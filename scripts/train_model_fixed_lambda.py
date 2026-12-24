import torch
import pyro
import pyro.distributions as dist
import pyro.distributions.transforms as T
import torch.nn as nn
import pandas as pd
from scipy.optimize import linear_sum_assignment
from pyro.nn import AutoRegressiveNN
from pyro.distributions.transforms.spline_autoregressive import SplineAutoregressive
from pyro.nn import DenseNN
from pyro.distributions.transforms.spline_coupling import SplineCoupling

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}", flush=True)

nrep = int(snakemake.wildcards["nrep"])
split_id = int(snakemake.wildcards["split"])
num_flow_layers = int(snakemake.wildcards["flow_layers"])
num_nn_layers = int(snakemake.wildcards["nn_layers"])
spline_order = snakemake.wildcards["spline_order"]

# ---- lambda和lam_gen都直接从wildcard读取 ----
fixed_lambda = float(snakemake.wildcards["lam"])
fixed_lam_gen = float(snakemake.wildcards["lam_gen"])

dat = torch.load(snakemake.input["dat"], weights_only=False)

X = dat["X"].float().to(device)
G = dat["G"].float().to(device)
Z_true = dat["Z_true"].float().to(device)
B_true = dat["B_true"].float().to(device)
idx1 = dat["idx1"].to(device)
idx2 = dat["idx2"].to(device)

if split_id == 1:
    split_idx = idx1
else:
    split_idx = idx2
X_split = X[split_idx]
G_split = G[split_idx]


def standardize(A, eps=1e-8):
    return (A - A.mean(dim=0, keepdim=True)) / (A.std(dim=0, keepdim=True) + eps)


def W(Y, G):
    Y = standardize(Y)
    denominator = torch.sum(Y ** 2)
    GtG = G.T @ G
    GtY = G.T @ Y
    beta = torch.linalg.solve(GtG, GtY)
    numerator = torch.sum(GtY * beta)
    return numerator / denominator


def W_per_factor(Y, G, eps=1e-8):
    """每个因子各自的R2 (跟G的解释度)，向量长度=k"""
    Y = standardize(Y)
    Yc = Y - Y.mean(dim=0, keepdim=True)
    B = torch.linalg.solve(G.T @ G, G.T @ Yc)
    HY = G @ B
    numerator = torch.sum(Yc * HY, dim=0)
    denominator = torch.sum(Yc ** 2, dim=0)
    return numerator / (denominator + eps)


def W_balanced(Y, G, eps=1e-4):
    """
    几何平均版本的W (通过对每个因子的R2取log再平均实现)。
    根据AM-GM不等式，在算术平均(=原始W，旋转不变)固定的前提下，
    几何平均在所有因子R2均匀分布时最大 —— 这能打破旋转对称性，
    逼模型把遗传信号均匀分配到全部k个因子上，而不是集中在少数几个上。
    clamp下限(eps)防止训练早期某个因子R2接近0时log炸掉。
    """
    W_each = W_per_factor(Y, G)
    W_each_clamped = torch.clamp(W_each, min=eps)
    return torch.mean(torch.log(W_each_clamped))


#active_snps = B_true.abs().sum(dim=1) > 0


def P_shared_SNP(Y, G, eps=1e-8):
    Y = standardize(Y)
    Yc = Y - Y.mean(dim=0, keepdim=True)
    B_est = torch.linalg.solve(G.T @ G, G.T @ Yc)
    B_penalty = B_est
    row_l1 = torch.linalg.vector_norm(B_penalty, ord=1, dim=1)
    row_l2 = torch.linalg.vector_norm(B_penalty, ord=2, dim=1)
    p_Y = torch.sum(row_l1 / (row_l2 + eps))
    return p_Y, B_est


def W_balanced_topq(Y, G, q, eps=1e-4):
    W_each = W_per_factor(Y, G)
    W_topq = torch.topk(W_each, k=q, largest=True).values
    return torch.mean(torch.log(torch.clamp(W_topq, min=eps)))


def genetic_redundancy_penalty(Y, G, eps=1e-8):
    """
    只惩罚'能被基因型解释的部分'之间的冗余(协方差)，而不是整个表型的相关性。
    对角线Cg_ii ≈ 每个因子的R2；非对角线Cg_ij衡量两个因子的遗传信号有多重复。
    正确留空的维度(Cg_ii≈0)对这个惩罚的贡献为0；复制品(跟已有因子的遗传信号
    高度相关)会被显著惩罚，且惩罚随相关程度单调递增，不存在logdet版本
    (W_logdet)那种"+alpha*I"托底导致复制反而不吃亏的问题。
    """
    Y = standardize(Y)
    Yc = Y - Y.mean(dim=0, keepdim=True)
    B = torch.linalg.solve(G.T @ G, G.T @ Yc)
    HY = G @ B
    Cg = HY.T @ HY / (Y.shape[0] - 1)
    off_diag = Cg - torch.diag(torch.diag(Cg))
    return torch.sum(off_diag ** 2) / Y.shape[1]


def objective(Y, G, lam=1.0, lam_gen=1.0):
    W_bal = W(Y, G)   # 用普通W(不是W_balanced): 避免"每维必须有信号"跟
                       # genetic_redundancy_penalty的"不许复制"两个约束互相矛盾
    P_Y, B_est = P_shared_SNP(Y, G)
    D_Y = genetic_redundancy_penalty(Y, G)
    obj = W_bal - lam * P_Y - lam_gen * D_Y
    return obj, W_bal, P_Y, D_Y, B_est


def f_theta(X, transforms):
    Y = X
    for t in transforms:
        Y = t(Y)
    return Y


def my_spline_autoregressive(input_dim, hidden_dims=None, count_bins=8, bound=3.0, order="linear"):
    if hidden_dims is None:
        hidden_dims = [input_dim * 10, input_dim * 10]
    if order == "linear":
        param_dims = [count_bins, count_bins, count_bins - 1, count_bins]
    elif order == "quadratic":
        param_dims = [count_bins, count_bins, count_bins - 1]
    else:
        raise ValueError("order must be 'linear' or 'quadratic'")
    arn = AutoRegressiveNN(input_dim, hidden_dims, param_dims=param_dims)
    return SplineAutoregressive(input_dim, arn, count_bins=count_bins, bound=bound, order=order)


use_learnable_rotation = True  # 设成False可以退回原来固定的Permute做对比

def my_spline_coupling(
    input_dim, split_dim=None, hidden_dims=None, count_bins=8, bound=3.0, order="linear"
):
    if split_dim is None:
        split_dim = input_dim // 2
    if hidden_dims is None:
        hidden_dims = [input_dim * 10, input_dim * 10]
    if order == "linear":
        param_dims = [
            (input_dim - split_dim) * count_bins,
            (input_dim - split_dim) * count_bins,
            (input_dim - split_dim) * (count_bins - 1),
            (input_dim - split_dim) * count_bins
        ]
    elif order == "quadratic":
        param_dims = [
            (input_dim - split_dim) * count_bins,
            (input_dim - split_dim) * count_bins,
            (input_dim - split_dim) * (count_bins - 1)
        ]
    nn_ = DenseNN(split_dim, hidden_dims, param_dims=param_dims)
    return SplineCoupling(input_dim, split_dim, nn_, count_bins=count_bins, bound=bound, order=order)


def build_transforms(k, num_flow_layers, num_nn_layers, hidden_width=512):
    hidden_dims = [hidden_width] * num_nn_layers
    transforms = []
    for _ in range(num_flow_layers):
        t_spline = my_spline_autoregressive(
            input_dim=k, count_bins=16, hidden_dims=hidden_dims, order=spline_order
        )
        transforms.append(t_spline)

        if use_learnable_rotation:
            transforms.append(T.householder(input_dim=k, count_transforms=k))
        else:
            transforms.append(T.Permute(torch.randperm(k, device=device)))
    return transforms, hidden_dims


k = X.shape[1]
hidden_width = 512   # 跟你现在正式流程用的值保持一致

pyro.clear_param_store()
train_seed = (nrep * 1000 + split_id * 100 + num_flow_layers * 10 + num_nn_layers)
torch.manual_seed(train_seed)
pyro.set_rng_seed(train_seed)

transforms, hidden_dims = build_transforms(
    k=k, num_flow_layers=num_flow_layers, num_nn_layers=num_nn_layers, hidden_width=hidden_width
)
flow_modules = nn.ModuleList([t for t in transforms if isinstance(t, nn.Module)])
flow_modules = flow_modules.to(device)
arn_params = []
householder_params = []
for t in transforms:
    if isinstance(t, SplineAutoregressive):
        arn_params.extend(list(t.parameters()))
    elif hasattr(t, "u_unnormed"):
        householder_params.extend(list(t.parameters()))

# Sanity check: every parameter must land in exactly one group
total_grouped = len(arn_params) + len(householder_params)
total_all = len(list(flow_modules.parameters()))
assert total_grouped == total_all, (
    f"Parameter grouping mismatch: grouped={total_grouped}, total={total_all}. "
    f"Some layer type isn't being captured by the isinstance/hasattr checks."
)

optimizer = torch.optim.Adam(
    [
        {"params": arn_params, "weight_decay": 1e-4},
        {"params": householder_params, "weight_decay": 0.0}
    ],
    lr=1e-4
)

num_steps = 3000
checkpoint_every = 50  # 每50步存一次'健康状态'，开销相对3000步可以忽略

last_good_state = {k_: v.clone() for k_, v in flow_modules.state_dict().items()}
last_good_step = 0

training_trace = []
for step in range(num_steps):
    optimizer.zero_grad()
    for t in transforms:
        if hasattr(t, "clear_cache"):
            t.clear_cache()
    Y_split = f_theta(X_split, transforms)

    if not torch.isfinite(Y_split).all():
        print(f"NON-FINITE Y at step {step} (lambda={fixed_lambda:.6g}, lam_gen={fixed_lam_gen:.6g}). "
              f"Rolling back to step={last_good_step}.", flush=True)
        flow_modules.load_state_dict(last_good_state)
        break

    obj, W_bal_value, P_value, D_value, _ = objective(
        Y_split, G_split, lam=fixed_lambda, lam_gen=fixed_lam_gen
    )

    if not torch.isfinite(obj):
        print(f"NON-FINITE objective at step {step} (lambda={fixed_lambda:.6g}, lam_gen={fixed_lam_gen:.6g}) | "
              f"W_bal={W_bal_value.item()} | P={P_value.item()} | D={D_value.item()}. "
              f"Rolling back to step={last_good_step}.", flush=True)
        flow_modules.load_state_dict(last_good_state)
        break

    loss = -obj
    loss.backward()

    grad_norm = torch.nn.utils.clip_grad_norm_(
        flow_modules.parameters(), max_norm=5.0, error_if_nonfinite=False
    )

    if not torch.isfinite(grad_norm):
        print(f"NON-FINITE gradient at step {step} (lambda={fixed_lambda:.6g}, lam_gen={fixed_lam_gen:.6g}). "
              f"Rolling back to step={last_good_step}.", flush=True)
        flow_modules.load_state_dict(last_good_state)
        break

    optimizer.step()

    with torch.no_grad():
        W_plain_value = W(Y_split, G_split)  # 跟W_bal是同一个函数结果，这里保留只是为了trace列名一致

    training_trace.append({
        "step": step,
        "objective": obj.item(),
        "W_balanced": W_bal_value.item(),
        "W_plain": W_plain_value.item(),
        "P": P_value.item(),
        "D": D_value.item(),
    })

    if step % checkpoint_every == 0:
        last_good_state = {k_: v.clone() for k_, v in flow_modules.state_dict().items()}
        last_good_step = step

    if step % 200 == 0:
        print(f"lambda={fixed_lambda:.6g} | lam_gen={fixed_lam_gen:.6g} | split={split_id} | step={step:4d} | "
              f"obj={obj.item():.4f} | W={W_bal_value.item():.4f} | "
              f"P={P_value.item():.2f} | D={D_value.item():.4f}", flush=True)

# ==================================================
# 诊断: 检查每一层的输出是否大量超出spline的bound=3范围
# ==================================================
with torch.no_grad():
    for t in transforms:
        if hasattr(t, "clear_cache"):
            t.clear_cache()
    Y = X_split
    for j, t in enumerate(transforms):
        Y = t(Y)
        print(
            j,
            type(t).__name__,
            Y.abs().max().item(),
            (Y.abs() > 3).float().mean().item(),
            flush=True
        )

X1 = X[idx1]
X2 = X[idx2]
with torch.no_grad():
    for t in transforms:
        if hasattr(t, "clear_cache"):
            t.clear_cache()
    fhat_X1 = f_theta(X1, transforms)
    for t in transforms:
        if hasattr(t, "clear_cache"):
            t.clear_cache()
    fhat_X2 = f_theta(X2, transforms)

training_trace_df = pd.DataFrame(training_trace)

torch.save(
    {
        "split": split_id,
        "lam": fixed_lambda,
        "lam_gen": fixed_lam_gen,
        "fhat_X1": fhat_X1.cpu(),
        "fhat_X2": fhat_X2.cpu(),
        "training_trace": training_trace_df.to_dict(orient="list"),
    },
    snakemake.output["results"]
)