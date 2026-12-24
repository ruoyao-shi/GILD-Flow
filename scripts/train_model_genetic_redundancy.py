import torch
import pyro
import pyro.distributions as dist
import pyro.distributions.transforms as T
import torch.nn as nn
import pandas as pd
from scipy.optimize import linear_sum_assignment
from pyro.nn import AutoRegressiveNN
from pyro.distributions.transforms.spline_autoregressive import SplineAutoregressive

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}", flush=True)

nrep = int(snakemake.wildcards["nrep"])
split_id = int(snakemake.wildcards["split"])
num_flow_layers = int(snakemake.wildcards["flow_layers"])
num_nn_layers = int(snakemake.wildcards["nn_layers"])
cv_summary = pd.read_csv(snakemake.input["cv_summary"])
spline_order = snakemake.wildcards["spline_order"]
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

k = X.shape[1]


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


def genetic_redundancy_penalty(Y, G, eps=1e-8):
    Y = standardize(Y)
    Yc = Y - Y.mean(dim=0, keepdim=True)
    B = torch.linalg.solve(G.T @ G, G.T @ Yc)
    HY = G @ B
    Cg = HY.T @ HY / (Y.shape[0] - 1)
    off_diag = Cg - torch.diag(torch.diag(Cg))
    return torch.sum(off_diag ** 2) / Y.shape[1]


def objective(Y, G, lam=1.0, lam_gen=1.0):
    W_val = W(Y, G)
    P_Y, B_est = P_shared_SNP(Y, G)
    D_Y = genetic_redundancy_penalty(Y, G)
    obj = W_val - lam * P_Y - lam_gen * D_Y
    return obj, W_val, P_Y, D_Y, B_est


def f_theta(X, transforms):
    Y = X
    for t in transforms:
        Y = t(Y)
    return Y


def normalize_cols_l2(A, eps=1e-8):
    A_centered = A - A.mean(dim=0, keepdim=True)
    col_l2 = torch.sqrt(torch.sum(A_centered ** 2, dim=0, keepdim=True))
    return A_centered / (col_l2 + eps)


def min_norm_scores(f_true, f_hat, return_Q=False, eps=1e-8):
    k_true = f_true.shape[1]
    k_hat = f_hat.shape[1]
    dev = f_true.device

    f_true_norm = normalize_cols_l2(f_true, eps=eps)
    f_hat_norm = normalize_cols_l2(f_hat, eps=eps)

    d = f_true_norm.T @ f_hat_norm

    true_idx_np, est_idx_np = linear_sum_assignment(
        -torch.abs(d).detach().cpu().numpy()
    )

    true_idx = torch.tensor(true_idx_np, device=dev)
    est_idx = torch.tensor(est_idx_np, device=dev)

    matched_scores = d[true_idx, est_idx]

    signs = torch.sign(matched_scores)
    signs[signs == 0] = 1.0

    Q = torch.zeros(k_hat, k_true, device=dev)
    Q[est_idx, true_idx] = signs

    f_hat_aligned = f_hat_norm @ Q

    squared_error = (f_true_norm - f_hat_aligned) ** 2
    frob_n = torch.sqrt(squared_error.sum())
    per_component_error = squared_error.sum(dim=0)

    est_for_true = torch.empty(k_true, dtype=torch.long, device=dev)
    signed_score_for_true = torch.empty(k_true, dtype=f_true.dtype, device=dev)

    est_for_true[true_idx] = est_idx
    signed_score_for_true[true_idx] = matched_scores

    solution = pd.DataFrame({
        "true_component": torch.arange(k_true).cpu().numpy(),
        "estimated_component": est_for_true.cpu().numpy(),
        "signed_match_score": signed_score_for_true.detach().cpu().numpy(),
        "absolute_match_score": torch.abs(signed_score_for_true).detach().cpu().numpy(),
        "squared_error": per_component_error.detach().cpu().numpy()
    })

    solution = solution.sort_values("absolute_match_score", ascending=False).reset_index(drop=True)

    result = {
        "solution": solution,
        "frob_n": frob_n.item(),
        "mean_abs_match_score": torch.abs(matched_scores).mean().item(),
        "f_true_normalized": f_true_norm.detach(),
        "f_hat_aligned": f_hat_aligned.detach(),
        "similarity_matrix": d.detach()
    }

    if return_Q:
        result["Q"] = Q.detach()

    return result


def my_spline_autoregressive(
    input_dim, hidden_dims=None, count_bins=8, bound=3.0, order="linear"
):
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


def build_transforms(k, num_flow_layers, num_nn_layers, hidden_width=512):
    hidden_dims = [hidden_width] * num_nn_layers
    transforms = []
    for _ in range(num_flow_layers):
        transforms.append(
            my_spline_autoregressive(
                input_dim=k, count_bins=16, hidden_dims=hidden_dims, order=spline_order
            )
        )
        transforms.append(T.householder(input_dim=k, count_transforms=k))
    return transforms, hidden_dims


# Final training on full data with best (lambda, lam_gen) pair from joint CV
hidden_width = 512
pyro.clear_param_store()
train_seed = (nrep * 1000 + split_id * 100 + num_flow_layers * 10 + num_nn_layers)
torch.manual_seed(train_seed)
pyro.set_rng_seed(train_seed)
transforms, hidden_dims = build_transforms(
    k=k,
    num_flow_layers=num_flow_layers,
    num_nn_layers=num_nn_layers,
    hidden_width=hidden_width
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

total_grouped = len(arn_params) + len(householder_params)
total_all = len(list(flow_modules.parameters()))
assert total_grouped == total_all, (
    f"Parameter grouping mismatch: grouped={total_grouped}, total={total_all}."
)

optimizer = torch.optim.Adam(
    [
        {"params": arn_params, "weight_decay": 1e-4},
        {"params": householder_params, "weight_decay": 0.0}
    ],
    lr=1e-4
)

# cv_summary is already sorted by frob_val ascending (best first) -- take row 0
best_lambda = cv_summary.iloc[0]["lambda"]
best_lam_gen = cv_summary.iloc[0]["lam_gen"]
num_steps = 3000
checkpoint_every = 50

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
        print(f"NON-FINITE Y at step {step} (lambda={best_lambda:.6g}, lam_gen={best_lam_gen:.6g}). "
              f"Rolling back to step={last_good_step}.", flush=True)
        flow_modules.load_state_dict(last_good_state)
        break

    obj, W_value, P_value, D_value, _ = objective(
        Y_split, G_split, lam=best_lambda, lam_gen=best_lam_gen
    )

    if not torch.isfinite(obj):
        print(f"NON-FINITE objective at step {step} (lambda={best_lambda:.6g}, lam_gen={best_lam_gen:.6g}) | "
              f"W={W_value.item()} | P={P_value.item()} | D={D_value.item()}. "
              f"Rolling back to step={last_good_step}.", flush=True)
        flow_modules.load_state_dict(last_good_state)
        break

    loss = -obj
    loss.backward()

    grad_norm = torch.nn.utils.clip_grad_norm_(
        flow_modules.parameters(), max_norm=5.0, error_if_nonfinite=False
    )

    if not torch.isfinite(grad_norm):
        print(f"NON-FINITE gradient at step {step} (lambda={best_lambda:.6g}, lam_gen={best_lam_gen:.6g}). "
              f"Rolling back to step={last_good_step}.", flush=True)
        flow_modules.load_state_dict(last_good_state)
        break

    optimizer.step()

    training_trace.append({
        "step": step,
        "objective": obj.item(),
        "W": W_value.item(),
        "P": P_value.item(),
        "D": D_value.item(),
    })

    if step % checkpoint_every == 0:
        last_good_state = {k_: v.clone() for k_, v in flow_modules.state_dict().items()}
        last_good_step = step

    if step % 100 == 0:
        print(
            f"split={split_id} | step={step:4d} | "
            f"lambda={best_lambda:.6g} | lam_gen={best_lam_gen:.6g} | "
            f"obj={obj.item():.4f} | W={W_value.item():.4f} | "
            f"P={P_value.item():.2f} | D={D_value.item():.4f}",
            flush=True)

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

with torch.no_grad():
    for t in transforms:
        if hasattr(t, "clear_cache"):
            t.clear_cache()
    Y_split_final = f_theta(X_split, transforms)
    obj_final, W_final, P_final, D_final, _ = objective(
        Y_split_final, G_split, lam=best_lambda, lam_gen=best_lam_gen
    )


torch.save(
    {
        "flow_state_dict": flow_modules.state_dict(),
        "best_lambda": float(best_lambda),
        "best_lam_gen": float(best_lam_gen),
        "k": k,
        "num_flow_layers": num_flow_layers,
        "num_nn_layers": num_nn_layers,
        "hidden_width": hidden_width,
        "hidden_dims": hidden_dims,
        "count_bins": 16,
    },
    snakemake.output["model"]
)
torch.save(
    {
        "split": split_id,
        "fhat_X1": fhat_X1.cpu(),
        "fhat_X2": fhat_X2.cpu(),
        "objective_final": obj_final.item(),
        "W_final": W_final.item(),
        "P_final": P_final.item(),
        "D_final": D_final.item(),
        "training_trace": training_trace_df.to_dict(orient="list"),
    },
    snakemake.output["results"]
)