import torch
import pandas as pd
from scipy.optimize import linear_sum_assignment

lam = float(snakemake.wildcards["lam"])
lam_gen = float(snakemake.wildcards["lam_gen"])

dat = torch.load(snakemake.input["dat"], weights_only=False)
res1 = torch.load(snakemake.input["results1"], weights_only=False)
res2 = torch.load(snakemake.input["results2"], weights_only=False)

X = dat["X"].float()
G = dat["G"].float()
Z_true = dat["Z_true"].float()
B_true = dat["B_true"].float()
idx1 = dat["idx1"]
idx2 = dat["idx2"]

fhat1_X1 = res1["fhat_X1"].float()
fhat1_X2 = res1["fhat_X2"].float()
fhat2_X1 = res2["fhat_X1"].float()
fhat2_X2 = res2["fhat_X2"].float()

active_snps = B_true.abs().sum(dim=1) > 0


def standardize(A, eps=1e-8):
    return (A - A.mean(dim=0, keepdim=True)) / (A.std(dim=0, keepdim=True) + eps)


def normalize_cols_l2(A, eps=1e-8):
    A_centered = A - A.mean(dim=0, keepdim=True)
    col_l2 = torch.sqrt(torch.sum(A_centered ** 2, dim=0, keepdim=True))
    return A_centered / (col_l2 + eps)


def min_norm_scores(f_true, f_hat, return_Q=False, eps=1e-8):
    dev = f_true.device
    f_true_norm = normalize_cols_l2(f_true, eps=eps)
    f_hat_norm = normalize_cols_l2(f_hat, eps=eps)
    d = f_true_norm.T @ f_hat_norm
    true_idx_np, est_idx_np = linear_sum_assignment(-torch.abs(d).detach().cpu().numpy())
    true_idx = torch.tensor(true_idx_np, device=dev)
    est_idx = torch.tensor(est_idx_np, device=dev)
    matched_scores = d[true_idx, est_idx]
    signs = torch.sign(matched_scores)
    signs[signs == 0] = 1.0
    Q = torch.zeros(f_hat.shape[1], f_true.shape[1], device=dev)
    Q[est_idx, true_idx] = signs
    f_hat_aligned = f_hat_norm @ Q
    squared_error = (f_true_norm - f_hat_aligned) ** 2
    frob_n = torch.sqrt(squared_error.sum())
    result = {"frob_n": frob_n.item(), "mean_abs_match_score": torch.abs(matched_scores).mean().item()}
    if return_Q:
        result["Q"] = Q.detach()
    return result


def W(Y, G):
    Y = standardize(Y)
    denominator = torch.sum(Y ** 2)
    GtG = G.T @ G
    GtY = G.T @ Y
    beta = torch.linalg.solve(GtG, GtY)
    numerator = torch.sum(GtY * beta)
    return numerator / denominator


def W_per_factor(Y, G, eps=1e-8):
    """诊断用：样本外每个因子各自的R2，看是否比之前更均匀了"""
    Y = standardize(Y)
    Yc = Y - Y.mean(dim=0, keepdim=True)
    B = torch.linalg.solve(G.T @ G, G.T @ Yc)
    HY = G @ B
    numerator = torch.sum(Yc * HY, dim=0)
    denominator = torch.sum(Yc ** 2, dim=0)
    return numerator / (denominator + eps)


def W_balanced(Y, G, eps=1e-4):
    """
    几何平均版本的W，仅作为诊断参照(对比算术平均W_oos均匀度如何)。
    注意: 训练时实际优化的是plain W，不是这个W_balanced -- 见objective()。
    """
    W_each = W_per_factor(Y, G)
    W_each_clamped = torch.clamp(W_each, min=eps)
    return torch.mean(torch.log(W_each_clamped))


def P_shared_SNP(Y, G, eps=1e-8):
    Y = standardize(Y)
    Yc = Y - Y.mean(dim=0, keepdim=True)
    B_est = torch.linalg.solve(G.T @ G, G.T @ Yc)
    B_penalty = B_est[active_snps]
    row_l1 = torch.linalg.vector_norm(B_penalty, ord=1, dim=1)
    row_l2 = torch.linalg.vector_norm(B_penalty, ord=2, dim=1)
    return torch.sum(row_l1 / (row_l2 + eps))


def genetic_redundancy_penalty(Y, G, eps=1e-8):
    Y = standardize(Y)
    Yc = Y - Y.mean(dim=0, keepdim=True)
    B = torch.linalg.solve(G.T @ G, G.T @ Yc)
    HY = G @ B
    Cg = HY.T @ HY / (Y.shape[0] - 1)
    off_diag = Cg - torch.diag(torch.diag(Cg))
    return torch.sum(off_diag ** 2) / Y.shape[1]


def objective(Y, G, lam, lam_gen):
    W_Y = W(Y, G)
    P_Y = P_shared_SNP(Y, G)
    D_Y = genetic_redundancy_penalty(Y, G)
    return W_Y - lam * P_Y - lam_gen * D_Y, W_Y, P_Y, D_Y


# ==================================================
# Align two splits' factor order, then build pure out-of-sample crossfit
# ==================================================
Y1_full = torch.cat([fhat1_X1, fhat1_X2], dim=0)
Y2_full = torch.cat([fhat2_X1, fhat2_X2], dim=0)
alignment = min_norm_scores(f_true=Y1_full, f_hat=Y2_full, return_Q=True)
Q = alignment["Q"]
fhat2_new_X1 = fhat2_X1 @ Q

fhat_crossfit = torch.empty_like(X)
fhat_crossfit[idx1] = fhat2_new_X1
fhat_crossfit[idx2] = fhat1_X2

obj_oos, W_oos, P_oos, D_oos = objective(fhat_crossfit, G, lam=lam, lam_gen=lam_gen)
truth_alignment = min_norm_scores(f_true=Z_true, f_hat=fhat_crossfit)

W_each_oos = W_per_factor(fhat_crossfit, G)
W_balanced_oos = W_balanced(fhat_crossfit, G)
print("样本外每个因子的R2:", W_each_oos.tolist())
print("样本外 W_balanced (诊断参照, 训练时实际不用这个):", W_balanced_oos.item())
print("样本外 D (genetic_redundancy_penalty):", D_oos.item())

pd.DataFrame([{
    "lam": lam,
    "lam_gen": lam_gen,
    "W_oos": W_oos.item(),
    "W_balanced_oos": W_balanced_oos.item(),
    "P_oos": P_oos.item(),
    "D_oos": D_oos.item(),
    "obj_oos": obj_oos.item(),
    "truth_frob": truth_alignment["frob_n"],
    "truth_match_score": truth_alignment["mean_abs_match_score"],
    "W_each_min": W_each_oos.min().item(),
    "W_each_max": W_each_oos.max().item(),
    "W_each_std": W_each_oos.std().item(),
}]).to_csv(snakemake.output["out"], index=False)