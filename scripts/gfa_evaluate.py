import torch
import pandas as pd
from scipy.optimize import linear_sum_assignment

nrep = int(snakemake.wildcards["nrep"])
dat = torch.load(snakemake.input["dat"], weights_only=False)

X = dat["X"].float()
B_true = dat["B_true"].float()
Z_true = dat["Z_true"].float()
G = dat["G"].float()
idx1 = dat["idx1"]
idx2 = dat["idx2"]

X1, X2 = X[idx1], X[idx2]
G1, G2 = G[idx1], G[idx2]

active_snps = B_true.abs().sum(dim=1) > 0

F1 = torch.tensor(pd.read_csv(snakemake.input["F1"]).values, dtype=torch.float32)
F2 = torch.tensor(pd.read_csv(snakemake.input["F2"]).values, dtype=torch.float32)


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

    d = f_true_norm.T @ f_hat_norm  # k_true x k_hat

    # GFA may return fewer/more factors than q_true; linear_sum_assignment
    # handles the rectangular case, matching min(k_true, k_hat) pairs.
    true_idx_np, est_idx_np = linear_sum_assignment(
        -torch.abs(d).detach().cpu().numpy()
    )
    true_idx = torch.tensor(true_idx_np, device=dev)
    est_idx = torch.tensor(est_idx_np, device=dev)

    matched_scores = d[true_idx, est_idx]
    signs = torch.sign(matched_scores)
    signs[signs == 0] = 1.0

    # Q maps f_hat's columns onto f_true's column space/order:
    # f_hat_norm (n x k_hat) @ Q (k_hat x k_true) -> (n x k_true)
    Q = torch.zeros(f_hat.shape[1], f_true.shape[1], device=dev)
    Q[est_idx, true_idx] = signs
    f_hat_aligned = f_hat_norm @ Q  # n x k_true, directly comparable to f_true_norm

    squared_error = (f_true_norm - f_hat_aligned) ** 2
    frob_n = torch.sqrt(squared_error.sum())

    solution = pd.DataFrame({
        "true_component": true_idx.cpu().numpy(),
        "estimated_component": est_idx.cpu().numpy(),
        "signed_match_score": matched_scores.detach().cpu().numpy(),
        "absolute_match_score": torch.abs(matched_scores).detach().cpu().numpy(),
    })
    solution = solution.sort_values("absolute_match_score", ascending=False).reset_index(drop=True)

    result = {
        "solution": solution,
        "frob_n": frob_n.item(),
        "mean_abs_match_score": torch.abs(matched_scores).mean().item(),
        "n_factors_hat": f_hat.shape[1],
    }
    if return_Q:
        result["Q"] = Q.detach()
    return result

# X = Y @ F^T
# X @ F = Y @ (F^T @ F)
# Y = X @ F @ (F^T @ F)^(-1)
def project_factor_scores(X_in, F_loadings, eps=1e-8):
    """
    Regression-based factor score estimate:
    if X ~ Zscore @ F^T, then Zscore_hat = X @ F @ (F^T F)^-1
    """
    X_in_std = standardize(X_in)
    FtF = F_loadings.T @ F_loadings
    FtF_reg = FtF + eps * torch.eye(FtF.shape[0])
    Yhat = X_in_std @ F_loadings @ torch.linalg.inv(FtF_reg)
    return Yhat


# ==================================================
# Cross-fitting, mirroring the CCA/flow baselines:
#   F1 (learned from split-1 summary stats) is applied out-of-sample
#   to split-2 individuals, and vice versa.
# ==================================================

Yhat_F1_on_X2 = project_factor_scores(X2, F1)  # out-of-sample for split2
Yhat_F2_on_X1 = project_factor_scores(X1, F2)  # out-of-sample for split1

# Also compute in-sample versions for both splits, to align F2's factor
# ordering/signs to F1's (same spirit as the flow/CCA alignment step)
Yhat_F1_on_X1 = project_factor_scores(X1, F1)
Yhat_F2_on_X2 = project_factor_scores(X2, F2)

Y1_full = torch.cat([Yhat_F1_on_X1, Yhat_F1_on_X2], dim=0)
Y2_full = torch.cat([Yhat_F2_on_X1, Yhat_F2_on_X2], dim=0)

alignment = min_norm_scores(f_true=Y1_full, f_hat=Y2_full, return_Q=True)
Q = alignment["Q"]

Yhat_F2_on_X1_aligned = Yhat_F2_on_X1 @ Q

n_factors_F1 = F1.shape[1]
n_factors_F2 = F2.shape[1]
matched = Q.abs().sum(dim=0) > 0
Yhat_F2_on_X1_aligned = Yhat_F2_on_X1_aligned[:, matched]
Yhat_F1_on_X2_matched = Yhat_F1_on_X2[:, matched]

# Cross-fitted representation: each person gets only an out-of-sample score
n_factors_hat = int(matched.sum())
Y_gfa_crossfit = torch.empty(X.shape[0], n_factors_hat, dtype=X.dtype)
#Y_gfa_crossfit[idx1] = Yhat_F2_on_X1_aligned
#Y_gfa_crossfit[idx2] = Yhat_F1_on_X2
Y_gfa_crossfit[idx1] = standardize(Yhat_F2_on_X1_aligned)
Y_gfa_crossfit[idx2] = standardize(Yhat_F1_on_X2_matched)

res_truth = min_norm_scores(f_true=Z_true, f_hat=Y_gfa_crossfit, return_Q=False)

n_match_alignment = (
    alignment["solution"]["absolute_match_score"] > 0.8
).sum()
n_match_truth = (
    res_truth["solution"]["absolute_match_score"] > 0.8
).sum()

torch.save(
    {
        "GFA_alignment_frob": float(alignment["frob_n"]),
        "GFA_alignment_match_score": float(alignment["mean_abs_match_score"]),
        "GFA_alignment_n_match": int(n_match_alignment),
        "GFA_alignment_solution": alignment["solution"].to_dict(orient="list"),

        "Y_gfa_crossfit": Y_gfa_crossfit.cpu(),

        "GFA_frob_n": float(res_truth["frob_n"]),
        "GFA_mean_abs_match_score": float(res_truth["mean_abs_match_score"]),
        "GFA_n_match": int(n_match_truth),
        "GFA_n_factors_hat": res_truth["n_factors_hat"],   # retained = min(k1, k2)
        "GFA_n_factors_F1": n_factors_F1,
        "GFA_n_factors_F2": n_factors_F2,
        "GFA_solution": res_truth["solution"].to_dict(orient="list"),
    },
    snakemake.output["out"]
)