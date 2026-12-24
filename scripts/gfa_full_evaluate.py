"""
GFA on the FULL data (no sample splitting): factor recovery vs Z_true.

Factor scores for all n individuals are obtained by projecting the full
phenotype matrix onto the full-data GFA factors F (same projection as
gfa_evaluate.py), then matched to Z_true with the same min_norm_scores.
No split-to-split alignment or cross-fit stacking is needed.
"""
import torch
import pandas as pd
from scipy.optimize import linear_sum_assignment

dat = torch.load(snakemake.input["dat"], weights_only=False, map_location="cpu")
X = dat["X"].float()
Z_true = dat["Z_true"].float()

F_full = torch.tensor(pd.read_csv(snakemake.input["F"]).values, dtype=torch.float32)


def standardize(A, eps=1e-8):
    return (A - A.mean(dim=0, keepdim=True)) / (A.std(dim=0, keepdim=True) + eps)


def normalize_cols_l2(A, eps=1e-8):
    A_centered = A - A.mean(dim=0, keepdim=True)
    col_l2 = torch.sqrt(torch.sum(A_centered ** 2, dim=0, keepdim=True))
    return A_centered / (col_l2 + eps)


# identical to min_norm_scores in gfa_evaluate.py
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


# identical to project_factor_scores in gfa_evaluate.py
def project_factor_scores(X_in, F_loadings, eps=1e-8):
    X_in_std = standardize(X_in)
    FtF = F_loadings.T @ F_loadings
    FtF_reg = FtF + eps * torch.eye(FtF.shape[0])
    return X_in_std @ F_loadings @ torch.linalg.inv(FtF_reg)


Y_gfa_full = standardize(project_factor_scores(X, F_full))     # n x k_hat

res_truth = min_norm_scores(f_true=Z_true, f_hat=Y_gfa_full)
n_match_truth = int((res_truth["solution"]["absolute_match_score"] > 0.8).sum())

print(f"GFA full: {F_full.shape[1]} factors | match = {res_truth['mean_abs_match_score']:.4f} | "
      f"frob = {res_truth['frob_n']:.4f} | n_match(>0.8) = {n_match_truth}", flush=True)

torch.save(
    {
        "Y_gfa_full": Y_gfa_full.cpu(),
        "GFA_full_frob_n": float(res_truth["frob_n"]),
        "GFA_full_mean_abs_match_score": float(res_truth["mean_abs_match_score"]),
        "GFA_full_n_match": n_match_truth,
        "GFA_full_n_factors_hat": res_truth["n_factors_hat"],
        "GFA_full_solution": res_truth["solution"].to_dict(orient="list"),
    },
    snakemake.output["out"]
)
