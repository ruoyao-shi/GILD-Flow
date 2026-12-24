"""
Post-hoc fix for DeepCCA cross-fitted representation (no retraining).

The original DeepCCA script stacked the two held-out halves WITHOUT
standardizing each half:
    Y_deepcca_crossfit[idx1] = dcca2_new_X1
    Y_deepcca_crossfit[idx2] = dcca1_X2
This script standardizes each half with its own mean/sd (same convention
as flow / CCA / GFA), recomputes the truth-matching metrics, and saves a
copy of the original results with ONLY these keys replaced:
    Y_deepcca_crossfit, DeepCCA_frob_n,
    DeepCCA_mean_abs_match_score, DeepCCA_solution
All other keys (models, LinearCCA weights, alignment, Bhat, beta_*) are
copied unchanged, so summary.py only needs its input path changed.

Snakemake inputs:  dat, deepcca
Snakemake output:  out
"""
import torch
import pandas as pd
from scipy.optimize import linear_sum_assignment

dat = torch.load(snakemake.input["dat"], weights_only=False, map_location="cpu")
res = torch.load(snakemake.input["deepcca"], weights_only=False, map_location="cpu")

Z_true = dat["Z_true"].float()
idx1 = dat["idx1"]
idx2 = dat["idx2"]


def standardize(A, eps=1e-8):
    return (A - A.mean(dim=0, keepdim=True)) / (A.std(dim=0, keepdim=True) + eps)


def normalize_cols_l2(A, eps=1e-8):
    A_centered = A - A.mean(dim=0, keepdim=True)
    col_l2 = torch.sqrt(torch.sum(A_centered ** 2, dim=0, keepdim=True))
    return A_centered / (col_l2 + eps)


# identical to min_norm_scores in the DeepCCA script (same output format)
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
    }
    if return_Q:
        result["Q"] = Q.detach()
    return result


Y_old = res["Y_deepcca_crossfit"].float()

# sanity check: recomputing on the OLD representation should reproduce the saved score
old_check = min_norm_scores(f_true=Z_true, f_hat=Y_old)
print(f"saved old score   : {res['DeepCCA_mean_abs_match_score']:.6f}", flush=True)
print(f"recomputed old    : {old_check['mean_abs_match_score']:.6f}", flush=True)

# each held-out half standardized with its own mean/sd
Y_new = torch.empty_like(Y_old)
Y_new[idx1] = standardize(Y_old[idx1])   # = standardize(dcca2_new_X1)
Y_new[idx2] = standardize(Y_old[idx2])   # = standardize(dcca1_X2)

res_truth = min_norm_scores(f_true=Z_true, f_hat=Y_new, return_Q=True)
print(f"new score         : {res_truth['mean_abs_match_score']:.6f}", flush=True)
print(f"old frob / new frob: {res['DeepCCA_frob_n']:.4f} / {res_truth['frob_n']:.4f}", flush=True)

out = dict(res)
out["Y_deepcca_crossfit"] = Y_new.cpu()
out["DeepCCA_frob_n"] = float(res_truth["frob_n"])
out["DeepCCA_mean_abs_match_score"] = float(res_truth["mean_abs_match_score"])
out["DeepCCA_solution"] = res_truth["solution"].to_dict(orient="list")

torch.save(out, snakemake.output["out"])
