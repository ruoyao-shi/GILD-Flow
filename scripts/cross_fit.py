import torch
import pyro
import pyro.distributions as dist
import pyro.distributions.transforms as T
import torch.nn as nn
import pandas as pd
from scipy.optimize import linear_sum_assignment

dat = torch.load(snakemake.input["dat"], weights_only=False)
res1 = torch.load(snakemake.input["results1"],weights_only=False)
res2 = torch.load(snakemake.input["results2"],weights_only=False)

X = dat["X"].float()
G = dat["G"].float()
Z_true = dat["Z_true"].float()
B_true = dat["B_true"].float()
idx1 = dat["idx1"]
idx2 = dat["idx2"]
G1 = G[idx1]
G2 = G[idx2]
# f1 predictions
fhat1_X1 = res1["fhat_X1"].float()
fhat1_X2 = res1["fhat_X2"].float()

# f2 predictions
fhat2_X1 = res2["fhat_X1"].float()
fhat2_X2 = res2["fhat_X2"].float()

active_snps = B_true.abs().sum(dim=1) > 0

n = 30000  # individuals
p = 1000    # SNPs
q = 10      # true latent genetic phenotype components
k = 20     # observed phenotypes
def standardize(A, eps=1e-8):
    return (A - A.mean(dim=0, keepdim=True)) / (A.std(dim=0, keepdim=True) + eps)
    
def W(Y, G):
    Y = standardize(Y)
    n = G.shape[0]
    one = torch.ones(n, 1)
    I = torch.eye(n)

    M = I - one @ one.T / n
    H = G @ torch.linalg.solve(G.T @ G, G.T)

    numerator = torch.trace(Y.T @ H @ Y)
    denominator = torch.trace(Y.T @ M @ Y)

    return numerator / denominator

def P_shared_SNP(Y, G, eps=1e-8):
    Y = standardize(Y)
    # Equivalent to M @ Y, without explicitly constructing M
    Yc = Y - Y.mean(dim=0, keepdim=True)
    B_est = torch.linalg.solve(G.T @ G, G.T @ Yc)

    B_penalty = B_est
    # For each SNP row b_r
    row_l1 = torch.linalg.vector_norm(B_penalty, ord=1, dim=1)
    row_l2 = torch.linalg.vector_norm(B_penalty, ord=2, dim=1)

    p_Y = torch.sum(row_l1 / (row_l2 + eps))

    return p_Y, B_est

def objective(Y, G, lam=1.0):
    W_Y = W(Y, G)
    P_Y, B_est = P_shared_SNP(Y, G)

    obj = W_Y - lam * P_Y

    return obj, W_Y, P_Y, B_est

def f_theta(X, transforms):
    """
    Apply normalizing flow transformation to X.
    This is Y = f_theta(X).
    """
    Y = X
    for t in transforms:
        Y = t(Y)
    return Y
    
def recovery_score(Y, Z_true):
    Y = standardize(Y)
    Z_true = standardize(Z_true)

    corr_YZ = Y.T @ Z_true / (Y.shape[0] - 1)
    # for each learned component, find the absolute correlation with the most similar true component
    best_abs_corr = torch.abs(corr_YZ).max(dim=1).values

    return best_abs_corr.mean()

def normalize_cols_l2(A, eps=1e-8):
    """
    Center each column, then make each column have L2 norm = 1.

    Input:
        A: n x k

    Output:
        A_norm: n x k
    """
    A_centered = A - A.mean(dim=0, keepdim=True)

    col_l2 = torch.sqrt(
        torch.sum(A_centered ** 2, dim=0, keepdim=True)
    )

    A_norm = A_centered / (col_l2 + eps)

    return A_norm


def min_norm_scores(f_true, f_hat, return_Q=False, eps=1e-8):
    """
    Adapted from the GFA min_norm() logic.

    Assumes:
        f_true: n x k_true
        f_hat:  n x k_hat

    Steps:
        1. Center + L2-normalize columns.
        2. Match true and estimated components one-to-one,
           maximizing absolute dot product.
        3. Flip signs of matched estimated components if needed.
        4. Compute Frobenius norm after alignment.

    Returns:
        result dictionary containing frob_n, matching table,
        aligned estimated components, and optionally Q.
    """

    k_true = f_true.shape[1]
    k_hat = f_hat.shape[1]
    f_true_norm = normalize_cols_l2(f_true, eps=eps)
    f_hat_norm = normalize_cols_l2(f_hat, eps=eps)

    # k_true x k_hat similarity matrix
    # Since both matrices are centered and L2-normalized,
    # this is approximately the correlation matrix.
    d = f_true_norm.T @ f_hat_norm

    # One-to-one matching that maximizes absolute similarity
    true_idx_np, est_idx_np = linear_sum_assignment(
        -torch.abs(d).detach().cpu().numpy()
    )

    true_idx = torch.tensor(true_idx_np)

    est_idx = torch.tensor(est_idx_np)

    # Signed matched similarities
    matched_scores = d[true_idx, est_idx]

    # Sign alignment
    signs = torch.sign(matched_scores)
    signs[signs == 0] = 1.0

    # Q has shape k_hat x k_true.
    # f_hat_norm @ Q will be reordered into true-component order
    # and sign-aligned.
    Q = torch.zeros(k_hat, k_true)

    Q[est_idx, true_idx] = signs

    # Estimated components after permutation/sign alignment
    f_hat_aligned = f_hat_norm @ Q

    # Same as:
    # z <- (f_true - fhq)^2
    squared_error = (f_true_norm - f_hat_aligned) ** 2

    # Same as:
    # frob_n <- sqrt(sum(z))
    frob_n = torch.sqrt(squared_error.sum())

    # Error contribution for each true component
    per_component_error = squared_error.sum(dim=0)

    # For an easy-to-read matching table:
    # true component j -> matched estimated component
    est_for_true = torch.empty(k_true, dtype=torch.long, device=f_true.device)

    signed_score_for_true = torch.empty(k_true, dtype=f_true.dtype, device=f_true.device)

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
    
Y1_full = torch.cat([fhat1_X1,fhat1_X2],dim=0)
Y2_full = torch.cat([fhat2_X1,fhat2_X2],dim=0)
alignment = min_norm_scores(f_true=Y1_full,f_hat=Y2_full,return_Q=True)
Q = alignment["Q"]
fhat2_new_X1 = fhat2_X1 @ Q
fhat2_new_X2 = fhat2_X2 @ Q
Y1_heldout = standardize(fhat1_X2)
Y2_heldout = standardize(fhat2_new_X1)

H1 = torch.linalg.solve(G1.T @ G1,G1.T)
H2 = torch.linalg.solve(G2.T @ G2,G2.T)
Bhat1 = H2 @ Y1_heldout
Bhat2 = H1 @ Y2_heldout
Bhat = (Bhat1 + Bhat2) / 2

# factor-level cross-fitting score
cf_factor_df = (
    alignment["solution"][
        [
            "true_component",
            "estimated_component",
            "signed_match_score",
            "absolute_match_score"
        ]
    ]
    .rename(
        columns={
            "true_component": "factor_index",
            "estimated_component": "matched_f2_factor",
            "signed_match_score": "cf_signed_score",
            "absolute_match_score": "cf_score"
        }
    )
)
fhat_crossfit = torch.empty_like(X)
#fhat_crossfit[idx1] = fhat2_new_X1
#fhat_crossfit[idx2] = fhat1_X2
fhat_crossfit[idx1] = Y2_heldout
fhat_crossfit[idx2] = Y1_heldout

# Match cross-fitted factors to truth
truth_alignment = min_norm_scores(
    f_true=Z_true,
    f_hat=fhat_crossfit,
    return_Q=True
)

truth_factor_df = (
    truth_alignment["solution"][
        [
            "true_component",
            "estimated_component",
            "signed_match_score",
            "absolute_match_score"
        ]
    ]
    .rename(
        columns={
            "true_component": "matched_true_factor",
            "estimated_component": "factor_index",
            "signed_match_score": "true_signed_score",
            "absolute_match_score": "true_score"
        }
    )
)

factor_level = (
    cf_factor_df
    .merge(
        truth_factor_df,
        on="factor_index",
        how="left"
    )
    .sort_values("factor_index")
    .reset_index(drop=True)
)

# 1-based factor labels for easier interpretation
factor_level["factor"] = (factor_level["factor_index"] + 1)
factor_level["matched_f2_factor"] = (factor_level["matched_f2_factor"] + 1)
factor_level["matched_true_factor"] = (factor_level["matched_true_factor"] + 1)

# CF-score based factor selection
factor_level["selected_cf_08"] = (factor_level["cf_score"] > 0.8)

def compare_beta_hat(B1,B2,mask=None,eps=1e-8):
    if mask is not None:
        B1 = B1[mask]
        B2 = B2[mask]
    diff = B1 - B2
    frob = torch.linalg.norm(diff,ord="fro")
    rmse = torch.sqrt(torch.mean(diff ** 2))
    relative_frob = (frob/torch.linalg.norm(B1,ord="fro").clamp_min(eps))
    b1 = B1.reshape(-1)
    b2 = B2.reshape(-1)
    b1 = b1 - b1.mean()
    b2 = b2 - b2.mean()

    corr = (torch.dot(b1, b2)/(torch.linalg.norm(b1)* torch.linalg.norm(b2)).clamp_min(eps))
    return {
        "frob": frob.item(),
        "rmse": rmse.item(),
        "relative_frob":relative_frob.item(),
        "corr": corr.item()
    }

beta_all = compare_beta_hat(Bhat1, Bhat2)
beta_active = compare_beta_hat(Bhat1, Bhat2, mask=active_snps)

torch.save(
    {
        "Q": Q.cpu(),
        "Y1_full": Y1_full.cpu(),
        "Y2_full": Y2_full.cpu(),
        "fhat2_new_X1":fhat2_new_X1.cpu(),
        "fhat2_new_X2":fhat2_new_X2.cpu(),
        "Bhat1": Bhat1.cpu(),
        "Bhat2": Bhat2.cpu(),
        "Bhat": Bhat.cpu(),
        "alignment_frob":alignment["frob_n"],
        "alignment_match_score":alignment["mean_abs_match_score"],
        "alignment_solution":alignment["solution"].to_dict(orient="list"),
        "beta_frob_all":beta_all["frob"],
        "beta_rmse_all":beta_all["rmse"],
        "beta_relative_frob_all":beta_all["relative_frob"],
        "beta_corr_all":beta_all["corr"],
        "beta_frob_active":beta_active["frob"],
        "beta_rmse_active":beta_active["rmse"],
        "beta_relative_frob_active":beta_active["relative_frob"],
        "beta_corr_active":beta_active["corr"],
        "fhat_crossfit": fhat_crossfit.cpu(),
        "truth_alignment_Q":truth_alignment["Q"].cpu(),
        "truth_alignment_frob":truth_alignment["frob_n"],
        "truth_alignment_match_score":truth_alignment["mean_abs_match_score"],
        "truth_alignment_solution":truth_alignment["solution"].to_dict(orient="list"),
        "factor_level":factor_level.to_dict(orient="list")
    },
    snakemake.output["out"]
)