import torch
import pyro
import pyro.distributions as dist
import pyro.distributions.transforms as T
import torch.nn as nn
import pandas as pd
from sklearn.cross_decomposition import CCA
from scipy.optimize import linear_sum_assignment

nrep = int(snakemake.wildcards["nrep"])
dat = torch.load(snakemake.input["dat"], weights_only=False)

X = dat["X"].float()
G = dat["G"].float()
Z_true = dat["Z_true"].float()
B_true = dat["B_true"].float()
idx1 = dat["idx1"]
idx2 = dat["idx2"]

X1 = X[idx1]
G1 = G[idx1]
Z1 = Z_true[idx1]

X2 = X[idx2]
G2 = G[idx2]
Z2 = Z_true[idx2]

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

active_snps = B_true.abs().sum(dim=1) > 0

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

def compare_beta_hat(B_dev, B_test, mask=None, eps=1e-8):

    if mask is not None:
        B_dev = B_dev[mask]
        B_test = B_test[mask]

    diff = B_dev - B_test

    # Frobenius distance
    frob = torch.linalg.norm(diff, ord="fro")

    # Root mean squared difference per beta entry
    rmse = torch.sqrt(torch.mean(diff ** 2))

    # Frobenius distance relative to the development beta magnitude
    relative_frob = (
        frob /
        torch.linalg.norm(B_dev, ord="fro").clamp_min(eps)
    )

    # Pearson correlation between vectorized beta matrices
    b_dev = B_dev.reshape(-1)
    b_test = B_test.reshape(-1)

    b_dev_centered = b_dev - b_dev.mean()
    b_test_centered = b_test - b_test.mean()

    corr = (
        torch.dot(b_dev_centered, b_test_centered)
        /
        (
            torch.linalg.norm(b_dev_centered)
            * torch.linalg.norm(b_test_centered)
        ).clamp_min(eps)
    )

    return {
        "frob": frob.item(),
        "rmse": rmse.item(),
        "relative_frob": relative_frob.item(),
        "corr": corr.item(),
    }

# Fit CCA separately in the two sample splits
cca1 = CCA(n_components=k,scale=True,max_iter=1000,tol=1e-6)
cca2 = CCA(n_components=k,scale=True,max_iter=1000,tol=1e-6)

# CCA1 is trained only on split 1
cca1.fit(X1.detach().cpu().numpy(),G1.detach().cpu().numpy())

# CCA2 is trained only on split 2
cca2.fit(X2.detach().cpu().numpy(),G2.detach().cpu().numpy())

# Apply both fitted CCA models to both sample splits
cca1_X1_np, _ = cca1.transform(X1.detach().cpu().numpy(),G1.detach().cpu().numpy())
cca1_X2_np, _ = cca1.transform(X2.detach().cpu().numpy(),G2.detach().cpu().numpy())

cca2_X1_np, _ = cca2.transform(X1.detach().cpu().numpy(),G1.detach().cpu().numpy())
cca2_X2_np, _ = cca2.transform(X2.detach().cpu().numpy(),G2.detach().cpu().numpy())

cca1_X1 = torch.tensor(cca1_X1_np,dtype=X.dtype)
cca1_X2 = torch.tensor(cca1_X2_np,dtype=X.dtype)
cca2_X1 = torch.tensor(cca2_X1_np,dtype=X.dtype)
cca2_X2 = torch.tensor(cca2_X2_np,dtype=X.dtype)

# Align CCA2 components to CCA1 components
Y1_full = torch.cat([cca1_X1,cca1_X2],dim=0)
Y2_full = torch.cat([cca2_X1,cca2_X2],dim=0)

alignment_cca = min_norm_scores(f_true=Y1_full,f_hat=Y2_full,return_Q=True)
Q_cca = alignment_cca["Q"]

cca2_new_X1 = cca2_X1 @ Q_cca
cca2_new_X2 = cca2_X2 @ Q_cca

# Cross-fitted beta estimates
# CCA1 was trained on split 1, so estimate beta on split 2.
# CCA2 was trained on split 2, so estimate beta on split 1.

Y1_heldout = standardize(cca1_X2)
Y2_heldout = standardize(cca2_new_X1)
H1 = torch.linalg.solve(G1.T @ G1,G1.T)
H2 = torch.linalg.solve(G2.T @ G2,G2.T)
Bhat1_cca = H2 @ Y1_heldout
Bhat2_cca = H1 @ Y2_heldout
Bhat_cca = (Bhat1_cca + Bhat2_cca) / 2

# Agreement between the two cross-fitted beta estimates
beta_cca_all = compare_beta_hat(Bhat1_cca,Bhat2_cca)
beta_cca_active = compare_beta_hat(Bhat1_cca,Bhat2_cca,mask=active_snps)

# Latent recovery of the final cross-fitted CCA output
Y_cca_crossfit = torch.empty(X.shape[0],k,dtype=X.dtype)

# Each person receives only an out-of-sample representation
#Y_cca_crossfit[idx1] = cca2_new_X1
#Y_cca_crossfit[idx2] = cca1_X2
Y_cca_crossfit[idx1] = Y2_heldout
Y_cca_crossfit[idx2] = Y1_heldout

res_cca_truth = min_norm_scores(f_true=Z_true,f_hat=Y_cca_crossfit,return_Q=True)

torch.save(
    {
        # Alignment between separately fitted CCA models
        "CCA_alignment_Q":Q_cca.cpu(),
        "CCA_alignment_frob":float(alignment_cca["frob_n"]),
        "CCA_alignment_match_score":float(alignment_cca["mean_abs_match_score"]),
        "CCA_alignment_solution":alignment_cca["solution"].to_dict(orient="list"),

        # Cross-fitted CCA representation
        "Y_cca_crossfit":Y_cca_crossfit.cpu(),

        # Recovery against Z_true
        "CCA_frob_n":float(res_cca_truth["frob_n"]),
        "CCA_mean_abs_match_score":float(res_cca_truth["mean_abs_match_score"]),
        "CCA_solution":res_cca_truth["solution"].to_dict(orient="list"),
        
        # Cross-fitted beta estimates
        "Bhat1_cca":Bhat1_cca.cpu(),
        "Bhat2_cca":Bhat2_cca.cpu(),
        "Bhat_cca":Bhat_cca.cpu(),

        # Beta agreement: all SNPs
        "beta_frob_all_cca":beta_cca_all["frob"],
        "beta_rmse_all_cca":beta_cca_all["rmse"],
        "beta_relative_frob_all_cca":beta_cca_all["relative_frob"],
        "beta_corr_all_cca":beta_cca_all["corr"],

        # Beta agreement: active SNPs
        "beta_frob_active_cca":beta_cca_active["frob"],
        "beta_rmse_active_cca":beta_cca_active["rmse"],
        "beta_relative_frob_active_cca":beta_cca_active["relative_frob"],
        "beta_corr_active_cca":beta_cca_active["corr"]
    },
    snakemake.output["out"]
)