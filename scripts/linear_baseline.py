import torch
import pandas as pd
from scipy.optimize import linear_sum_assignment

nrep = int(snakemake.wildcards["nrep"])
dat = torch.load(snakemake.input["dat"], weights_only=False)

X = dat["X"].float()
Z_true = dat["Z_true"].float()
idx1 = dat["idx1"]
idx2 = dat["idx2"]

X1, X2 = X[idx1], X[idx2]
Z1, Z2 = Z_true[idx1], Z_true[idx2]


def standardize(A, eps=1e-8):
    return (A - A.mean(dim=0, keepdim=True)) / (A.std(dim=0, keepdim=True) + eps)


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
    }
    if return_Q:
        result["Q"] = Q.detach()
    return result


# ==================================================
# Best linear approximation: OLS regression of Z_true on X.
#
# With n this large (asymptotic regime, as advisor noted), OLS estimates
# are essentially at their population/oracle values -- negligible
# sampling error. This gives a clean theoretical ceiling: "how well could
# ANY linear method (given perfect estimation) ever recover Z_true from
# the observed phenotypes X". If GFA's actual performance closely tracks
# this ceiling, that shows GFA's limitation comes from the linearity
# assumption itself (model misspecification), not estimation inefficiency.
#
# Cross-fitted the same way as the other baselines (fit on one split,
# evaluate out-of-sample on the other) for apples-to-apples comparison
# in summary.csv.
# ==================================================
def fit_ols(X_train, Z_train):
    X_mean = X_train.mean(dim=0, keepdim=True)
    Z_mean = Z_train.mean(dim=0, keepdim=True)
    Xc = X_train - X_mean
    Zc = Z_train - Z_mean
    B = torch.linalg.lstsq(Xc, Zc).solution  # k x q, more numerically stable than normal equations
    return B, X_mean, Z_mean


def predict(X_new, B, X_mean, Z_mean):
    return (X_new - X_mean) @ B + Z_mean


B1, X1_mean, Z1_mean = fit_ols(X1, Z1)  # fit on split 1
B2, X2_mean, Z2_mean = fit_ols(X2, Z2)  # fit on split 2

Zhat_on_2 = predict(X2, B1, X1_mean, Z1_mean)  # split-1 model, out-of-sample on split 2
Zhat_on_1 = predict(X1, B2, X2_mean, Z2_mean)  # split-2 model, out-of-sample on split 1

Y_linear_crossfit = torch.empty_like(Z_true)
Y_linear_crossfit[idx1] = Zhat_on_1
Y_linear_crossfit[idx2] = Zhat_on_2

res_truth = min_norm_scores(f_true=Z_true, f_hat=Y_linear_crossfit, return_Q=False)

n_match = (res_truth["solution"]["absolute_match_score"] > 0.8).sum()

torch.save(
    {
        "Y_linear_crossfit": Y_linear_crossfit.cpu(),
        "linear_frob_n": res_truth["frob_n"],
        "linear_mean_abs_match_score": res_truth["mean_abs_match_score"],
        "linear_n_match": int(n_match),
        "linear_solution": res_truth["solution"].to_dict(orient="list"),
    },
    snakemake.output["out"]
)