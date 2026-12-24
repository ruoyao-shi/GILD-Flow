import torch
import pyro
import pyro.distributions as dist
import pyro.distributions.transforms as T
import torch.nn as nn
import pandas as pd
from scipy.optimize import linear_sum_assignment
from pyro.nn import AutoRegressiveNN
from pyro.distributions.transforms.spline_autoregressive import SplineAutoregressive

# ==================================================
# Device setup
# ==================================================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}", flush=True)

nrep = int(snakemake.wildcards["nrep"])
split_id = int(snakemake.wildcards["split"])
dat = torch.load(snakemake.input["dat"], weights_only=False)
num_flow_layers = int(snakemake.wildcards["flow_layers"])
num_nn_layers = int(snakemake.wildcards["nn_layers"])
spline_order = snakemake.wildcards["spline_order"]

X = dat["X"].float().to(device)
Z_true = dat["Z_true"].float().to(device)
B_true = dat["B_true"].float().to(device)
G = dat["G"].float().to(device)
idx1 = dat["idx1"].to(device)
idx2 = dat["idx2"].to(device)

if split_id == 1:
    split_idx = idx1
else:
    split_idx = idx2

X_split = X[split_idx]
G_split = G[split_idx]
Z_split = Z_true[split_idx]

n_split = X_split.shape[0]
k = X.shape[1]


def standardize(A, eps=1e-8):
    return (A - A.mean(dim=0, keepdim=True)) / (A.std(dim=0, keepdim=True) + eps)


def W(Y, G):
    """
    Plain arithmetic-mean W. This is the objective's W term for the
    q<k / genetic_redundancy_penalty setup: unlike W_balanced, plain W
    imposes no catastrophic penalty on a genuinely near-zero-R2
    dimension, which is required for correctly leaving k-q "extra"
    dimensions empty once duplication is separately discouraged by
    genetic_redundancy_penalty below.
    """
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
    """
    Penalizes redundancy only in the GENETICALLY-EXPLAINED part of Y
    (Cg = HY^T HY, where HY = G @ OLS-fit), not raw phenotype
    correlation. A correctly-empty dimension paired with a genuine
    factor gives exactly zero penalty; a near-duplicate factor is
    penalized in proportion to its correlation with the original
    (verified: 0.20 at r=0.5, up to 0.81 at r=1.0). No "+alpha*I"
    floor term (unlike the rejected W_logdet variant), so duplication
    is never free or rewarded.
    """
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

    # Q sized (k_hat, k_true): fixes the bug where est_idx (ranging over
    # f_hat's columns) could exceed a (k_true, k_true)-sized Q once q != k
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


# ==================================================
# Joint 2D grid: lambda (sparsity) x lam_gen (anti-duplication)
#
# Determined empirically that the two penalties can interact (the
# sharp duplicate-to-noise threshold in lam_gen was observed to shift
# with data difficulty), so lambda and lam_gen are searched jointly
# via CV rather than independently, one after the other.
# ==================================================
hidden_width = 512

lambda_grid  = [0.00003, 0.0001, 0.0003]
lam_gen_grid = [2, 5, 10]

# Cross-validation for (lambda, lam_gen) selection within one data split
n_folds = 3
num_steps_cv = 500
torch.manual_seed(nrep + split_id)

all_idx = torch.randperm(n_split, device=device)
folds = torch.chunk(all_idx, n_folds)

cv_results = []

for fold_id in range(n_folds):
    val_idx = folds[fold_id]
    train_idx = torch.cat([
        folds[j]
        for j in range(n_folds)
        if j != fold_id
    ])
    X_train = X_split[train_idx]
    G_train = G_split[train_idx]

    X_val = X_split[val_idx]
    G_val = G_split[val_idx]
    Z_val = Z_split[val_idx]

    for lam in lambda_grid:
        for lam_gen in lam_gen_grid:
            pyro.clear_param_store()
            fold_seed = nrep * 100 + split_id * 10 + fold_id
            torch.manual_seed(fold_seed)
            pyro.set_rng_seed(fold_seed)

            transforms, hidden_dims = build_transforms(
                k=k,
                num_flow_layers=num_flow_layers,
                num_nn_layers=num_nn_layers,
                hidden_width=hidden_width
            )
            flow_modules = nn.ModuleList([
                t for t in transforms
                if isinstance(t, nn.Module)
            ])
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

            checkpoint_every = 50
            last_good_state = {k_: v.clone() for k_, v in flow_modules.state_dict().items()}
            last_good_step = 0

            for step in range(num_steps_cv):
                optimizer.zero_grad()
                for t in transforms:
                    if hasattr(t, "clear_cache"):
                        t.clear_cache()
                Y_train = f_theta(X_train, transforms)

                if not torch.isfinite(Y_train).all():
                    print(f"NON-FINITE Y at step {step} (lambda={lam}, lam_gen={lam_gen}, "
                          f"fold={fold_id}, split={split_id}). "
                          f"Rolling back to step={last_good_step}.", flush=True)
                    flow_modules.load_state_dict(last_good_state)
                    break

                obj, W_value, P_value, D_value, _ = objective(
                    Y_train, G_train, lam=lam, lam_gen=lam_gen
                )

                if not torch.isfinite(obj):
                    print(f"NON-FINITE objective at step {step} (lambda={lam}, lam_gen={lam_gen}, "
                          f"fold={fold_id}, split={split_id}) | "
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
                    print(f"NON-FINITE gradient at step {step} (lambda={lam}, lam_gen={lam_gen}, "
                          f"fold={fold_id}, split={split_id}). "
                          f"Rolling back to step={last_good_step}.", flush=True)
                    flow_modules.load_state_dict(last_good_state)
                    break

                optimizer.step()

                if step % checkpoint_every == 0:
                    last_good_state = {k_: v.clone() for k_, v in flow_modules.state_dict().items()}
                    last_good_step = step

                if step % 100 == 0:
                    print(
                        f"split={split_id} | fold={fold_id} | lambda={lam:.6g} | lam_gen={lam_gen:.6g} | "
                        f"step={step:4d} | obj={obj.item():.4f} | W={W_value.item():.4f} | "
                        f"P={P_value.item():.2f} | D={D_value.item():.4f}",
                        flush=True
                    )

            with torch.no_grad():
                for t in transforms:
                    if hasattr(t, "clear_cache"):
                        t.clear_cache()
                Y_val = f_theta(X_val, transforms)
                obj_val, W_val, P_val, D_val, _ = objective(Y_val, G_val, lam=lam, lam_gen=lam_gen)
                frob_val = min_norm_scores(f_true=Z_val, f_hat=Y_val)["frob_n"]

            cv_results.append({
                "split": split_id,
                "fold": fold_id,
                "lambda": lam,
                "lam_gen": lam_gen,
                "W_val": W_val.item(),
                "P_val": P_val.item(),
                "D_val": D_val.item(),
                "obj_val": obj_val.item(),
                "frob_val": float(frob_val)
            })
            print(
                f"split={split_id} | fold={fold_id} | lambda={lam:.6g} | lam_gen={lam_gen:.6g} | "
                f"frob={frob_val:.4f}",
                flush=True
            )

cv_df = pd.DataFrame(cv_results)
cv_summary = (
    cv_df
    .groupby(["lambda", "lam_gen"], as_index=False)[["W_val", "P_val", "D_val", "obj_val", "frob_val"]]
    .mean()
    .sort_values("frob_val", ascending=True)
    .reset_index(drop=True))
cv_df.to_csv(snakemake.output["cv_results"], index=False)
cv_summary.to_csv(snakemake.output["cv_summary"], index=False)