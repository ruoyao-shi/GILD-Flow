import sys
import torch
import torch.nn as nn
import pandas as pd
from scipy.optimize import linear_sum_assignment

# ==================================================
# Make the cloned DeepCCA repo importable.
# Adjust this path to wherever you `git clone`'d it.
# ==================================================
DEEPCCA_REPO_PATH = "/nfs/turbo/sph-jvmorr/IDP/DeepCCA"
sys.path.append(DEEPCCA_REPO_PATH)

from DeepCCAModels import DeepCCA  # noqa: E402

# ==================================================
# Device setup
# ==================================================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}", flush=True)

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
p = 1000   # SNPs
q = 10     # true latent genetic phenotype components
k = 20     # observed phenotypes

active_snps = B_true.abs().sum(dim=1) > 0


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


def compare_beta_hat(B_dev, B_test, mask=None, eps=1e-8):
    if mask is not None:
        B_dev = B_dev[mask]
        B_test = B_test[mask]
    diff = B_dev - B_test
    frob = torch.linalg.norm(diff, ord="fro")
    rmse = torch.sqrt(torch.mean(diff ** 2))
    relative_frob = frob / torch.linalg.norm(B_dev, ord="fro").clamp_min(eps)
    b_dev = B_dev.reshape(-1) - B_dev.reshape(-1).mean()
    b_test = B_test.reshape(-1) - B_test.reshape(-1).mean()
    corr = torch.dot(b_dev, b_test) / (
        torch.linalg.norm(b_dev) * torch.linalg.norm(b_test)
    ).clamp_min(eps)
    return {
        "frob": frob.item(),
        "rmse": rmse.item(),
        "relative_frob": relative_frob.item(),
        "corr": corr.item(),
    }


# ==================================================
# Linear CCA post-processing (new)
#
# DCCA's trace-norm training objective is invariant to any invertible
# linear transformation applied to either network's raw output -- the
# loss only constrains the SUBSPACE spanned by (H1, H2), not how the k
# output neurons individually divide up that subspace. This means the
# raw network outputs used previously have no per-dimension identity,
# unlike classical CCA (dimensions ordered by canonical correlation),
# GFA (each factor estimated individually), or flow (W_balanced
# explicitly forces per-dimension structure) -- so Hungarian one-to-one
# matching against Z_true can systematically UNDER-estimate DeepCCA's
# true recovered signal, which may be present but smeared arbitrarily
# across its k output dimensions.
#
# Fix: after training, fit a standard linear CCA on each model's own
# network outputs on ITS OWN training split only (never touching the
# other split, to preserve the same "never train on held-out data"
# discipline used for the network itself), producing canonical weight
# matrices that re-express the k output dimensions as properly
# ordered, uniquely-identified canonical variates. Apply this fixed
# linear map out-of-sample exactly as the network itself is applied
# out-of-sample.
# ==================================================
class LinearCCA:
    def __init__(self, outdim_size, r1=1e-4, r2=1e-4):
        self.outdim_size = outdim_size
        self.r1 = r1
        self.r2 = r2
        self.mean1 = None
        self.mean2 = None
        self.w1 = None
        self.w2 = None

    def fit(self, H1, H2):
        """
        H1, H2: n x k tensors -- the network's OWN outputs on its OWN
        training split (in-sample only). Computes canonical weight
        matrices w1, w2 (k x outdim_size) such that H1c @ w1 and
        H2c @ w2 are properly ordered (by descending canonical
        correlation), uniquely-identified canonical variates.
        """
        n = H1.shape[0]
        self.mean1 = H1.mean(dim=0, keepdim=True)
        self.mean2 = H2.mean(dim=0, keepdim=True)
        H1c = H1 - self.mean1
        H2c = H2 - self.mean2

        o1 = H1.shape[1]
        o2 = H2.shape[1]

        Sigma11 = (H1c.T @ H1c) / (n - 1) + self.r1 * torch.eye(o1, dtype=H1.dtype)
        Sigma22 = (H2c.T @ H2c) / (n - 1) + self.r2 * torch.eye(o2, dtype=H2.dtype)
        Sigma12 = (H1c.T @ H2c) / (n - 1)

        # Symmetric inverse-square-root via eigendecomposition
        def inv_sqrt(S, eps=1e-10):
            eigvals, eigvecs = torch.linalg.eigh(S)
            eigvals_clamped = torch.clamp(eigvals, min=eps)
            return eigvecs @ torch.diag(eigvals_clamped.pow(-0.5)) @ eigvecs.T

        Sigma11_inv_sqrt = inv_sqrt(Sigma11)
        Sigma22_inv_sqrt = inv_sqrt(Sigma22)

        T = Sigma11_inv_sqrt @ Sigma12 @ Sigma22_inv_sqrt
        U, D, Vt = torch.linalg.svd(T)

        m = self.outdim_size
        self.w1 = Sigma11_inv_sqrt @ U[:, :m]
        self.w2 = Sigma22_inv_sqrt @ Vt.T[:, :m]
        self.canonical_correlations = D[:m]
        return self

    def transform(self, H1=None, H2=None):
        out = []
        if H1 is not None:
            out.append((H1 - self.mean1) @ self.w1)
        if H2 is not None:
            out.append((H2 - self.mean2) @ self.w2)
        return out if len(out) > 1 else out[0]


def train_deepcca(X_train, G_train, outdim_size, num_epochs=1000, lr=1e-4, seed=0):
    """
    Full-batch training of DeepCCA on one split.
    X_train: n_train x k   (view 1)
    G_train: n_train x p   (view 2)
    Returns the trained model AND a LinearCCA object fit on this same
    model's own training-split outputs (in-sample only).
    """
    torch.manual_seed(seed)

    input_size1 = X_train.shape[1]   # k
    input_size2 = G_train.shape[1]   # p

    layer_sizes1 = [1024, 1024, 1024, outdim_size]
    layer_sizes2 = [1024, 1024, 1024, 1024, outdim_size]

    model = DeepCCA(
        layer_sizes1=layer_sizes1,
        layer_sizes2=layer_sizes2,
        input_size1=input_size1,
        input_size2=input_size2,
        outdim_size=outdim_size,
        use_all_singular_values=False,
        device=device
    ).to(device)

    X_train_d = X_train.double().to(device)
    G_train_d = G_train.double().to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    for epoch in range(num_epochs):
        optimizer.zero_grad()
        out1, out2 = model(X_train_d, G_train_d)
        loss = model.loss(out1, out2)
        loss.backward()
        optimizer.step()

        if epoch % 100 == 0:
            print(f"  epoch={epoch:4d} | loss={loss.item():.4f}", flush=True)

    # Fit linear CCA on this model's own training-split outputs only
    with torch.no_grad():
        out1_train, out2_train = model(X_train_d, G_train_d)
    lcca = LinearCCA(outdim_size=outdim_size).fit(
        out1_train.float().cpu(), out2_train.float().cpu()
    )

    return model, lcca


def apply_deepcca(model, lcca, X_in, G_in):
    """
    Applies the trained network, then the model's own fitted linear CCA
    projection, to X_in/G_in (which may be in- or out-of-sample --
    the caller decides which). Returns view-1's canonical variates,
    which now have a proper per-dimension identity (unlike the raw
    network output used previously).
    """
    with torch.no_grad():
        X_in_d = X_in.double().to(device)
        G_in_d = G_in.double().to(device)
        out1, out2 = model(X_in_d, G_in_d)
    out1_lcca, out2_lcca = lcca.transform(out1.float().cpu(), out2.float().cpu())
    return out1_lcca, out2_lcca


# ==================================================
# Cross-fitting, mirroring the sklearn CCA baseline:
#   model1 trained only on split 1, applied out-of-sample to split 2
#   model2 trained only on split 2, applied out-of-sample to split 1
#
# Everything below this point is UNCHANGED from before: it operates on
# dcca1_X1/dcca1_X2/dcca2_X1/dcca2_X2 exactly as previously, only now
# these are linear-CCA-processed canonical variates rather than raw
# network output.
# ==================================================
outdim_size = k

print("Training DeepCCA on split 1...", flush=True)
model1, lcca1 = train_deepcca(X1, G1, outdim_size=outdim_size, num_epochs=1000, seed=nrep * 10 + 1)

print("Training DeepCCA on split 2...", flush=True)
model2, lcca2 = train_deepcca(X2, G2, outdim_size=outdim_size, num_epochs=1000, seed=nrep * 10 + 2)

dcca1_X1, _ = apply_deepcca(model1, lcca1, X1, G1)   # model1, in-sample
dcca1_X2, _ = apply_deepcca(model1, lcca1, X2, G2)   # model1, out-of-sample

dcca2_X1, _ = apply_deepcca(model2, lcca2, X1, G1)   # model2, out-of-sample
dcca2_X2, _ = apply_deepcca(model2, lcca2, X2, G2)   # model2, in-sample

# Align model2's components to model1's components (permutation/sign) --
# still required even after linear CCA, since the two models' canonical
# variates are fit on independent finite samples and can differ in
# ordering (near-tied canonical correlations) and sign (arbitrary per
# direction).
Y1_full = torch.cat([dcca1_X1, dcca1_X2], dim=0)
Y2_full = torch.cat([dcca2_X1, dcca2_X2], dim=0)

alignment = min_norm_scores(f_true=Y1_full, f_hat=Y2_full, return_Q=True)
Q = alignment["Q"]

dcca2_new_X1 = dcca2_X1 @ Q
dcca2_new_X2 = dcca2_X2 @ Q

# Cross-fitted beta estimates (same logic as your other baselines)
Y1_heldout = standardize(dcca1_X2)
Y2_heldout = standardize(dcca2_new_X1)
H1 = torch.linalg.solve(G1.T @ G1, G1.T)
H2 = torch.linalg.solve(G2.T @ G2, G2.T)
Bhat1 = H2 @ Y1_heldout
Bhat2 = H1 @ Y2_heldout
Bhat = (Bhat1 + Bhat2) / 2

beta_all = compare_beta_hat(Bhat1, Bhat2)
beta_active = compare_beta_hat(Bhat1, Bhat2, mask=active_snps)

# Cross-fitted representation: each person gets only an out-of-sample estimate
Y_deepcca_crossfit = torch.empty(X.shape[0], k, dtype=X.dtype)
Y_deepcca_crossfit[idx1] = dcca2_new_X1
Y_deepcca_crossfit[idx2] = dcca1_X2

res_truth = min_norm_scores(f_true=Z_true, f_hat=Y_deepcca_crossfit, return_Q=True)

torch.save(
    {
        # Trained models saved so future evaluation-method changes
        # don't require retraining from scratch again
        "model1_state_dict": model1.state_dict(),
        "model2_state_dict": model2.state_dict(),
        "lcca1_mean1": lcca1.mean1, "lcca1_mean2": lcca1.mean2,
        "lcca1_w1": lcca1.w1, "lcca1_w2": lcca1.w2,
        "lcca2_mean1": lcca2.mean1, "lcca2_mean2": lcca2.mean2,
        "lcca2_w1": lcca2.w1, "lcca2_w2": lcca2.w2,

        "DeepCCA_alignment_Q": Q.cpu(),
        "DeepCCA_alignment_frob": float(alignment["frob_n"]),
        "DeepCCA_alignment_match_score": float(alignment["mean_abs_match_score"]),
        "DeepCCA_alignment_solution": alignment["solution"].to_dict(orient="list"),

        "Y_deepcca_crossfit": Y_deepcca_crossfit.cpu(),

        "DeepCCA_frob_n": float(res_truth["frob_n"]),
        "DeepCCA_mean_abs_match_score": float(res_truth["mean_abs_match_score"]),
        "DeepCCA_solution": res_truth["solution"].to_dict(orient="list"),

        "Bhat1_deepcca": Bhat1.cpu(),
        "Bhat2_deepcca": Bhat2.cpu(),
        "Bhat_deepcca": Bhat.cpu(),

        "beta_frob_all_deepcca": beta_all["frob"],
        "beta_rmse_all_deepcca": beta_all["rmse"],
        "beta_relative_frob_all_deepcca": beta_all["relative_frob"],
        "beta_corr_all_deepcca": beta_all["corr"],

        "beta_frob_active_deepcca": beta_active["frob"],
        "beta_rmse_active_deepcca": beta_active["rmse"],
        "beta_relative_frob_active_deepcca": beta_active["relative_frob"],
        "beta_corr_active_deepcca": beta_active["corr"],
    },
    snakemake.output["out"]
)