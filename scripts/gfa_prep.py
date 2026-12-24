import torch
import pandas as pd

nrep = int(snakemake.wildcards["nrep"])
dat = torch.load(snakemake.input["dat"], weights_only=False)

X = dat["X"].float()
G = dat["G"].float()
idx1 = dat["idx1"]
idx2 = dat["idx2"]

X1, G1 = X[idx1], G[idx1]
X2, G2 = X[idx2], G[idx2]


def summary_stats(X_split, G_split):
    """
    Univariate SNP-trait association (simple linear regression),
    computed for every (SNP, trait) pair at once via matrix ops.
    Assumes X_split and G_split are already standardized
    (mean 0, unit variance per column), as in your simulation.
    """
    n = G_split.shape[0]

    # beta_hat[j, i] = slope of X_i ~ G_j
    beta_hat = (G_split.T @ X_split) / (n - 1)  # p x k

    # standard error under standardized-variable simple regression
    se = torch.sqrt(
        torch.clamp(1 - beta_hat ** 2, min=1e-8) / (n - 2)
    )

    return beta_hat, se, n


beta_hat1, se1, n1 = summary_stats(X1, G1)
beta_hat2, se2, n2 = summary_stats(X2, G2)


def save_csv(beta_hat, se, path_beta, path_se):
    pd.DataFrame(beta_hat.numpy()).to_csv(path_beta, index=False)
    pd.DataFrame(se.numpy()).to_csv(path_se, index=False)


save_csv(beta_hat1, se1, snakemake.output["beta1"], snakemake.output["se1"])
save_csv(beta_hat2, se2, snakemake.output["beta2"], snakemake.output["se2"])

with open(snakemake.output["n_txt"], "w") as f:
    f.write(f"{n1},{n2}\n")