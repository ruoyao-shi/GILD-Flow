"""
GFA on the FULL data (no sample splitting): GWAS summary statistics.
Same computation as gfa_prep.py, applied once to all n individuals.
"""
import torch
import pandas as pd

dat = torch.load(snakemake.input["dat"], weights_only=False, map_location="cpu")

X = dat["X"].float()
G = dat["G"].float()


def summary_stats(X_in, G_in):
    """
    Univariate SNP-trait association (simple linear regression),
    computed for every (SNP, trait) pair at once via matrix ops.
    Assumes X and G are standardized (mean 0, unit variance per column).
    Identical to gfa_prep.py.
    """
    n = G_in.shape[0]
    beta_hat = (G_in.T @ X_in) / (n - 1)                                   # p x k
    se = torch.sqrt(torch.clamp(1 - beta_hat ** 2, min=1e-8) / (n - 2))
    return beta_hat, se, n


beta_hat, se, n = summary_stats(X, G)

pd.DataFrame(beta_hat.numpy()).to_csv(snakemake.output["beta"], index=False)
pd.DataFrame(se.numpy()).to_csv(snakemake.output["se"], index=False)
with open(snakemake.output["n_txt"], "w") as f:
    f.write(f"{n}\n")
