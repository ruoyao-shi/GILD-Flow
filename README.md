# GILD-Flow simulation

Snakemake pipeline for the simulation study in **Genetically Informed Deep Learning for Nonlinear Latent Representation Recovery**.

GILD-Flow uses normalizing flows to recover genetically informative latent
factors from nonlinear mixtures of observed phenotypes. This repository
simulates data, fits GILD-Flow, and compares it with GFA, CCA, DeepCCA, and a
linear oracle baseline.

## Simulation settings

Each replicate has 30,000 individuals, 1,000 SNPs, 10 true latent factors, and
20 observed phenotypes. Two settings are run, with 100 replicates each:

| Setting | `h2_Z` (genetic share of latent factor variance) | `X_noise_sd` (phenotype noise SD) |
|---|---|---|
| Low noise | 0.99 | 1e-10 |
| High noise | 0.6 | 0.1 |

These settings, and the number of replicates (`nrep`), are defined at the top
of the `Snakefile`.

## Requirements

- Python, with PyTorch, Pyro, SciPy, scikit-learn, and pandas
- R, with [GFA](https://github.com/jean997/GFA)
- Snakemake
- A GPU is recommended for GILD-Flow and DeepCCA

The DeepCCA baseline also needs the code from
[Michaelvll/DeepCCA](https://github.com/Michaelvll/DeepCCA):

```bash
git clone https://github.com/Michaelvll/DeepCCA.git
```

Then:

1. Set the path to the cloned folder at the top of `scripts/deepcca.py`.
2. In `DeepCCA/objectives.py`, replace each
   `torch.symeig(A, eigenvectors=True)` with `torch.linalg.eigh(A)`.
   `torch.symeig` has been removed from recent versions of PyTorch.

## Usage

1. Set the output directories in `config.yaml`.
2. Set the SLURM account in `run_snakemake.sh`, and the partition and resources in `cluster.yaml`.
3. Check the planned jobs, then submit:

```bash
snakemake -n
bash run_snakemake.sh
```

For a quick test, set `nrep = 1` in the `Snakefile` first.

## Pipeline

| Step | Script(s) in `scripts/` |
|---|---|
| Simulate genotypes, latent factors, and phenotypes | `simulate_data.py` |
| Select GILD-Flow tuning parameters by cross-validation, within each half of the data | `cv_lambda_genetic_redundancy.py` |
| Train the final GILD-Flow model on each half | `train_model_genetic_redundancy.py` |
| Cross-fit, align components, and evaluate GILD-Flow | `cross_fit.py` |
| CCA baseline | `cca.py` |
| DeepCCA baseline | `deepcca.py`, `deepcca_restandardize.py` |
| GFA baseline, fit on each half | `gfa_prep.py`, `gfa.R`, `gfa_evaluate.py` |
| GFA baseline, fit on the full data | `gfa_prep_full.py`, `gfa_full.R`, `gfa_full_evaluate.py` |
| Linear oracle baseline (uses the true latent factors) | `linear_baseline.py` |
| Combine results from all methods and replicates | `summary.py` |

### Optional: tuning parameter sweep

`train_model_fixed_lambda.py` and `lambda_sweep_evaluate.py` fit and evaluate
GILD-Flow over a fixed grid of tuning parameters. The sweep is off by default.
To run it, uncomment the `lambda_sweep_dir` target in `rule all`. The full grid
is large, so reduce `lambda_sweep_list`, `lam_gen_list`, or `nrep` first.

## Output

Written to `output_dir`, as set in `config.yaml`:

- `summary.csv`: results for each method, setting, and replicate
- `factor_summary.csv`: results for each factor

