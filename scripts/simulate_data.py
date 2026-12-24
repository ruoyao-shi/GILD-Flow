import torch
import pyro
import pyro.distributions as dist
import pyro.distributions.transforms as T
import torch.nn as nn

nrep = int(snakemake.wildcards["nrep"])
X_noise_sd = float(snakemake.wildcards["X_noise_sd"])
h2_Z = float(snakemake.wildcards["h2_Z"])
torch.manual_seed(nrep)
pyro.set_rng_seed(nrep)

def standardize(A, eps=1e-8):
    return (A - A.mean(dim=0, keepdim=True)) / (A.std(dim=0, keepdim=True) + eps)

# Simulate Genotype data n*p
n = 30000  # individuals
p = 1000    # SNPs
q = 10      # true latent genetic phenotype components
k = 20     # observed phenotypes
maf = torch.rand(p) * 0.4 + 0.1 # minor allele frequencies between 0.1 and 0.5
G_raw = torch.distributions.Binomial(total_count=2, probs=maf).sample((n,))
G = standardize(G_raw)

# Simulate true SNP effects on latent Z
B_true = torch.zeros(p, q)
block_size = 50 # each latent Z is influenced by 50 SNPs, and 1-500 are effect SNPs.
for j in range(q):
    idx = slice(j * block_size, (j + 1) * block_size)
    effects = torch.randn(block_size)
    effects = effects / effects.norm()
    B_true[idx, j] = effects

# Simulate latent genetic phenotypes Z
h2_Z = h2_Z
genetic_part = G @ B_true
genetic_part = standardize(genetic_part)
noise_part = torch.randn(n, q)
noise_part = standardize(noise_part)
Z_true = torch.sqrt(torch.tensor(h2_Z)) * genetic_part + \
         torch.sqrt(torch.tensor(1 - h2_Z)) * noise_part
Z_true = standardize(Z_true)

# Generate observed phenotypes X (n*k) from Z_true
A_random = torch.randn(k, q)
A, _ = torch.linalg.qr(A_random)

#U = Z_true @ A_random
U = Z_true @ A.T
U = standardize(U)
# nonlinear distortion
def signed_power(u, a, eps=1e-8):
    return torch.sign(u) * torch.abs(u).clamp_min(eps).pow(a)

gamma = 0.6
U_product = U.clone()
for i in range(2, k):
    U_product[:, i] = U[:, i] + gamma * U[:, i - 1] * U[:, i - 2]

c = 2.0
X = torch.tanh(c * signed_power(U_product, 0.5)) + X_noise_sd * torch.randn(n, k)

#X = signed_power(U, 0.5) + X_noise_sd * torch.randn(n, k)
#X = U + 0.5 * torch.tanh(U) + X_noise_sd * torch.randn(n, k)
X = standardize(X)

# Two-fold sample splitting for cross-fitting
torch.manual_seed(nrep)
all_idx = torch.randperm(n)
n1 = n // 2
idx1 = all_idx[:n1]
idx2 = all_idx[n1:]

torch.save(
    {"X": X.cpu(),"Z_true": Z_true.cpu(),"B_true": B_true.cpu(),"G": G.cpu(),
    "idx1": idx1.cpu(),"idx2": idx2.cpu(),},
    snakemake.output["out"])