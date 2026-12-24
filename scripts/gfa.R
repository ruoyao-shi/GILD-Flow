library(GFA)
library(readr)

nrep <- snakemake@wildcards[["nrep"]]

beta1 <- as.matrix(read_csv(snakemake@input[["beta1"]], show_col_types = FALSE))
se1   <- as.matrix(read_csv(snakemake@input[["se1"]], show_col_types = FALSE))
beta2 <- as.matrix(read_csv(snakemake@input[["beta2"]], show_col_types = FALSE))
se2   <- as.matrix(read_csv(snakemake@input[["se2"]], show_col_types = FALSE))

n_line <- readLines(snakemake@input[["n_txt"]])
n_split <- as.numeric(strsplit(n_line, ",")[[1]])
n1 <- n_split[1]
n2 <- n_split[2]

k <- ncol(beta1)

Z_hat1 <- beta1 / se1
Z_hat2 <- beta2 / se2

# ==================================================
# Cross-fitting:
#   fit GFA structure on split 1, get GLS loadings using split 2
#   fit GFA structure on split 2, get GLS loadings using split 1
# ==================================================

fit1 <- gfa_fit(Z_hat = Z_hat1, N = rep(n1, k))
fit2 <- gfa_fit(Z_hat = Z_hat2, N = rep(n2, k))
F1 <- fit1$F_hat
F2 <- fit2$F_hat

write_csv(as.data.frame(F1), snakemake@output[["F1"]])
write_csv(as.data.frame(F2), snakemake@output[["F2"]])