# GFA on the FULL data (no sample splitting).
# Same call as gfa.R, applied once to the full-data summary statistics.
# Also outputs the GLS loadings (variants x factors) from gfa_loadings_gls().

library(GFA)
library(readr)

beta <- as.matrix(read_csv(snakemake@input[["beta"]], show_col_types = FALSE))
se   <- as.matrix(read_csv(snakemake@input[["se"]],   show_col_types = FALSE))
n    <- as.numeric(readLines(snakemake@input[["n_txt"]])[1])

k <- ncol(beta)
Z_hat <- beta / se

fit <- gfa_fit(Z_hat = Z_hat, N = rep(n, k))
F_full <- fit$F_hat                                  # traits x factors

# GLS loadings: SNP effects on each GFA factor, with SEs and p-values
gls <- gfa_loadings_gls(beta_hat = beta, S = se, fit = fit)

write_csv(as.data.frame(F_full), snakemake@output[["F"]])
write_csv(as.data.frame(gls$L), snakemake@output[["L_gls"]])
write_csv(as.data.frame(gls$S), snakemake@output[["S_gls"]])
write_csv(as.data.frame(gls$P), snakemake@output[["P_gls"]])
