# Snakemake pipeline for GLID-Flow simulation
#
#
# LICENSE: CC0. Do what you want with the code, but it has no guarantees.
#          https://creativecommons.org/share-your-work/public-domain/cc0/
#
#
#
# ./run_snakemake.sh
#
# don't forget to update cluster.yaml


import pandas as pd
import os
from snakemake.utils import validate

###### Load configuration file
configfile: "config.yaml"
out_dir = config["out"]["output_dir"] # where results will go
data_dir = config["out"]["data_dir"] # where the simulated data
cv_dir = config["out"]["cv_dir"] # where the cv lambda results
model_dir = config["out"]["model_dir"] # where the final model
res_dir = config["out"]["res_dir"] # where the final model results
crossfit_dir = config["out"]["crossfit_dir"]
cca_dir = config["out"]["cca_dir"] # where the cca results
deepcca_dir = config["out"]["deepcca_dir"] # where the cca results
gfa_dir = config["out"]["gfa_dir"] # where the gfa results
linear_dir = config["out"]["linear_dir"] # where the linear results
nrep = 100
nrep_list = list(range(nrep))
flow_layer_list = [5]
nn_layer_list = [5]
spline_orders = ["quadratic"]
lambda_sweep_dir = "results/lambda_sweep/"
lambda_sweep_list = ["0", "0.00001", "0.00003", "0.0001", "0.0003", "0.0005", "0.0007", "0.001", "0.003", "0.005"]
#lambda_sweep_list = ["0.0003"]
lam_gen_list = ["0.5", "1.0", "2.0", "5.0", "10.0", "15.0","20.0", "25.0"]
#lam_gen_list = ["2.0"]
h2_Z_list       = [0.6, 0.99]
X_noise_sd_list = [0.1, 1e-10]
def paired_expand(pattern, **kwargs):
    return expand(
        expand(pattern, zip,
               h2_Z=h2_Z_list, X_noise_sd=X_noise_sd_list,
               allow_missing=True),
        **kwargs
    )
rule all:
    input:
        out_dir + "summary.csv",
        out_dir + "factor_summary.csv",
        #paired_expand(lambda_sweep_dir + "eval.h2_Z_{h2_Z}.X_noise_sd_{X_noise_sd}.flow_{flow_layers}.nn_{nn_layers}.order_{spline_order}.lam_{lam}.lam_gen_{lam_gen}.{nrep}.csv", 
        #              flow_layers = flow_layer_list, nn_layers = nn_layer_list, 
        #              spline_order=spline_orders, lam=lambda_sweep_list, lam_gen = lam_gen_list, nrep = nrep_list),
        #paired_expand(linear_dir + "linear_results.h2_Z_{h2_Z}.X_noise_sd_{X_noise_sd}.{nrep}.pt",nrep = nrep_list),
        #paired_expand(gfa_dir + "gfa_results.h2_Z_{h2_Z}.X_noise_sd_{X_noise_sd}.{nrep}.pt", nrep = nrep_list)

rule simulate:
    output: out = data_dir + "dat.h2_Z_{h2_Z}.X_noise_sd_{X_noise_sd}.{nrep}.pt"
    script: "scripts/simulate_data.py"

rule cv_lambda:
    input: dat = data_dir + "dat.h2_Z_{h2_Z}.X_noise_sd_{X_noise_sd}.{nrep}.pt"
    output:
        cv_results = cv_dir + "cv_results.h2_Z_{h2_Z}.X_noise_sd_{X_noise_sd}.flow_{flow_layers}.nn_{nn_layers}.split_{split}.order_{spline_order}.{nrep}.csv",
        cv_summary = cv_dir + "cv_summary.h2_Z_{h2_Z}.X_noise_sd_{X_noise_sd}.flow_{flow_layers}.nn_{nn_layers}.split_{split}.order_{spline_order}.{nrep}.csv"
    script:"scripts/cv_lambda_genetic_redundancy.py"

rule train_model:
    input: dat = data_dir + "dat.h2_Z_{h2_Z}.X_noise_sd_{X_noise_sd}.{nrep}.pt",
           cv_summary = cv_dir + "cv_summary.h2_Z_{h2_Z}.X_noise_sd_{X_noise_sd}.flow_{flow_layers}.nn_{nn_layers}.split_{split}.order_{spline_order}.{nrep}.csv"
    output: 
        model = model_dir + "final_model.h2_Z_{h2_Z}.X_noise_sd_{X_noise_sd}.flow_{flow_layers}.nn_{nn_layers}.split_{split}.order_{spline_order}.{nrep}.pt",
        results = res_dir + "final_results.h2_Z_{h2_Z}.X_noise_sd_{X_noise_sd}.flow_{flow_layers}.nn_{nn_layers}.split_{split}.order_{spline_order}.{nrep}.pt"
    script:"scripts/train_model_genetic_redundancy.py"

rule cross_fit:
    input: dat = data_dir + "dat.h2_Z_{h2_Z}.X_noise_sd_{X_noise_sd}.{nrep}.pt",
           results1 = res_dir + "final_results.h2_Z_{h2_Z}.X_noise_sd_{X_noise_sd}.flow_{flow_layers}.nn_{nn_layers}.split_1.order_{spline_order}.{nrep}.pt",
           results2 = res_dir + "final_results.h2_Z_{h2_Z}.X_noise_sd_{X_noise_sd}.flow_{flow_layers}.nn_{nn_layers}.split_2.order_{spline_order}.{nrep}.pt"
    output:
        out = crossfit_dir + "cross_fit_results.h2_Z_{h2_Z}.X_noise_sd_{X_noise_sd}.flow_{flow_layers}.nn_{nn_layers}.order_{spline_order}.{nrep}.pt"
    script:
        "scripts/cross_fit.py"

rule cca:
    input:
        dat = data_dir + "dat.h2_Z_{h2_Z}.X_noise_sd_{X_noise_sd}.{nrep}.pt"
    output:
        out = cca_dir + "cca_results.h2_Z_{h2_Z}.X_noise_sd_{X_noise_sd}.{nrep}.pt"
    script: "scripts/cca.py"

rule deepcca:
    input:
        dat = data_dir + "dat.h2_Z_{h2_Z}.X_noise_sd_{X_noise_sd}.{nrep}.pt"
    output:
        out = deepcca_dir + "deepcca_results.h2_Z_{h2_Z}.X_noise_sd_{X_noise_sd}.{nrep}.pt"
    script:
        "scripts/deepcca.py"

rule deepcca_std:
    input:
        dat = data_dir + "dat.h2_Z_{h2_Z}.X_noise_sd_{X_noise_sd}.{nrep}.pt",
        deepcca = deepcca_dir + "deepcca_results.h2_Z_{h2_Z}.X_noise_sd_{X_noise_sd}.{nrep}.pt"
    output:
        out = deepcca_dir + "deepcca_std_results.h2_Z_{h2_Z}.X_noise_sd_{X_noise_sd}.{nrep}.pt"
    script:
        "scripts/deepcca_restandardize.py"

rule linear_baseline:
    input:
        dat = data_dir + "dat.h2_Z_{h2_Z}.X_noise_sd_{X_noise_sd}.{nrep}.pt"
    output:
        out = linear_dir + "linear_results.h2_Z_{h2_Z}.X_noise_sd_{X_noise_sd}.{nrep}.pt"
    script:
        "scripts/linear_baseline.py"

rule gfa_prep:
    input:
        dat = data_dir + "dat.h2_Z_{h2_Z}.X_noise_sd_{X_noise_sd}.{nrep}.pt"
    output:
        beta1 = gfa_dir + "beta1.h2_Z_{h2_Z}.X_noise_sd_{X_noise_sd}.{nrep}.csv",
        se1   = gfa_dir + "se1.h2_Z_{h2_Z}.X_noise_sd_{X_noise_sd}.{nrep}.csv",
        beta2 = gfa_dir + "beta2.h2_Z_{h2_Z}.X_noise_sd_{X_noise_sd}.{nrep}.csv",
        se2   = gfa_dir + "se2.h2_Z_{h2_Z}.X_noise_sd_{X_noise_sd}.{nrep}.csv",
        n_txt = gfa_dir + "n.h2_Z_{h2_Z}.X_noise_sd_{X_noise_sd}.{nrep}.txt"
    script:
        "scripts/gfa_prep.py"

rule gfa:
    input:
        beta1 = gfa_dir + "beta1.h2_Z_{h2_Z}.X_noise_sd_{X_noise_sd}.{nrep}.csv",
        se1   = gfa_dir + "se1.h2_Z_{h2_Z}.X_noise_sd_{X_noise_sd}.{nrep}.csv",
        beta2 = gfa_dir + "beta2.h2_Z_{h2_Z}.X_noise_sd_{X_noise_sd}.{nrep}.csv",
        se2   = gfa_dir + "se2.h2_Z_{h2_Z}.X_noise_sd_{X_noise_sd}.{nrep}.csv",
        n_txt = gfa_dir + "n.h2_Z_{h2_Z}.X_noise_sd_{X_noise_sd}.{nrep}.txt"
    output:
        F1 = gfa_dir + "F1.h2_Z_{h2_Z}.X_noise_sd_{X_noise_sd}.{nrep}.csv",
        F2 = gfa_dir + "F2.h2_Z_{h2_Z}.X_noise_sd_{X_noise_sd}.{nrep}.csv"
    script:
        "scripts/gfa.R"

rule gfa_evaluate:
    input:
        dat = data_dir + "dat.h2_Z_{h2_Z}.X_noise_sd_{X_noise_sd}.{nrep}.pt",
        F1 = gfa_dir + "F1.h2_Z_{h2_Z}.X_noise_sd_{X_noise_sd}.{nrep}.csv",
        F2 = gfa_dir + "F2.h2_Z_{h2_Z}.X_noise_sd_{X_noise_sd}.{nrep}.csv"
    output:
        out = gfa_dir + "gfa_results.h2_Z_{h2_Z}.X_noise_sd_{X_noise_sd}.{nrep}.pt"
    script:
        "scripts/gfa_evaluate.py"

rule gfa_prep_full:
    input:
        dat = data_dir + "dat.h2_Z_{h2_Z}.X_noise_sd_{X_noise_sd}.{nrep}.pt"
    output:
        beta  = gfa_dir + "beta_full.h2_Z_{h2_Z}.X_noise_sd_{X_noise_sd}.{nrep}.csv",
        se    = gfa_dir + "se_full.h2_Z_{h2_Z}.X_noise_sd_{X_noise_sd}.{nrep}.csv",
        n_txt = gfa_dir + "n_full.h2_Z_{h2_Z}.X_noise_sd_{X_noise_sd}.{nrep}.txt"
    script:
        "scripts/gfa_prep_full.py"

rule gfa_full:
    input:
        beta  = gfa_dir + "beta_full.h2_Z_{h2_Z}.X_noise_sd_{X_noise_sd}.{nrep}.csv",
        se    = gfa_dir + "se_full.h2_Z_{h2_Z}.X_noise_sd_{X_noise_sd}.{nrep}.csv",
        n_txt = gfa_dir + "n_full.h2_Z_{h2_Z}.X_noise_sd_{X_noise_sd}.{nrep}.txt"
    output:
        F     = gfa_dir + "F_full.h2_Z_{h2_Z}.X_noise_sd_{X_noise_sd}.{nrep}.csv",
        L_gls = gfa_dir + "L_gls_full.h2_Z_{h2_Z}.X_noise_sd_{X_noise_sd}.{nrep}.csv",
        S_gls = gfa_dir + "S_gls_full.h2_Z_{h2_Z}.X_noise_sd_{X_noise_sd}.{nrep}.csv",
        P_gls = gfa_dir + "P_gls_full.h2_Z_{h2_Z}.X_noise_sd_{X_noise_sd}.{nrep}.csv"
    script:
        "scripts/gfa_full.R"

rule gfa_full_evaluate:
    input:
        dat = data_dir + "dat.h2_Z_{h2_Z}.X_noise_sd_{X_noise_sd}.{nrep}.pt",
        F   = gfa_dir + "F_full.h2_Z_{h2_Z}.X_noise_sd_{X_noise_sd}.{nrep}.csv"
    output:
        out = gfa_dir + "gfa_full_results.h2_Z_{h2_Z}.X_noise_sd_{X_noise_sd}.{nrep}.pt"
    script:
        "scripts/gfa_full_evaluate.py"

rule train_lambda_sweep:
    input:
        dat = data_dir + "dat.h2_Z_{h2_Z}.X_noise_sd_{X_noise_sd}.{nrep}.pt"
    output:
        results = lambda_sweep_dir + "results.h2_Z_{h2_Z}.X_noise_sd_{X_noise_sd}." \
                  "flow_{flow_layers}.nn_{nn_layers}.order_{spline_order}." \
                  "split_{split}.lam_{lam}.lam_gen_{lam_gen}.{nrep}.pt"
    script:
        "scripts/train_model_fixed_lambda.py"

rule lambda_sweep_evaluate:
    input:
        dat = data_dir + "dat.h2_Z_{h2_Z}.X_noise_sd_{X_noise_sd}.{nrep}.pt",
        results1 = lambda_sweep_dir + "results.h2_Z_{h2_Z}.X_noise_sd_{X_noise_sd}." \
                   "flow_{flow_layers}.nn_{nn_layers}.order_{spline_order}." \
                   "split_1.lam_{lam}.lam_gen_{lam_gen}.{nrep}.pt",
        results2 = lambda_sweep_dir + "results.h2_Z_{h2_Z}.X_noise_sd_{X_noise_sd}." \
                   "flow_{flow_layers}.nn_{nn_layers}.order_{spline_order}." \
                   "split_2.lam_{lam}.lam_gen_{lam_gen}.{nrep}.pt"
    output:
        out = lambda_sweep_dir + "eval.h2_Z_{h2_Z}.X_noise_sd_{X_noise_sd}." \
              "flow_{flow_layers}.nn_{nn_layers}.order_{spline_order}.lam_{lam}.lam_gen_{lam_gen}.{nrep}.csv"
    script:
        "scripts/lambda_sweep_evaluate.py"

rule summary:
    input:
        flow = paired_expand(crossfit_dir + "cross_fit_results.h2_Z_{h2_Z}.X_noise_sd_{X_noise_sd}.flow_{flow_layers}.nn_{nn_layers}.order_{spline_order}.{nrep}.pt", flow_layers = flow_layer_list, nn_layers = nn_layer_list, spline_order=spline_orders, nrep = nrep_list),
        cca = paired_expand(cca_dir + "cca_results.h2_Z_{h2_Z}.X_noise_sd_{X_noise_sd}.{nrep}.pt", nrep = nrep_list),
        deepcca = paired_expand(deepcca_dir + "deepcca_std_results.h2_Z_{h2_Z}.X_noise_sd_{X_noise_sd}.{nrep}.pt", nrep = nrep_list),
        gfa = paired_expand(gfa_dir + "gfa_results.h2_Z_{h2_Z}.X_noise_sd_{X_noise_sd}.{nrep}.pt", nrep = nrep_list),
        gfa_full = paired_expand(gfa_dir + "gfa_full_results.h2_Z_{h2_Z}.X_noise_sd_{X_noise_sd}.{nrep}.pt", nrep = nrep_list),
        linear = paired_expand(linear_dir + "linear_results.h2_Z_{h2_Z}.X_noise_sd_{X_noise_sd}.{nrep}.pt", nrep = nrep_list)
    params:
        nreps = nrep_list,
        h2_noise_pairs = list(zip(h2_Z_list, X_noise_sd_list)),
        flow_layers=flow_layer_list,
        nn_layers=nn_layer_list,
        spline_order = spline_orders
    output:
        summary = out_dir + "summary.csv",
        factor = out_dir + "factor_summary.csv"
    script: "scripts/summary.py"