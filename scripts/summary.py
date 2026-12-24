import torch
import pandas as pd


# ==================================================
# Output containers
# ==================================================

out = []
factor_out = []


# ==================================================
# Parameters
# ==================================================

nreps = snakemake.params["nreps"]
h2_noise_pairs = snakemake.params["h2_noise_pairs"]
flow_layers_list = snakemake.params["flow_layers"]
nn_layers_list = snakemake.params["nn_layers"]
spline_order_list = snakemake.params["spline_order"]


# ==================================================
# Load CCA results
#
# CCA does not depend on spline_order
# ==================================================

cca_dict = {}
cca_idx = 0

for h2_Z, X_noise_sd in h2_noise_pairs:
    for nrep in nreps:

        cca_dict[
            (
                h2_Z,
                X_noise_sd,
                nrep
            )
        ] = torch.load(
            snakemake.input.cca[cca_idx],
            map_location="cpu",
            weights_only=False
        )

        cca_idx += 1


# ==================================================
# Load DeepCCA results
#
# DeepCCA does not depend on spline_order, flow_layers, nn_layers
# (same structure as CCA)
# ==================================================

deepcca_dict = {}
deepcca_idx = 0

for h2_Z, X_noise_sd in h2_noise_pairs:
    for nrep in nreps:

        deepcca_dict[
            (
                h2_Z,
                X_noise_sd,
                nrep
            )
        ] = torch.load(
            snakemake.input.deepcca[deepcca_idx],
            map_location="cpu",
            weights_only=False
        )

        deepcca_idx += 1


# ==================================================
# Load GFA results
#
# GFA does not depend on spline_order, flow_layers, nn_layers
# (same structure as CCA / DeepCCA)
# ==================================================

gfa_dict = {}
gfa_idx = 0

for h2_Z, X_noise_sd in h2_noise_pairs:
    for nrep in nreps:

        gfa_dict[
            (
                h2_Z,
                X_noise_sd,
                nrep
            )
        ] = torch.load(
            snakemake.input.gfa[gfa_idx],
            map_location="cpu",
            weights_only=False
        )

        gfa_idx += 1


# ==================================================
# Load GFA results fitted on the FULL data (no sample splitting)
#
# Same structure as the split-data GFA above
# ==================================================

gfa_full_dict = {}
gfa_full_idx = 0

for h2_Z, X_noise_sd in h2_noise_pairs:
    for nrep in nreps:

        gfa_full_dict[
            (
                h2_Z,
                X_noise_sd,
                nrep
            )
        ] = torch.load(
            snakemake.input.gfa_full[gfa_full_idx],
            map_location="cpu",
            weights_only=False
        )

        gfa_full_idx += 1


# ==================================================
# Load best-linear-approximation baseline results
#
# Also does not depend on spline_order, flow_layers, nn_layers
# (same structure as CCA / DeepCCA / GFA)
# ==================================================

linear_dict = {}
linear_idx = 0

for h2_Z, X_noise_sd in h2_noise_pairs:
    for nrep in nreps:

        linear_dict[
            (
                h2_Z,
                X_noise_sd,
                nrep
            )
        ] = torch.load(
            snakemake.input.linear[linear_idx],
            map_location="cpu",
            weights_only=False
        )

        linear_idx += 1


# ==================================================
# Load cross-fitting results
# ==================================================

idx = 0

for h2_Z, X_noise_sd in h2_noise_pairs:
    for flow_layers in flow_layers_list:
        for nn_layers in nn_layers_list:
            for spline_order in spline_order_list:
                for nrep in nreps:

                    flow_file = snakemake.input.flow[idx]

                    idx += 1

                    res = torch.load(
                        flow_file,
                        map_location="cpu",
                        weights_only=False
                    )

                    cca_res = cca_dict[
                        (
                            h2_Z,
                            X_noise_sd,
                            nrep
                        )
                    ]

                    deepcca_res = deepcca_dict[
                        (
                            h2_Z,
                            X_noise_sd,
                            nrep
                        )
                    ]

                    gfa_res = gfa_dict[
                        (
                            h2_Z,
                            X_noise_sd,
                            nrep
                        )
                    ]

                    gfa_full_res = gfa_full_dict[
                        (
                            h2_Z,
                            X_noise_sd,
                            nrep
                        )
                    ]

                    linear_res = linear_dict[
                        (
                            h2_Z,
                            X_noise_sd,
                            nrep
                        )
                    ]


                    # ==================================
                    # f1 vs f2 alignment
                    # ==================================

                    alignment_solution = pd.DataFrame(
                        res[
                            "alignment_solution"
                        ]
                    )

                    n_match_alignment = (
                        alignment_solution[
                            "absolute_match_score"
                        ] > 0.8
                    ).sum()

                    n_match_alignment_09 = (
                        alignment_solution[
                            "absolute_match_score"
                        ] > 0.9
                    ).sum()


                    # ==================================
                    # averaged fhat vs truth
                    # ==================================

                    truth_solution = pd.DataFrame(
                        res[
                            "truth_alignment_solution"
                        ]
                    )

                    n_match_truth = (
                        truth_solution[
                            "absolute_match_score"
                        ] > 0.8
                    ).sum()

                    n_match_truth_09 = (
                        truth_solution[
                            "absolute_match_score"
                        ] > 0.9
                    ).sum()


                    # ==================================
                    # CCA
                    # ==================================

                    cca_solution = pd.DataFrame(
                        cca_res[
                            "CCA_solution"
                        ]
                    )

                    n_match_cca = (
                        cca_solution[
                            "absolute_match_score"
                        ] > 0.8
                    ).sum()

                    n_match_cca_09 = (
                        cca_solution[
                            "absolute_match_score"
                        ] > 0.9
                    ).sum()


                    # ==================================
                    # DeepCCA
                    # ==================================

                    deepcca_solution = pd.DataFrame(
                        deepcca_res[
                            "DeepCCA_solution"
                        ]
                    )

                    n_match_deepcca = (
                        deepcca_solution[
                            "absolute_match_score"
                        ] > 0.8
                    ).sum()

                    n_match_deepcca_09 = (
                        deepcca_solution[
                            "absolute_match_score"
                        ] > 0.9
                    ).sum()


                    # ==================================
                    # GFA
                    # ==================================

                    gfa_solution = pd.DataFrame(
                        gfa_res[
                            "GFA_solution"
                        ]
                    )

                    n_match_gfa = (
                        gfa_solution[
                            "absolute_match_score"
                        ] > 0.8
                    ).sum()

                    n_match_gfa_09 = (
                        gfa_solution[
                            "absolute_match_score"
                        ] > 0.9
                    ).sum()


                    # ==================================
                    # GFA on full data
                    # ==================================

                    gfa_full_solution = pd.DataFrame(
                        gfa_full_res[
                            "GFA_full_solution"
                        ]
                    )

                    n_match_gfa_full = (
                        gfa_full_solution[
                            "absolute_match_score"
                        ] > 0.8
                    ).sum()

                    n_match_gfa_full_09 = (
                        gfa_full_solution[
                            "absolute_match_score"
                        ] > 0.9
                    ).sum()


                    # ==================================
                    # Best linear approximation (oracle)
                    # ==================================

                    linear_solution = pd.DataFrame(
                        linear_res[
                            "linear_solution"
                        ]
                    )

                    n_match_linear = (
                        linear_solution[
                            "absolute_match_score"
                        ] > 0.8
                    ).sum()

                    n_match_linear_09 = (
                        linear_solution[
                            "absolute_match_score"
                        ] > 0.9
                    ).sum()


                    # ==================================
                    # Replicate-level summary
                    # ==================================

                    out.append({

                        "nrep":
                            nrep,

                        "h2_Z":
                            h2_Z,

                        "X_noise_sd":
                            X_noise_sd,

                        "flow_layers":
                            flow_layers,

                        "nn_layers":
                            nn_layers,

                        "spline_order":
                            spline_order,


                        # ------------------------------
                        # f1 vs f2 reproducibility
                        # ------------------------------

                        "flow_alignment_frob":
                            res[
                                "alignment_frob"
                            ],

                        "flow_alignment_match_score":
                            res[
                                "alignment_match_score"
                            ],

                        "flow_alignment_n_match":
                            int(
                                n_match_alignment
                            ),

                        "flow_alignment_n_match_09":
                            int(
                                n_match_alignment_09
                            ),


                        # ------------------------------
                        # averaged fhat vs truth
                        # ------------------------------

                        "truth_frob":
                            res[
                                "truth_alignment_frob"
                            ],

                        "truth_match_score":
                            res[
                                "truth_alignment_match_score"
                            ],

                        "truth_n_match":
                            int(
                                n_match_truth
                            ),

                        "truth_n_match_09":
                            int(
                                n_match_truth_09
                            ),


                        # ------------------------------
                        # Cross-fitted beta agreement
                        # ------------------------------

                        "beta_frob_all_learned":
                            res[
                                "beta_frob_all"
                            ],

                        "beta_rmse_all_learned":
                            res[
                                "beta_rmse_all"
                            ],

                        "beta_relative_frob_all_learned":
                            res[
                                "beta_relative_frob_all"
                            ],

                        "beta_corr_all_learned":
                            res[
                                "beta_corr_all"
                            ],

                        "beta_frob_active_learned":
                            res[
                                "beta_frob_active"
                            ],

                        "beta_rmse_active_learned":
                            res[
                                "beta_rmse_active"
                            ],

                        "beta_relative_frob_active_learned":
                            res[
                                "beta_relative_frob_active"
                            ],

                        "beta_corr_active_learned":
                            res[
                                "beta_corr_active"
                            ],


                        # ------------------------------
                        # CCA recovery vs truth
                        # ------------------------------

                        "frob_n_cca":
                            cca_res[
                                "CCA_frob_n"
                            ],

                        "match_score_cca":
                            cca_res[
                                "CCA_mean_abs_match_score"
                            ],

                        "n_match_cca":
                            int(
                                n_match_cca
                            ),

                        "n_match_cca_09":
                            int(
                                n_match_cca_09
                            ),


                        # ------------------------------
                        # CCA beta agreement
                        # ------------------------------

                        "beta_frob_all_cca":
                            cca_res[
                                "beta_frob_all_cca"
                            ],

                        "beta_rmse_all_cca":
                            cca_res[
                                "beta_rmse_all_cca"
                            ],

                        "beta_relative_frob_all_cca":
                            cca_res[
                                "beta_relative_frob_all_cca"
                            ],

                        "beta_corr_all_cca":
                            cca_res[
                                "beta_corr_all_cca"
                            ],

                        "beta_frob_active_cca":
                            cca_res[
                                "beta_frob_active_cca"
                            ],

                        "beta_rmse_active_cca":
                            cca_res[
                                "beta_rmse_active_cca"
                            ],

                        "beta_relative_frob_active_cca":
                            cca_res[
                                "beta_relative_frob_active_cca"
                            ],

                        "beta_corr_active_cca":
                            cca_res[
                                "beta_corr_active_cca"
                            ],


                        # ------------------------------
                        # DeepCCA recovery vs truth
                        # ------------------------------

                        "frob_n_deepcca":
                            deepcca_res[
                                "DeepCCA_frob_n"
                            ],

                        "match_score_deepcca":
                            deepcca_res[
                                "DeepCCA_mean_abs_match_score"
                            ],

                        "n_match_deepcca":
                            int(
                                n_match_deepcca
                            ),

                        "n_match_deepcca_09":
                            int(
                                n_match_deepcca_09
                            ),


                        # ------------------------------
                        # DeepCCA beta agreement
                        # ------------------------------

                        "beta_frob_all_deepcca":
                            deepcca_res[
                                "beta_frob_all_deepcca"
                            ],

                        "beta_rmse_all_deepcca":
                            deepcca_res[
                                "beta_rmse_all_deepcca"
                            ],

                        "beta_relative_frob_all_deepcca":
                            deepcca_res[
                                "beta_relative_frob_all_deepcca"
                            ],

                        "beta_corr_all_deepcca":
                            deepcca_res[
                                "beta_corr_all_deepcca"
                            ],

                        "beta_frob_active_deepcca":
                            deepcca_res[
                                "beta_frob_active_deepcca"
                            ],

                        "beta_rmse_active_deepcca":
                            deepcca_res[
                                "beta_rmse_active_deepcca"
                            ],

                        "beta_relative_frob_active_deepcca":
                            deepcca_res[
                                "beta_relative_frob_active_deepcca"
                            ],

                        "beta_corr_active_deepcca":
                            deepcca_res[
                                "beta_corr_active_deepcca"
                            ],


                        # ------------------------------
                        # GFA recovery vs truth
                        # ------------------------------

                        "frob_n_gfa":
                            gfa_res[
                                "GFA_frob_n"
                            ],

                        "match_score_gfa":
                            gfa_res[
                                "GFA_mean_abs_match_score"
                            ],

                        "n_match_gfa":
                            int(
                                n_match_gfa
                            ),

                        "n_match_gfa_09":
                            int(
                                n_match_gfa_09
                            ),

                        "n_factors_hat_gfa":
                            gfa_res[
                                "GFA_n_factors_hat"
                            ],


                        # ------------------------------
                        # GFA on full data, recovery vs truth
                        # ------------------------------

                        "frob_n_gfa_full":
                            gfa_full_res[
                                "GFA_full_frob_n"
                            ],

                        "match_score_gfa_full":
                            gfa_full_res[
                                "GFA_full_mean_abs_match_score"
                            ],

                        "n_match_gfa_full":
                            int(
                                n_match_gfa_full
                            ),

                        "n_match_gfa_full_09":
                            int(
                                n_match_gfa_full_09
                            ),

                        "n_factors_hat_gfa_full":
                            gfa_full_res[
                                "GFA_full_n_factors_hat"
                            ],


                        # ------------------------------
                        # Best linear approximation (oracle ceiling)
                        # ------------------------------

                        "frob_n_linear":
                            linear_res[
                                "linear_frob_n"
                            ],

                        "match_score_linear":
                            linear_res[
                                "linear_mean_abs_match_score"
                            ],

                        "n_match_linear":
                            int(
                                n_match_linear
                            ),

                        "n_match_linear_09":
                            int(
                                n_match_linear_09
                            )
                    })


                    # ==================================
                    # Factor-level summary
                    # ==================================

                    factor_df = pd.DataFrame(
                        res[
                            "factor_level"
                        ]
                    )

                    factor_df.insert(
                        0,
                        "spline_order",
                        spline_order
                    )

                    factor_df.insert(
                        0,
                        "nn_layers",
                        nn_layers
                    )

                    factor_df.insert(
                        0,
                        "flow_layers",
                        flow_layers
                    )

                    factor_df.insert(
                        0,
                        "X_noise_sd",
                        X_noise_sd
                    )

                    factor_df.insert(
                        0,
                        "h2_Z",
                        h2_Z
                    )

                    factor_df.insert(
                        0,
                        "nrep",
                        nrep
                    )

                    factor_out.append(
                        factor_df
                    )


# ==================================================
# Save replicate-level summary
# ==================================================

summary_df = pd.DataFrame(
    out
)

summary_df.to_csv(
    snakemake.output["summary"],
    index=False
)


# ==================================================
# Save factor-level summary
# ==================================================

factor_summary_df = pd.concat(
    factor_out,
    ignore_index=True
)

factor_summary_df.to_csv(
    snakemake.output["factor"],
    index=False
)