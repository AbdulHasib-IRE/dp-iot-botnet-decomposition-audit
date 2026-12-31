# dp-iot-botnet-decomposition-audit

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25258821.svg)](https://doi.org/10.5281/zenodo.25258821)

Code and results for a controlled decomposition of the utility cost of differentially private training in IoT botnet detection. A single multilayer perceptron is trained with Adam inside the Opacus clipping-and-noise mechanism (DP-Adam) on two N-BaIoT devices (Danmini Doorbell, Ecobee Thermostat) and a Mirai/benign subset of CICIoT2023, and the private-training deficit is split into the steps that produce it: the Opacus wrapper, Poisson sampling, per-example clipping and noise. The revision adds matched sampling and step-budget controls, a validation-only clipping threshold, validation-only tuning of both models, five repeated splits and a capture-ordered split, with five seeds per configuration, paired tests, Holm correction and a fixed equivalence margin. Experiment E10 tests a fairness-aware clipping rule, DPSGD-Global-Adapt (Esipova et al., ICLR 2023), against standard clipping in one per-example training loop at eps = 1.

A second, separate study was added in December 2026: private feature scaling for differentially private intrusion detection on six networks. It has its own data, code and runs, all in `scaling_study/`, and shares no result file with the first study.

Archived on Zenodo: [10.5281/zenodo.25258821](https://doi.org/10.5281/zenodo.25258821) (all versions; resolves to the latest).

Author: Abdul Hasib ([ORCID 0009-0000-6630-4240](https://orcid.org/0009-0000-6630-4240)), Department of Internet of Things and Robotics Engineering, University of Frontier Technology, Bangladesh.

## Contents

| File or folder | What it holds |
|---|---|
| `DP_IoT_Sweep_STI2026.ipynb` | N-BaIoT pipeline: download, extraction, deduplication with a label-conflict check, per-class capping (seed 42), stratified 70/15/15 split and training-only z-scoring; first experiments |
| `DP_IoT_Sweep_JOURNAL2026.ipynb` | Five-seed replication on N-BaIoT, the CICIoT2023 pipeline (download, deduplication, capping, split), and the secondary diagnostics (membership inference, private random forest, explanation faithfulness, nearest-neighbour audit) |
| `DP_IoT_Revision2027.ipynb` | All revision experiments, statistics and export (Cells 1 to 12, 723 training runs) |
| `results_original/` | Result tables written by the two earlier notebooks |
| `results_revision/` | One JSON file per revision run (723), the master tables, statistics, registry and split metadata |
| `e10_global_adapt.py` | E10: arms B and Opacus A, own-loop standard clipping (Acust) and Global-Adapt (GA) at eps = 1, run on a CPU |
| `e10_analyse.py` | E10 statistics: reproduction check against the GPU runs, paired tests with Holm correction, TOST, per-class recall, collapse counts |
| `alarm_vs_family.py` | Splits errors on attack flows into 'labelled benign' and 'wrong attack family': exact counts for E10, an upper bound for the GPU runs |
| `results_e10_cpu/` | One JSON file per E10 run (60) and the CSV files written by `e10_analyse.py` and `alarm_vs_family.py` |
| `scaling_study/` | Second study: cleaning scripts, row-level splits, noise plan, private networks and trees, and all runs (see the section below) |
| `requirements.txt` | Library versions recorded in the revision sessions |
| `CITATION.cff`, `.zenodo.json` | Citation and archive metadata |

## Data

The raw data are public and are not redistributed here.

- **N-BaIoT** (Meidan et al., 2018), UCI Machine Learning Repository: https://archive.ics.uci.edu/dataset/442/detection+of+iot+botnet+attacks+n+baiot. Devices used: Danmini Doorbell and Ecobee Thermostat, benign traffic plus five Gafgyt and five Mirai attack files each, 115 features.
- **CICIoT2023** (Neto et al., 2023), Canadian Institute for Cybersecurity: https://www.unb.ca/cic/datasets/iotdataset-2023.html. Files used: benign, `Mirai-greeth_flood`, `Mirai-greip_flood` and `Mirai-udpplain` from the CSV release, 39 features. Downloading requires registration on the CIC site; the notebook expects you to paste your own session token where it says `<PASTE-YOUR-OWN-CIC-SESSION-TOKEN>`.

Every split is rebuilt deterministically from the raw files:

| Split | Built by | Seeds |
|---|---|---|
| Original stratified 70/15/15 | STI notebook (N-BaIoT), JOURNAL notebook Cell 9 (CICIoT2023) | split seed 42 |
| Five repeated stratified splits | Revision notebook, Cell 7 | 11, 22, 33, 44, 55 |
| Capture-ordered (N-BaIoT) and file-ordered (CICIoT2023) | Revision notebook, Cell 8 | stored order, 1% gap at each boundary |

Revision Cell 7 rebuilds the original split from the capped pools and confirms that it is identical to the stored arrays on all three subsets. The split sizes, class counts and near-duplicate shares are in `results_revision/cell7_split_info.json` and `results_revision/ordered_*_meta.json`.

## Reproducing the revision

1. Run the STI and JOURNAL notebooks to obtain the processed arrays under `Research/DP_IoT_Sweep_JOURNAL2026/data/<subset>/` on Google Drive, or point `SRC_JOURNAL` in Cell 1 of the revision notebook to your own copy.
2. Open `DP_IoT_Revision2027.ipynb` in Google Colab with a GPU runtime and run Cell 1, then Cells 2 to 12 in order. Every long cell stops after about 40 minutes and resumes from the saved results when run again; Cells 7 to 12 contain their own setup and can be run after a runtime restart.
3. Cell 10 recomputes every statistic from the per-run files, Cell 11 prints the master tables and Cell 12 writes the export archive.

Training seeds are 7, 42, 99, 123 and 2026; the tuning search uses selection seed 1, which is not an evaluation seed. All runs were recorded on a Tesla T4 with Python 3.13, PyTorch 2.14.1, Opacus 1.6.0, scikit-learn 1.6.1 and NumPy 2.4.6, and took 4.71 hours of recorded training time.

## Reproducing E10 (fairness-aware clipping, CPU)

1. Put the processed arrays of the original split (`X_train.npy`, `y_train.npy`, `X_val.npy`, `y_val.npy`, `X_test.npy`, `y_test.npy`, from the JOURNAL notebook) under one folder per subset and set `E10_DATA` to that folder; the subfolder names are listed in `SUBDIR` at the top of `e10_global_adapt.py`.
2. Run `python e10_global_adapt.py --jobs Danmini:GA:7,Danmini:Acust:7,...` for the subsets Danmini, Ecobee and CICIoT2023, the arms B, A, Acust and GA, and the seeds 7, 42, 99, 123 and 2026 (60 runs). Each run writes one JSON file to `E10_OUT` (default `results_e10_cpu`).
3. Run `python e10_analyse.py` to rebuild every CSV in `results_e10_cpu/`.

Global-Adapt uses C0 = 1, Z0 = 50, eta_Z = 0.1, tau = 1 and sigma2 = 10, the values reported by its authors, fixed before any run. The gradient multiplier sigma1 is found by bisection so that PRV composition of the gradient mechanism and the noisy-count mechanism gives eps = 1 at delta = 1e-5. The 60 runs were recorded on two CPU threads with Python 3.13, PyTorch 2.16.0, Opacus 1.6.0, scikit-learn 1.9.1 and NumPy 2.5.3, and took 0.49 hours of recorded training time. Single private CPU runs differ from the matching GPU runs by up to 0.1067 macro-F1, so E10 arms are compared only with one another.

## Result files

`results_revision/all_runs.csv` lists every run with its settings and scores, one row per run. Run names encode the experiment:

| Prefix | Experiment |
|---|---|
| `wrap_{subset}_{B,W0,W1,C,A}_s{seed}` | Decomposition chain at eps = 1 |
| `sweep_{subset}_eps{e}_s{seed}` | Budgets 0.1, 0.5, 2 and 5 |
| `mech_{subset}_{Ccls,Bunw,Cunw}_s{seed}` | Class-weighting probe (exploratory) |
| `mq_{subset}_{B,C,A{e}}_s{seed}` | Matched steps per epoch |
| `long_{subset}_{B,C}_s{seed}` | Matched step budget (exploratory) |
| `clip_{subset}_C{c}_s{seed}` | Clipping threshold sweep at eps = 1 |
| `rsplit_{subset}_sp{split}_{arm}` | Repeated splits |
| `ord_{subset}_{arm}_s{seed}` | Ordered split (arm D is the random forest) |
| `tune_{subset}_{B,A}_{config}_s1` | Tuning search on validation |
| `tuned_{subset}_{B,A}_s{seed}` | Tuned configurations, five seeds |

Each run file stores the noise multiplier, the privacy spent, the share of clipped per-sample gradients, the best and last validation macro-F1, test accuracy, macro precision, macro recall, macro-F1 and per-class F1 at the best-validation and last-epoch checkpoints, and the per-epoch history. `stats_all.csv` holds the 168 paired tests (mean difference, 95% confidence interval, p, paired effect size, Holm-corrected p), `stats_tost.csv` the equivalence tests, `summary_tables.csv` the master tables and `registry.json` the protocol, accountant analysis and every summary in machine-readable form.

## Second study: `scaling_study/`

Private networks are trained on fifteen datasets from six networks. The scaling arms share one training recipe and differ only in how the features are scaled; `old_setup` (the recipe of the first study) and the two non-private arms use their own. Budgets are record-level (epsilon, delta) with delta = 1e-5 (add or remove one record).

Scope of the guarantee: for the private scalings (`ours`, `no_balance`, `flat_hist`, `bisection`, `private_meanvar`, `private_meannorm`, `private_robust`) the stated epsilon covers the scaling, the class counts and the training. `exact_z`, `z_adaptclip`, `z_globaladapt` and `old_setup` standardise with exact training means and deviations, so their epsilon does not cover that step; they are comparison arms. Hyperparameters were chosen on validation data without spending budget, for all arms alike.

| File | What it holds |
|---|---|
| `1_clean_nbaiot.py`, `2_clean_unsw_rtiot.py`, `3_clean_cicids_diad.py` | Cleaning on Google Colab (CPU): clock columns, identifiers, exact duplicates and rows with two labels are removed |
| `4_build_data.py` | Rebuilds the exact training, validation and test arrays from the cleaned files and `splits.npz` |
| `splits.npz` | For each of the 669,200 rows: 8-byte hash of its features, class index and part (0 training, 1 validation, 2 test). No feature values |
| `bundle_meta.json` | Shape, class counts and split sizes of the fifteen datasets |
| `noise_plan.py`, `dp_plan.json` | Noise calibration (Opacus PRV accountant) and the settings of the 355 groups |
| `5_private_networks_gpu.py` | The scaling methods and DP-Adam training on a GPU |
| `dp_results.json.gz` | The 3,550 finished runs (10 seeds per group) with validation and test confusion matrices |
| `private_trees.py`, `6_trees_tune.py`, `7_trees_final.py` | Private boosted trees after Maddock et al. (CCS 2022): model, tuning on validation data and final runs |
| `trees_tune_all.jsonl`, `trees_best.json`, `trees_final_all.jsonl` | The 240 tuning runs, the chosen settings and the 710 final runs (10 seeds) with confusion matrices |
| `statistics_all.py` | Rebuilds `summary.csv` and `tests.csv` from the main runs |
| `8_extra_runs.py`, `extra_plan.json`, `extra_results.json.gz` | Runs added after the main comparison (118 groups, 920 runs, CPU): the missing cells of the recipe-by-scaling table, the new learning rate with the old batch, references without clipping and noise, the encoding stored with 64 levels, other noise levels for the scaling, and UNSW-NB15 with all ten classes |
| `9_trees_unsw10.py`, `trees_unsw10.jsonl` | Private trees on UNSW-NB15 with all ten classes (10 runs) |
| `splits_unsw10.npz`, `onehot_features.json` | Row hashes, classes and parts of the ten-class UNSW-NB15 set; names of the one-hot columns of RT-IoT2022 and UNSW-NB15 |
| `cost_infer.c`, `cost_run.py`, `cost.json` | Model size and time per flow on one CPU core |
| `statistics_extra.py` | Rebuilds `extra_summary.csv` and `extra_tests.csv` from the runs of script 8 |
| `splits_added.npz` | Five further random splits, the split by file position and the official UNSW-NB15 partition (0 training, 1 validation, 2 test), row by row in the order of `bundle.npz` from script 4 |
| `10_added_plan.py`, `11_added_runs.py`, `added_plan.json`, `added_results.json.gz` | 382 groups, 2,090 runs on the CPU: new splits (stage A), clipping and noise one at a time (B), clipping norm 0.1 to 30 (C), epsilon 0.1 (D, G), later rows (E) and the shadow models of the membership attack (F) |
| `12_forests.py`, `forests.jsonl` | Private random forest, random forest without privacy, and private boosted trees on the added splits and at epsilon 0.1 (415 runs) |
| `13_membership.py`, `membership.json` | Likelihood-ratio and loss attack: AUC and true-positive rate at 1% false positives for each of 16 target models |
| `14_explanations.py`, `explanations.json` | Integrated gradients: feature rankings, their agreement and the permutation check on five splits |
| `15_accounting.py`, `accounting.json` | Noise that epsilon 1 requires against the number of training rows |
| `statistics_added.py` | Rebuilds `added_summary.csv` and `added_tests.csv` and prints the attack and explanation summaries |
| `16_second_network.py`, `second_network_results.json.gz` | The comparison of exact z-scoring and the encoding at epsilon 1 on a second, larger network with hidden layers of 128, 64 and 32 units (28 groups, 140 runs on the CPU, seeds 1 to 5); settings copied from `dp_plan.json`, nothing tuned for this network |
| `17_exact_ranks.py`, `exact_ranks_results.json.gz`, `statistics_exact_ranks.py` | Ranks without noise at epsilon 1: exact empirical ranks, exact counts on the public grid with one and with two trees, and the latter under the training noise of the private encoding (56 groups, 560 runs on the CPU, seeds 1 to 10); settings copied from `dp_plan.json`, nothing tuned. Separates the gain of the rank transform from the cost of estimating it privately |
| `statistics_second.py` | Recomputes the comparison on the second network and its equivalence with the main network |

Datasets: nine N-BaIoT devices, CICIoT2023, RT-IoT2022, UNSW-NB15, CICIDS2017 (improved labels, and the original labels as a sensitivity set) and CIC IoT-DIAD 2024. None is redistributed.

To check the statistics: `cd scaling_study && python statistics_all.py && python statistics_extra.py && python statistics_added.py && python statistics_second.py && python statistics_exact_ranks.py` (NumPy and SciPy, no data or GPU needed). To rerun: scripts 1 to 3 on Colab, then `4_build_data.py`, `noise_plan.py` and scripts 5 to 17.

Protocol change: a first set of tree runs used full inverse-frequency class weights, which penalised the trees. It was discarded after the epsilon = 1 test scores had been read, and the trees were tuned again on validation data without class weights. Only the second set is included here. The runs of scripts 8 to 17 were planned after the main test scores had been read and are exploratory.

## Privacy scope (first study)

The guarantee is record-level, $(\epsilon, \delta)$ with $\delta = 10^{-5}$, computed by the Opacus PRV accountant over all training epochs. Standardisation statistics and class weights are computed from training data without noise, and the tuned configurations are the best of 24 private runs, so neither falls under the single-run guarantee. Checkpoint selection uses validation data only.

## Licence and citation

Code is released under the MIT licence (`LICENSE`). If you use this repository, please cite it using `CITATION.cff`.

## Changelog

- **v3.3.0** (31 December 2026): `scaling_study/` gains script 17 and its results: exact ranks beside their private estimate at epsilon 1 (560 runs), with `statistics_exact_ranks.py`.
- **v3.2.0** (30 December 2026): `scaling_study/` gains script 16 and its results: the comparison of exact z-scoring and the encoding at epsilon 1 on a second, larger network (140 runs), with `statistics_second.py`.
- **v3.1.0** (25 December 2026): `scaling_study/` gains scripts 10 to 15 and their results: five further random splits, a split by file position, clipping and noise one at a time, a clipping-norm sweep, epsilon 0.1, a private random forest, a membership attack and an analysis of explanations.
- **v3.0.0** (24 December 2026): second study in `scaling_study/`; added runs, ten-class UNSW-NB15 check and inference cost; `4_build_data.py` now builds the one-hot columns of RT-IoT2022 and UNSW-NB15, without which those two sets could not be rebuilt.
- **v2.1.0** (December 2026): experiment E10 (`e10_global_adapt.py`, `e10_analyse.py`, `results_e10_cpu/`) and the split of attack errors into missed alarms and wrong families (`alarm_vs_family.py`).
- **v2.0.0** (December 2026): revision experiments (`DP_IoT_Revision2027.ipynb`, `results_revision/`); original results moved to `results_original/`; notebook outputs cleared; the CICIoT2023 session token in the JOURNAL notebook replaced by a placeholder.
- **v1.0.0** (August 2026): original notebooks and results.
