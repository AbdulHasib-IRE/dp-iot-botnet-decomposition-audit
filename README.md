# dp-iot-botnet-decomposition-audit

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25258821.svg)](https://doi.org/10.5281/zenodo.25258821)

Code and results for a controlled decomposition of the utility cost of differentially private training in IoT botnet detection. A single multilayer perceptron is trained with Adam inside the Opacus clipping-and-noise mechanism (DP-Adam) on two N-BaIoT devices (Danmini Doorbell, Ecobee Thermostat) and a Mirai/benign subset of CICIoT2023, and the private-training deficit is split into the steps that produce it: the Opacus wrapper, Poisson sampling, per-example clipping and noise. The revision adds matched sampling and step-budget controls, a validation-only clipping threshold, validation-only tuning of both models, five repeated splits and a capture-ordered split, with five seeds per configuration, paired tests, Holm correction and a fixed equivalence margin. Experiment E10 tests a fairness-aware clipping rule, DPSGD-Global-Adapt (Esipova et al., ICLR 2023), against standard clipping in one per-example training loop at eps = 1.

Associated manuscript: *Private IoT botnet detectors keep the alarm but lose the attack family: a controlled decomposition and a test of fairness-aware clipping* (in preparation for journal submission).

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

## Privacy scope

The guarantee is record-level, $(\epsilon, \delta)$ with $\delta = 10^{-5}$, computed by the Opacus PRV accountant over all training epochs. Standardisation statistics and class weights are computed from training data without noise, and the tuned configurations are the best of 24 private runs, so neither falls under the single-run guarantee. Checkpoint selection uses validation data only.

## Licence and citation

Code is released under the MIT licence (`LICENSE`). If you use this repository, please cite it using `CITATION.cff`.

## Changelog

- **v2.0.0** (December 2026): revision experiments (`DP_IoT_Revision2027.ipynb`, `results_revision/`); original results moved to `results_original/`; notebook outputs cleared; the CICIoT2023 session token in the JOURNAL notebook replaced by a placeholder.
- **v1.0.0** (August 2026): original notebooks and results.
