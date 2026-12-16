# FoN Loss: Clustering-Based Negative Sample Weighting for Contrastive Time-Series Representation Learning

This repository contains the code for the paper

> **Focus on Negative Samples: Clustering-Based Negative Sample Weighting for Contrastive Time-Series Representation Learning**

FoN loss (Focus on Negative samples) is a plug-in objective for contrastive time-series representation learning.
It clusters the raw training data, converts the distances between cluster centroids into an
**Anchor-to-Sample weight matrix**, and uses this matrix to reweight the negative candidates that a contrastive
backbone has already formed. The encoder architecture, the positive pairs, and the construction of negative
candidates of the backbone are not changed.

The repository applies FoN loss to five contrastive backbones:

| Backbone | Classification (UCR / UEA) | Forecasting | Directory |
|---|:---:|:---:|---|
| TS2Vec   | ✓ | ✓ | `ts2vec/` |
| TS-TCC   | ✓ |   | `TS-TCC/` |
| CoST     |   | ✓ | `CoST/` |
| MF-CLR   | ✓ | ✓ | `MF-CLR/` |
| TimesURL | ✓ | ✓ | `TimesURL/` |

---

## 1. How FoN loss works

1. **Task-specific clustering of the raw training data.**
   * Classification: each training instance (a `T x F` series) is flattened into one clustering vector.
   * Forecasting: the values of all training series and features at each timestamp form one clustering vector.

   Each clustering vector is z-normalized separately, and K-means with Euclidean distance assigns every instance
   (classification) or timestamp (forecasting) to one of `C` clusters.

2. **Anchor-to-Sample weight matrix.** With centroid distances `d_ab`, the weight matrix is

   ```
   A[a, b] = (C - 1) * (d_ab + eps)^-1 / sum_{v != a} (d_av + eps)^-1    for a != b
   A[a, a] = 1
   ```

   so that, in every row, the off-diagonal weights average to 1. Clusters that are closer to the anchor cluster
   receive weights above 1 and farther clusters receive weights below 1. With `C = 2`, every weight equals 1 and
   FoN loss reduces to the backbone objective, so `C >= 3` is used.

3. **Reweighting during training.** For an anchor in cluster `a` and a negative candidate in cluster `b`, the
   exponential term of the candidate in the softmax denominator is multiplied by `A[a, b]` (implemented by adding
   `log A[a, b]` to its logit). The positive term is unchanged. The cluster indices are carried along with the
   inputs as metadata and are never passed to the encoder.

The implementation of steps 1 and 2 is in `*/models/clustering.py` (`clustering.py` and
`dataloader/clustering.py` for MF-CLR and TS-TCC), and the weighted losses are in the loss file of each backbone:

| Backbone | FoN-weighted terms | File |
|---|---|---|
| TS2Vec   | instance-wise and temporal contrastive losses | `ts2vec/models/losses.py` |
| CoST     | momentum contrastive trend loss (queue keys keep their cluster indices) and the seasonal instance-wise loss | `CoST/cost.py` |
| TS-TCC   | temporal contrasting loss (the NT-Xent contextual loss is unchanged) | `TS-TCC/models/TC.py` |
| MF-CLR   | instance-wise loss and the cross-frequency feature distance-matching term | `MF-CLR/lossfunc.py` |
| TimesURL | instance-wise and temporal losses including the universum candidates | `TimesURL/src/models/losses.py` |

---

## 2. Installation

The code was tested with Python 3.12, PyTorch 2.5.1 (CUDA 12.1), and the packages in `requirements.txt`.

```bash
python -m venv .venv
source .venv/bin/activate
pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu121   # choose the build for your CUDA
pip install -r requirements.txt
```

Every script uses the interpreter given by the `PYTHON` environment variable (default: `python`).

---

## 3. Datasets

Put all datasets in the `datasets/` folder at the repository root, using the following layout.

```
datasets/
├── UCR/<Name>/<Name>_TRAIN.tsv, <Name>_TEST.tsv      # 128 UCR archive datasets
├── UEA/<Name>/<Name>_TRAIN.arff, <Name>_TEST.arff    # UEA archive datasets (29 are used in the paper)
├── ETTh1.csv, ETTh2.csv, ETTm1.csv                   # ETT datasets
├── WTH.csv                                           # Weather
└── exchange_rate.csv                                 # Exchange-rate
```

| Dataset | Source |
|---|---|
| UCR archive (2018) | https://www.cs.ucr.edu/~eamonn/time_series_data_2018/ |
| UEA archive | https://www.timeseriesclassification.com/ |
| ETTh1, ETTh2, ETTm1 | https://github.com/zhouhaoyi/ETDataset |
| Weather (`WTH.csv`) | https://drive.google.com/drive/folders/1ohGYWWohJlOlb2gsGTeEq3Wii2egnEPR |
| Exchange-rate | https://github.com/laiguokun/multivariate-time-series-data/tree/master/exchange_rate |

The forecasting files are CSV files with a `date` column followed by the variables, as in the ETT datasets.
For Exchange-rate, add a `date` column (daily dates) to the raw text file and save it as `exchange_rate.csv`.
TS-TCC uses its own tensor format. `scripts/tstcc_classification.sh` converts the required dataset automatically
into `TS-TCC/data/` on its first run.

---

## 4. Quick start

```bash
# TS2Vec baseline and TS2Vec + FoN loss (C = 3) on GunPoint, then on ETTh1 forecasting
bash scripts/demo.sh
```

Each run script trains the **baseline** and the **FoN loss** variant of one backbone on one dataset and writes
the result CSV files to `outputs/<backbone>/...`. The folder of a FoN run ends with `_fon_C<C>`.

| Script | Arguments | Example |
|---|---|---|
| `scripts/ts2vec_classification.sh`   | `{UCR,UEA} DATASET [C]` | `bash scripts/ts2vec_classification.sh UEA BasicMotions 5` |
| `scripts/ts2vec_forecasting.sh`      | `DATASET [C]`           | `bash scripts/ts2vec_forecasting.sh ETTh1 3` |
| `scripts/tstcc_classification.sh`    | `{UCR,UEA} DATASET [C]` | `bash scripts/tstcc_classification.sh UCR GunPoint 4` |
| `scripts/cost_forecasting.sh`        | `DATASET [C]`           | `bash scripts/cost_forecasting.sh ETTm1 3` |
| `scripts/mfclr_classification.sh`    | `{UCR,UEA} DATASET [C]` | `bash scripts/mfclr_classification.sh UCR GunPoint 3` |
| `scripts/mfclr_forecasting.sh`       | `DATASET [C] [TARGET_FREQ]` | `bash scripts/mfclr_forecasting.sh exchange_rate 9 daily` |
| `scripts/timesurl_classification.sh` | `{UCR,UEA} DATASET [C]` | `bash scripts/timesurl_classification.sh UCR GunPoint 3` |
| `scripts/timesurl_forecasting.sh`    | `DATASET [C]`           | `bash scripts/timesurl_forecasting.sh WTH 9` |
| `scripts/select_cluster_number.sh`   | `{UCR,UEA} DATASET [C_MIN] [C_MAX]` | `bash scripts/select_cluster_number.sh UCR GunPoint 3 10` |

The forecasting dataset names are `ETTh1`, `ETTh2`, `ETTm1`, `WTH`, and `exchange_rate`.
For MF-CLR forecasting, the target frequency is `hourly` for the ETT datasets and Weather and `daily` for
Exchange-rate.

### Common options

All scripts read the following environment variables.

| Variable | Default | Meaning |
|---|---|---|
| `PYTHON` | `python` | Python interpreter |
| `GPU` | `0` | GPU index |
| `SEED` | `42` (`2025` for TimesURL forecasting) | random seed |
| `MODE` | `both` | `base` runs only the baseline, `fon` only FoN loss, `both` runs both |
| `VALIDATION` | `0` | `1` holds out a validation split from the training set and reports validation scores |
| `OUT` | `outputs/` | root folder of the result files |
| `EXTRA` | (empty) | extra arguments appended to every training command, e.g. `EXTRA="--iters 50"` for a short test run (TS2Vec, CoST, TimesURL) |

Examples:

```bash
GPU=1 MODE=fon bash scripts/ts2vec_classification.sh UCR ECG200 6
EXTRA="--iters 30" bash scripts/ts2vec_forecasting.sh ETTh2 4        # short sanity check
```

### Selecting the number of clusters

In the paper, the number of clusters `C` is a hyperparameter that is selected for each dataset on validation data
(Algorithm 1). `scripts/select_cluster_number.sh` trains one TS2Vec model with FoN loss per candidate `C` with a
held-out validation split and stores the validation scores under `outputs/select_C/`. After choosing the `C` with
the best validation score, run the corresponding script with `VALIDATION=0` to obtain the test score.
The same procedure applies to the other backbones with `VALIDATION=1 MODE=fon`.

---

## 5. Settings used in the paper

All backbones use a batch size of 16. The other settings follow the official implementations and are set by the
scripts.

| Backbone | Optimizer, learning rate | Training budget | Notes |
|---|---|---|---|
| TS2Vec   | AdamW, 1e-3 | 200 iterations (600 if the training set has more than 100,000 values) | maximum training length 201 for forecasting |
| CoST     | SGD (momentum 0.9, weight decay 1e-4), 1e-3 | same rule as TS2Vec | maximum training length 201 |
| TS-TCC   | Adam, 3e-4 | 100 epochs | self-supervised training followed by linear evaluation |
| MF-CLR   | AdamW, 1e-3 | 100 epochs | input length 128 |
| TimesURL | AdamW, 1e-4 | same rule as TS2Vec | contrastive-loss weight `--lmd 1`; maximum training length 201 for forecasting |

FoN loss uses K-means with Euclidean distance (`--cluster_method kmeans --distance_metric euclidean
--weighting_method original`). Within each backbone, the baseline and the FoN loss variant use identical settings
except for the weighting of the negative candidates.

### Optional arguments of the training entry points

* `--cluster_method {kmeans, hierarchical, gmm}` selects the clustering algorithm (TS2Vec).
* `--weighting_method {original, random, reverse}` replaces the proposed weight matrix with the random or reversed
  matrices of the ablation study.
* `--tau_inst` and `--tau_temp` enable the instance-wise and temporal SoftCLT losses (TS2Vec, TS-TCC, TimesURL; MF-CLR
  supports `--tau_inst` only). They can be combined with FoN loss through `--clustering 1`.
  For CoST, which has no temporal contrastive loss, the SoftCLT temporal loss is added to the trend representations
  by setting the environment variable `COST_SOFT_TT` (e.g. `COST_SOFT_TT=1 bash scripts/cost_forecasting.sh ETTh1 3`).
* `--hcl_beta` enables hard negative sampling (Robinson et al., 2021) on TS2Vec.

---

## 6. Output files

| Backbone | Result files |
|---|---|
| TS2Vec, CoST, TimesURL | CSV files under the folder given by `--save_path` (`outputs/<backbone>/...`) |
| TS-TCC | CSV files under `--results_dir` and training logs under `outputs/tstcc/logs` |
| MF-CLR | CSV files under `--results_save_dir` |

Classification files report the test accuracy (`acc`) and forecasting files report MSE and MAE for every
prediction horizon.

---

## 7. Repository structure

```
.
├── scripts/          # run scripts (see Section 4)
├── datasets/         # put the datasets here (not included)
├── ts2vec/           # TS2Vec + FoN loss
├── CoST/             # CoST + FoN loss
├── TS-TCC/           # TS-TCC + FoN loss
├── MF-CLR/           # MF-CLR + FoN loss
├── TimesURL/         # TimesURL + FoN loss
└── requirements.txt
```

---

## 8. Acknowledgements and licenses

The backbone implementations are based on the official code of
[TS2Vec](https://github.com/yuezhihan/ts2vec),
[CoST](https://github.com/salesforce/CoST),
[TS-TCC](https://github.com/emadeldeen24/TS-TCC),
[MF-CLR](https://github.com/duanjufang/MF-CLR), and
[TimesURL](https://github.com/Alrash/TimesURL),
and the SoftCLT losses follow [SoftCLT](https://github.com/seunghan96/softclt).
Each backbone directory keeps the license of its original repository. Please also cite the original papers when
you use the corresponding backbone.

<!--
## Citation

```bibtex
@article{lee2026fon,
  title   = {Focus on Negative Samples: Clustering-Based Negative Sample Weighting for Contrastive Time-Series Representation Learning},
  author  = {Lee, Seonggye and Park, Jinwoo and Kang, Pilsung},
  journal = {Neurocomputing},
  note    = {Under review},
  year    = {2026}
}
```
-->
