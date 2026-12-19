# EEG-GTLM: Depression Detection from Resting-State EEG

Classifying major depressive disorder (MDD) vs. healthy controls (HC) from resting-state EEG. The project fine-tunes a small language model (Qwen2.5-1.5B-Instruct with LoRA) on EEG features written out as text. Attention inside the model is biased by scalp-electrode relationships (a graph-text language model, "GTLM"). It is compared against classical, CNN and GNN baselines.

## Datasets

See [data.txt](data.txt) for the download links.

| Dataset | Description | Subjects used |
|---|---|---|
| [MODMA](https://www.kaggle.com/datasets/manavrajpurohit/modma-dataset?select=EEG_128channels_resting_lanzhou_2015) | 128-channel resting EEG (Lanzhou, 2015) | 44 |
| [Mumtaz](https://figshare.com/articles/dataset/EEG_Data_New/4244171) | 19-channel 10-20 resting EEG, eyes closed | 54 |

Raw data is not included in the repo.

## Pipeline

```
raw data ─► *_to_npy ─► build_graph_dataset_new ─► make_splits ─► models ─► pooled_eval / compare_models
```

1. **Convert raw recordings to `.npy`**
   - [mat_to_npy.py](mat_to_npy.py): MODMA `.mat` files.
   - [mumtaz_to_npy.py](mumtaz_to_npy.py): Mumtaz EDF files, reduced to 19 channels at 250 Hz.
2. **Build the windowed graph dataset** with [build_graph_dataset_new.py](build_graph_dataset_new.py). It uses 10 s windows, notch filtering and artifact rejection. It computes band power for delta/theta/alpha/beta/gamma, plus visibility-graph (VG) node features and pairwise similarity. It writes `arrays.npz` to the graph directory.
3. **Make subject-level cross-validation splits** with [make_splits.py](make_splits.py). The splits are repeated and stratified, and they are always grouped by subject so windows never leak across train and test.
4. **Optional feature extractors**
   - [electrode_features.py](electrode_features.py): per-electrode absolute and relative band power.
   - [feature_families.py](feature_families.py): fine spectral features, asymmetry, ratios and coherence/iCoh coupling.
5. **Train and evaluate models** (see below).
6. **Pool and compare**
   - [pooled_eval.py](pooled_eval.py): pooled subject-level AUROC with bootstrap CI, permutation p-value and Bonferroni correction.
   - [compare_models.py](compare_models.py): paired bootstrap comparison of two models.

Window probabilities are averaged per subject, and metrics are computed at the subject level ([common.py](common.py)).

## Models

| Script | What it runs |
|---|---|
| [gtlm_eeg.py](gtlm_eeg.py) | Main GTLM. Qwen + LoRA, with node-level (`--unit node`) or electrode-level tokens and VG or power features. |
| [gtlm_eeg2.py](gtlm_eeg2.py) | Earlier electrode-level GTLM variant. |
| [baselines_classical.py](baselines_classical.py) | Logistic regression and XGBoost. |
| [baselines_cnn.py](baselines_cnn.py) | EEGNet, ShallowConvNet, DeepConvNet. |
| [baselines_gnn.py](baselines_gnn.py) | Dense GCN and GAT. |
| [diagnostic.py](diagnostic.py) | Diagnostic and leakage checks on the baselines. |
| [band_ablation.py](band_ablation.py) | Frequency-band ablation. |

### Attention bias options (`--bias`)

`none`, `adjacency` (scalp distance), `coh`, `icoh`, `vg_js` (visibility-graph similarity), and shuffled controls (`shuffled`, `coh_shuffled`, `icoh_shuffled`, `vg_js_shuffled`). The shuffled controls test whether the bias structure actually matters. Use `--text_coupling` to put coupling into the text prompt instead. `--gamma` sets the bias strength and `--sigma` sets the scalp kernel width.

## Quick start

```bash
# 1. Convert raw data
python mumtaz_to_npy.py --out_dir data/npy_mumtaz --edf_dir <path/to/edfs>

# 2. Build graph dataset
python build_graph_dataset_new.py --npy_dir data/npy_mumtaz --labels <labels file> \
    --out_dir data/graphs_mumtaz_3to12

# 3. Splits
python make_splits.py --graph_dir data/graphs_mumtaz_3to12 --out splits_mumtaz_3to12.json \
    --folds 15 --repeats 3

# 4. Baselines
python baselines_classical.py --graph_dir data/graphs_mumtaz_3to12 \
    --splits splits_mumtaz_3to12.json --out_dir results_mumtaz_3to12

# 5. GTLM (all four visibility-graph configurations)
bash run_gtlm_vg.sh

# 6. Pooled stats
python pooled_eval.py --results_dir results_gtlm_vg
python compare_models.py --dirs results_gtlm_vg --a "GTLM [nodes-vg+vg_js]" --b "GTLM [nodes-vg+none]"
```

Check each script's `--help` for the full options. [run_gtlm_vg.sh](run_gtlm_vg.sh) has hard-coded cluster paths (`/work/npg5522/...`), so edit them before you run it elsewhere.

### Requirements

Python with `numpy`, `pandas`, `scipy`, `scikit-learn`, `xgboost`, `torch`, `transformers`, `peft`, `mne`, `python-igraph`, `h5py`. A GPU is needed for GTLM training. `--debug_tiny` runs a tiny random model on CPU for testing.

## Results

Each `results_*` folder holds per-fold results, subject-level predictions, a summary CSV, logs and a `pooled_eval.csv`. Pooled subject-level AUROC (top rows):

| Folder | Model | AUROC |
|---|---|---|
| `results_mumtaz_3to12` | EEGNet | 0.942 |
| `results_mumtaz_3to12` | LogReg (fine spectral) | 0.919 |
| `results_gtlm15` | GTLM [icoh] | 0.807 |
| `results_gtlm15` | GTLM [none] | 0.792 |
| `results_gtlm_vg` | GTLM [nodes-vg+none] | 0.730 |
| `results_gtlm_vg` | GTLM [nodes-vg+vg_js] | 0.726 |
| `results_modma` | LogReg [asym+ratios] | 0.635 |
| `results_modma` | DeepConvNet | 0.630 |

Within the GTLM runs, the structured attention bias gives no clear gain over the shuffled control. In `results_gtlm15`, icoh scores 0.807 and icoh_shuffled scores 0.802. In `results_gtlm_vg`, vg_js scores 0.726 and vg_js_shuffled scores 0.765. On Mumtaz, the CNN and classical baselines beat the GTLM runs. MODMA is much harder for every model.

## Layout

```
*.py                    pipeline, models, evaluation
run_gtlm_vg.sh          GTLM visibility-graph experiment driver
data.txt                dataset links
results_gtlm15/         GTLM, 15-fold, coherence/iCoh biases (Mumtaz)
results_gtlm_vg/        GTLM, visibility-graph node features and bias (Mumtaz)
results_mumtaz_3to12/   baselines on Mumtaz
results_modma/          baselines on MODMA
```
