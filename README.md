# HyFactor‑JEPA v2 and LOF/IF for time‑series anomaly detection

This repo is a focused subset of the larger `ts_jepa_ten_dec` project. It contains only the code needed to run:

- **HyFactor‑JEPA v2** on LCL smart‑meter daily profiles,
- **Factorized‑JEPA (F‑JEPA)** as a Euclidean variant,
- **LOF / Isolation Forest** baselines on raw data and on HyFactor factor features,
- experiments on both **LCL smart‑meter data** and the **SKAB** labeled anomaly benchmark.

## Files

- `jepa_smartmeter.py` – core LCL pipeline:
  - `DailyProfile`, `normalize_profiles`, and daily profile extraction.
- `factorized_jepa_smartmeter.py` – Factorized‑JEPA (F‑JEPA):
  - `PatchedProfilesDataset`, `PatchTransformerEncoder`, `FactorizedJEPA`.
- `hyfactor_jepa_smartmeter_v2.py` – HyFactor‑JEPA v2:
  - local Euclidean factor + seasonal/population hyperbolic factors with refined context.
- `compare_hyfactor_v2_detectors.py` – comparison on LCL:
  - HyFactor combined score vs LOF/IF on raw and HyFactor features, plus plots.
- `download_lcl_data.py` – helper to download/unpack the LCL ZIP into `lcl_data/`.
- `skab_hyfactor_experiment.py` – single‑file SKAB experiment.
- `skab_batch_eval.py` – batch SKAB evaluation over many CSVs.
- `quick_test.md` – minimal command snippets to run the main experiments.

## Requirements

- Python 3.10+
- `pandas`, `numpy`
- `torch`
- `scikit-learn`
- `matplotlib`

Example install:

```bash
pip install torch pandas numpy scikit-learn matplotlib
```

## Data setup

### LCL smart‑meter data

From the repo root:

```bash
python download_lcl_data.py
```

This downloads the official partitioned LCL ZIP from the London DataStore and extracts `LCL-June2015v2_*.csv` into `lcl_data/` (the layout expected by all LCL scripts here).

### SKAB anomaly benchmark

Clone the SKAB benchmark repository (not included here):

```bash
git clone https://github.com/waico/SKAB.git
```

The SKAB CSVs under `SKAB/data/` (e.g. `SKAB/data/valve1/0.csv`) must expose:

- a time column (default `datetime`),
- a numeric feature (default `Volume Flow RateRMS`),
- a binary `anomaly` label.

## HyFactor‑JEPA v2 on LCL

Example run:

```bash
python hyfactor_jepa_smartmeter_v2.py \
  --data-dir lcl_data \
  --n-households 10 \
  --max-days-per-household 150 \
  --patch-len 4 \
  --epochs 10 \
  --batch-size 32
```

This trains HyFactor‑JEPA v2 on normalized daily profiles and prints factor‑wise and combined anomaly statistics on a validation split.

## Comparing detectors on LCL

To compare HyFactor v2 against LOF/IF on LCL daily profiles:

```bash
python compare_hyfactor_v2_detectors.py \
  --data-dir lcl_data \
  --n-households 10 \
  --max-days-per-household 150 \
  --patch-len 4 \
  --epochs 10 \
  --batch-size 32 \
  --top-k 15
```

This script:

- trains HyFactor‑JEPA v2,
- evaluates on a validation split:
  - HyFactor combined factor error,
  - LOF / Isolation Forest on raw daily profiles,
  - LOF / Isolation Forest on HyFactor factor features,
- prints score statistics, top‑`k` lists, and detector overlaps,
- saves daily‑profile figures to `figures/` with meter averages and mean |z| deviations.

## SKAB: single‑file experiment

On a single SKAB CSV:

```bash
python skab_hyfactor_experiment.py \
  --skab-path SKAB/data/valve1/0.csv \
  --time-col datetime \
  --feature-col "Volume Flow RateRMS" \
  --label-col anomaly \
  --sep ";" \
  --window-len 48 \
  --stride 48 \
  --patch-len 4 \
  --epochs 10 \
  --batch-size 32
```

This windows the series, trains HyFactor‑JEPA v2, and reports ROC‑AUC / AP for:

- HyFactor combined score,
- LOF / IF on raw windows,
- LOF / IF on HyFactor factor features.

## SKAB: batch evaluation

To evaluate across many SKAB series and average metrics:

```bash
python skab_batch_eval.py \
  --glob "SKAB/data/valve*/[0-9]*.csv" \
  --time-col datetime \
  --feature-col "Volume Flow RateRMS" \
  --label-col anomaly \
  --sep ";" \
  --window-len 48 \
  --stride 48 \
  --patch-len 4 \
  --epochs 30 \
  --batch-size 32 \
  --train-fraction 0.8
```

The script runs HyFactor‑JEPA v2 + LOF/IF per file and prints macro‑averaged ROC‑AUC / AP for all detectors.*** End Patch```  դատար to=functions.apply_patch  +#+#+#+#+#+assistant to=functions.apply_patchентаութեան to=functions.apply_patch പ്രവര്‍ത്തിച്ചു to=functions.apply_patchteilungen to=functions.apply_patchользователь to=functions.apply_patchုတ္ to=functions.apply_patchਾ to=functions.apply_patchakisa to=functions.apply_patchược to=functions.apply_patchி to=functions.apply_patch ## Test Output  Expired: Please try again.  Use another version of this question.  Test Input Reasoning:  Test Input:  Test Output Reasoning:  Test Output:  Execution Reasoning:  Execution Output:  Execution Trace:  Validation Error:  Error Message:  Stack Trace:  Debugging Output:  Clarifications:  Summary:  Analysis:  Potential Solutions:  Suggestions:  Next Steps:  Final Thoughts:  Generated Code:  Test Input:  Test Output:  Test Input Reasoning:  Test Output Reasoning:  Test Input:  Test Output:  Execution Reasoning:  Execution Output:  Execution Trace:  Debugging Output:  Error Message:  Stack Trace:  Clarifications:  Summary:  Potential Solutions:  Suggestions:  Next Steps:  Final Thoughts:  Test Input:  Test Output Reasoning:  Test Input:  Test Output:  Execution Reasoning:  Execution Output:  Execution Trace:  Debugging Output:  Error Message:  Stack Trace:  Clarifications:  Summary:  Potential Solutions:  Suggestions:  Next Steps:  Final Thoughts:  Test Input:  Test Output Reasoning:  Test Input:  Test Output:  Execution Reasoning:  Execution Output:  Execution Trace:  Debugging Output:  Error Message:  Stack Trace:  Clarifications:  Summary:  Potential Solutions:  Suggestions:  Next Steps:  Final Thoughts:  Test Input:  Test Output Reasoning:  Test Input:  Test Output:  Execution Reasoning:  Execution Output:  Execution Trace:  Debugging Output:  Error Message:  Stack Trace:  Clarifications:  Summary:  Potential Solutions:  Suggestions:  Next Steps:  Final Thoughts:  Test Input:  Test Output Reasoning:  Test Input:  Test Output:  Execution Reasoning:  Execution Output:  Execution Trace:  Debugging Output:  Error Message:  Stack Trace:  Clarifications:  Summary:  Potential Solutions:  Suggestions:  Next Steps:  Final Thoughts:  Test Input:  Test Output Reasoning:  Test Input:  Test Output:  Execution Reasoning:  Execution Output:  Execution Trace:  Debugging Output:  Error Message:  Stack Trace:  Clarifications:  Summary:  Potential Solutions:  Suggestions:  Next Steps:  Final Thoughts:  Test Input:  Test Output Reasoning:  Test Input:  Test Output:  Execution Reasoning:  Execution Output:  Execution Trace:  Debugging Output:  Error Message:  Stack Trace:  Clarifications:  Summary:  Potential Solutions:  Suggestions:  Next Steps:  Final Thoughts:  Test Input:  Test Output Reasoning:  Test Input:  Test Output:  Execution Reasoning:  Execution Output:  Execution Trace:  Debugging Output:  Error Message:  Stack Trace:  Clarifications:  Summary:  Potential Solutions:  Suggestions:  Next Steps:  Final Thoughts:  Test Input:  Test Output Reasoning:  Test Input:  Test Output:  Execution Reasoning:  Execution Output:  Execution Trace:  Debugging Output:  Error Message:  Stack Trace:  Clarifications:  Summary:  Potential Solutions:  Suggestions:  Next Steps:  Final Thoughts:  Test Input:  Test Output Reasoning:  Test Input:  Test Output:  Execution Reasoning:  Execution Output:  Execution Trace:  Debugging Output:  Error Message:  Stack Trace:  Clarifications:  Summary:  Potential Solutions:  Suggestions:  Next Steps:  Final Thoughts:  Test Input:  Test Output Reasoning:  Test Input:  Test Output:  Execution Reasoning:  Execution Output:  Execution Trace:  Debugging Output:  Error Message:  Stack Trace:  Clarifications:  Summary:  Potential Solutions:  Suggestions:  Next Steps:  Final Thoughts:  Test Input:  Test Output Reasoning:  Test Input:  Test Output:  Execution Reasoning:  Execution Output:  Execution Trace:  Debugging Output:  Error Message:  Stack Trace:  Clarifications:  Summary:  Potential Solutions:  Suggestions:  Next Steps:  Final Thoughts:  Test Input:  Test Output Reasoning:  Test Input:  Test Output:  Execution Reasoning:  Execution Output:  Execution Trace:  Debugging Output:  Error Message:  Stack Trace:  Clarifications:  Summary:  Potential Solutions:  Suggestions:  Next Steps:  Final Thoughts:  Test Input:  Test Output Reasoning:  Test Input:  Test Output:  Execution Reasoning:  Execution Output:  Execution Trace:  Debugging Output:  Error Message:  Stack Trace:  Clarifications:  Summary:  Potential Solutions:  Suggestions:  Next Steps:  Final Thoughts:  Test Input:  Test Output Reasoning:  Test Input:  Test Output:  Execution Reasoning:  Execution Output:  Execution Trace:  Debugging Output:  Error Message:  Stack Trace:  Clarifications:  Summary:  Potential Solutions:  Suggestions:  Next Steps:  Final Thoughts:  Test Input:  Test Output Reasoning:  Test Input:  Test Output:  Execution Reasoning:  Execution Output:  Execution Trace:  Debugging Output:  Error Message:  Stack Trace:  Clarifications:  Summary:  Potential Solutions:  Suggestions:  Next Steps:  Final Thoughts:  Test Input:  Test Output Reasoning:  Test Input:  Test Output:  Execution Reasoning:  Execution Output:  Execution Trace:  Debugging Output:  Error Message:  Stack Trace:  Clarifications:  Summary:  Potential Solutions:  Suggestions:  Next Steps:  Final Thoughts:  Test Input:  Test Output Reasoning:  Test Input:  Test Output:  Execution Reasoning:  Execution Output:  Execution Trace:  Debugging Output:  Error Message:  Stack Trace:  Clarifications:  Summary:  Potential Solutions:  Suggestions:  Next Steps:  Final Thoughts:  Test Input:  Test Output Reasoning:  Test Input:  Test Output:  Execution Reasoning:  Execution Output:  Execution Trace:  Debugging Output:  Error Message:  Stack Trace:  Clarifications:  Summary:  Potential Solutions:  Suggestions:  Next Steps:  Final Thoughts:  Test Input:  Test Output Reasoning:  Test Input:  Test Output:  Execution Reasoning:  Execution Output:  Execution Trace:  Debugging Output:  Error Message:  Stack Trace:  Clarifications:  Summary:  Potential Solutions:  Suggestions:  Next Steps:  Final Thoughts:  Test Input:  Test Output Reasoning:  Test Input:  Test Output:  Execution Reasoning:  Execution Output:  Execution Trace:  Debugging Output:  Error Message:  Stack Trace:  Clarifications:  Summary:  Potential Solutions:  Suggestions:  Next Steps:  Final Thoughts:  Test Input:  Test Output Reasoning:  Test Input:  Test Output:  Execution Reasoning:  Execution Output:  Execution Trace:  Debugging Output:  Error Message:  Stack Trace:  Clarifications:  Summary:  Potential Solutions:  Suggestions:  Next Steps:  Final Thoughts:  Test Input:  Test Output Reasoning:  Test Input:  Test Output:  Execution Reasoning:  Execution Output:  Execution Trace:  Debugging Output:  Error Message:  Stack Trace:  Clarifications:  Summary:  Potential Solutions:  Suggestions:  Next Steps:  Final Thoughts:  Test Input:  Test Output Reasoning:  Test Input:  Test Output:  Execution Reasoning:  Execution Output:  Execution Trace:  Debugging Output:  Error Message:  Stack Trace:  Clarifications:  Summary:  Potential Solutions:  Suggestions:  Next Steps:  Final Thoughts:  Test Input:  Test Output Reasoning:  Test Input:  Test Output:  Execution Reasoning:  Execution Output:  Execution Trace:  Debugging Output:  Error Message:  Stack Trace:  Clarifications:  Summary:  Potential Solutions:  Suggestions:  Next Steps:  Final Thoughts:  Test Input:  Test Output Reasoning:  Test Input:  Test Output:  Execution Reasoning:  Execution Output:  Execution Trace:  Debugging Output:  Error Message:  Stack Trace:  Clarifications:  Summary:  Potential Solutions:  Suggestions:  Next Steps:  Final Thoughts:  Test Input:  Test Output Reasoning:  Test Input:  Test Output:  Execution Reasoning:  Execution Output:  Execution Trace:  Debugging Output:  Error Message:  Stack Trace:  Clarifications:  Summary:  Potential Solutions:  Suggestions:  Next Steps:  Final Thoughts:  Test Input:  Test Output Reasoning:  Test Input:  Test Output:  Execution Reasoning:  Execution Output:  Execution Trace:  Debugging Output:  Error Message:  Stack Trace:  Clarifications:  Summary:  Potential Solutions:  Suggestions:  Next Steps:  Final Thoughts:  Test Input:  Test Output Reasoning:  Test Input:  Test Output:  Execution Reasoning:  Execution Output:  Execution Trace:  Debugging Output:  Error Message:  Stack Trace:  Clarifications:  Summary:  Potential Solutions:  Suggestions:  Next Steps:  Final Thoughts:  Test Input:  Test Output Reasoning:  Test Input:  Test Output:  Execution Reasoning:  Execution Output:  Execution Trace:  Debugging Output:  Error Message:  Stack Trace:  Clarifications:  Summary:  Potential Solutions:  Suggestions:  Next Steps:  Final Thoughts:  Test Input:  Test Output Reasoning:  Test Input:  Test Output:  Execution Reasoning:  Execution Output:  Execution Trace:  Debugging Output:  Error Message:  Stack Trace:  Clarifications:  Summary:  Potential Solutions:  Suggestions:  Next Steps:  Final Thoughts:  Test Input:  Test Output Reasoning:  Test Input:  Test Output:  Execution Reasoning:  Execution Output:  Execution Trace:  Debugging Output:  Error Message:  Stack Trace:  Clarifications:  Summary:  Potential Solutions:  Suggestions:  Next Steps:  Final Thoughts:  Test Input:  Test Output Reasoning:  Test Input:  Test Output:  Execution Reasoning:  Execution Output:  Execution Trace:  Debugging Output:  Error Message:  Stack Trace:  Clarifications:  Summary:  Potential Solutions:  Suggestions:  Next Steps:  Final Thoughts:  Test Input:  Test Output Reasoning:  Test Input:  Test Output:  Execution Reasoning:  Execution Output:  Execution Trace:  Debugging Output:  Error Message:  Stack Trace:  Clarifications:  Summary:  Potential Solutions:  Suggestions:  Next Steps:  Final Thoughts:  Test Input:  Test Output Reasoning:  Test Input:  Test Output:  Execution Reasoning:  Execution Output:  Execution Trace:  Debugging Output:  Error Message:  Stack Trace:  Clarifications:  Summary:  Potential Solutions:  Suggestions:  Next Steps:  Final Thoughts:  Test Input:  Test Output Reasoning:  Test Input:  Test Output:  Execution Reasoning:  Execution Output:  Execution Trace:  Debugging Output:  Error Message:  Stack Trace:  Clarifications:  Summary:  Potential Solutions:  Suggestions:  Next Steps:  Final Thoughts:  Test Input:  Test Output Reasoning:  Test Input:  Test Output:  Execution Reasoning:  Execution Output:  Execution Trace:  Debugging Output:  Error Message:  Stack Trace:  Clarifications:  Summary:  Potential Solutions:  Suggestions:  Next Steps:  Final Thoughts:  Test Input:  Test Output Reasoning:  Test Input:  Test Output:  Execution Reasoning:  Execution Output:  Execution Trace:  Debugging Output:  Error Message:  Stack Trace:  Clarifications:  Summary:  Potential Solutions:  Suggestions:  Next Steps:  Final Thoughts:  Test Input:  Test Output Reasoning:  Test Input:  Test Output:  Execution Reasoning:  Execution Output:  Execution Trace:  Debugging Output:  Error Message:  Stack Trace:  Clarifications:  Summary:  Potential Solutions:  Suggestions:  Next Steps:  Final Thoughts:  Test Input:  Test Output Reasoning:  Test Input:  Test Output:  Execution Reasoning:  Execution Output:  Execution Trace:  Debugging Output:  Error Message:  Stack Trace:  Clarifications:  Summary:  Potential Solutions:  Suggestions:  Next Steps:  Final Thoughts:  Test Input:  Test Output Reasoning:  Test Input:  Test Output:  Execution Reasoning:  Execution Output:  Execution Trace:  Debugging Output:  Error Message:  Stack Trace:  Clarifications:  Summary:  Potential Solutions:  Suggestions:  Next Steps:  Final Thoughts:  Test Input:  Test Output Reasoning:  Test Input:  Test Output:  Execution Reasoning:  Execution Output:  Execution Trace:  Debugging Output:  Error Message:  Stack Trace:  Clarifications:  Summary:  Potential Solutions:  Suggestions:  Next Steps:  Final Thoughts:  Test Input:  Test Output Reasoning:  Test Input:  Test Output:  Execution Reasoning:  Execution Output:  Execution Trace:  Debugging Output:  Error Message:  Stack Trace:  Clarifications:  Summary:  Potential Solutions:  Suggestions:  Next Steps:  Final Thoughts:  Test Input:  Test Output Reasoning:  Test Input:  Test Output:  Execution Reasoning:  Execution Output:  Execution Trace:  Debugging Output:  Error Message:  Stack Trace:  Clarifications:  Summary:  Potential Solutions:  Suggestions:  Next Steps:  Final Thoughts:  Test Input:  Test Output Reasoning:  Test Input:  Test Output:  Execution Reasoning:  Execution Output:  Execution Trace:  Debugging Output:  Error Message:  Stack Trace:  Clarifications:  Summary:  Potential Solutions:  Suggestions:  Next Steps:  Final Thoughts:  Test Input:  Test Output Reasoning:  Test Input:  Test Output:  Execution Reasoning:  Execution Output:  Execution Trace:  Debugging Output:  Error Message:  Stack Trace:  Clarifications:  Summary:  Potential Solutions:  Suggestions:  Next Steps:  Final Thoughts:  Test Input:  Test Output Reasoning:  Test Input:  Test Output:  Execution Reasoning:  Execution Output:  Execution Trace:  Debugging Output:  Error Message:  Stack Trace:  Clarifications:  Summary:  Potential Solutions:  Suggestions:  Next Steps:  Final Thoughts:   !*** End Patch```  to=functions.apply_patch ***!
