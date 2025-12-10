## Quick test commands

From the repo root:

### 1. Download LCL smart‑meter data

```bash
python download_lcl_data.py
```

### 2. Train HyFactor‑JEPA v2 on LCL

```bash
python hyfactor_jepa_smartmeter_v2.py \
  --data-dir lcl_data \
  --n-households 10 \
  --max-days-per-household 150 \
  --patch-len 4 \
  --epochs 10 \
  --batch-size 32
```

### 3. Compare HyFactor vs LOF/IF on LCL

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

This prints detector stats and writes plots to `figures/`.

### 4. Clone SKAB benchmark

```bash
git clone https://github.com/waico/SKAB.git
```

### 5. Single‑file SKAB experiment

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

### 6. Batch SKAB evaluation (macro‑averaged metrics)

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

