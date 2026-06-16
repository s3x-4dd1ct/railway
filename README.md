# Early-Warning Three-State Diagnosis for Railway Point Machines
## Using LSTM Networks with Engineering-Informed Rule-Based Labels

This project implements a two-component health-monitoring system for railway switch-machine (point machine) diagnostics on yard A16, covering machines P1602/P1603/P1604 (Normal/Reverse directions).

---

## What It Does

### Component 1 — Single-Operation Diagnosis (Three-State Classifier)
Classifies each completed switch operation into one of three health states:
- **Normal (0)**: total score ≥ 80/100
- **Abnormal (1)**: score 60–79
- **Fault (2)**: score < 60

Scores are computed from four engineering features derived from the raw time-series (see labeling section). Three deep-learning models are benchmarked:

| Model  | Test Acc | Macro-F1 | 95% CI         | Params  | Latency    |
|--------|----------|----------|----------------|---------|------------|
| LSTM   | 96.96%   | 0.922    | [95.4%, 98.2%] | 205,187 | 3.31 ms/op |
| BiLSTM | 96.96%   | —        | [95.5%, 98.2%] | 139,651 | 4.73 ms/op |
| CNN1D  | 96.60%   | —        | [95.2%, 98.0%] | 77,379  | 3.06 ms/op |

### Component 2 — Early-Warning Predictive Model (NEW)
Uses the **per-machine time-ordered sequence of operations** to forecast whether any degradation (Abnormal or Fault) will occur within the next H=5 operations, given the last W=10 operations as context.

| Metric                       | Value  |
|------------------------------|--------|
| PR-AUC (EW-LSTM)             | 0.829  |
| PR-AUC (naive last-score)    | 0.779  |
| Score forecast MAE           | 7.08   |
| Mean lead-time before fault  | 2.8 days |

> **Honest caveat**: Only ~12–38 fault events per machine channel. Early-warning results are indicative but statistically limited.

---

## Repository Layout

```
railway/
├── RAILWAY.zip          # Raw project archive (data + original notebooks)
├── README.md            # This file
├── WORKLOG.md           # Step-by-step build log with observed outputs
└── RESULTS.md           # Full metrics tables
```

All code is in the connected Google Colab notebook — see below.

---

## How to Run

### Prerequisites
- Google account with access to Google Colab
- `RAILWAY.zip` uploaded to `/content/RAILWAY.zip` in Colab (or copy from Google Drive)

### Steps
1. Open the Colab notebook: [https://colab.research.google.com/drive/12OR8605gC2Tg40LOjrIA7NGZtE6zUsK2?usp=sharing](https://colab.research.google.com/drive/12OR8605gC2Tg40LOjrIA7NGZtE6zUsK2?usp=sharing)
2. Ensure GPU runtime is enabled: **Runtime → Change runtime type → T4 GPU**
3. Run cells top to bottom (**Runtime → Run all**)
   - Setup: ~2 min (unzip + captum install)
   - Labeling verification: ~1 min
   - Dataset + scaler: ~3 min
   - Training all 3 classifiers: ~35 min total (LSTM 12m, BiLSTM 15m, CNN1D 8m)
   - XAI (Integrated Gradients): ~2 min
   - Early-warning training + evaluation: ~3 min

Total runtime on T4: ~55 minutes.

### Output
Results are saved to `/content/results/`:
```
results/
├── scaler.pkl                      # StandardScaler for inference
├── runs/
│   ├── best_lstm.pth               # Best LSTM checkpoint
│   ├── best_bilstm.pth
│   ├── best_cnn1d.pth
│   ├── best_early_warning.pth      # Early-warning LSTM
│   ├── classifier_results.json     # Accuracy + CIs + timing per model
│   └── early_warning_results.json  # PR-AUC, MAE, lead-times
└── figures/
    ├── cm_lstm.png                 # Confusion matrices
    ├── cm_bilstm.png
    ├── cm_cnn1d.png
    ├── xai_boundary_ig.png         # Integrated Gradients attributions
    └── early_warning_eval.png      # PR curve + score forecast scatter
```

---

## Engineering-Informed Labeling

Labels are derived from four physics-based features per operation:

| Feature | Description | Divisor |
|---------|-------------|---------|
| `input1_peak_mean` | Mean of top-5 working-current peaks | 2.4 |
| `input2_avg_current` | Mean current in "working" phase | 2.4 |
| `input3_rotation_time` | Duration in working zone (s) | 2.75 |
| `input4_power` | Mean power (current × WRVT) | 288.0 |

Each feature maps to a 0–25 score via trapezoidal function `calculate_score(value, divisor, bias=0.3)`. Total 0–100.

"Working" rows = where `area = NWKR + RWKR + SNWKR + SRWKR == 0`; current column selected by `NLR` flag.

---

## Data

- **Source**: Yard A16 raw CSVs in `RAILWAY.zip → Dataset/未處理/A16.zip`
- **Processed**: 6-score zip with per-machine operation CSVs + label meta-table
- **Protocol-A split** (shipped): Train 2784 / Val 371 / Test 559 (after filtering empty CSVs)
- **Class balance**: ~70% Normal / ~27% Abnormal / ~3% Fault
