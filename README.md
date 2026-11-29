# Reproducibility Package: Multi-Source Multi-Dimensional Data Fusion and Gradient-Based Telemetry Attribution for Wi-Fi Access Point QoE Assessment

This directory contains the datasets, derived result tables, and runnable Python scripts required to reproduce the experiments in the IEEE Access manuscript:

> **Title:** Multi-Source Multi-Dimensional Data Fusion and Gradient-Based Telemetry Attribution for Wi-Fi Access Point QoE Assessment  
> **Authors:** Nyi Nyi Kyaw and Yayu Gao  
> **Affiliation:** School of Electronic Information and Communication, Huazhong University of Science and Technology (HUST)

---

## Directory Structure

```text
ieee_access_reproducibility_package/
├── README.md
├── requirements.txt
├── data/
│   ├── connect_data.csv.gz          # Operational multi-class corpus (160,059 records, 217 columns, gzipped)
│   ├── venue_dy_data/               # Multi-venue 1 s telemetry CSVs (1dy, 2dy, 3dy, 4dy)
│   ├── train_dataset/               # 215-feature operational datasets (final_sc.csv.gz, final_wz.csv.gz)
│   └── results_csv/                 # Paper benchmark CSV outputs & Pareto curves
├── outputs/                         # Generated figures and CSVs from running src/ scripts
└── src/
    ├── cross_venue_domain_adaptation.py   # Two-stage cross-venue transfer & calibration study
    ├── boostin_reporting_trigger_study.py # BoostIn data attribution & uplink trigger evaluation
    ├── temporal_granularity_study.py      # Sliding-window (W) and stride (S) ablation
    ├── shap_explainability_analysis.py    # SHAP feature attribution analysis
    ├── edge_hardware_profiling.py         # Edge latency, RAM, and 1,000-AP concurrency benchmark
    └── boostin_engine/                    # BoostInForGBDT core attribution implementation
```

---

## Environment Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

---

## Running the Experiments

From the `ieee_access_reproducibility_package/` root directory:

```bash
python3 src/boostin_reporting_trigger_study.py
python3 src/edge_hardware_profiling.py
python3 src/shap_explainability_analysis.py
python3 src/temporal_granularity_study.py
python3 src/cross_venue_domain_adaptation.py
```

All generated figures (`.png`, `.pdf`) and summary tables (`.csv`, `.tex`) are saved to `outputs/`.
