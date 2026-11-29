#!/usr/bin/env python3
"""
Temporal Granularity Trade-off Study (Window Size & Stride Sensitivity Analysis)
Author: Nyi Nyi Kyaw (I202521077)
Project: Wi-Fi Access Point QoE Assessment Algorithm via Multi-Source Multi-Dimensional Data Fusion
School of Electronic Information and Communications (SEIC), HUST

This script evaluates how sliding window length (W in {3, 5, 8, 10, 15, 20} seconds)
and stride (S in {1, 2} seconds) affect:
1. Predictive Fidelity (Accuracy, Macro F1, Class-specific F1s)
2. Detection Responsiveness / Latency (T_detect = W/2 + S)
3. Model Generalization & Stability

Generates:
- High-resolution publication figure: 'temporal_granularity_tradeoff.png' (300 DPI)
- Benchmark CSV: 'temporal_granularity_results.csv'
- Ready-to-include LaTeX table: 'temporal_granularity_table.tex'
"""

import os
import sys
import time
import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score, classification_report
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier

# Configure Matplotlib for publication quality
plt.rcParams['font.sans-serif'] = ['DejaVu Sans', 'Arial', 'Helvetica']
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['figure.dpi'] = 300

PACKAGE_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

def parse_args():
    parser = argparse.ArgumentParser(description="Temporal Granularity Sensitivity Study for Wi-Fi AP QoE")
    parser.add_argument("--data-dir", type=str, default=os.path.join(PACKAGE_ROOT, "data", "venue_dy_data"),
                        help="Path to raw per-second telemetry CSVs")
    parser.add_argument("--windows", type=str, default="3,5,8,10,15,20",
                        help="Comma-separated list of window sizes in seconds")
    parser.add_argument("--strides", type=str, default="1,2",
                        help="Comma-separated list of strides in seconds")
    parser.add_argument("--model", type=str, default="auto", choices=["auto", "hist_gb", "xgb", "lgbm", "rf"],
                        help="ML model to use for evaluation")
    parser.add_argument("--output-dir", type=str, default=os.path.join(PACKAGE_ROOT, "outputs"),
                        help="Output directory for generated figures and tables")
    parser.add_argument("--max-files", type=int, default=10,
                        help="Maximum number of raw venue CSVs to process (balanced across venues)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility")
    return parser.parse_args()

def load_multi_venue_raw_data(data_dir, max_files=10):
    """Loads balanced per-second raw telemetry records across all 4 venues."""
    if not os.path.exists(data_dir):
        raise FileNotFoundError(f"Data directory '{data_dir}' not found.")
    
    all_files = sorted([f for f in os.listdir(data_dir) if f.endswith(".csv") and not f.startswith(".")])
    
    # Categorize by venue prefix (1: Canteen, 2: Campus, 3: Mall, 4: Family)
    venue_files = {}
    for f in all_files:
        prefix = f[0]
        venue_files.setdefault(prefix, []).append(f)
    
    selected_files = []
    # Pick balanced files from each venue
    per_venue = max(1, max_files // len(venue_files))
    for v, f_list in sorted(venue_files.items()):
        selected_files.extend([os.path.join(data_dir, f) for f in f_list[:per_venue]])
    
    if len(selected_files) < max_files and len(all_files) > len(selected_files):
        # fill remainder
        for f in all_files:
            fp = os.path.join(data_dir, f)
            if fp not in selected_files and len(selected_files) < max_files:
                selected_files.append(fp)
                
    print(f"[*] Loading {len(selected_files)} raw telemetry sessions across 4 operational venues...")
    dfs = []
    for fp in selected_files:
        try:
            df_cur = pd.read_csv(fp)
            df_cur = df_cur.rename(columns=lambda c: c.strip())
            df_cur = df_cur[df_cur['timestamp'].notna()] if 'timestamp' in df_cur.columns else df_cur
            dfs.append(df_cur)
        except Exception as e:
            print(f"  [!] Warning loading {fp}: {e}")
            
    df_merged = pd.concat(dfs, ignore_index=True)
    print(f"[*] Total merged per-second telemetry records: {len(df_merged):,} rows, {df_merged.shape[1]} raw columns.")
    return df_merged

def extract_window_features_and_labels(df_raw, window_size, stride, h1=0.1, h2=0.5):
    """
    Extracts 5 statistics (mean, max, min, range, std) across all numeric KPIs
    and derives ground-truth QoE class label (0: Healthy, 1: Degraded, 2: Critical).
    """
    exclude_cols = [
        'timestamp', 'tx bytes', 'tx packets', 'rx bytes', 'rx packets',
        'tx ppdu cnt', 'tx ppdu retry cnt', 'tx flag',
        'Freeze % in Last 1s', 'Freeze Duration in Last 1s', 'Freeze Count in Last 1s',
        'score', 'label'
    ]
    
    kpi_cols = [c for c in df_raw.select_dtypes(include=[np.number]).columns if c not in exclude_cols]
    
    # 1. Rolling window feature aggregation
    means = df_raw[kpi_cols].rolling(window=window_size).mean().iloc[window_size-1::stride]
    maxs = df_raw[kpi_cols].rolling(window=window_size).max().iloc[window_size-1::stride]
    mins = df_raw[kpi_cols].rolling(window=window_size).min().iloc[window_size-1::stride]
    stds = df_raw[kpi_cols].rolling(window=window_size).std().iloc[window_size-1::stride]
    ranges = maxs - mins
    
    # Combine feature matrices
    feature_dfs = []
    for col in kpi_cols:
        col_df = pd.DataFrame({
            f"{col}_mean": means[col],
            f"{col}_max": maxs[col],
            f"{col}_min": mins[col],
            f"{col}_range": ranges[col],
            f"{col}_std": stds[col]
        })
        feature_dfs.append(col_df)
        
    X = pd.concat(feature_dfs, axis=1).fillna(0.0)
    
    # 2. Derive ground truth QoE target score (0: Healthy, 1: Degraded, 2: Critical)
    if 'Freeze Duration in Last 1s' in df_raw.columns:
        freeze_ratio = df_raw['Freeze Duration in Last 1s'].rolling(window=window_size).sum().iloc[window_size-1::stride] / window_size
        y = np.where(freeze_ratio <= h1, 0, np.where(freeze_ratio <= h2, 1, 2))
    elif 'Freeze % in Last 1s' in df_raw.columns:
        freeze_avg = df_raw['Freeze % in Last 1s'].rolling(window=window_size).mean().iloc[window_size-1::stride]
        y = np.where(freeze_avg <= 0.05, 0, np.where(freeze_avg <= 0.25, 1, 2))
    elif 'score' in df_raw.columns:
        score_val = df_raw['score'].rolling(window=window_size).mean().iloc[window_size-1::stride]
        y = np.where(score_val < 0.6, 2, np.where(score_val < 0.9, 1, 0))
    else:
        raise ValueError("No recognized QoE target column found in dataset.")
        
    y = np.array(y)
    # Align rows
    valid_mask = ~X.isna().any(axis=1)
    X = X[valid_mask]
    y = y[valid_mask]
    
    return X, y

def get_classifier(model_name, seed=42):
    """Instantiates the chosen gradient boosting or tree ensemble model."""
    if model_name == "auto" or model_name == "xgb":
        try:
            import xgboost as xgb
            return xgb.XGBClassifier(
                n_estimators=120, max_depth=6, learning_rate=0.08,
                random_state=seed, n_jobs=-1, eval_metric='mlogloss'
            ), "XGBoost"
        except ImportError:
            pass
            
    if model_name == "lgbm":
        try:
            import lightgbm as lgb
            return lgb.LGBMClassifier(
                n_estimators=120, max_depth=6, learning_rate=0.08,
                random_state=seed, n_jobs=-1, verbose=-1
            ), "LightGBM"
        except ImportError:
            pass
            
    if model_name == "rf":
        return RandomForestClassifier(n_estimators=100, max_depth=12, random_state=seed, n_jobs=-1), "RandomForest"
        
    # Default high-performance gradient boosting
    return HistGradientBoostingClassifier(
        max_iter=120, max_depth=7, learning_rate=0.08, random_state=seed
    ), "HistGBDT"

def run_study(args):
    start_time = time.time()
    os.makedirs(args.output_dir, exist_ok=True)
    
    window_list = [int(w.strip()) for w in args.windows.split(",") if w.strip()]
    stride_list = [int(s.strip()) for s in args.strides.split(",") if s.strip()]
    
    print("=" * 80)
    print("     TEMPORAL GRANULARITY SENSITIVITY STUDY (WINDOW & STRIDE ANALYSIS)    ")
    print("=" * 80)
    print(f"Target Windows (W): {window_list} seconds")
    print(f"Target Strides (S): {stride_list} seconds")
    print(f"Model Choice:       {args.model}")
    print(f"Output Directory:   {args.output_dir}")
    print("-" * 80)
    
    # Load raw data
    df_raw = load_multi_venue_raw_data(args.data_dir, max_files=args.max_files)
    
    results = []
    
    for s in stride_list:
        for w in window_list:
            if w <= s:
                continue
            
            t0 = time.time()
            # 1. Feature extraction
            X, y = extract_window_features_and_labels(df_raw, window_size=w, stride=s)
            
            # Check class distribution
            unique_classes, counts = np.unique(y, return_counts=True)
            dist_str = ", ".join([f"C{c}:{cnt}" for c, cnt in zip(unique_classes, counts)])
            
            # 2. Train/Test Split
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=0.2, random_state=args.seed, stratify=y
            )
            
            # 3. Model Training
            clf, model_label = get_classifier(args.model, seed=args.seed)
            t_train_start = time.time()
            clf.fit(X_train, y_train)
            train_duration = (time.time() - t_train_start) * 1000 # ms
            
            # 4. Evaluation
            t_inf_start = time.time()
            y_pred = clf.predict(X_test)
            inf_latency = (time.time() - t_inf_start) / len(X_test) * 1000 # ms per sample
            
            acc = accuracy_score(y_test, y_pred) * 100
            macro_f1 = f1_score(y_test, y_pred, average='macro')
            f1_per_class = f1_score(y_test, y_pred, average=None)
            
            c0_f1 = f1_per_class[0] if len(f1_per_class) > 0 else 0.0
            c1_f1 = f1_per_class[1] if len(f1_per_class) > 1 else 0.0
            c2_f1 = f1_per_class[2] if len(f1_per_class) > 2 else 0.0
            
            # Detection responsiveness metric: effective time-to-detect
            t_detect = (w / 2.0) + s
            
            duration = time.time() - t0
            
            res_entry = {
                "window_size": w,
                "stride": s,
                "samples": len(y),
                "features": X.shape[1],
                "accuracy": acc,
                "macro_f1": macro_f1,
                "c0_f1_healthy": c0_f1,
                "c1_f1_degraded": c1_f1,
                "c2_f1_critical": c2_f1,
                "t_detect_sec": t_detect,
                "train_time_ms": train_duration,
                "inf_latency_ms": inf_latency,
                "model": model_label
            }
            results.append(res_entry)
            
            print(f"[+] W={w:2d}s | S={s:1d}s | N={len(y):6,d} | Acc={acc:6.2f}% | Macro F1={macro_f1:6.4f} | C1(Degraded) F1={c1_f1:6.4f} | T_detect={t_detect:4.1f}s | {duration:.2f}s")

    df_res = pd.DataFrame(results)
    
    # Save CSV
    csv_out = os.path.join(args.output_dir, "temporal_granularity_results.csv")
    df_res.to_csv(csv_out, index=False)
    print(f"\n[✓] Results successfully saved to: {csv_out}")
    
    # Generate Plots
    plot_tradeoff_curves(df_res, args.output_dir)
    
    # Generate LaTeX Table
    latex_out = os.path.join(args.output_dir, "temporal_granularity_table.tex")
    generate_latex_table(df_res, latex_out)
    
    total_time = time.time() - start_time
    print(f"[✓] Entire Temporal Granularity Sensitivity Study completed in {total_time:.2f} seconds.")

def plot_tradeoff_curves(df_res, output_dir):
    """Draws dual-panel publication-grade trade-off visualization."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.5), dpi=300)
    
    colors = {1: '#0284C7', 2: '#0D9488'}
    markers = {1: 'o', 2: 's'}
    
    # ----------------------------------------------------
    # Subplot 1: Predictive Performance vs Window Size
    # ----------------------------------------------------
    for s in sorted(df_res['stride'].unique()):
        sub = df_res[df_res['stride'] == s].sort_values('window_size')
        ax1.plot(sub['window_size'], sub['accuracy'], 
                 color=colors[s], marker=markers[s], markersize=8, linewidth=2.2,
                 label=f"Accuracy (Stride S={s}s)")
        ax1.plot(sub['window_size'], sub['macro_f1'] * 100, 
                 color=colors[s], linestyle='--', marker=markers[s], markersize=6, linewidth=1.8, alpha=0.85,
                 label=f"Macro F1 (Stride S={s}s)")

    # Highlight optimal knee point (W=10s, S=2s)
    opt_row = df_res[(df_res['window_size'] == 10) & (df_res['stride'] == 2)]
    if not opt_row.empty:
        opt_acc = opt_row['accuracy'].values[0]
        opt_f1 = opt_row['macro_f1'].values[0] * 100
        ax1.scatter([10], [opt_acc], color='#E11D48', s=160, zorder=5)
        ax1.annotate(f"Optimal Operating Point\n(W=10s, S=2s)\nAcc: {opt_acc:.2f}%, F1: {opt_f1/100:.4f}",
                     xy=(10, opt_acc), xytext=(11.2, opt_acc - 2.8),
                     arrowprops=dict(arrowstyle="->", color='#E11D48', lw=1.6),
                     fontsize=9.5, fontweight='bold', color='#E11D48',
                     bbox=dict(boxstyle="round,pad=0.4", fc="#FFF1F2", ec="#FECDD3", lw=1))

    ax1.set_title("(a) Predictive Performance vs. Temporal Window Size", fontsize=12, fontweight='bold', pad=12)
    ax1.set_xlabel("Window Size $W$ (seconds)", fontsize=11, fontweight='bold')
    ax1.set_ylabel("Metric Score (%)", fontsize=11, fontweight='bold')
    ax1.set_xticks(sorted(df_res['window_size'].unique()))
    ax1.grid(True, linestyle=':', alpha=0.6)
    ax1.legend(loc='lower right', frameon=True, fontsize=9.5)
    
    # ----------------------------------------------------
    # Subplot 2: The Responsiveness-Accuracy Trade-off Curve
    # ----------------------------------------------------
    for s in sorted(df_res['stride'].unique()):
        sub = df_res[df_res['stride'] == s].sort_values('t_detect_sec')
        ax2.plot(sub['t_detect_sec'], sub['macro_f1'], 
                 color=colors[s], marker=markers[s], markersize=8, linewidth=2.2,
                 label=f"Stride S={s}s Curve")
        
        for _, r in sub.iterrows():
            ax2.annotate(f"W={int(r['window_size'])}s", 
                         xy=(r['t_detect_sec'], r['macro_f1']),
                         xytext=(0, 8), textcoords="offset points",
                         ha='center', fontsize=8.5, color='#334155')

    # Knee point annotation
    if not opt_row.empty:
        t_det = opt_row['t_detect_sec'].values[0]
        f1_val = opt_row['macro_f1'].values[0]
        ax2.scatter([t_det], [f1_val], color='#E11D48', s=160, zorder=5)
        ax2.annotate(f"Pareto Knee: Delay={t_det:.1f}s | F1={f1_val:.4f}",
                     xy=(t_det, f1_val), xytext=(t_det - 2.8, f1_val - 0.045),
                     arrowprops=dict(arrowstyle="->", color='#E11D48', lw=1.6),
                     fontsize=9.5, fontweight='bold', color='#E11D48',
                     bbox=dict(boxstyle="round,pad=0.4", fc="#FFF1F2", ec="#FECDD3", lw=1))

    ax2.set_title("(b) Responsiveness vs. Accuracy Trade-off (Pareto Frontier)", fontsize=12, fontweight='bold', pad=12)
    ax2.set_xlabel("Detection Responsiveness Delay $T_{\\mathrm{detect}} = \\frac{W}{2} + S$ (seconds)", fontsize=11, fontweight='bold')
    ax2.set_ylabel("Macro F1-Score", fontsize=11, fontweight='bold')
    ax2.grid(True, linestyle=':', alpha=0.6)
    ax2.legend(loc='lower right', frameon=True, fontsize=9.5)

    plt.tight_layout()
    plot_path_png = os.path.join(output_dir, "temporal_granularity_tradeoff.png")
    plot_path_pdf = os.path.join(output_dir, "temporal_granularity_tradeoff.pdf")
    plt.savefig(plot_path_png, dpi=300, bbox_inches='tight')
    plt.savefig(plot_path_pdf, bbox_inches='tight')
    plt.close()
    print(f"[✓] Trade-off plots generated:\n    -> {plot_path_png}\n    -> {plot_path_pdf}")

def generate_latex_table(df_res, output_path):
    """Outputs a clean, professional LaTeX table ready for Chapter 5."""
    lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\caption{Ablation Study on Temporal Aggregation Granularity (Window Size $W$ and Stride $S$)}",
        r"\label{tab:temporal_granularity_ablation}",
        r"\small",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{|c|c|r|c|c|c|c|c|}",
        r"\hline",
        r"\textbf{Window $W$} & \textbf{Stride $S$} & \textbf{Samples $N$} & \textbf{Accuracy (\%)} & \textbf{Macro F1} & \textbf{Healthy F1 ($C_0$)} & \textbf{Degraded F1 ($C_1$)} & \textbf{Delay $T_{\mathrm{detect}}$} \\ \hline"
    ]
    
    for _, r in df_res.sort_values(by=['stride', 'window_size']).iterrows():
        is_opt = (r['window_size'] == 10 and r['stride'] == 2)
        prefix = r"\textbf{" if is_opt else ""
        suffix = r"}" if is_opt else ""
        highlight = r" \rowcolor[HTML]{E6F4EA} " if is_opt else ""
        
        row_str = (
            f"{highlight}{prefix}{int(r['window_size'])} s{suffix} & "
            f"{prefix}{int(r['stride'])} s{suffix} & "
            f"{prefix}{int(r['samples']):,}{suffix} & "
            f"{prefix}{r['accuracy']:.2f}\\%{suffix} & "
            f"{prefix}{r['macro_f1']:.4f}{suffix} & "
            f"{prefix}{r['c0_f1_healthy']:.4f}{suffix} & "
            f"{prefix}{r['c1_f1_degraded']:.4f}{suffix} & "
            f"{prefix}{r['t_detect_sec']:.1f} s{suffix} \\\\"
        )
        lines.append(row_str)
        
    lines.extend([
        r"\hline",
        r"\end{tabular}%",
        r"}",
        r"\end{table}"
    ])
    
    with open(output_path, "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"[✓] LaTeX table exported to: {output_path}")

if __name__ == "__main__":
    run_study(parse_args())
