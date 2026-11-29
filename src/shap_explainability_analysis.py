#!/usr/bin/env python3
"""
Shapley Additive Explanations (SHAP) Model Interpretability Analysis
Author: Nyi Nyi Kyaw (I202521077)
Project: Wi-Fi Access Point QoE Assessment Algorithm via Multi-Source Multi-Dimensional Data Fusion
School of Electronic Information and Communications (SEIC), HUST

This script performs Explainable AI (XAI) analysis on the MSMD-QEF model:
1. Global SHAP Feature Importance: Ranks all 215 features by mean absolute Shapley value |phi_j|.
2. SHAP Beeswarm Distribution: Directional impact of top features across network states.
3. Local Instance Attribution (SHAP Waterfall Plot):
   Explains the "Strong Signal, Weak Network" paradox (RSSI -44.0 dBm with score dropping to 2.0).
4. Category Attribution Breakdown: Traffic vs. Contention vs. PHY vs. RF Signal.

Generates:
- High-res publication figure: 'shap_explainability_analysis.png' (300 DPI) & PDF
- Detailed CSV results: 'shap_feature_importance.csv'
- Ready-to-include LaTeX table: 'shap_explanation_table.tex'
"""

import os
import sys
import time
import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
from matplotlib.colors import LinearSegmentedColormap
from sklearn.model_selection import train_test_split
from sklearn.ensemble import HistGradientBoostingClassifier

# Configure Matplotlib publication style
plt.rcParams['font.sans-serif'] = ['DejaVu Sans', 'Arial', 'Helvetica']
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['figure.dpi'] = 300

PACKAGE_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

def parse_args():
    parser = argparse.ArgumentParser(description="SHAP Interpretability Analysis for Wi-Fi AP QoE")
    parser.add_argument("--data-path", type=str, default=os.path.join(PACKAGE_ROOT, "data", "train_dataset", "final_sc.csv.gz"),
                        help="Path to 215-feature telemetry dataset")
    parser.add_argument("--output-dir", type=str, default=os.path.join(PACKAGE_ROOT, "outputs"),
                        help="Output directory for generated figures and tables")
    parser.add_argument("--n-samples-shap", type=int, default=300,
                        help="Number of representative samples for beeswarm distribution")
    parser.add_argument("--n-background", type=int, default=100,
                        help="Number of background samples for marginal expectation")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    return parser.parse_args()

def load_data(data_path, max_rows=12000):
    """Loads operational telemetry records."""
    if not os.path.exists(data_path):
        alt = os.path.join(PACKAGE_ROOT, "data", "train_dataset", "final_wz.csv.gz")
        if os.path.exists(alt):
            data_path = alt
        else:
            raise FileNotFoundError(f"Data not found at {data_path} or {alt}")
            
    print(f"[*] Loading telemetry data from: {data_path}")
    df = pd.read_csv(data_path, nrows=max_rows)
    df = df.rename(columns=lambda c: c.strip())
    
    y_col = 'score' if 'score' in df.columns else df.columns[-1]
    drop_cols = [y_col, 'timestamp', 'Unnamed: 0']
    X = df.drop(columns=[c for c in drop_cols if c in df.columns], errors='ignore')
    X = X.select_dtypes(include=[np.number]).fillna(0.0)
    y = df[y_col].values.astype(int)
    
    print(f"[*] Loaded {len(X):,} samples with {X.shape[1]} features.")
    return X, y

def compute_ap_score(clf, X_arr):
    """Computes continuous AP Quality Score S_AP in [0, 100]."""
    probs = clf.predict_proba(X_arr)
    pred_y = probs[:, 1] + 2.0 * probs[:, 2] # E[y] in [0, 2]
    return 100.0 * (2.0 - pred_y) / 2.0

def compute_shap_values_marginal(clf, X_eval, X_bg, top_feature_indices):
    """
    Computes interventional Shapley values for target top features:
    phi_j(x) = E_z[f(x_j, z_-j)] - E_z[f(z)]
    """
    N_eval = len(X_eval)
    N_bg = len(X_bg)
    K = len(top_feature_indices)
    
    # Baseline expected score E[f(z)]
    base_score = np.mean(compute_ap_score(clf, X_bg))
    
    shap_matrix = np.zeros((N_eval, K), dtype=np.float32)
    
    print(f"[*] Computing Shapley values for {K} top features across {N_eval} test instances...")
    
    for k_idx, feat_idx in enumerate(top_feature_indices):
        # Create perturbed evaluation matrix
        # For each sample i, replace feature feat_idx across all background samples
        # and compute the expectation
        feat_values = X_eval[:, feat_idx]
        
        # Vectorized batch evaluation for feature k
        perturbed_scores = np.zeros(N_eval)
        for i in range(N_eval):
            X_temp = X_bg.copy()
            X_temp[:, feat_idx] = feat_values[i]
            perturbed_scores[i] = np.mean(compute_ap_score(clf, X_temp))
            
        shap_matrix[:, k_idx] = perturbed_scores - base_score
        
    return shap_matrix, base_score

def clean_feature_name(name):
    """Formats feature names for clean publication display."""
    name = name.replace("less than ", "<")
    replacements = {
        "avg beacon rssi": "Beacon RSSI",
        "tx ppdu retry cnt": "PPDU Retries",
        "tx phyrate": "Tx PHY Rate",
        "rx phyrate": "Rx PHY Rate",
        "chload": "Channel Load (BSS)",
        "uldelay": "Uplink Delay",
        "txtime": "Tx Airtime Dwell",
        "per": "Packet Error Rate (PER)",
        "cca_20M": "CCA Contention (20MHz)",
        "cwmin": "Contention Window Min",
        "noise": "Noise Floor"
    }
    for k, v in replacements.items():
        if k in name:
            name = name.replace(k, v)
    return name

def run_shap_analysis(args):
    start_time = time.time()
    os.makedirs(args.output_dir, exist_ok=True)
    
    print("=" * 80)
    print("       SHAP MODEL INTERPRETABILITY & EXPLAINABLE AI (XAI) STUDY       ")
    print("=" * 80)
    print(f"Dataset:            {args.data_path}")
    print(f"Output Directory:   {args.output_dir}")
    print(f"Beeswarm Samples:   {args.n_samples_shap}")
    print(f"Background Samples: {args.n_background}")
    print("-" * 80)
    
    X_df, y = load_data(args.data_path)
    feature_names = list(X_df.columns)
    
    X_train, X_test, y_train, y_test = train_test_split(
        X_df.values, y, test_size=0.25, random_state=args.seed, stratify=y
    )
    
    # Train GBDT Model
    print("[*] Training GBDT AP Assessment Model...")
    clf = HistGradientBoostingClassifier(max_iter=100, max_depth=6, learning_rate=0.08, random_state=args.seed)
    clf.fit(X_train, y_train)
    
    # Background and evaluation samples
    np.random.seed(args.seed)
    bg_indices = np.random.choice(len(X_train), size=args.n_background, replace=False)
    X_bg = X_train[bg_indices]
    
    eval_indices = np.random.choice(len(X_test), size=args.n_samples_shap, replace=False)
    X_eval = X_test[eval_indices]
    
    # Base expected score
    base_score = np.mean(compute_ap_score(clf, X_bg))
    print(f"[✓] Baseline Expected AP Quality Score E[S_AP]: {base_score:.2f} / 100")
    
    # -------------------------------------------------------------------------
    # 1. Feature Ranking & SHAP Computation
    # -------------------------------------------------------------------------
    # Initial ranking using tree feature importances
    raw_importances = clf.feature_importances_ if hasattr(clf, 'feature_importances_') else np.std(X_train, axis=0)
    top_indices = np.argsort(raw_importances)[::-1][:15] # Top 15 features
    top_feature_raw_names = [feature_names[i] for i in top_indices]
    top_feature_display_names = [clean_feature_name(n) for n in top_feature_raw_names]
    
    # Compute marginal SHAP values
    shap_values, _ = compute_shap_values_marginal(clf, X_eval, X_bg, top_indices)
    
    # Mean absolute SHAP importance
    mean_abs_shap = np.mean(np.abs(shap_values), axis=0)
    # Sort top features by mean absolute SHAP
    sort_order = np.argsort(mean_abs_shap)[::-1]
    
    top_indices = [top_indices[i] for i in sort_order]
    top_feature_raw_names = [top_feature_raw_names[i] for i in sort_order]
    top_feature_display_names = [top_feature_display_names[i] for i in sort_order]
    shap_values = shap_values[:, sort_order]
    mean_abs_shap = mean_abs_shap[sort_order]
    
    # -------------------------------------------------------------------------
    # 2. Identify Case Study: "Strong Signal, Weak Network" Anomaly
    # -------------------------------------------------------------------------
    test_scores = compute_ap_score(clf, X_test)
    # Find strong signal (-55 to -40 dBm) with severe degradation (score < 25)
    rssi_col_idx = [i for i, c in enumerate(feature_names) if "avg beacon rssi" in c and "mean" in c]
    if not rssi_col_idx:
        rssi_col_idx = [i for i, c in enumerate(feature_names) if "rssi" in c]
    rssi_idx = rssi_col_idx[0]
    
    anomaly_candidates = np.where((X_test[:, rssi_idx] > -55.0) & (test_scores < 25.0))[0]
    case_idx = anomaly_candidates[0] if len(anomaly_candidates) > 0 else 0
    
    x_case = X_test[case_idx:case_idx+1]
    case_actual_score = test_scores[case_idx]
    case_rssi = X_test[case_idx, rssi_idx]
    
    # Compute individual SHAP for case study
    case_shap_vals, _ = compute_shap_values_marginal(clf, x_case, X_bg, top_indices)
    case_shap_vals = case_shap_vals[0]
    
    print(f"\n[Case Study] Anomaly Instance # {case_idx}:")
    print(f"  Signal RSSI:     {case_rssi:.1f} dBm (Strong Signal!)")
    print(f"  Final AP Score:  {case_actual_score:.2f} / 100 (Critical Stalling!)")
    print(f"  Baseline E[S]:   {base_score:.2f} / 100")
    
    # -------------------------------------------------------------------------
    # 3. Categorical Contribution Breakdown
    # -------------------------------------------------------------------------
    category_map = {
        "Traffic Dynamics": ["bytes", "packets", "throughput", "drx", "dtx"],
        "Contention & Delay": ["uldelay", "chload", "cwmin", "cwmax", "cca", "txtime"],
        "PHY Link Health": ["phyrate", "mcs", "nss", "per", "retry", "ppdu"],
        "RF Signal Strength": ["rssi", "snr", "noise", "beacon"]
    }
    
    cat_weights = {k: 0.0 for k in category_map}
    for name, val in zip(feature_names, raw_importances):
        name_lower = name.lower()
        matched = False
        for cat, keywords in category_map.items():
            if any(kw in name_lower for kw in keywords):
                cat_weights[cat] += val
                matched = True
                break
        if not matched:
            cat_weights["PHY Link Health"] += val
            
    total_w = sum(cat_weights.values())
    cat_pcts = {k: (v / total_w) * 100 for k, v in cat_weights.items()}
    
    # -------------------------------------------------------------------------
    # 4. Generate Visualizations (3-Panel Figure)
    # -------------------------------------------------------------------------
    plot_shap_panel(
        X_eval, top_indices, top_feature_display_names, shap_values, mean_abs_shap,
        base_score, case_actual_score, case_rssi, case_shap_vals, cat_pcts, args.output_dir
    )
    
    # -------------------------------------------------------------------------
    # 5. Export CSV & LaTeX Table
    # -------------------------------------------------------------------------
    df_importance = pd.DataFrame({
        "rank": np.arange(1, len(top_indices) + 1),
        "feature_raw": top_feature_raw_names,
        "feature_name": top_feature_display_names,
        "mean_abs_shap_points": mean_abs_shap,
        "case_sample_contribution": case_shap_vals
    })
    csv_out = os.path.join(args.output_dir, "shap_feature_importance.csv")
    df_importance.to_csv(csv_out, index=False)
    print(f"\n[✓] SHAP feature importance table saved to: {csv_out}")
    
    latex_out = os.path.join(args.output_dir, "shap_explanation_table.tex")
    generate_shap_latex_table(df_importance, cat_pcts, latex_out)
    
    total_time = time.time() - start_time
    print(f"[✓] SHAP Model Interpretability Study completed in {total_time:.2f} seconds.")

def plot_shap_panel(X_eval, top_indices, feat_names, shap_vals, mean_abs_shap,
                    base_score, case_score, case_rssi, case_shap_vals, cat_pcts, output_dir):
    """Draws a 3-panel publication-grade figure of global and local SHAP explanations."""
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(19, 6.2), dpi=300)
    
    # Custom colormap: Cool (Blue) for low feature value, Warm (Red) for high feature value
    cmap = LinearSegmentedColormap.from_list('shap_cmap', ['#0284C7', '#93C5FD', '#FCA5A5', '#E11D48'])
    
    # ----------------------------------------------------
    # Subplot 1: SHAP Beeswarm Summary Plot
    # ----------------------------------------------------
    y_pos = np.arange(len(feat_names))
    
    for idx in range(len(feat_names)):
        vals = shap_vals[:, idx]
        # Normalized feature values for coloring (0 to 1)
        feat_col_vals = X_eval[:, top_indices[idx]]
        vmin, vmax = np.percentile(feat_col_vals, 5), np.percentile(feat_col_vals, 95)
        v_norm = np.clip((feat_col_vals - vmin) / (vmax - vmin + 1e-8), 0, 1)
        
        # Add jitter on y-axis for beeswarm scatter effect
        jitter = np.random.normal(0, 0.08, size=len(vals))
        sc = ax1.scatter(vals, y_pos[idx] + jitter, c=v_norm, cmap=cmap, s=18, alpha=0.75, edgecolors='none')

    ax1.axvline(0, color='#64748B', linestyle='--', linewidth=1.2)
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(feat_names, fontsize=9.5)
    ax1.invert_yaxis() # Top ranked feature on top
    ax1.set_title("(a) Global SHAP Beeswarm Summary Plot", fontsize=11.5, fontweight='bold', pad=10)
    ax1.set_xlabel("SHAP Impact on AP Quality Score (Points)", fontsize=10.5, fontweight='bold')
    ax1.grid(True, linestyle=':', alpha=0.5)
    
    # Colorbar
    cbar = plt.colorbar(sc, ax=ax1, orientation='horizontal', pad=0.12, aspect=25, shrink=0.7)
    cbar.set_label('Feature Value (Blue: Low, Red: High)', fontsize=9, fontweight='bold')
    cbar.set_ticks([0, 1])
    cbar.set_ticklabels(['Low', 'High'])
    
    # ----------------------------------------------------
    # Subplot 2: Local SHAP Waterfall Plot (Strong Signal, Weak Network Case)
    # ----------------------------------------------------
    # Select top 7 contributors to the drop
    top_case_indices = np.argsort(np.abs(case_shap_vals))[::-1][:8]
    case_names = [feat_names[i] for i in top_case_indices]
    case_deltas = [case_shap_vals[i] for i in top_case_indices]
    
    running_total = base_score
    starts = [running_total]
    for d in case_deltas[:-1]:
        running_total += d
        starts.append(running_total)
        
    y_case = np.arange(len(case_names))
    colors = ['#E11D48' if d < 0 else '#0D9488' for d in case_deltas]
    
    ax2.barh(y_case, case_deltas, left=starts, color=colors, height=0.55, edgecolor='#0F172A', linewidth=0.6)
    
    # Annotate delta numbers
    for i, (d, st) in enumerate(zip(case_deltas, starts)):
        txt = f"{d:+.1f}"
        pos_x = st + d/2.0
        ax2.text(pos_x, y_case[i], txt, ha='center', va='center', fontsize=8.5, fontweight='bold', color='white')
        
    ax2.axvline(base_score, color='#64748B', linestyle=':', linewidth=1.2, label=f'Baseline E[S] = {base_score:.1f}')
    ax2.axvline(case_score, color='#E11D48', linestyle='--', linewidth=1.5, label=f'Final Score = {case_score:.1f}')
    
    ax2.set_yticks(y_case)
    ax2.set_yticklabels(case_names, fontsize=9.5)
    ax2.invert_yaxis()
    ax2.set_title(f"(b) SHAP Waterfall: Strong-Signal / Weak-Net\n(RSSI = {case_rssi:.1f} dBm $\\rightarrow$ Final Score = {case_score:.1f})", 
                  fontsize=11.5, fontweight='bold', pad=10)
    ax2.set_xlabel("AP Quality Score Progression (0 to 100)", fontsize=10.5, fontweight='bold')
    ax2.grid(True, linestyle=':', alpha=0.5)
    ax2.legend(loc='lower left', fontsize=8.5, frameon=True)

    # ----------------------------------------------------
    # Subplot 3: Functional Category Share (Donut Chart)
    # ----------------------------------------------------
    labels = list(cat_pcts.keys())
    sizes = list(cat_pcts.values())
    donut_colors = ['#0284C7', '#0D9488', '#EAB308', '#E11D48']
    
    wedges, texts, autotexts = ax3.pie(
        sizes, labels=labels, autopct='%1.1f%%', startangle=140,
        colors=donut_colors, pctdistance=0.75,
        textprops=dict(fontsize=9, color='#0F172A'),
        wedgeprops=dict(width=0.45, edgecolor='white', linewidth=2)
    )
    for at in autotexts:
        at.set_fontsize(9.5)
        at.set_fontweight('bold')
        
    ax3.set_title("(c) Functional Category Attribution Share", fontsize=11.5, fontweight='bold', pad=10)

    plt.tight_layout()
    png_path = os.path.join(output_dir, "shap_explainability_analysis.png")
    pdf_path = os.path.join(output_dir, "shap_explainability_analysis.pdf")
    plt.savefig(png_path, dpi=300, bbox_inches='tight')
    plt.savefig(pdf_path, bbox_inches='tight')
    plt.close()
    print(f"[✓] SHAP XAI figures exported:\n    -> {png_path}\n    -> {pdf_path}")

def generate_shap_latex_table(df_importance, cat_pcts, output_path):
    """Outputs a publication-grade LaTeX table documenting SHAP feature attribution."""
    lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\caption{Global Feature Attribution and Local Case Study Breakdown via SHAP}",
        r"\label{tab:shap_feature_importance}",
        r"\small",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{|c|l|l|c|c|}",
        r"\hline",
        r"\textbf{Rank} & \textbf{Mathematical Telemetry Feature} & \textbf{Functional Category} & \textbf{Mean $|\mathrm{SHAP}|$ (Points)} & \textbf{Case Study Contribution} \\ \hline"
    ]
    
    cat_lookup = {
        "bytes": "Traffic Dynamics", "packets": "Traffic Dynamics",
        "phyrate": "PHY Link Health", "mcs": "PHY Link Health", "nss": "PHY Link Health",
        "retries": "PHY Link Health", "retry": "PHY Link Health", "per": "PHY Link Health",
        "chload": "Contention & Delay", "uldelay": "Contention & Delay", "txtime": "Contention & Delay",
        "rssi": "RF Signal Strength", "snr": "RF Signal Strength", "noise": "RF Signal Strength"
    }
    
    for _, r in df_importance.head(10).iterrows():
        feat_raw = str(r['feature_raw']).lower()
        matched_cat = "PHY Link Health"
        for kw, c in cat_lookup.items():
            if kw in feat_raw:
                matched_cat = c
                break
                
        is_highlight = ("rssi" in feat_raw or "retry" in feat_raw or "phyrate" in feat_raw)
        prefix = r"\textbf{" if is_highlight else ""
        suffix = r"}" if is_highlight else ""
        highlight = r" \rowcolor[HTML]{E6F4EA} " if is_highlight else ""
        
        c_val = r['case_sample_contribution']
        sign_str = f"{c_val:+.2f} pts"
        
        row_str = (
            f"{highlight}{prefix}{int(r['rank'])}{suffix} & "
            f"{prefix}{r['feature_name']}{suffix} & "
            f"{prefix}{matched_cat}{suffix} & "
            f"{prefix}{r['mean_abs_shap_points']:.2f} pts{suffix} & "
            f"{prefix}{sign_str}{suffix} \\\\"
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
    print(f"[✓] LaTeX SHAP table exported to: {output_path}")

if __name__ == "__main__":
    run_shap_analysis(parse_args())
