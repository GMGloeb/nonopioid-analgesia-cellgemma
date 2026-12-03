"""Generate 4 publication-grade multi-panel figures (300 DPI PNG + vector PDF)."""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from cache_utils import load_cache_npz  # noqa: E402

RES = ROOT / "results"
FIG_DIR = ROOT / "manuscript" / "figures"

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "font.size": 8.5,
    "axes.titlesize": 9.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.5,
    "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5,
    "legend.fontsize": 7.2,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

COLORS = {
    "analog": "#0D9488",      # teal for altered structural analogs
    "clinical": "#2563EB",    # royal blue for clinical non-opioids
    "opioid": "#DC2626",      # crimson for opioids / psychotropics / controls
    "muted": "#64748B",
}


def category_color(cls: str) -> str:
    if str(cls).startswith("Altered_"):
        return COLORS["analog"]
    if any(k in str(cls) for k in ("Opioid", "Biased_MOR", "CB1_Psychotropic", "Pronociceptive", "pH_Gated")):
        return COLORS["opioid"]
    return COLORS["clinical"]


def save_both(fig: plt.Figure, stem: str) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / f"{stem}.png", bbox_inches="tight", dpi=300)
    fig.savefig(FIG_DIR / f"{stem}.pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {stem}.png and {stem}.pdf")


def fig1_chemistry_docking(df_rank: pd.DataFrame, df_dock: pd.DataFrame) -> None:
    fig = plt.figure(figsize=(16.5, 5.6))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.15, 1.32, 1.12], wspace=0.36)

    # Panel A: TPSA vs cLogP peripheralization map with parent->analog arrows
    ax1 = fig.add_subplot(gs[0, 0])
    d = df_dock.set_index("drug_id")
    ax1.axhspan(75, 146, color="#ECFDF5", alpha=0.7, zorder=0)
    ax1.axhline(75.0, color="#059669", linestyle="--", lw=1.1, zorder=1)
    ax1.text(0.35, 77.5, "BBB Exclusion Zone (TPSA >= 75 A$^2$)", color="#065F46", fontsize=7.0, style="italic")

    for name, r in d.iterrows():
        c = category_color(r["class"])
        marker = "D" if str(r["class"]).startswith("Altered_") else ("s" if c == COLORS["opioid"] else "o")
        ax1.scatter(r["clogp"], r["tpsa"], c=c, marker=marker, s=54, edgecolors="white", linewidth=0.7, zorder=4)

    arrows = [
        ("NFEPP", "ANA-NF1"),
        ("JWH-133", "ANA-CB2"),
        ("Olorinab", "ANA-CB3"),
        ("S1RA", "ANA-SG1"),
        ("A-803467", "ANA-NV1"),
        ("Suzetrigine", "ANA-NV2"),
    ]
    for p, a in arrows:
        ax1.annotate(
            "",
            xy=(d.loc[a, "clogp"], d.loc[a, "tpsa"]),
            xytext=(d.loc[p, "clogp"], d.loc[p, "tpsa"]),
            arrowprops=dict(arrowstyle="-|>", color="#0F766E", lw=1.1, alpha=0.75, shrinkA=4, shrinkB=5, connectionstyle="arc3,rad=0.12"),
            zorder=3,
        )

    offsets = {
        "ANA-CB3": (6, 4),
        "ANA-NV2": (-46, -4),
        "Olorinab": (6, -8),
        "Suzetrigine": (6, -5),
        "VX-150": (6, -6),
        "ANA-NF1": (6, 4),
        "ANA-NV1": (6, 5),
        "ANA-CB2": (-48, -9),
        "ANA-SG1": (-42, 5),
        "ANA-NF2": (6, -7),
        "JWH-133": (-36, 4),
        "NFEPP": (-34, -8),
        "Fentanyl": (5, -2),
        "A-803467": (5, -7),
        "S1RA": (5, -8),
        "Delta-9-THC": (-24, 6),
        "Morphine": (5, 4),
    }
    for name, (dx, dy) in offsets.items():
        if name in d.index:
            ax1.annotate(
                name,
                (d.loc[name, "clogp"], d.loc[name, "tpsa"]),
                xytext=(dx, dy),
                textcoords="offset points",
                fontsize=6.7,
                color="#1E293B",
            )
    ax1.set_xlim(0.2, 6.9)
    ax1.set_ylim(0, 146)
    ax1.set_xlabel("Lipophilicity (cLogP)")
    ax1.set_ylabel("Topological Polar Surface Area (TPSA, A$^2$)")
    ax1.set_title("A. Structural Alteration Drives BBB Exclusion")

    handles = [
        mpatches.Patch(color=COLORS["analog"], label="Designed Analogs (0 PAINS)"),
        mpatches.Patch(color=COLORS["clinical"], label="Clinical / Ref Non-Opioids"),
        mpatches.Patch(color=COLORS["opioid"], label="Opioids / THC / Controls"),
    ]
    ax1.legend(handles=handles, loc="upper right", frameon=True, framealpha=0.92, fontsize=6.8)

    # Panel B: 5-Target Vina Docking Heatmap
    ax2 = fig.add_subplot(gs[0, 1])
    focus_order = [
        "ANA-CB3", "ANA-CB2", "ANA-CB1", "Olorinab", "JWH-133", "Delta-9-THC",
        "ANA-NV1", "ANA-NV2", "Suzetrigine", "VX-150", "A-803467",
        "ANA-SG1", "S1RA",
        "ANA-NF1", "ANA-NF2", "ANA-NF3", "NFEPP", "Fentanyl", "Morphine",
    ]
    cols_v = ["Vina_NaV18_7WE4", "Vina_CB2_6KPF", "Vina_CB1_5XR8", "Vina_MOR_8EF5_pH62", "Vina_SIGMAR1_5HK1"]
    col_lbls = ["NaV1.8\n(7WE4)", "CB2\n(6KPF)", "CB1\n(5XR8)", "MOR pH6.2\n(8EF5)", "SIGMAR1\n(5HK1)"]
    mat = d.loc[focus_order, cols_v].to_numpy(dtype=float)
    im = ax2.imshow(mat, aspect="auto", cmap="viridis_r", vmin=-11.6, vmax=-7.0)
    ax2.set_xticks(range(len(col_lbls)))
    ax2.set_xticklabels(col_lbls, fontsize=7.5)
    ax2.set_yticks(range(len(focus_order)))
    ax2.set_yticklabels(focus_order, fontsize=7.3)
    for ytick, name in zip(ax2.get_yticklabels(), focus_order):
        if name.startswith("ANA-"):
            ytick.set_color("#0F766E")
            ytick.set_fontweight("bold")
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            val = mat[i, j]
            txt_c = "white" if val <= -9.6 else "#0F172A"
            ax2.text(j, i, f"{val:.2f}", ha="center", va="center", fontsize=6.4, color=txt_c)
    cbar = fig.colorbar(im, ax=ax2, fraction=0.042, pad=0.03)
    cbar.set_label("Vina Score (kcal/mol)", fontsize=7.5)
    ax2.set_title("B. Multi-Target 3D Docking Energetics")

    # Panel C: Selectivity & pH-Gated MOR Shift
    ax3 = fig.add_subplot(gs[0, 2])
    # Top subplot inside C: CB2 vs CB1 specificity vs best NaV1.8/SIGMAR1 score
    # Let's plot CB2-CB1 ddG (x, more negative = CB2-selective) vs SIGMAR1 affinity (y, negative = tighter)
    sub = d.copy()
    sub["ddG_CB2_CB1"] = sub["Vina_CB2_6KPF"] - sub["Vina_CB1_5XR8"]
    for name, r in sub.iterrows():
        if name == "Pregabalin":
            continue
        c = category_color(r["class"])
        marker = "D" if str(r["class"]).startswith("Altered_") else "o"
        ax3.scatter(r["ddG_CB2_CB1"], -r["Vina_SIGMAR1_5HK1"], c=c, marker=marker, s=52, edgecolors="white", lw=0.7, zorder=4)
    ax3.axvline(0.0, color="#94A3B8", linestyle="--", lw=1.0)
    ax3.text(-0.62, 11.28, "CB2 > CB1 Selective", fontsize=7.0, color="#065F46", style="italic")
    ax3.text(0.18, 11.28, "CB1 Off-Target", fontsize=7.0, color="#991B1B", style="italic")
    c_lbls = {
        "ANA-NV1": (-0.61, 10.83, (6, -3)),
        "ANA-SG1": (0.43, 11.20, (-40, -2)),
        "ANA-NF2": (0.43, 10.92, (6, 1)),
        "A-803467": (-0.28, 10.42, (-10, 6)),
        "ANA-CB2": (-0.09, 7.26, (-14, 7)),
        "JWH-133": (0.81, 9.87, (-38, 6)),
        "S1RA": (0.46, 10.75, (-34, -8)),
        "Olorinab": (-0.12, 9.21, (-34, -8)),
        "NFEPP": (0.87, 9.43, (-30, -8)),
        "Suzetrigine": (0.32, 7.27, (6, -2)),
    }
    for nm, (x, y, (dx, dy)) in c_lbls.items():
        ax3.annotate(nm, (x, y), xytext=(dx, dy), textcoords="offset points", fontsize=6.7, color="#1E293B")
    ax3.set_xlim(-0.72, 1.02)
    ax3.set_ylim(6.8, 11.55)
    ax3.set_xlabel(r"CB2 vs CB1 $\Delta\Delta G$ (kcal/mol; negative = CB2-preferring)")
    ax3.set_ylabel(r"SIGMAR1 (5HK1) Binding Strength ($-\Delta G$, kcal/mol)")
    ax3.set_title("C. CB2/CB1 Selectivity vs SIGMAR1 Potency")

    save_both(fig, "pa_fig1_chemical_docking")


def fig2_drg_screen_naasi(df_rank: pd.DataFrame) -> None:
    fig = plt.figure(figsize=(17.0, 5.6))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.15, 1.05, 1.25], wspace=0.52)

    # Panel A: Full 24-compound NAASI bar ranking
    ax1 = fig.add_subplot(gs[0, 0])
    r_sorted = df_rank.sort_values("NAASI_score", ascending=True)
    cols = [category_color(c) for c in r_sorted["class"]]
    y_pos = np.arange(len(r_sorted))
    ax1.barh(y_pos, r_sorted["NAASI_score"], color=cols, height=0.72, edgecolor="none")
    ax1.axvline(0.0, color="#334155", lw=0.8)
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(r_sorted["agent"], fontsize=7.2)
    for ytick, name in zip(ax1.get_yticklabels(), r_sorted["agent"]):
        if str(name).startswith("ANA-"):
            ytick.set_color("#0F766E")
            ytick.set_fontweight("bold")
    for y, val in zip(y_pos, r_sorted["NAASI_score"]):
        ha = "left" if val >= 0 else "right"
        pad = 0.03 if val >= 0 else -0.03
        ax1.text(val + pad, y, f"{val:+.2f}", va="center", ha=ha, fontsize=6.2, color="#1E293B")
    ax1.set_xlim(-1.48, 1.22)
    ax1.set_xlabel("Non-Addictive Analgesic Selectivity Index (NAASI)")
    ax1.set_title("A. 24-Compound Integrated NAASI Ranking")

    # Panel B: Parent vs Altered Analog Performance Pairs (NAASI & r_KD_SCN10A)
    ax2 = fig.add_subplot(gs[0, 1])
    r_idx = df_rank.set_index("agent")
    pairs = [
        ("Olorinab", "ANA-CB3"),
        ("S1RA", "ANA-SG1"),
        ("S1RA", "ANA-NV1"),
        ("NFEPP", "ANA-NF2"),
        ("NFEPP", "ANA-NF1"),
        ("Suzetrigine", "ANA-NV2"),
    ]
    pair_labels = [f"{p} -> {a}" for p, a in pairs]
    y_p = np.arange(len(pairs))[::-1]
    for yi, (p, a) in zip(y_p, pairs):
        vp = float(r_idx.loc[p, "r_KD_SCN10A"])
        va = float(r_idx.loc[a, "r_KD_SCN10A"])
        ax2.plot([vp, va], [yi, yi], color="#94A3B8", lw=2.0, zorder=2)
        ax2.scatter(vp, yi, color="#475569", s=58, zorder=3, label="Parent Scaffold" if yi == y_p[0] else "")
        ax2.scatter(va, yi, color=COLORS["analog"], marker="D", s=62, zorder=4, label="Altered Analog" if yi == y_p[0] else "")
        if va >= vp:
            ax2.text(va + 0.009, yi, f"{va:+.3f}", va="center", ha="left", fontsize=6.9, color="#0F766E")
        else:
            ax2.text(va - 0.009, yi, f"{va:+.3f}", va="center", ha="right", fontsize=6.9, color="#0F766E")
    ax2.set_yticks(y_p)
    ax2.set_yticklabels(pair_labels, fontsize=7.4)
    ax2.set_xlim(-0.045, 0.265)
    ax2.set_xlabel(r"Full-Genome CRISPR $\it{SCN10A}$ KD Phenocopy ($r$)")
    ax2.set_title("B. Scaffold Alteration Gains Over Parent Drugs")
    ax2.legend(loc="lower right", frameon=True)

    # Panel C: Regulated DRG stress-suppression & cytoprotective resolution genes across leads
    ax3 = fig.add_subplot(gs[0, 2])
    genes_show = ["SERPING1", "CLU", "APOE", "TUBA1B", "HSPA1A", "MT2A", "CST3", "EPHX1", "SELENOP", "GDF15", "GPNMB", "PTGDS"]
    agents_show = ["ANA-CB3", "ANA-NF2", "ANA-NV1", "ANA-SG1", "ANA-NF1", "Suzetrigine", "Fentanyl"]
    mat_g = np.zeros((len(genes_show), len(agents_show)))
    for j, ag in enumerate(agents_show):
        arr = load_cache_npz(RES / "cache" / f"S1A_DRG_{ag}.npz")
        g2i = {str(g): i for i, g in enumerate(arr["genes"])}
        for i, gn in enumerate(genes_show):
            mat_g[i, j] = float(arr["residual"][g2i[gn]]) if gn in g2i else 0.0
    im3 = ax3.imshow(mat_g, aspect="auto", cmap="RdBu_r", vmin=-0.50, vmax=0.35)
    ax3.set_xticks(range(len(agents_show)))
    ax3.set_xticklabels(agents_show, rotation=28, ha="right", fontsize=7.3)
    ax3.set_yticks(range(len(genes_show)))
    ax3.set_yticklabels(genes_show, fontsize=7.5)
    ax3.axhline(6.5, color="#1E293B", lw=1.2, linestyle="--")
    for i in range(mat_g.shape[0]):
        for j in range(mat_g.shape[1]):
            v = mat_g[i, j]
            if abs(v) >= 0.05:
                c = "white" if abs(v) > 0.28 else "#0F172A"
                ax3.text(j, i, f"{v:+.2f}", ha="center", va="center", fontsize=6.2, color=c)
    cbar3 = fig.colorbar(im3, ax=ax3, fraction=0.045, pad=0.03)
    cbar3.set_label("CellGemma Residual Delta", fontsize=7.5)
    ax3.set_title("C. DRG Stress Down vs Cytoprotective Up Genes")

    save_both(fig, "pa_fig2_drg_screen_naasi")


def fig3_crispr_geo(df_runs: pd.DataFrame) -> None:
    fig = plt.figure(figsize=(17.0, 5.6))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.38, 1.05, 1.0], wspace=0.52)

    # Panel A: CRISPR KD Phenocopy Heatmap (selected top compounds x 12 targets)
    ax1 = fig.add_subplot(gs[0, 0])
    cm = pd.read_csv(RES / "crispr_phenocopy_matrix.csv", index_col=0)
    show_agents = [
        "A-803467", "NFEPP", "ANA-SG1", "JWH-133", "ANA-NF2", "Morphine",
        "ANA-CB3", "ANA-NV1", "ANA-NF1", "Fentanyl", "VX-150", "Oliceridine",
        "ANA-CB2", "Delta-9-THC", "S1RA", "Suzetrigine", "Pregabalin", "Olorinab",
    ]
    kd_cols = ["SCN10A", "SCN9A", "SIGMAR1", "TRPV1", "TRPA1", "PTGS2", "CNR2", "FAAH", "CACNA2D1", "CNR1", "OPRM1", "P2RX7"]
    m_kd = cm.loc[show_agents, kd_cols].to_numpy(dtype=float)
    im1 = ax1.imshow(m_kd, aspect="auto", cmap="YlGnBu", vmin=-0.06, vmax=0.28)
    ax1.set_xticks(range(len(kd_cols)))
    ax1.set_xticklabels(kd_cols, rotation=32, ha="right", fontsize=7.2)
    ax1.set_yticks(range(len(show_agents)))
    ax1.set_yticklabels(show_agents, fontsize=7.3)
    for ytick, nm in zip(ax1.get_yticklabels(), show_agents):
        if nm.startswith("ANA-"):
            ytick.set_color("#0F766E")
            ytick.set_fontweight("bold")
    for i in range(m_kd.shape[0]):
        for j in range(m_kd.shape[1]):
            v = m_kd[i, j]
            c = "white" if v >= 0.16 else "#0F172A"
            ax1.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=5.9, color=c)
    cbar = fig.colorbar(im1, ax=ax1, fraction=0.042, pad=0.03)
    cbar.set_label("Pearson r (18,127 Genes)", fontsize=7.3)
    ax1.set_title("A. Full-Genome CRISPR Knockdown Phenocopy")

    # Panel B: GSE347475 IL1B sensitization reversal vs anti-LIF analgesia phenocopy
    ax2 = fig.add_subplot(gs[0, 1])
    s1a = df_runs[df_runs["stage"] == "1A_DRG_Sensitized_Screen"].set_index("agent")
    ax2.axhline(0.0, color="#94A3B8", linestyle="--", lw=0.9)
    ax2.axvline(0.0, color="#94A3B8", linestyle="--", lw=0.9)
    ax2.axvspan(-0.15, 0.0, ymin=0.45, ymax=1.0, color="#ECFDF5", alpha=0.55, zorder=0)
    for nm, r in s1a.iterrows():
        c = category_color(r["class"])
        marker = "D" if str(r["class"]).startswith("Altered_") else "o"
        ax2.scatter(r["r_vs_IL1B_sensitization"], r["r_vs_antiLIF_analgesia"], c=c, marker=marker, s=50, edgecolors="white", lw=0.7, zorder=4)
    lbl_geo = {
        "ANA-NF2": (5, 4),
        "A-803467": (-42, 4),
        "NFEPP": (5, -8),
        "ANA-CB3": (5, 4),
        "Morphine": (5, 2),
        "Ketorolac": (-38, -8),
        "Suzetrigine": (-44, 5),
        "Pregabalin": (-42, -9),
        "ANA-NV1": (-38, 5),
        "ANA-SG1": (5, -7),
    }
    for nm, (dx, dy) in lbl_geo.items():
        ax2.annotate(
            nm,
            (s1a.loc[nm, "r_vs_IL1B_sensitization"], s1a.loc[nm, "r_vs_antiLIF_analgesia"]),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=6.8,
            color="#1E293B",
        )
    ax2.set_xlim(-0.145, 0.125)
    ax2.set_ylim(-0.145, 0.125)
    ax2.set_xlabel("r vs GSE347475 IL1B Pain Sensitization\n(negative = reverses pain program)")
    ax2.set_ylabel("r vs GSE347475 anti-LIF Analgesia\n(positive = mimics pain resolution)")
    ax2.set_title("B. Empirical Human Sensory Neuron Validation")

    # Panel C: Stage 1B Cross-Context Neural Replication (DRG Sensitized, DRG Ctrl, Sensory iPSC)
    ax3 = fig.add_subplot(gs[0, 2])
    rep_agents = ["Suzetrigine", "ANA-NV1", "ANA-CB3", "ANA-NF1"]
    contexts = ["Human_DRG_IL1B_Sensitized", "Human_DRG_Ctrl", "SensoryNeuron_IL1B_Sensitized"]
    ctx_labels = ["Sensitized\nPrimary DRG", "Control\nPrimary DRG", "IL1B iPSC\nSensory"]
    x = np.arange(len(rep_agents))
    width = 0.25
    ctx_colors = ["#0F766E", "#2563EB", "#F59E0B"]
    for k, (ctx, clbl, cc) in enumerate(zip(contexts, ctx_labels, ctx_colors)):
        vals = []
        for ag in rep_agents:
            sub = df_runs[(df_runs["context"] == ctx) & (df_runs["agent"] == ag)]
            vals.append(-float(sub.iloc[0]["r_vs_IL1B_sensitization"]) if len(sub) else 0.0)
        ax3.bar(x + (k - 1) * width, vals, width=width, color=cc, label=clbl, edgecolor="none")
    ax3.axhline(0.0, color="#334155", lw=0.8)
    ax3.set_xticks(x)
    ax3.set_xticklabels(rep_agents, rotation=15, fontsize=7.6)
    ax3.set_ylabel("Pain Reversal (-r vs IL1B Sensitization)")
    ax3.set_title("C. Cross-Cohort Neural Reproducibility")
    ax3.legend(loc="lower right", frameon=True)

    save_both(fig, "pa_fig3_crispr_geo")


def fig4_cns_safety_combos(df_runs: pd.DataFrame, df_rank: pd.DataFrame, df_syn: pd.DataFrame) -> None:
    fig = plt.figure(figsize=(17.0, 5.4))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.12, 1.0, 1.2], wspace=0.52)

    # Panel A: CNS SH-SY5Y Opioid Mimicry vs BBB Peripheralization
    ax1 = fig.add_subplot(gs[0, 0])
    cns_sub = df_runs[df_runs["context"] == "CNS_SHSY5Y_Ctrl"].copy()
    # Exclude exact self-identity Morphine/Fentanyl r=1.0 from zoom or plot with clear boundary
    plot_cns = cns_sub[~cns_sub["agent"].isin(["Morphine", "Fentanyl"])].copy()
    r_idx = df_rank.set_index("agent")
    tpsa_vals = []
    cols = []
    for _, row in plot_cns.iterrows():
        ag = row["agent"]
        if ag in r_idx.index:
            tpsa_vals.append(float(r_idx.loc[ag, "tpsa"]))
            cols.append(category_color(r_idx.loc[ag, "class"]))
        elif ag == "Suzetrigine + ANA-CB3":
            tpsa_vals.append(115.3)  # average of 103.54 & 127.07 (both >100 BBB-excluded)
            cols.append("#7C3AED")
        else:
            tpsa_vals.append(100.1)
            cols.append("#7C3AED")
    plot_cns["tpsa_eff"] = tpsa_vals
    ax1.axhspan(-0.02, 0.14, xmin=0, xmax=0.35, color="#ECFDF5", alpha=0.55, zorder=0)
    for (_, row), c in zip(plot_cns.iterrows(), cols):
        mk = "*" if "+" in row["agent"] else ("D" if str(row["agent"]).startswith("ANA-") else "o")
        sz = 120 if mk == "*" else 56
        ax1.scatter(row["cns_r_Fentanyl_tx"], row["cns_r_Morphine_tx"], c=c, marker=mk, s=sz, edgecolors="white", lw=0.7, zorder=4)
    lbl_cns = {
        "Suzetrigine + ANA-CB3": (6, 4),
        "ANA-NV1 + ANA-CB3": (6, -8),
        "Delta-9-THC": (6, -2),
        "Oliceridine": (6, 3),
        "ANA-SG1": (6, -4),
        "ANA-NF1": (6, 2),
        "ANA-NF2": (6, 2),
        "ANA-NV1": (-40, 4),
        "ANA-CB3": (-36, 7),
        "Suzetrigine": (-22, -13),
    }
    p_map = plot_cns.set_index("agent")
    for nm, (dx, dy) in lbl_cns.items():
        if nm in p_map.index:
            ax1.annotate(nm, (p_map.loc[nm, "cns_r_Fentanyl_tx"], p_map.loc[nm, "cns_r_Morphine_tx"]), xytext=(dx, dy), textcoords="offset points", fontsize=6.7, color="#1E293B")
    ax1.set_xlim(-0.02, 0.42)
    ax1.set_ylim(-0.03, 0.44)
    ax1.set_xlabel("r vs CNS Fentanyl Transcriptome (SH-SY5Y)")
    ax1.set_ylabel("r vs CNS Morphine Transcriptome (SH-SY5Y)")
    ax1.set_title("A. CNS Opioid Divergence in Human SH-SY5Y")

    # Panel B: Empirical Human Myeloid CB2 Phenocopy (GSE250616)
    ax2 = fig.add_subplot(gs[0, 1])
    mye = df_runs[df_runs["context"] == "Myeloid_CB2_Inflamed"].sort_values("r_vs_Myeloid_JWH133_CB2", ascending=True)
    y_m = np.arange(len(mye))
    mcols = [category_color(c) for c in mye["class"]]
    ax2.barh(y_m, mye["r_vs_Myeloid_JWH133_CB2"], color=mcols, height=0.62)
    ax2.axvline(0.0, color="#334155", lw=0.8)
    ax2.set_yticks(y_m)
    ax2.set_yticklabels(mye["agent"], fontsize=7.8)
    for ytick, nm in zip(ax2.get_yticklabels(), mye["agent"]):
        if nm.startswith("ANA-"):
            ytick.set_color("#0F766E")
            ytick.set_fontweight("bold")
    for y, v in zip(y_m, mye["r_vs_Myeloid_JWH133_CB2"]):
        ha = "left" if v >= 0 else "right"
        pad = 0.002 if v >= 0 else -0.002
        ax2.text(v + pad, y, f"{v:+.3f}", va="center", ha=ha, fontsize=7.0)
    ax2.set_xlim(-0.032, 0.115)
    ax2.set_xlabel("r vs GSE250616 Empirical JWH-133 CB2 Signature")
    ax2.set_title("B. Myeloid CB2 Anti-Inflammatory Phenocopy")

    # Panel C: Stage 2B Combination vs Best Single Agent
    ax3 = fig.add_subplot(gs[0, 2])
    syn_s = df_syn.sort_values("r_KD_SCN10A", ascending=True)
    y_c = np.arange(len(syn_s))
    ax3.barh(y_c - 0.16, syn_s["drg_stress_suppression"], height=0.30, color="#0D9488", label="DRG Stress Suppression")
    ax3.barh(y_c + 0.16, syn_s["r_KD_SCN10A"], height=0.30, color="#2563EB", label="SCN10A KD Phenocopy (r)")
    ax3.set_yticks(y_c)
    ax3.set_yticklabels(syn_s["combo"], fontsize=7.2)
    ax3.axvline(0.0, color="#334155", lw=0.8)
    ax3.set_xlim(-0.01, 0.19)
    ax3.set_xlabel("Combination Effect Magnitude")
    ax3.set_title("C. Stage 2B Multi-Agent Combination Profiling")
    ax3.legend(loc="lower right", frameon=True)

    save_both(fig, "pa_fig4_cns_safety_combos")


def main() -> None:
    df_rank = pd.read_csv(RES / "stage1a_integrated_ranking.csv")
    df_dock = pd.read_csv(RES / "docking_master_summary.csv")
    df_runs = pd.read_csv(RES / "all_runs_signatures.csv")
    df_syn = pd.read_csv(RES / "combination_synergy_summary.csv")

    fig1_chemistry_docking(df_rank, df_dock)
    fig2_drg_screen_naasi(df_rank)
    fig3_crispr_geo(df_runs)
    fig4_cns_safety_combos(df_runs, df_rank, df_syn)
    print("Generated all 4 figures successfully.")


if __name__ == "__main__":
    main()
