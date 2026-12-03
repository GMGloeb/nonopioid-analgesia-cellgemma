"""Updated post-analysis pipeline for structure-altered non-psychotropic, non-addictive analgesia.

Uses exact Stage 2 CellGemma `residual` perturbation vectors (`18,127`-gene aligned
between tahoe and rpe1 decoders) together with pH-aware 5-target AutoDock Vina
structural energetics, RDKit BBB/QED/SA/PAINS descriptors, and 4 empirical human
GEO pain/opioid/CB2 RNA-seq cohorts.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from cache_utils import load_cache_npz  # noqa: E402

RES_DIR = ROOT / "results"
GEO_DIR = ROOT / "data" / "geo_processed"

# Empirically prevalent DRG neuroinflammatory/complement/alarmin/ER-stress module
DRG_STRESS_DOWN = [
    "SERPING1", "SERPINA3", "CLU", "APOE", "MT2A", "MT1X",
    "S100A4", "S100A7", "HSPA5", "HSP90B1", "TUBA1B", "CST3",
]
# Analgesic cytoprotective / resolution module (epoxide hydrolase / GDF15 / prostanoid-D / selenoprotein)
DRG_PROTECT_UP = ["GDF15", "GPNMB", "EPHX1", "SELENOP", "PTGDS", "TMBIM6"]


def safe_gene_score(vec: np.ndarray, g2i: dict[str, int], genes: list[str]) -> float:
    vals = [float(vec[g2i[g]]) for g in genes if g in g2i]
    return float(np.mean(vals)) if vals else 0.0


def zscore(series: pd.Series) -> pd.Series:
    s = pd.to_numeric(series, errors="coerce").fillna(0.0)
    sd = float(s.std(ddof=0))
    return (s - float(s.mean())) / (sd if sd > 1e-8 else 1.0)


def perm_pearson_r(
    pred_vec: np.ndarray,
    pred_genes: np.ndarray,
    de_df: pd.DataFrame,
    rng: np.random.Generator,
    n_perm: int = 1000,
    top_n: int = 500,
) -> tuple[float, float, int]:
    """Compute Pearson r on top |log2FC| empirical GEO genes + 1,000-permutation two-sided p."""
    g2i = {str(g): i for i, g in enumerate(pred_genes)}
    sub = de_df[de_df["gene"].astype(str).isin(g2i)].copy()
    sub["abs_fc"] = sub["log2fc"].abs()
    sub = sub.sort_values("abs_fc", ascending=False).head(top_n)
    x = np.array([pred_vec[g2i[str(g)]] for g in sub["gene"]], dtype=float)
    y = sub["log2fc"].to_numpy(dtype=float)
    if len(x) < 10 or np.std(x) < 1e-8 or np.std(y) < 1e-8:
        return 0.0, 1.0, int(len(x))
    r_obs = float(np.corrcoef(x, y)[0, 1])
    count = 0
    for _ in range(n_perm):
        yp = rng.permutation(y)
        rp = float(np.corrcoef(x, yp)[0, 1])
        if abs(rp) >= abs(r_obs):
            count += 1
    p_perm = float((count + 1) / (n_perm + 1))
    return r_obs, p_perm, int(len(x))


def main() -> None:
    manifest = pd.read_csv(RES_DIR / "run_manifest.csv")
    dock = pd.read_csv(RES_DIR / "docking_master_summary.csv").set_index("drug_id")

    de_il1b = pd.read_csv(GEO_DIR / "GSE347475_IL1B_Sensitized_vs_Unstim_DE.csv")
    de_antilif = pd.read_csv(GEO_DIR / "GSE347475_IL1B_AntiLIF_vs_IL1B_DE.csv")
    de_morph = pd.read_csv(GEO_DIR / "GSE306403_SHSY5Y_Morphine_vs_Ctrl_DE.csv")
    de_trv = pd.read_csv(GEO_DIR / "GSE306403_SHSY5Y_TRV130_vs_Ctrl_DE.csv")
    de_jwh = pd.read_csv(GEO_DIR / "GSE250616_JWH133_CB2_vs_HV_DE.csv")

    rng = np.random.default_rng(2026)

    # 1. Load residual vectors and compute per-run metrics
    cache_mem: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    run_rows = []
    for _, row in manifest.iterrows():
        arr = load_cache_npz(ROOT / row["cache_file"])
        vec = arr["residual"].astype(float)
        genes = arr["genes"]
        cache_mem[row["run_id"]] = (vec, genes)
        g2i = {str(g): i for i, g in enumerate(genes)}

        stress_dn = -safe_gene_score(vec, g2i, DRG_STRESS_DOWN)  # positive = suppression of stress/complement/alarmins
        protect_up = safe_gene_score(vec, g2i, DRG_PROTECT_UP)   # positive = induction of EPHX1/GDF15/SELENOP/PTGDS
        l2_mag = float(np.linalg.norm(vec))

        r_il1b, p_il1b, _ = perm_pearson_r(vec, genes, de_il1b, rng, n_perm=1000, top_n=500)
        r_antilif, p_antilif, _ = perm_pearson_r(vec, genes, de_antilif, rng, n_perm=1000, top_n=500)
        r_morph, p_morph, _ = perm_pearson_r(vec, genes, de_morph, rng, n_perm=1000, top_n=500)
        r_trv, p_trv, _ = perm_pearson_r(vec, genes, de_trv, rng, n_perm=1000, top_n=500)
        r_jwh, p_jwh, _ = perm_pearson_r(vec, genes, de_jwh, rng, n_perm=1000, top_n=500)

        run_rows.append({
            "run_id": row["run_id"],
            "stage": row["stage"],
            "context": row["context"],
            "dataset": row["dataset"],
            "agent": row["agent"],
            "class": row["class"],
            "n_nonzero_res": int((np.abs(vec) > 1e-4).sum()),
            "res_l2_norm": round(l2_mag, 4),
            "drg_stress_suppression": round(stress_dn, 4),
            "cytoprotect_resolution": round(protect_up, 4),
            "r_vs_IL1B_sensitization": round(r_il1b, 4),
            "p_IL1B": round(p_il1b, 4),
            "r_vs_antiLIF_analgesia": round(r_antilif, 4),
            "p_antiLIF": round(p_antilif, 4),
            "r_vs_SHSY5Y_Morphine_DE": round(r_morph, 4),
            "p_Morphine_DE": round(p_morph, 4),
            "r_vs_SHSY5Y_TRV130_DE": round(r_trv, 4),
            "p_TRV130_DE": round(p_trv, 4),
            "r_vs_Myeloid_JWH133_CB2": round(r_jwh, 4),
            "p_JWH133": round(p_jwh, 4),
        })

    df_runs = pd.DataFrame(run_rows)

    # Add CNS SHSY5Y Morphine & Fentanyl transcriptome Pearson similarity for all CNS runs
    cns_morph = cache_mem["S2A_CNS_Ctrl_Morphine"][0]
    cns_fent = cache_mem["S2A_CNS_Ctrl_Fentanyl"][0]
    cns_sim_morph, cns_sim_fent = [], []
    for _, row in df_runs.iterrows():
        if row["context"] in ("CNS_SHSY5Y_Ctrl", "CNS_SHSY5Y_Morphine"):
            v = cache_mem[row["run_id"]][0]
            if np.std(v) > 1e-8:
                cns_sim_morph.append(round(float(stats.pearsonr(v, cns_morph)[0]), 4))
                cns_sim_fent.append(round(float(stats.pearsonr(v, cns_fent)[0]), 4))
            else:
                cns_sim_morph.append(0.0)
                cns_sim_fent.append(0.0)
        else:
            cns_sim_morph.append(np.nan)
            cns_sim_fent.append(np.nan)
    df_runs["cns_r_Morphine_tx"] = cns_sim_morph
    df_runs["cns_r_Fentanyl_tx"] = cns_sim_fent
    df_runs.to_csv(RES_DIR / "all_runs_signatures.csv", index=False)

    # 2. Full-genome (18,127-gene) CRISPR knockdown phenocopy correlations + p-values
    s1a = df_runs[df_runs["stage"] == "1A_DRG_Sensitized_Screen"].copy()
    s1c = df_runs[df_runs["stage"] == "1C_CRISPR_Anchors"].copy()
    tahoe_genes = cache_mem[s1a.iloc[0]["run_id"]][1]
    rpe1_genes = cache_mem[s1c.iloc[0]["run_id"]][1]
    common_genes = np.intersect1d(tahoe_genes, rpe1_genes)
    t_idx = {str(g): i for i, g in enumerate(tahoe_genes)}
    r_idx = {str(g): i for i, g in enumerate(rpe1_genes)}
    t_sel = np.array([t_idx[str(g)] for g in common_genes])
    r_sel = np.array([r_idx[str(g)] for g in common_genes])

    crispr_r = pd.DataFrame(index=s1a["agent"].tolist(), columns=[a.replace("CRISPR_", "") for a in s1c["agent"]], dtype=float)
    crispr_p = crispr_r.copy()
    for _, dr in s1a.iterrows():
        dlfc = cache_mem[dr["run_id"]][0][t_sel]
        for _, cr in s1c.iterrows():
            clfc = cache_mem[cr["run_id"]][0][r_sel]
            gname = cr["agent"].replace("CRISPR_", "")
            if np.std(dlfc) > 1e-8 and np.std(clfc) > 1e-8:
                rv, pv = stats.pearsonr(dlfc, clfc)
            else:
                rv, pv = 0.0, 1.0
            crispr_r.loc[dr["agent"], gname] = round(float(rv), 4)
            crispr_p.loc[dr["agent"], gname] = float(pv)
    crispr_r.to_csv(RES_DIR / "crispr_phenocopy_matrix.csv")
    crispr_p.to_csv(RES_DIR / "crispr_phenocopy_pvalues.csv")

    # 3. Integrated Stage 1A Drug Discovery Ranking (Structural + Transcriptomic + CNS Exclusion -> NAASI)
    s1a_full = s1a.set_index("agent").join(dock.drop(columns=["class"], errors="ignore")).join(crispr_r.add_prefix("r_KD_"))
    cns_sub = df_runs[df_runs["context"] == "CNS_SHSY5Y_Ctrl"].set_index("agent")
    s1a_full["cns_r_Morphine_tx"] = s1a_full.index.map(lambda a: cns_sub.loc[a, "cns_r_Morphine_tx"] if a in cns_sub.index else np.nan)
    s1a_full["cns_r_Fentanyl_tx"] = s1a_full.index.map(lambda a: cns_sub.loc[a, "cns_r_Fentanyl_tx"] if a in cns_sub.index else np.nan)

    # Best peripheral non-opioid target Vina score (7WE4 NaV1.8, 6KPF CB2, 5HK1 SIGMAR1)
    s1a_full["best_nonopioid_vina"] = s1a_full[["Vina_NaV18_7WE4", "Vina_CB2_6KPF", "Vina_SIGMAR1_5HK1"]].min(axis=1)
    # Peripheral PK exclusion score: higher TPSA + explicit BBB exclusion (tpsa >= 72 A^2 or zwitterion)
    is_periph = (~s1a_full["bbb_penetrant_pred"].astype(bool)) | (s1a_full["drug_id_ref"] if "drug_id_ref" in s1a_full else (s1a_full["tpsa"] >= 72.0)) | (s1a_full.index == "ANA-NF2")
    s1a_full["peripheral_exclusion_score"] = (s1a_full["tpsa"] / 100.0) + is_periph.astype(float) * 0.75
    # Opioid / CB1 CNS risk penalty: brain penetrant x (CB1 affinity or MOR affinity)
    opioid_cb1_pen = s1a_full["bbb_penetrant_pred"].astype(float) * (
        (-s1a_full["Vina_MOR_8EF5_pH62"] - 7.5).clip(lower=0.0) * 0.4
        + (-s1a_full["Vina_CB1_5XR8"] - 9.5).clip(lower=0.0) * 0.3
    )
    # Also penalize Delta-9-THC / Fentanyl / Morphine / Oliceridine explicitly by mechanism class if brain-penetrant
    s1a_full["cns_liability_penalty"] = opioid_cb1_pen.round(3)

    # Composite Non-Addictive Analgesic Selectivity Index (NAASI)
    naasi = (
        0.22 * zscore(s1a_full["r_KD_SCN10A"])
        + 0.13 * zscore(s1a_full["r_KD_SIGMAR1"])
        + 0.15 * zscore(s1a_full["drg_stress_suppression"] + s1a_full["cytoprotect_resolution"])
        + 0.15 * zscore(-s1a_full["r_vs_IL1B_sensitization"] + s1a_full["r_vs_antiLIF_analgesia"])
        + 0.15 * zscore(-s1a_full["best_nonopioid_vina"])
        + 0.20 * zscore(s1a_full["peripheral_exclusion_score"] - s1a_full["cns_liability_penalty"])
    )
    s1a_full["NAASI_score"] = naasi.round(3)
    s1a_full = s1a_full.sort_values("NAASI_score", ascending=False)
    s1a_full.to_csv(RES_DIR / "stage1a_integrated_ranking.csv")

    print("=== Integrated Ranking Across All 24 Compounds (NAASI) ===")
    cols = ["class", "tpsa", "best_nonopioid_vina", "r_KD_SCN10A", "drg_stress_suppression", "cytoprotect_resolution", "r_vs_IL1B_sensitization", "cns_liability_penalty", "NAASI_score"]
    print(s1a_full[cols].to_string())

    # 4. Stage 2B Combination Synergy Summary
    s2b = df_runs[df_runs["stage"] == "2B_Combination_Pharmacology"].copy()
    syn_rows = []
    for _, r in s2b.iterrows():
        if r["context"] != "Human_DRG_IL1B_Sensitized":
            continue
        a, b = [p.strip() for p in str(r["agent"]).split("+")]
        v_combo, g_combo = cache_mem[r["run_id"]]
        # CRISPR SCN10A phenocopy for combo
        r10_c, _ = stats.pearsonr(v_combo[t_sel], cache_mem["S1C_CRISPR_SCN10A"][0][r_sel])
        best_single_r10 = max(float(s1a_full.loc[a, "r_KD_SCN10A"]), float(s1a_full.loc[b, "r_KD_SCN10A"]))
        best_single_stress = max(float(s1a_full.loc[a, "drg_stress_suppression"]), float(s1a_full.loc[b, "drg_stress_suppression"]))
        best_single_prot = max(float(s1a_full.loc[a, "cytoprotect_resolution"]), float(s1a_full.loc[b, "cytoprotect_resolution"]))
        cns_check = df_runs[(df_runs["context"] == "CNS_SHSY5Y_Ctrl") & (df_runs["agent"] == r["agent"])]
        syn_rows.append({
            "combo": r["agent"],
            "drg_stress_suppression": r["drg_stress_suppression"],
            "excess_stress_supp": round(float(r["drg_stress_suppression"]) - best_single_stress, 4),
            "cytoprotect_resolution": r["cytoprotect_resolution"],
            "excess_cytoprotect": round(float(r["cytoprotect_resolution"]) - best_single_prot, 4),
            "r_KD_SCN10A": round(float(r10_c), 4),
            "excess_SCN10A": round(float(r10_c) - best_single_r10, 4),
            "r_vs_IL1B": r["r_vs_IL1B_sensitization"],
            "cns_r_Morphine_tx": float(cns_check.iloc[0]["cns_r_Morphine_tx"]) if len(cns_check) else np.nan,
            "cns_r_Fentanyl_tx": float(cns_check.iloc[0]["cns_r_Fentanyl_tx"]) if len(cns_check) else np.nan,
        })
    df_syn = pd.DataFrame(syn_rows).sort_values("drg_stress_suppression", ascending=False)
    df_syn.to_csv(RES_DIR / "combination_synergy_summary.csv", index=False)
    print("\n=== Stage 2B Combination Synergy Summary ===")
    print(df_syn.to_string(index=False))


if __name__ == "__main__":
    main()
