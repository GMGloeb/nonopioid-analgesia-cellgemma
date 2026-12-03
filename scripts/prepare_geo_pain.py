"""Preprocess and benchmark-validate four human pain, opioid, and CB2 RNA-seq GEO cohorts.

Outputs standardized log-TPM / TPM mean expression baselines (for CellGemma Stage 1/2
inference) and empirical differential expression tables (`DE = treated/sensitized - ctrl`)
for:
  1. GSE355229: Primary human thoracic dorsal root ganglia (DRG; Healthy Ctrl vs Neuropathy PD)
  2. GSE347475: Human iPSC-derived sensory neurons (Unstim_CM vs IL1B_CM pain sensitization vs IL1B_CM+anti-LIF)
  3. GSE306403: Human differentiated SH-SY5Y CNS neurons (Water Ctrl vs Morphine 193 nM vs TRV130 200 nM vs Naloxone 200 nM)
  4. GSE250616: Human primary macrophages & microglia (Inflamed HIV+DMSO vs CB2 agonist JWH-133 1 uM vs Mock)
"""

from __future__ import annotations

import gzip
import tarfile
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "geo_raw"
OUT = ROOT / "data" / "geo_processed"


def _bh_fdr(pvals: np.ndarray) -> np.ndarray:
    p = np.asarray(pvals, dtype=float)
    n = len(p)
    order = np.argsort(p)
    ranked = p[order]
    fdr = ranked * n / (np.arange(1, n + 1))
    fdr = np.minimum.accumulate(fdr[::-1])[::-1]
    out = np.empty(n, dtype=float)
    out[order] = np.clip(fdr, 0.0, 1.0)
    return out


def compute_de(df_tpm: pd.DataFrame, case_cols: list[str], ctrl_cols: list[str]) -> pd.DataFrame:
    """Compute Welch t-test / log2FC on log2(TPM + 1) across gene symbols."""
    case = np.log2(df_tpm[case_cols].to_numpy(dtype=float) + 1.0)
    ctrl = np.log2(df_tpm[ctrl_cols].to_numpy(dtype=float) + 1.0)
    mean_case = case.mean(axis=1)
    mean_ctrl = ctrl.mean(axis=1)
    log2fc = mean_case - mean_ctrl
    _, pvals = stats.ttest_ind(case, ctrl, axis=1, equal_var=False)
    pvals = np.where(np.isnan(pvals), 1.0, pvals)
    de = pd.DataFrame({
        "gene": df_tpm.index.astype(str),
        "log2fc": log2fc,
        "mean_case_log2tpm": mean_case,
        "mean_ctrl_log2tpm": mean_ctrl,
        "mean_case_tpm": df_tpm[case_cols].mean(axis=1).to_numpy(dtype=float),
        "mean_ctrl_tpm": df_tpm[ctrl_cols].mean(axis=1).to_numpy(dtype=float),
        "pval": pvals,
        "fdr": _bh_fdr(pvals),
    })
    return de


def _dedup_mean(df: pd.DataFrame, gene_col: str) -> pd.DataFrame:
    df = df.dropna(subset=[gene_col]).copy()
    df[gene_col] = df[gene_col].astype(str).str.strip()
    df = df[df[gene_col] != ""]
    return df.groupby(gene_col, sort=False).mean(numeric_only=True)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)

    # 1. GSE355229: Primary human DRG TPM + Ensembl->Symbol dictionary
    print("Processing GSE355229 (Primary Human Thoracic DRG)...")
    drg_raw = pd.read_csv(RAW / "GSE355229_PD_human_DRG_TPM_matrix_GEO.tsv.gz", sep="\t")
    ens_to_sym = (
        drg_raw[["gene_id", "gene_symbol"]]
        .dropna()
        .assign(ens=lambda x: x["gene_id"].astype(str).str.split(".").str[0])
        .drop_duplicates("ens")
        .set_index("ens")["gene_symbol"]
        .to_dict()
    )
    drg_tpm = _dedup_mean(drg_raw.drop(columns=["gene_id"]), "gene_symbol")
    drg_ctrl_cols = [c for c in drg_tpm.columns if "Ctrl" in c]
    drg_young_cols = [c for c in drg_tpm.columns if "YoungCtrl" in c]
    drg_pd_cols = [c for c in drg_tpm.columns if c.startswith("PD")]
    assert len(drg_ctrl_cols) == 12 and len(drg_pd_cols) == 8

    de_drg = compute_de(drg_tpm, drg_pd_cols, drg_ctrl_cols)
    de_drg.to_csv(OUT / "GSE355229_human_DRG_PD_vs_Ctrl_DE.csv", index=False)

    drg_baselines = pd.DataFrame({
        "Human_DRG_Ctrl_TPM": drg_tpm[drg_ctrl_cols].mean(axis=1),
        "Human_DRG_YoungCtrl_TPM": drg_tpm[drg_young_cols].mean(axis=1),
        "Human_DRG_Neuropathy_TPM": drg_tpm[drg_pd_cols].mean(axis=1),
    })
    drg_baselines.to_csv(OUT / "GSE355229_human_DRG_baselines_TPM.csv")

    # Verify authentic human DRG nociceptor identity
    for g in ["SCN10A", "SCN9A", "TRPV1", "CALCA", "OPRM1"]:
        val = float(drg_baselines.loc[g, "Human_DRG_Ctrl_TPM"])
        print(f"  DRG Ctrl TPM[{g}] = {val:.2f}")
        min_tpm = 2.0 if g == "OPRM1" else 10.0
        assert val > min_tpm, f"Expected DRG expression > {min_tpm} TPM for {g}, got {val}"

    # 2. GSE347475: Human iPSC sensory neurons + IL1B inflammatory pain sensitization vs anti-LIF
    print("Processing GSE347475 (Human Sensory Neurons Unstim_CM vs IL1B_CM vs anti-LIF)...")
    fib_raw = pd.read_csv(RAW / "GSE347475_txi_fibCM_TPM.csv.gz")
    fib_raw = fib_raw.rename(columns={"Unnamed: 0": "gene"})
    fib_tpm = _dedup_mean(fib_raw, "gene")
    unstim_cols = ["RR_1", "RR_9", "RR_17", "RR_28", "RR_36"]
    il1b_cols = ["RR_3", "RR_11", "RR_19", "RR_30", "RR_38"]
    antilif_cols = ["RR_4", "RR_12", "RR_20", "RR_31", "RR_39"]

    de_il1b = compute_de(fib_tpm, il1b_cols, unstim_cols)
    de_il1b.to_csv(OUT / "GSE347475_IL1B_Sensitized_vs_Unstim_DE.csv", index=False)
    de_antilif = compute_de(fib_tpm, antilif_cols, il1b_cols)
    de_antilif.to_csv(OUT / "GSE347475_IL1B_AntiLIF_vs_IL1B_DE.csv", index=False)

    # Also store mean TPM baselines
    sens_baselines = pd.DataFrame({
        "SensoryNeuron_Unstim_TPM": fib_tpm[unstim_cols].mean(axis=1),
        "SensoryNeuron_IL1B_Sensitized_TPM": fib_tpm[il1b_cols].mean(axis=1),
        "SensoryNeuron_AntiLIF_TPM": fib_tpm[antilif_cols].mean(axis=1),
    })
    sens_baselines.to_csv(OUT / "GSE347475_sensory_neuron_baselines_TPM.csv")

    # Sanity-check pain/sensitization markers in IL1B_CM vs Unstim_CM
    il1b_map = de_il1b.set_index("gene")["log2fc"].to_dict()
    antilif_map = de_antilif.set_index("gene")["log2fc"].to_dict()
    for g in ["IL6", "PTGS2", "SOCS3", "STAT3", "CCL2", "LIF"]:
        if g in il1b_map:
            print(f"  GSE347475 log2FC[{g}]: IL1B={il1b_map[g]:+.3f}, antiLIF={antilif_map.get(g, np.nan):+.3f}")

    # Combine Human DRG Ctrl baseline + IL1B inflammatory fold-change OR direct GSE347475 IL1B_Sensitized TPM
    # Check both primary DRG & IL1B-sensitized sensory neuron markers!
    for g in ["SCN10A", "SCN9A", "TRPV1", "NTRK1", "CALCA"]:
        if g in sens_baselines.index:
            print(f"  iPSC Sensory TPM[{g}] = {sens_baselines.loc[g, 'SensoryNeuron_IL1B_Sensitized_TPM']:.2f}")

    # 3. GSE306403: Human SH-SY5Y CNS neurons treated with Morphine / Metamorphine / TRV130 / Naloxone
    print("Processing GSE306403 (Human SH-SY5Y CNS Morphine / TRV130 / Naloxone)...")
    sh_raw = pd.read_csv(RAW / "GSE306403_RNAseq_counts_matrix.txt.gz", sep="\t")
    sh_raw["gene"] = sh_raw["Geneid"].astype(str).map(ens_to_sym)
    sh_raw = sh_raw.dropna(subset=["gene"])
    sh_counts = sh_raw.drop(columns=["Geneid"]).groupby("gene", sort=False).sum(numeric_only=True)

    # Grab Ensembl gene exonic lengths from GSE250616 counts to compute true TPM!
    with tarfile.open(RAW / "GSE250616_RAW.tar", "r") as tf:
        first_member = tf.getmembers()[0]
        with gzip.open(tf.extractfile(first_member), "rt") as f:
            len_df = pd.read_csv(f, sep="\t", usecols=["Geneid", "Length"])
    len_df["gene"] = len_df["Geneid"].astype(str).map(ens_to_sym)
    gene_len = len_df.dropna(subset=["gene"]).groupby("gene")["Length"].median()

    def counts_to_tpm(cnt_df: pd.DataFrame) -> pd.DataFrame:
        common = cnt_df.index.intersection(gene_len.index)
        c = cnt_df.loc[common].to_numpy(dtype=float)
        lengths_kb = (gene_len.loc[common].to_numpy(dtype=float) / 1000.0)[:, None]
        rpk = c / np.maximum(lengths_kb, 0.1)
        tpm = rpk / np.maximum(rpk.sum(axis=0, keepdims=True), 1e-9) * 1e6
        return pd.DataFrame(tpm, index=common, columns=cnt_df.columns)

    sh_tpm = counts_to_tpm(sh_counts)
    sh_ctrl = ["Control049", "Control1109", "Control1404"]
    sh_morph = ["M1_140423", "M10409", "M1_1109"]
    sh_meta = ["M2_040923", "M2_110923", "M2_140423"]
    sh_trv = ["M3_0409_1", "M3_040923_2", "M3_110923"]
    sh_bend = ["M4_040923", "M4_110923", "M4_140423"]
    sh_nal = ["M5_040923", "M5_110923", "M5_140423"]

    compute_de(sh_tpm, sh_morph, sh_ctrl).to_csv(OUT / "GSE306403_SHSY5Y_Morphine_vs_Ctrl_DE.csv", index=False)
    compute_de(sh_tpm, sh_trv, sh_ctrl).to_csv(OUT / "GSE306403_SHSY5Y_TRV130_vs_Ctrl_DE.csv", index=False)
    compute_de(sh_tpm, sh_nal, sh_ctrl).to_csv(OUT / "GSE306403_SHSY5Y_Naloxone_vs_Ctrl_DE.csv", index=False)
    compute_de(sh_tpm, sh_morph, sh_nal).to_csv(OUT / "GSE306403_SHSY5Y_Morphine_vs_Naloxone_DE.csv", index=False)

    sh_baselines = pd.DataFrame({
        "SHSY5Y_Ctrl_TPM": sh_tpm[sh_ctrl].mean(axis=1),
        "SHSY5Y_Morphine_TPM": sh_tpm[sh_morph].mean(axis=1),
        "SHSY5Y_TRV130_TPM": sh_tpm[sh_trv].mean(axis=1),
        "SHSY5Y_Naloxone_TPM": sh_tpm[sh_nal].mean(axis=1),
    })
    sh_baselines.to_csv(OUT / "GSE306403_SHSY5Y_baselines_TPM.csv")
    morph_de = pd.read_csv(OUT / "GSE306403_SHSY5Y_Morphine_vs_Ctrl_DE.csv").set_index("gene")["log2fc"]
    for g in ["FOS", "EGR1", "JUN", "OPRM1", "CREB1"]:
        if g in morph_de.index:
            print(f"  SH-SY5Y Morphine log2FC[{g}] = {morph_de[g]:+.3f} (Ctrl TPM={sh_baselines.loc[g, 'SHSY5Y_Ctrl_TPM']:.2f})")

    # 4. GSE250616: Human Myeloid (MDM & iMg) HIV+DMSO vs HIV+JWH-133 1 uM CB2 agonist
    print("Processing GSE250616 (Human Macrophage/Microglia CB2 JWH-133)...")
    cb2_frames = {}
    with tarfile.open(RAW / "GSE250616_RAW.tar", "r") as tf:
        for member in tf.getmembers():
            if not member.name.endswith(".counts.txt.gz"):
                continue
            with gzip.open(tf.extractfile(member), "rt") as f:
                df_m = pd.read_csv(f, sep="\t")
            sample_col = df_m.columns[-1]
            df_m["gene"] = df_m["Geneid"].astype(str).map(ens_to_sym)
            df_m = df_m.dropna(subset=["gene"])
            s = df_m.groupby("gene", sort=False)[sample_col].sum()
            cb2_frames[sample_col] = s
    cb2_counts = pd.DataFrame(cb2_frames)
    cb2_tpm = counts_to_tpm(cb2_counts)

    hv_cols = [c for c in cb2_tpm.columns if c.endswith("-H-V")]
    hj_cols = [c for c in cb2_tpm.columns if c.endswith("-H-J1")]
    mv_cols = [c for c in cb2_tpm.columns if c.endswith("-M-V")]
    assert len(hv_cols) == 6 and len(hj_cols) == 4 and len(mv_cols) == 6

    compute_de(cb2_tpm, hv_cols, mv_cols).to_csv(OUT / "GSE250616_Inflamed_HV_vs_Mock_DE.csv", index=False)
    compute_de(cb2_tpm, hj_cols, hv_cols).to_csv(OUT / "GSE250616_JWH133_CB2_vs_HV_DE.csv", index=False)

    cb2_baselines = pd.DataFrame({
        "Myeloid_Mock_TPM": cb2_tpm[mv_cols].mean(axis=1),
        "Myeloid_Inflamed_HV_TPM": cb2_tpm[hv_cols].mean(axis=1),
        "Myeloid_JWH133_CB2_TPM": cb2_tpm[hj_cols].mean(axis=1),
    })
    cb2_baselines.to_csv(OUT / "GSE250616_myeloid_cb2_baselines_TPM.csv")
    print(f"  Myeloid CNR2 TPM: Mock={cb2_baselines.loc['CNR2', 'Myeloid_Mock_TPM']:.2f}, HV={cb2_baselines.loc['CNR2', 'Myeloid_Inflamed_HV_TPM']:.2f}")
    assert cb2_baselines.loc["CNR2", "Myeloid_Inflamed_HV_TPM"] > 1.0

    # Also build synthetic IL1B-sensitized primary human DRG profile = DRG_Ctrl * 2**(IL1B_log2FC)
    # capping log2FC to [-3, +3] so authentic DRG sodium channel levels combine cleanly with acute IL1B nociceptor hyperexcitability!
    common_drg = drg_baselines.index.intersection(il1b_map.keys())
    lfc_vec = np.clip([il1b_map[g] for g in common_drg], -3.0, 3.0)
    sensitized_drg = drg_baselines.loc[common_drg, "Human_DRG_Ctrl_TPM"] * (2.0 ** lfc_vec)
    combined_drg = drg_baselines.copy()
    combined_drg["Human_DRG_IL1B_Sensitized_TPM"] = combined_drg["Human_DRG_Ctrl_TPM"]
    combined_drg.loc[common_drg, "Human_DRG_IL1B_Sensitized_TPM"] = sensitized_drg
    combined_drg.to_csv(OUT / "combined_pain_DRG_baselines_TPM.csv")
    print("Saved all preprocessed GEO pain cohorts cleanly!")


if __name__ == "__main__":
    main()
