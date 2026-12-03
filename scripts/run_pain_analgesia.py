"""Execute the 76 deterministic local CellGemma virtual perturbation runs for non-opioid analgesia.

Stages:
  1A (n = 24): Full 24-compound panel on Human_DRG_IL1B_Sensitized (tahoe decoder)
  1B (n = 12): 4 priority scaffolds (Suzetrigine, ANA-NV1, ANA-CB3, ANA-NF1) x 3 additional
               neural/pain contexts (Human_DRG_Ctrl, SensoryNeuron_IL1B_Sensitized, CNS_SHSY5Y_Ctrl)
  1C (n = 12): 12 target CRISPR knockdowns (rpe1 decoder) in Human_DRG_IL1B_Sensitized
  2A (n = 18): Cross-lineage CNS safety & myeloid CB2 resolution profiling across 3 contexts
               (SHSY5Y_Ctrl, SHSY5Y_Morphine, Myeloid_CB2_Inflamed) x 6 agents
  2B (n = 10): Rational non-addictive synergy combinations in Human_DRG_IL1B_Sensitized
               and paired CNS_SHSY5Y_Ctrl off-target checks
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

from huggingface_hub import hf_hub_download
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from cellgemma_engine import (  # noqa: E402
    CellGemmaLocalRunner,
    format_combo_perturbation,
    format_crispr_perturbation,
    format_drug_perturbation,
)

GEO_DIR = ROOT / "data" / "geo_processed"
LIB_CSV = ROOT / "data" / "pain_drug_library.csv"
RES_DIR = ROOT / "results"
CACHE_DIR = RES_DIR / "cache"

CRISPR_TARGETS = [
    "SCN10A",
    "SCN9A",
    "CNR2",
    "CNR1",
    "OPRM1",
    "SIGMAR1",
    "FAAH",
    "TRPV1",
    "TRPA1",
    "PTGS2",
    "CACNA2D1",
    "P2RX7",
]


def load_baselines() -> dict[str, dict[str, float]]:
    drg = pd.read_csv(GEO_DIR / "combined_pain_DRG_baselines_TPM.csv", index_col=0)
    sens = pd.read_csv(GEO_DIR / "GSE347475_sensory_neuron_baselines_TPM.csv", index_col=0)
    sh = pd.read_csv(GEO_DIR / "GSE306403_SHSY5Y_baselines_TPM.csv", index_col=0)
    cb2 = pd.read_csv(GEO_DIR / "GSE250616_myeloid_cb2_baselines_TPM.csv", index_col=0)

    return {
        "Human_DRG_IL1B_Sensitized": drg["Human_DRG_IL1B_Sensitized_TPM"].to_dict(),
        "Human_DRG_Ctrl": drg["Human_DRG_Ctrl_TPM"].to_dict(),
        "SensoryNeuron_IL1B_Sensitized": sens["SensoryNeuron_IL1B_Sensitized_TPM"].to_dict(),
        "CNS_SHSY5Y_Ctrl": sh["SHSY5Y_Ctrl_TPM"].to_dict(),
        "CNS_SHSY5Y_Morphine": sh["SHSY5Y_Morphine_TPM"].to_dict(),
        "Myeloid_CB2_Inflamed": cb2["Myeloid_Inflamed_HV_TPM"].to_dict(),
    }


def _slug(s: str) -> str:
    return "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in s)


def build_run_manifest(df_lib: pd.DataFrame, kg_sentences: dict[str, str]) -> list[dict]:
    lib_map = df_lib.set_index("drug_id").to_dict(orient="index")
    manifest: list[dict] = []

    def drug_prompt(drug_id: str, conc_override: float | None = None) -> str:
        info = lib_map[drug_id]
        conc = conc_override if conc_override is not None else float(info["conc_um"])
        return format_drug_perturbation(drug_id, str(info["smiles"]), conc)

    # Stage 1A (24 runs): Full 24-compound screen on Human_DRG_IL1B_Sensitized
    for _, row in df_lib.iterrows():
        did = str(row["drug_id"])
        manifest.append({
            "run_id": f"S1A_DRG_{_slug(did)}",
            "stage": "1A_DRG_Sensitized_Screen",
            "context": "Human_DRG_IL1B_Sensitized",
            "dataset": "tahoe",
            "agent": did,
            "class": row["class"],
            "perturbation_text": drug_prompt(did),
        })

    # Stage 1B (12 runs): 4 priority scaffolds across 3 extra contexts
    stage1b_agents = ["Suzetrigine", "ANA-NV1", "ANA-CB3", "ANA-NF1"]
    stage1b_contexts = ["Human_DRG_Ctrl", "SensoryNeuron_IL1B_Sensitized", "CNS_SHSY5Y_Ctrl"]
    for ctx in stage1b_contexts:
        for did in stage1b_agents:
            manifest.append({
                "run_id": f"S1B_{_slug(ctx)}_{_slug(did)}",
                "stage": "1B_Neural_Replication",
                "context": ctx,
                "dataset": "tahoe",
                "agent": did,
                "class": lib_map[did]["class"],
                "perturbation_text": drug_prompt(did),
            })

    # Stage 1C (12 runs): 12 target CRISPR KDs in Human_DRG_IL1B_Sensitized (rpe1 decoder)
    for gene in CRISPR_TARGETS:
        manifest.append({
            "run_id": f"S1C_CRISPR_{gene}",
            "stage": "1C_CRISPR_Anchors",
            "context": "Human_DRG_IL1B_Sensitized",
            "dataset": "rpe1",
            "agent": f"CRISPR_{gene}",
            "class": "CRISPR_KD",
            "perturbation_text": format_crispr_perturbation(gene, kg_sentences),
        })

    # Stage 2A (18 runs): Cross-lineage selectivity & CNS safety (6 agents x 3 contexts)
    # Note CNS_SHSY5Y_Ctrl already covers Suzetrigine, ANA-NV1, ANA-CB3, ANA-NF1 in S1B,
    # so for SHSY5Y_Ctrl we run 6 distinct agents: Fentanyl, Morphine, Oliceridine, Delta-9-THC, ANA-NF2, ANA-SG1;
    # and across CNS_SHSY5Y_Morphine & Myeloid_CB2_Inflamed we run 6 key agents x 2 = 12 (total 18!).
    s2a_sh_ctrl = ["Fentanyl", "Morphine", "Oliceridine", "Delta-9-THC", "ANA-NF2", "ANA-SG1"]
    for did in s2a_sh_ctrl:
        manifest.append({
            "run_id": f"S2A_CNS_Ctrl_{_slug(did)}",
            "stage": "2A_CrossLineage_Selectivity",
            "context": "CNS_SHSY5Y_Ctrl",
            "dataset": "tahoe",
            "agent": did,
            "class": lib_map[did]["class"],
            "perturbation_text": drug_prompt(did),
        })

    s2a_morph_myeloid = ["Suzetrigine", "ANA-NV1", "ANA-CB3", "ANA-NF1", "Fentanyl", "JWH-133"]
    for ctx in ["CNS_SHSY5Y_Morphine", "Myeloid_CB2_Inflamed"]:
        for did in s2a_morph_myeloid:
            manifest.append({
                "run_id": f"S2A_{_slug(ctx)}_{_slug(did)}",
                "stage": "2A_CrossLineage_Selectivity",
                "context": ctx,
                "dataset": "tahoe",
                "agent": did,
                "class": lib_map[did]["class"],
                "perturbation_text": drug_prompt(did),
            })

    # Stage 2B (10 runs): Rational non-addictive multi-target combinations (8 in Sensitized DRG + 2 CNS checks)
    combos_drg = [
        ("Suzetrigine + ANA-CB3", "Suzetrigine", "ANA-CB3"),
        ("ANA-NV1 + ANA-CB3", "ANA-NV1", "ANA-CB3"),
        ("ANA-NV2 + ANA-CB3", "ANA-NV2", "ANA-CB3"),
        ("Suzetrigine + S1RA", "Suzetrigine", "S1RA"),
        ("ANA-CB3 + PF-04457845", "ANA-CB3", "PF-04457845"),
        ("ANA-NF1 + S1RA", "ANA-NF1", "S1RA"),
        ("ANA-NV1 + ANA-NF1", "ANA-NV1", "ANA-NF1"),
        ("Olorinab + Suzetrigine", "Olorinab", "Suzetrigine"),
    ]
    for label, a, b in combos_drg:
        manifest.append({
            "run_id": f"S2B_DRG_{_slug(label)}",
            "stage": "2B_Combination_Pharmacology",
            "context": "Human_DRG_IL1B_Sensitized",
            "dataset": "tahoe",
            "agent": label,
            "class": "Combination_DRG",
            "perturbation_text": format_combo_perturbation([drug_prompt(a), drug_prompt(b)]),
        })

    combos_cns = [
        ("Suzetrigine + ANA-CB3", "Suzetrigine", "ANA-CB3"),
        ("ANA-NV1 + ANA-CB3", "ANA-NV1", "ANA-CB3"),
    ]
    for label, a, b in combos_cns:
        manifest.append({
            "run_id": f"S2B_CNS_{_slug(label)}",
            "stage": "2B_Combination_Pharmacology",
            "context": "CNS_SHSY5Y_Ctrl",
            "dataset": "tahoe",
            "agent": label,
            "class": "Combination_CNS_Check",
            "perturbation_text": format_combo_perturbation([drug_prompt(a), drug_prompt(b)]),
        })

    assert len(manifest) == 76, f"Expected 76 runs, got {len(manifest)}"
    return manifest


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    df_lib = pd.read_csv(LIB_CSV)
    baselines = load_baselines()
    kg_path = hf_hub_download("google/cellgemma-e4b", "kg_sentences.json", local_files_only=True)
    with open(kg_path) as f:
        kg_sentences = json.load(f)
    manifest = build_run_manifest(df_lib, kg_sentences)

    print(f"Loaded {len(df_lib)} compounds, {len(baselines)} biological contexts, and {len(manifest)} planned CellGemma runs.")
    stage_counts = pd.Series([m["stage"] for m in manifest]).value_counts().sort_index()
    print(stage_counts.to_string())

    if args.dry_run:
        print("\nSample prompts (first & last 3):")
        for m in manifest[:3] + manifest[-3:]:
            print(f"  [{m['run_id']}] ({m['context']}, {m['dataset']}) -> {m['perturbation_text']}")
        print("DRY RUN OK.")
        return

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    runner = CellGemmaLocalRunner()

    # Pre-build context baselines once per (context, dataset)
    target_sums = {"tahoe": 2200.0, "rpe1": 12800.0, "k562": 12800.0}
    ctx_cache: dict[tuple[str, str], tuple[list[str], np.ndarray, np.ndarray]] = {}
    for m in manifest:
        key = (m["context"], m["dataset"])
        if key not in ctx_cache:
            tsum = target_sums.get(m["dataset"], 2200.0)
            ctx_cache[key] = runner.build_custom_control(m["dataset"], baselines[m["context"]], target_sum=tsum)

    records = []
    t0 = time.time()
    for idx, m in enumerate(manifest, 1):
        out_npz = CACHE_DIR / f"{m['run_id']}.npz"
        if out_npz.exists():
            print(f"[{idx:02d}/{len(manifest)}] CACHED {m['run_id']}")
        else:
            genes, ctrl_expr, baseline = ctx_cache[(m["context"], m["dataset"])]
            t_run = time.time()
            res = runner.predict(
                dataset=m["dataset"],
                perturbation_text=m["perturbation_text"],
                genes=genes,
                ctrl_expr=ctrl_expr,
                baseline=baseline,
                temperature=0.0,
                max_new_tokens=512,
                seed=42,
            )
            np.savez_compressed(
                out_npz,
                dataset=np.array(m["dataset"]),
                lfc=res["pred_lfc"].astype(np.float32),
                pred_expr=res["pred_expr"].astype(np.float32),
                residual=res["residual_vec"].astype(np.float32),
            )
            dt = time.time() - t_run
            lfc = res["pred_lfc"]
            print(
                f"[{idx:02d}/{len(manifest)}] {m['run_id']} ({dt:.1f}s) | "
                f"up(>0.25)={(lfc > 0.25).sum()} down(<-0.25)={(lfc < -0.25).sum()} | "
                f"n_up={len(res['up_genes'])} n_dn={len(res['down_genes'])}"
            )

        records.append({
            "run_id": m["run_id"],
            "stage": m["stage"],
            "context": m["context"],
            "dataset": m["dataset"],
            "agent": m["agent"],
            "class": m["class"],
            "prompt_sha256": hashlib.sha256(m["perturbation_text"].encode()).hexdigest()[:16],
            "cache_file": str(out_npz.relative_to(ROOT)),
        })

    pd.DataFrame(records).to_csv(RES_DIR / "run_manifest.csv", index=False)
    print(f"\nCompleted {len(manifest)} runs in {time.time() - t0:.1f}s. Saved results/run_manifest.csv")


if __name__ == "__main__":
    main()
