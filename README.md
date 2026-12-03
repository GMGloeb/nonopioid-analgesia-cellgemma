# Structure-Altered Non-Psychotropic, Non-Addictive Analgesic Discovery

Standalone computational drug-design study integrating structure-based scaffold alteration, pH-aware five-target molecular docking (`AutoDock Vina v1.2.7`), four human pain/opioid/CB2 RNA-seq cohorts (NCBI GEO), and 76 deterministic local `google/cellgemma-e4b` transcriptomic perturbation experiments.

## Key Outcomes
- **Altered Scaffold Library (`24` Compounds, `0` PAINS):** Rational medicinal chemistry modifications across three core mechanisms (peripheralized low-$\mathrm{p}K_a$ MOR `ANA-NF1..3`, peripherally restricted CB2 `ANA-CB1..3`, and NaV1.8/SIGMAR1 hybrids `ANA-NV1..2`, `ANA-SG1`; SA scores `2.24–4.39`).
- **Validated 3D Target Docking:** Human `NaV1.8` (`7WE4`, native `95T` redocking symmetry-corrected RMSD = `1.036 Å`), `CB2` (`6KPF`), `CB1` (`5XR8`), fentanyl-bound `MOR` (`8EF5`, `pH 6.2` vs `pH 7.4` microstates), and `SIGMAR1` (`5HK1`).
- **Lead Candidates (`NAASI`):**
  1. **`ANA-CB3` (`NAASI = +0.920`, `TPSA = 127.07 Å²`):** Neutral `2-(methylsulfonyl)pyrimidine` replacement of olorinab's pyridine N-oxide driving DRG stress suppression (`+0.2129`) and `18,127`-gene `SCN10A` knockdown phenocopy (`r = 0.1967`).
  2. **`ANA-NF2` (`NAASI = +0.767`):** Zwitterionic `4'-carboxymethyl-phenethyl` fluorofentanyl analog reversing empirical `GSE347475` IL-1$\beta$ sensitization (`r = -0.0748`) and concordantly mimicking anti-LIF pain resolution (`r = 0.0902`, permutation `p = 0.043`).
  3. **`ANA-NV1` (`NAASI = +0.720`):** `A-803467` $\times$ `S1RA` hybrid engaging `SIGMAR1` (`-10.83 kcal/mol`), `CB2` (`-10.78 kcal/mol`, `CB2 > CB1` $\Delta\Delta G = -0.61\text{ kcal/mol}$), and `NaV1.8` (`-8.67 kcal/mol`), inducing maximal `EPHX1`/`SELENOP`/`GDF15`/`GPNMB` cytoprotection (`+0.1584`).
  4. **Central Opioid Orthogonalization:** Co-administering peripherally restricted `Suzetrigine + ANA-CB3` in human `SH-SY5Y` CNS neurons reduced central morphine (`r = 0.0084`) and fentanyl (`r = 0.0364`) transcriptome cross-signatures toward orthogonality.

## Repository Structure
- `protocols/protocol_nonopioid_analgesia.md`: Experimental design and perturbation manifest.
- `scripts/prepare_geo_pain.py`: Preprocessing and differential expression for `GSE355229`, `GSE347475`, `GSE306403`, and `GSE250616`.
- `scripts/build_pain_library.py`: PubChem curation, analog engineering, and RDKit PAINS/QED/SA audit.
- `scripts/run_pain_analgesia.py`: Deterministic 76-run `google/cellgemma-e4b` perturbation pipeline.
- `scripts/pain_post_analysis.py`: Full-genome CRISPR phenocopy, 1,000-permutation GEO validation, CNS safety divergence, and NAASI scoring.
- `scripts/plot_pain_figures.py`: Generates 300 DPI PNG and vector PDF Figures 1–4.
- `manuscript/nonopioid_analgesia_cellgemma.tex` & `.pdf`: Standalone 12-page manuscript.
- `results/` & `data/`: Docking summaries, `18,127`-gene residual `.npz` caches, processed GEO DE tables, and verified compound descriptors.
