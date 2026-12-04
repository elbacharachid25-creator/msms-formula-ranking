# Model card — MS/MS molecular formula predictor (formula_predictor v2.1)

## What the model does
Given the high-resolution MS/MS spectrum of an unknown compound (precursor m/z of the [M+H]+ ion and its fragment peaks), the model returns a short ranked list of candidate molecular formulas. All candidates are chemically valid by construction (integer RDBE ≥ 0, Seven Golden Rules element ratios) and lie within 10 ppm of the measured neutral mass.

It is a **formula annotation tool**, not a structure identification tool: the formula narrows the search, and the structure must then be confirmed (database search, library spectra, retention time, reference standard).

## Intended domain
**Environmental micropollutants analysed by LC-HRMS in positive mode:** pesticides, pharmaceuticals, their transformation products and halogenated industrial contaminants, as encountered in non-target screening of water, wastewater and environmental samples.

| Condition | Required |
| --- | --- |
| Instrument | High-resolution MS/MS (Orbitrap, Q-TOF) |
| Ionisation | ESI or APCI, **positive mode** |
| Precursor ion | **[M+H]+** only |
| Compound | Neutral, single-component **organic** molecule |
| Neutral mass | About **70–1000 Da** (training range) |
| Elements | C, H, N, O, S, P, F, Cl, Br, I |
| Spectrum | Preferably **≥ 3 fragment peaks** |

## Out of domain (do not use, or interpret with great caution)
- [M+Na]+, [M+NH4]+ or other adducts; negative mode ([M−H]−)
- GC-MS electron-ionisation (EI) spectra, low-resolution MS/MS
- Inorganic compounds, salts, metals, organometallics
- Compounds above 1000 Da (peptides, large glycosides, lipids)
- Chemical classes absent or nearly absent from training: **PFAS** (2 molecules), **flotation reagents such as xanthates and dithiophosphates** (2 molecules)

## Training data
MassBank library distributed by MassBank of North America (MoNA), downloaded 24 November 2026: 27,059 curated experimental [M+H]+ MS/MS spectra of 3,553 compounds. Main chemical families (share of molecules): phenols 19 %, carboxylic acids 18 %, halogenated aromatics 12 %, amino acids 6 %, carbamates/ureas 4.7 %, sulfonamides 3.4 %, organophosphates 3.3 %, triazines 1.4 %. Element frequency (share of spectra): N 77 %, O 89 %, S 16 %, Cl 15 %, F 6.5 %, P 3 %, I and Br < 1 %.

## Expected performance
Measured on compounds never seen in training (10 leakage-controlled splits, simulated precursor error of 3 ppm):

| Metric | Molecule-level splits | Scaffold-level splits |
| --- | --- | --- |
| Correct formula ranked 1st | 83.4 ± 2.7 % | 83.3 ± 1.4 % |
| Correct formula in top 5 | 93.7 ± 2.2 % | 94.0 ± 0.9 % |
| Ranked 1st, formula absent from training | 76.2 ± 3.7 % | 78.0 ± 2.0 % |

Performance is lower for formulas containing P, F, Br or I (top-1 roughly 35–60 % for P and F; Br and I based on few spectra), and when the spectrum has only one or two fragments.

## How to read the output
- **rank / score** — order of preference and share of the model's score; the score is not a calibrated probability.
- **ppm_error** — candidate mass minus measured mass. If your instrument is accurate to ~1 ppm, candidates beyond ±2 ppm are unlikely.
- **fragments_explained** — share of fragment intensity explained by sub-formulas of the candidate; a correct formula usually explains most of it.
- **domain** — whether training molecules shared the candidate's element set: **typical** (≥ 20 molecules), **rare** (1–19), **never seen** (0). Treat "rare" and "never seen" proposals with more caution.
- A **WARNING** line is printed when the neutral mass is outside the training range or the spectrum has fewer than 3 fragments.

## Recommended workflow
1. Run the model and keep the top-5 formulas.
2. Filter with the precursor mass accuracy of your instrument and the MS1 isotope pattern (M+1 for carbon number; M+2 for Cl, Br, S).
3. Search the remaining formulas in PubChem, CompTox or NORMAN SusDat.
4. Confirm the structure with library spectra, retention time or a reference standard.

## Reference
R. El-Bacha, S. Talbi, A. Hafid, S. Rabi, Molecular formula annotation of tandem mass spectra by chemically constrained candidate ranking: a leakage-controlled evaluation on MassBank (submitted). Code and results: https://doi.org/10.5281/zenodo.24679426
