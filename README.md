# Molecular formula annotation of tandem mass spectra by chemically constrained candidate ranking

Code, results and a ready-to-use predictor for the article *"Molecular formula annotation of tandem mass spectra by chemically constrained candidate ranking: a leakage-controlled evaluation on MassBank"* (R. El-Bacha, S. Talbi, A. Hafid, S. Rabi; submitted to *Chemometrics and Intelligent Laboratory Systems*).

**Version 1.1** adds an improved model (sub-formula annotation of fragments + learning-to-rank), a predictor that returns candidate formulas for any [M+H]+ MS/MS spectrum, and an applicability-domain check.

## What the study does

- Curates 27,059 [M+H]+ MS/MS spectra of 3,553 compounds from the MassBank library distributed by MassBank of North America (MoNA).
- Partitions the data by compound (InChIKey first block) or by Bemis–Murcko scaffold, 70/15/15, five seeds per scheme, with programmatic leakage checks.
- Shows that direct regression of atom counts behaves as a lookup of known formulas.
- Enumerates chemically valid candidate formulas (10 ppm window, integer RDBE ≥ 0, Seven Golden Rules ratios) after a simulated 3 ppm precursor error, and ranks them with and without features derived from the MS/MS spectrum.

## Results (test sets, mean ± SD over five splits per scheme)

| Model | Top-1, molecule splits | Top-1, scaffold splits | Top-5 | Top-1, formulas absent from training |
| --- | --- | --- | --- | --- |
| Ranking by mass error only | 22.5 ± 2.5 % | 20.8 ± 0.9 % | 47.0 / 45.2 % | 18.7 / 18.6 % |
| R_chem (candidate chemistry only) | 70.0 ± 3.7 % | 70.0 ± 1.8 % | 88.3 / 88.9 % | 58.4 / 61.8 % |
| R_full (article model, 1-Da binned spectrum) | 74.5 ± 3.0 % | 74.7 ± 1.3 % | 89.7 / 91.1 % | 64.0 / 67.5 % |
| **R_v2_rank (v1.1: sub-formula annotation + LambdaRank)** | **83.4 ± 2.7 %** | **83.3 ± 1.4 %** | **93.7 / 94.0 %** | **76.2 / 78.0 %** |

The v2 gain over R_full (+8.6 to +8.9 top-1 points) is significant in all ten splits (paired bootstrap over test compounds, p < 0.001). About half comes from the learning-to-rank objective and half from the sub-formula annotation of fragments; mass-defect descriptors alone add little.

## Using the predictor

The folder `predictor/` contains everything needed to annotate your own spectra (Google Colab or a local Python environment such as PyCharm). Read `predictor/MODEL_CARD.md` first: it states the intended domain, the expected performance and how to read the output.

**Intended domain:** environmental micropollutants analysed by LC-HRMS in positive mode (pesticides, pharmaceuticals, their transformation products, halogenated industrial contaminants); [M+H]+ precursor, neutral organic molecule, 70–1000 Da, elements C H N O S P F Cl Br I.

```python
import pandas as pd
from formula_predictor import train_predictor, save_predictor, load_predictor, predict_formula, annotate_mgf

# 1. train once (about 40 min on Colab) on the curated table produced by the notebook (Step 3)
df = pd.read_parquet("mona_clean_MH.parquet")
model = train_predictor(df)
save_predictor(model, "formula_predictor_v2.joblib")

# 2. annotate one spectrum ([M+H]+ precursor m/z, fragment m/z and intensities)
model = load_predictor("formula_predictor_v2.joblib")
predict_formula(model, precursor_mz=216.1010, mz=[174.0541, 132.0071], intensity=[100, 30])

# 3. annotate every spectrum of an MGF file exported from the instrument software
annotate_mgf(model, "my_spectra.mgf", "results.csv", top=5)
```

Each proposed formula comes with its mass error, RDBE, the share of fragment intensity it explains, and a domain label (**typical**, **rare** or **never seen**, according to how many training molecules share its element set). A warning is printed for spectra outside the training mass range or with fewer than three fragments. The model file is not stored in this repository: train it once with the code above (the trained model depends on the installed scikit-learn and LightGBM versions).

## Repository contents

| Folder | Content |
| --- | --- |
| `notebooks/` | `MoNA_MS2_formula_prediction.ipynb`: the complete pipeline (Google Colab), from download and curation to the final tables (Steps 1–11: article; Steps 12–13: improved model v2) |
| `predictor/` | `formula_predictor.py` (v2.1), `main.py` (local example), `requirements.txt`, `MODEL_CARD.md` |
| `results/` | Per-split result files of the article (`results_*`, `run_info_*`, tuning grids, `TABLE_2–4.csv`); v2 results in `results/v2/` (`v2b_*`) |
| `splits/` | InChIKey (first block) lists of the training, validation and test compounds of every split |
| `figures/` | Figures 1 and 2 of the article (PDF and PNG) |
| `scripts/` | `make_figs.py`: regenerates the figures from `results/` |

## Reproducing the analysis

1. Open `notebooks/MoNA_MS2_formula_prediction.ipynb` in Google Colab (*File → Upload notebook*).
2. In Step 2, set `URL` to the JSON download link of the **MassBank** library on the MoNA download page (https://mona.fiehnlab.ucdavis.edu/downloads). Download links are generated by MoNA and may change.
3. Run Steps 1 → 4, then Step 10 and Step 11 (article results, about one hour per split on a Colab CPU), and Steps 12–13 for the improved model (about two hours per split).

Results are written to `MyDrive/mona` in Google Drive. Finished splits are skipped if the session is restarted.

## Data

The raw spectra are not redistributed here. They are available from MoNA (MassBank library), under the licences attached to the individual MassBank records. The compound identifiers in `splits/` allow the exact partitions to be reconstructed.

## Software

Python 3 with RDKit, scikit-learn, LightGBM, pandas, NumPy, pyarrow, ijson and matplotlib (see `requirements.txt`).

## Licence

Code: MIT (see `LICENSE`). Result files and figures: CC BY 4.0.

## Contact

Rachid El-Bacha — rachid.elbacha@usms.ac.ma
