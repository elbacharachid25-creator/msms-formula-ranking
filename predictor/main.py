"""
main.py — use the trained formula predictor locally (PyCharm).

Project folder layout:
    formula_predictor.py
    formula_predictor.joblib      <- trained model, downloaded from Google Drive (MyDrive/mona)
    main.py
    spectrum.txt                  <- optional: your spectrum, two columns "m/z intensity"
"""
from pathlib import Path

import numpy as np

from formula_predictor import load_predictor, predict_formula

HERE = Path(__file__).parent
model = load_predictor(HERE / "formula_predictor.joblib")


def read_spectrum(path):
    """Text or CSV file with two columns: m/z and intensity (one peak per line)."""
    data = np.loadtxt(path, delimiter=None if str(path).endswith(".txt") else ",")
    return data[:, 0], data[:, 1]


if __name__ == "__main__":
    # --- Example 1: peaks typed directly (illustrative values)
    result = predict_formula(model,
                             precursor_mz=195.0877,
                             mz=[138.0662, 110.0713, 83.0604, 69.0447],
                             intensity=[100, 35, 12, 8])
    print(result.to_string(index=False))

    # --- Example 2: spectrum read from a file (uncomment and set the precursor m/z)
    # mz, intensity = read_spectrum(HERE / "spectrum.txt")
    # print(predict_formula(model, precursor_mz=195.0877, mz=mz, intensity=intensity).to_string(index=False))

    # --- Example 3: every MS/MS spectrum of an MGF file exported from the instrument software
    # from formula_predictor import annotate_mgf
    # table = annotate_mgf(model, HERE / "my_spectra.mgf", HERE / "results.csv", top=5)
    # print(table.to_string(index=False))
