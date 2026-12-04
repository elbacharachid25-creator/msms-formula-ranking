"""
formula_predictor.py  (version 2.0: sub-formula annotation + learning-to-rank, model "R_v2_rank")
Molecular formula annotation of [M+H]+ MS/MS spectra by chemically constrained candidate ranking.

Final model of the study "Molecular formula annotation of tandem mass spectra by chemically
constrained candidate ranking" (El-Bacha, Talbi, Hafid, Rabi).

Scope of validity (same as the study):
  - positive mode, [M+H]+ precursor, high-resolution MS2 spectrum
  - neutral, single-component organic molecule, neutral mass <= 1000 Da
  - elements C, H, N, O, S, P, F, Cl, Br, I

Usage (Google Colab):
    from formula_predictor import train_predictor, save_predictor, load_predictor, predict_formula
    model = train_predictor(df)                      # df = curated table (mona_clean_MH.parquet)
    save_predictor(model, "/content/drive/MyDrive/mona/formula_predictor.joblib")
    model = load_predictor("/content/drive/MyDrive/mona/formula_predictor.joblib")
    predict_formula(model, precursor_mz=195.0877, mz=[...], intensity=[...])
    annotate_mgf(model, "my_spectra.mgf", "results.csv")    # batch: many spectra from an MGF file

Intended domain: environmental micropollutants analysed by LC-HRMS in positive mode (pesticides,
pharmaceuticals, their transformation products, halogenated industrial contaminants). Each proposed
formula is labelled "typical", "rare" or "never seen" according to how many training molecules share
its element set; a warning is printed for spectra outside the training mass range or with < 3 fragments.
A model trained with version 2.0 can be upgraded without retraining:  model = add_domain(model, df)
"""
import itertools
import re
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
try:
    import lightgbm as lgb
except ImportError as err:
    raise ImportError("Install LightGBM first:  pip install lightgbm") from err
from sklearn.model_selection import GroupKFold

# ----------------------------------------------------------------------------- constants
ELEMS = ["C", "H", "N", "O", "S", "P", "F", "Cl", "Br", "I"]
HET = ["N", "O", "S", "P", "F", "Cl", "Br", "I"]
HET_IDX = [ELEMS.index(e) for e in HET]
MASS = {"C": 12.0, "H": 1.00782503207, "N": 14.0030740048, "O": 15.99491461956, "S": 31.97207100,
        "P": 30.97376163, "F": 18.99840322, "Cl": 34.96885268, "Br": 78.9183371, "I": 126.904473}
MASS_VEC = np.array([MASS[e] for e in ELEMS])
PROTON = 1.007276
CAPS = {"C": 70, "H": 140, "N": 10, "O": 20, "S": 3, "P": 3, "F": 9, "Cl": 6, "Br": 2, "I": 3}
MAX_MASS = 1000.0

LOSSES = {"H2O": {"H": 2, "O": 1}, "NH3": {"N": 1, "H": 3}, "CO": {"C": 1, "O": 1}, "CO2": {"C": 1, "O": 2},
          "HCN": {"H": 1, "C": 1, "N": 1}, "HCl": {"H": 1, "Cl": 1}, "HF": {"H": 1, "F": 1},
          "HBr": {"H": 1, "Br": 1}, "HI": {"H": 1, "I": 1}, "H2S": {"H": 2, "S": 1},
          "SO2": {"S": 1, "O": 2}, "SO3": {"S": 1, "O": 3}, "H3PO4": {"H": 3, "P": 1, "O": 4}}
LOSS_COMP = np.array([[d.get(e, 0) for e in ELEMS] for d in LOSSES.values()])
LOSS_MASS = LOSS_COMP @ MASS_VEC
LOSS_TOL = 0.005

ELEM_COLS = [f"n_{e}" for e in ELEMS]
CHEM_FEATS = ["abs_ppm", "ppm", "ppm_rank", "n_cands", "mass", "RDBE",
              "H_C", "N_C", "O_C", "S_C", "P_C", "F_C", "Cl_C", "Br_C", "I_C", "hetero_C"] + ELEM_COLS
SPEC_FEATS = [f"p_{e}" for e in HET] + ["ll_presence", "loss_support", "loss_conflict", "n_peaks"]
SUB_COLS = ["sub_expl_int", "sub_expl_frac", "sub_n_unexpl", "sub_base_expl", "sub_n_decomposable"]
DEF_COLS = ["def_base", "def_wmean", "def_min", "def_max", "rdef_min", "rdef_wmean", "def_loss_base", "n_heavy_def"]
FEATS = CHEM_FEATS + SPEC_FEATS + SUB_COLS + DEF_COLS
TOPN_PEAKS = 15
FRAG_TOL_PPM, FRAG_TOL_ABS = 10.0, 0.002


# ----------------------------------------------------------------------------- helpers
def formula_counts(formula):
    c = dict.fromkeys(ELEMS, 0)
    for el, n in re.findall(r"([A-Z][a-z]?)(\d*)", formula):
        if el not in c:
            return None
        c[el] += int(n) if n else 1
    return [c[e] for e in ELEMS]


def counts_to_formula(row):
    """Hill notation: C, H, then the other elements alphabetically."""
    parts = []
    for e in ["C", "H"] + sorted(e for e in ELEMS if e not in ("C", "H")):
        n = int(row[ELEMS.index(e)])
        if n:
            parts.append(e if n == 1 else f"{e}{n}")
    return "".join(parts)


def clean_peaks(mz, intensity, min_rel=0.005):
    mz, it = np.asarray(mz, float), np.asarray(intensity, float)
    keep = it >= min_rel * it.max()
    return mz[keep], it[keep]


def spectrum_vector(mz, intensity, precursor_mz, M, max_mz=1000, max_loss=200):
    """[M, mass defect, 1-Da binned fragments (0-999), 1-Da binned neutral losses (0-199)]."""
    it = np.sqrt(np.asarray(intensity, float))
    it = it / it.max()
    frag, loss = np.zeros(max_mz), np.zeros(max_loss)
    for m, i in zip(mz, it):
        if m < max_mz:
            frag[int(m)] = max(frag[int(m)], i)
        l = int(round(precursor_mz - m))
        if 1 <= l < max_loss:
            loss[l] = max(loss[l], i)
    return np.concatenate([[M, M - round(M)], frag, loss])


def top_peaks(mz, intensity, precursor_mz):
    mz, it = np.asarray(mz, float), np.asarray(intensity, float)
    keep = mz < precursor_mz - 0.5                 # the precursor peak carries no information
    mz, it = mz[keep], it[keep]
    o = np.argsort(-it)[:TOPN_PEAKS]
    return mz[o], (it[o] / it[o].sum() if len(o) else it[o])


def defect_features(mz, intensity, precursor_mz):
    """Mass-defect descriptors of the fragments (lost by 1-Da binning)."""
    mz, w = top_peaks(mz, intensity, precursor_mz)
    if len(mz) == 0:
        return np.zeros(len(DEF_COLS))
    d = mz - np.round(mz)
    rel = d / mz * 1000
    loss = precursor_mz - mz
    dl = loss - np.round(loss)
    return np.array([d[0], (w * d).sum(), d.min(), d.max(), rel.min(), (w * rel).sum(),
                     dl[0], float((rel < -0.1).sum())])


def detected_losses(mz, precursor_mz):
    l = precursor_mz - np.asarray(mz, float)
    return (np.abs(l[:, None] - LOSS_MASS[None, :]) <= LOSS_TOL).any(0)


# ----------------------------------------------------------------------------- candidates
class CandidateGenerator:
    def __init__(self, bounds, tol_ppm=10.0):
        self.bounds, self.tol_ppm = bounds, tol_ppm
        het = np.array(list(itertools.product(*[range(bounds[e] + 1) for e in HET])), dtype=np.int16)
        hm = het @ np.array([MASS[e] for e in HET])
        keep = hm <= MAX_MASS
        order = np.argsort(hm[keep])
        self.het, self.het_mass = het[keep][order], hm[keep][order]
        c = np.arange(1, bounds["C"] + 1)
        h = np.arange(0, bounds["H"] + 1)
        self.ch_c, self.ch_h = np.repeat(c, len(h)), np.tile(h, len(c))
        self.ch_mass = self.ch_c * MASS["C"] + self.ch_h * MASS["H"]
        c0 = np.arange(0, bounds["C"] + 1)
        self.ch0_c, self.ch0_h = np.repeat(c0, len(h)), np.tile(h, len(c0))
        self.ch0_mass = self.ch0_c * MASS["C"] + self.ch0_h * MASS["H"]

    def _lookup(self, m, tol, ch_c, ch_h, ch_mass):
        target = m - ch_mass
        lo = np.searchsorted(self.het_mass, target - tol, "left")
        hi = np.searchsorted(self.het_mass, target + tol, "right")
        n = hi - lo
        sel = np.nonzero(n > 0)[0]
        if len(sel) == 0:
            return np.zeros((0, len(ELEMS)), np.int16)
        reps = n[sel]
        pair = np.repeat(sel, reps)
        start = np.repeat(lo[sel], reps)
        offs = np.arange(reps.sum()) - np.repeat(np.cumsum(reps) - reps, reps)
        comp = np.zeros((len(pair), len(ELEMS)), np.int16)
        comp[:, 0], comp[:, 1] = ch_c[pair], ch_h[pair]
        comp[:, HET_IDX] = self.het[start + offs]
        return comp

    def decompose_fragment(self, m, cmax):
        """Neutral sub-formulas (C >= 0) within tolerance of m, element-wise <= cmax."""
        tol = max(m * FRAG_TOL_PPM * 1e-6, FRAG_TOL_ABS)
        comp = self._lookup(m, tol, self.ch0_c, self.ch0_h, self.ch0_mass)
        comp = comp[(comp <= cmax).all(1)]
        if len(comp):
            cf = comp.astype(float)
            rdbe = cf[:, 0] + 1 + (cf[:, 2] + cf[:, 5]) / 2 - (cf[:, 1] + cf[:, 6:].sum(1)) / 2
            comp = comp[rdbe >= -0.5]
        return comp

    @staticmethod
    def golden_rules(comp):
        C, H = comp[:, 0].astype(float), comp[:, 1].astype(float)
        N, O, S, P, F, Cl, Br, I = [comp[:, ELEMS.index(e)].astype(float) for e in HET]
        rdbe = C + 1 + (N + P) / 2 - (H + F + Cl + Br + I) / 2
        ok = (rdbe >= 0) & (np.abs(rdbe - np.round(rdbe)) < 1e-6)
        ok &= (H / C >= 0.2) & (H / C <= 3.1) & (N / C <= 1.3) & (O / C <= 1.2) & (P / C <= 0.3) \
              & (S / C <= 0.8) & (F / C <= 1.5) & (Cl / C <= 0.8) & (Br / C <= 0.8) & (I / C <= 0.8)
        return ok, rdbe

    def __call__(self, M):
        comp = self._lookup(M, M * self.tol_ppm * 1e-6, self.ch_c, self.ch_h, self.ch_mass)
        if len(comp) == 0:
            return comp, np.zeros(0)
        ok, _ = self.golden_rules(comp)
        comp = comp[ok]
        ppm = (M - comp @ MASS_VEC) / M * 1e6
        return comp, ppm


def subformula_features(gen, comp, mz, intensity, precursor_mz):
    """Per candidate: how well its sub-formulas explain the most intense fragment peaks."""
    out = np.zeros((len(comp), len(SUB_COLS)), np.float32)
    mz, w = top_peaks(mz, intensity, precursor_mz)
    if len(comp) == 0 or len(mz) == 0:
        return out
    cmax = comp.max(0)
    E = np.zeros((len(comp), len(mz)), bool)
    n_dec = 0
    for k, m in enumerate(mz):
        F = gen.decompose_fragment(m - PROTON, cmax)
        if len(F) == 0:
            continue
        n_dec += 1
        for a in range(0, len(F), 2000):
            E[:, k] |= (F[None, a:a + 2000, :] <= comp[:, None, :]).all(2).any(1)
    out[:, 0], out[:, 1], out[:, 2], out[:, 3], out[:, 4] = E @ w, E.mean(1), len(mz) - E.sum(1), E[:, 0], n_dec
    return out


def candidate_table(comp, ppm, n_total, p_presence, loss_det, n_peaks, sub=None, defect=None):
    """Feature table of the candidates of ONE spectrum (same features as R_full in the study)."""
    cf = comp.astype(float)
    C = cf[:, 0]
    _, rdbe = CandidateGenerator.golden_rules(comp)
    has = comp[:, HET_IDX] > 0
    p = np.clip(p_presence, 1e-4, 1 - 1e-4)
    contained = (comp[:, None, :] >= LOSS_COMP[None, :, :]).all(2)
    det = np.asarray(loss_det)[None, :]
    t = pd.DataFrame(cf, columns=ELEM_COLS)
    t["ppm"], t["abs_ppm"] = ppm, np.abs(ppm)
    t["ppm_rank"], t["n_cands"] = np.arange(len(comp)), n_total
    t["mass"], t["RDBE"] = cf @ MASS_VEC, rdbe
    for e in ["H", "N", "O", "S", "P", "F", "Cl", "Br", "I"]:
        t[f"{e}_C"] = cf[:, ELEMS.index(e)] / C
    t["hetero_C"] = cf[:, 2:].sum(1) / C
    for k, e in enumerate(HET):
        t[f"p_{e}"] = p[k]
    t["ll_presence"] = np.where(has, np.log(p), np.log(1 - p)).sum(1)
    t["loss_support"] = (contained & det).sum(1)
    t["loss_conflict"] = (~contained & det).sum(1)
    t["n_peaks"] = n_peaks
    if sub is not None:
        t[SUB_COLS] = sub
    if defect is not None:
        t[DEF_COLS] = np.repeat(np.asarray(defect)[None, :], len(comp), 0)
    return t.astype(np.float32)


def _presence_model(seed):
    return RandomForestClassifier(n_estimators=200, max_features="sqrt", min_samples_leaf=2,
                                  n_jobs=-1, random_state=seed)


def _presence_proba(model, X):
    out = []
    for p, cls in zip(model.predict_proba(X), model.classes_):
        cls = list(cls)
        out.append(p[:, cls.index(1)] if 1 in cls else np.zeros(len(X)))
    return np.column_stack(out)


# ----------------------------------------------------------------------------- training
def train_predictor(df, noise_ppm=3.0, top_k=1000, seed=42,
                    ranker_params=None, verbose=True):
    """
    Trains the final model on ALL curated spectra (no test set: the study already measured performance).
    df columns: inchikey14, formula, precursor_mz, mz (list), intensity (list)  -> mona_clean_MH.parquet
    """
    ranker_params = ranker_params or {"learning_rate": 0.05, "num_leaves": 31}
    t0 = time.time()
    log = (lambda *a: print(f"[{time.time() - t0:6.0f} s]", *a)) if verbose else (lambda *a: None)
    df = df.reset_index(drop=True)
    Y = np.array([formula_counts(f) for f in df.formula])
    groups = df.inchikey14.values

    bounds = {e: int(min(CAPS[e], Y[:, k].max())) for k, e in enumerate(ELEMS)}
    gen = CandidateGenerator(bounds)
    log("element bounds:", bounds, "| heteroatom combinations:", len(gen.het))

    rng = np.random.default_rng(seed)
    prec_obs = df.precursor_mz.values * (1 + rng.normal(0, noise_ppm, len(df)) * 1e-6)
    M_obs = prec_obs - PROTON

    DEF = np.stack([defect_features(r.mz, r.intensity, r.precursor_mz) for r in df.itertuples()])
    XP = np.stack([spectrum_vector(r.mz, r.intensity, r.precursor_mz, M_obs[i])
                   for i, r in enumerate(df.itertuples())])
    XP = np.column_stack([XP, DEF])
    YP = (Y[:, HET_IDX] > 0).astype(int)
    loss_det = np.stack([detected_losses(r.mz, r.precursor_mz) for r in df.itertuples()])
    n_peaks = df.mz.map(len).values
    log("spectra encoded:", XP.shape)

    # out-of-fold presence probabilities for the ranker's training rows
    P = np.zeros((len(df), len(HET)))
    for k, (a, b) in enumerate(GroupKFold(n_splits=5).split(XP, groups=groups)):
        P[b] = _presence_proba(_presence_model(seed).fit(XP[a], YP[a]), XP[b])
        log(f"presence classifier, out-of-fold {k + 1}/5")
    presence = _presence_model(seed).fit(XP, YP)
    log("presence classifier fitted on all spectra")

    blocks, labels = [], []
    for i in range(len(df)):
        comp, ppm = gen(M_obs[i])
        if len(comp) == 0:
            continue
        o = np.argsort(np.abs(ppm))[:top_k]
        r = df.iloc[i]
        sub = subformula_features(gen, comp[o], r.mz, r.intensity, r.precursor_mz)
        t = candidate_table(comp[o], ppm[o], len(comp), P[i], loss_det[i], n_peaks[i], sub, DEF[i])
        blocks.append(t)
        labels.append((comp[o] == Y[i]).all(1))
        if i % 5000 == 0:
            log(f"candidates {i}/{len(df)}")
    rows = pd.concat(blocks, ignore_index=True)
    y = np.concatenate(labels)
    log("candidate rows:", len(rows), "| true formulas covered:", int(y.sum()))

    groups_sizes = np.array([len(l) for l in labels])
    ranker = lgb.LGBMRanker(objective="lambdarank", n_estimators=300, random_state=seed, verbose=-1,
                            lambdarank_truncation_level=10, **ranker_params)
    ranker.fit(rows[FEATS], y.astype(int), group=groups_sizes)
    log("ranker fitted")
    return {"bounds": bounds, "presence": presence, "ranker": ranker, "top_k": top_k,
            "tol_ppm": gen.tol_ppm, "version": "2.1", "domain": build_domain(df)}


def save_predictor(model, path):
    joblib.dump(model, path, compress=3)


def load_predictor(path):
    return joblib.load(path)


# ----------------------------------------------------------------------------- applicability domain
DOMAIN_TEXT = ("Intended domain: environmental micropollutants analysed by LC-HRMS in positive mode "
               "(pesticides, pharmaceuticals, their transformation products, halogenated industrial contaminants); "
               "[M+H]+ precursor, neutral organic molecule, 70-1000 Da, elements C H N O S P F Cl Br I.")


def element_key(counts):
    """Element set of a formula, e.g. 'C,H,Cl,N,O' (the 'composition class')."""
    return ",".join(e for k, e in enumerate(ELEMS) if counts[k] > 0)


def build_domain(df):
    """Describes the training domain: mass range and how many training MOLECULES share each element set."""
    mols = df.drop_duplicates("inchikey14")
    keys = pd.Series([element_key(formula_counts(f)) for f in mols.formula]).value_counts()
    M = mols.precursor_mz.values - PROTON
    return {"element_sets": keys.to_dict(), "n_molecules": int(len(mols)),
            "mass_min": float(M.min()), "mass_max": float(M.max())}


def add_domain(model, df):
    """Attaches the domain description to a trained model (no retraining needed)."""
    model["domain"] = build_domain(df)
    return model


def domain_label(n):
    return "typical" if n >= 20 else ("rare" if n >= 1 else "never seen")


# ----------------------------------------------------------------------------- prediction
_GEN_CACHE = {}


def predict_formula(model, precursor_mz, mz, intensity, top=5, warn=True):
    """
    Ranks candidate formulas for one [M+H]+ MS/MS spectrum.
    precursor_mz : measured m/z of the [M+H]+ precursor
    mz, intensity: fragment peaks (any intensity scale)
    Returns a table of the `top` best candidates with their score (share of the total score).
    """
    key = tuple(sorted(model["bounds"].items()))
    if key not in _GEN_CACHE:
        _GEN_CACHE[key] = CandidateGenerator(model["bounds"], model["tol_ppm"])
    gen = _GEN_CACHE[key]

    mz, it = clean_peaks(mz, intensity)
    if len(mz) == 0:
        raise ValueError("No fragment peak given.")
    M = precursor_mz - PROTON
    dom = model.get("domain")
    notes = []
    if dom and not (dom["mass_min"] - 5 <= M <= dom["mass_max"] + 5):
        notes.append(f"neutral mass {M:.2f} Da is outside the training range "
                     f"({dom['mass_min']:.0f}-{dom['mass_max']:.0f} Da)")
    n_frag = int((mz < precursor_mz - 0.5).sum())
    if n_frag < 3:
        notes.append(f"only {n_frag} fragment peak(s): the spectrum may not separate the candidates")
    if warn and notes:
        print("WARNING - " + "; ".join(notes) + ".")
    comp, ppm = gen(M)
    if len(comp) == 0:
        return pd.DataFrame(columns=["rank", "formula", "neutral_mass", "ppm_error", "RDBE", "score"])
    o = np.argsort(np.abs(ppm))[:model["top_k"]]
    comp, ppm = comp[o], ppm[o]

    defect = defect_features(mz, it, precursor_mz)
    x = np.concatenate([spectrum_vector(mz, it, precursor_mz, M), defect])[None, :]
    p = _presence_proba(model["presence"], x)[0]
    sub = subformula_features(gen, comp, mz, it, precursor_mz)
    t = candidate_table(comp, ppm, len(o), p, detected_losses(mz, precursor_mz), len(mz), sub, defect)
    raw = model["ranker"].predict(t[FEATS])
    s = np.exp(raw - raw.max())                    # softmax over the candidates of this spectrum
    best = np.argsort(-s)[:top]
    return pd.DataFrame({
        "rank": np.arange(1, len(best) + 1),
        "formula": [counts_to_formula(comp[j]) for j in best],
        "neutral_mass": np.round(comp[best] @ MASS_VEC, 5),
        "ppm_error": np.round(ppm[best], 2),
        "RDBE": t["RDBE"].values[best],
        "fragments_explained": np.round(sub[best, 0], 2),
        "score": np.round(s[best] / s.sum(), 3),
        **({"composition": [element_key(comp[j]) for j in best],
            "training_molecules_same_elements": [dom["element_sets"].get(element_key(comp[j]), 0) for j in best],
            "domain": [domain_label(dom["element_sets"].get(element_key(comp[j]), 0)) for j in best]}
           if dom else {}),
    })


# ----------------------------------------------------------------------------- batch annotation
def read_mgf(path):
    """Reads an MGF file (MSConvert, MZmine, MS-DIAL...). Yields (title, precursor_mz, mz, intensity)."""
    title, prec, peaks = None, None, []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line == "BEGIN IONS":
                title, prec, peaks = None, None, []
            elif line == "END IONS":
                if prec is not None and peaks:
                    p = np.array(peaks, float)
                    yield title, prec, p[:, 0], p[:, 1]
            elif line.upper().startswith("PEPMASS="):
                prec = float(line.split("=", 1)[1].split()[0])
            elif line.upper().startswith("TITLE="):
                title = line.split("=", 1)[1]
            elif line and line[0].isdigit():
                parts = line.split()
                if len(parts) >= 2:
                    peaks.append((float(parts[0]), float(parts[1])))


def annotate_mgf(model, mgf_path, out_csv, top=5):
    """Annotates every spectrum of an MGF file ([M+H]+ precursors) and writes the top candidates to a CSV."""
    rows = []
    for n, (title, prec, mz, it) in enumerate(read_mgf(mgf_path), 1):
        try:
            res = predict_formula(model, prec, mz, it, top=top, warn=False)
        except ValueError:
            continue
        res.insert(0, "precursor_mz", prec)
        res.insert(0, "spectrum", title or f"spectrum_{n}")
        rows.append(res)
    out = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()
    out.to_csv(out_csv, index=False)
    return out
