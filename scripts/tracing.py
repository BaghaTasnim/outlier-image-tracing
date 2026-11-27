"""
tracing.py : logique de traçage (module à importer par le dashboard et par l'évaluation).

Contrat avec le reste de l'équipe
---------------------------------
  trace_day(feat, day)                     -> dict   (outlier de C1 : une journée)
  trace_group(feat, column, value)         -> dict   (outlier de C3 : un groupe, ex. une caméra)
Les deux renvoient :
  verdict  : "cause_found" ou "no_single_cause"
  ranked   : DataFrame [image_id, score], triée, la plus responsable en premier
  selected : liste d'image_id retenues comme « cause »  (vide si pas de cause unique)
  reason   : une phrase pour l'affichage
  summary  : phrases inter-vues (ce que partagent les images retenues)

Trois motifs de traçage : appartenance (membership), contribution (classement), inter-vues (summary).

Méthode pour une journée (aucune vérité terrain n'est utilisée)
  1. Référence = images des jours NON signalés. Chaque image est standardisée par rapport aux images
     de la MÊME caméra (brightness, contrast, log10 blur_score).
  2. Direction du décalage = moyenne des z-scores de la journée. Score d'une image = sa projection
     sur cette direction (plus il est haut, plus l'image va dans le sens de l'écart).
  3. Groupe retenu : images dont le score dépasse le 95e percentile des images de référence. Statistique « écart » : moyenne des k images les mieux classées moins moyenne des autres
     (maximum sur plusieurs k). Comparée à 1000 journées aléatoires tirées de la référence
     (test de permutation). p petit -> un sous-ensemble se démarque -> « cause_found ».
     p grand -> le décalage est diffus -> « no_single_cause ».
"""

from math import comb

import numpy as np
import pandas as pd

FEATURES = ["brightness", "contrast", "log_blur"]
K_FRACTIONS = (0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50)
MIN_CAMERA_IMAGES = 30

TEXT = {  # textes d'affichage : à traduire ici si besoin
    "found": "{day}: {stat} is {direction} ({value:.1f} vs {ref:.1f} usual). {k} of {n} images carry the shift "
             "(p = {p:.3f}, {conf} confidence).",
    "none": "{day}: {stat} is {direction} ({value:.1f} vs {ref:.1f} usual), but no small set of images "
            "explains it (p = {p:.2f}). The shift is spread across the day: no single cause.",
    "group": "{n} images with {column} = {value}: median {stat} {med:.2f} vs {med_rest:.2f} for the others "
             "(effect size {effect:+.2f}).",
}


def prepare(feat: pd.DataFrame) -> pd.DataFrame:
    f = feat.copy()
    f["log_blur"] = np.log10(f["blur_score"].clip(lower=1e-3))
    return f


# ----------------------------------------------------------------------
# Détection des outliers
# ----------------------------------------------------------------------
def daily_series(feat: pd.DataFrame, stat: str = "brightness") -> pd.Series:
    return feat.groupby("upload_date")[stat].mean()


def quartiles(series: pd.Series):
    """Q1 et Q3 selon la méthode du cours (chapitre 2) : médiane de chaque moitié, médiane exclue.
    Exemple 2, 3, ..., 11, 40 : Q1 = 4 et Q3 = 10 (numpy method="weibull" = QUARTILE.EXC d'Excel)."""
    q1, q3 = np.quantile(series.astype(float).to_numpy(), [0.25, 0.75], method="weibull")
    return float(q1), float(q3)


def iqr_fences(series: pd.Series, k: float = 1.5):
    """Clôtures de Tukey : (Q1 - k x IQR, Q3 + k x IQR). Exemple du cours : (-5, 19)."""
    q1, q3 = quartiles(series)
    iqr = q3 - q1
    return q1 - k * iqr, q3 + k * iqr


def flag_outliers(series: pd.Series, method: str = "iqr", k: float = 1.5, z_threshold: float = 3.5) -> pd.DataFrame:
    """IQR (méthode principale, clôtures à k x IQR) ou z-score robuste (comparaison)."""
    s = series.astype(float)
    if method == "iqr":
        q1, q3 = quartiles(s)
        iqr = q3 - q1
        lo, hi = q1 - k * iqr, q3 + k * iqr
        flagged = (s < lo) | (s > hi)
        score = np.where(s < lo, (lo - s) / iqr, np.where(s > hi, (s - hi) / iqr, 0.0))
    elif method == "rz":
        med = s.median()
        mad = (s - med).abs().median()
        z = (s - med) / (1.4826 * mad)
        flagged = z.abs() > z_threshold
        score = z.abs().to_numpy()
    else:
        raise ValueError("method doit être 'iqr' ou 'rz'")
    return pd.DataFrame({"value": s, "flagged": flagged, "score": score,
                         "direction": np.where(s < s.median(), "low", "high")})


# ----------------------------------------------------------------------
# Jour : contribution, test de la « cause unique »
# ----------------------------------------------------------------------
def _camera_stats(ref: pd.DataFrame) -> dict:
    allm, alls = ref[FEATURES].mean(), ref[FEATURES].std()
    stats = {"__all__": (allm.to_numpy(), alls.to_numpy())}
    for cam, g in ref.groupby("source_camera"):
        if len(g) >= MIN_CAMERA_IMAGES:
            stats[cam] = (g[FEATURES].mean().to_numpy(), g[FEATURES].std().to_numpy())
    return stats


def _zscores(df: pd.DataFrame, stats: dict) -> np.ndarray:
    x = df[FEATURES].to_numpy(dtype=float)
    z = np.empty_like(x)
    for cam in df["source_camera"].unique():
        m = (df["source_camera"] == cam).to_numpy()
        mu, sd = stats.get(cam, stats["__all__"])
        z[m] = (x[m] - mu) / sd
    return z


def _gap(scores: np.ndarray):
    order = np.sort(scores)[::-1]
    n = len(order)
    best, best_k = -np.inf, 0
    for frac in K_FRACTIONS:
        k = max(2, int(round(frac * n)))
        if k >= n:
            continue
        gap = order[:k].mean() - order[k:].mean()
        if gap > best:
            best, best_k = gap, k
    return best, best_k


def _binom_tail(n: int, k: int, p: float) -> float:
    """P(X >= k) pour X ~ Binomiale(n, p)."""
    return float(sum(comb(n, i) * p ** i * (1 - p) ** (n - i) for i in range(k, n + 1)))


def summarize(selected: pd.DataFrame, day_df: pd.DataFrame, cols=("source_camera", "label")) -> list:
    """Inter-vues : une caractéristique est signalée si elle domine les images retenues (>= 60 %)
    et si cette dominance est improbable par hasard (test binomial, p < 0.01). Au moins 8 images."""
    out = []
    if len(selected) < 8:
        return out
    for col in cols:
        counts = selected[col].value_counts()
        top, cnt = counts.index[0], int(counts.iloc[0])
        share_sel = cnt / len(selected)
        share_day = float((day_df[col] == top).mean())
        if share_sel >= 0.6 and share_sel > share_day and _binom_tail(len(selected), cnt, share_day) < 0.01:
            out.append(f"{cnt} of {len(selected)} selected images have {col} = {top} "
                       f"({share_day:.0%} of the day's images).")
    return out


def trace_day(feat: pd.DataFrame, day: str, stat: str = "brightness", flagged_days=None,
              alpha: float = 0.05, n_perm: int = 1000, seed: int = 42) -> dict:
    f = feat if "log_blur" in feat.columns else prepare(feat)
    series = daily_series(f, stat)
    flags = flag_outliers(series)
    if flagged_days is None:
        flagged_days = set(flags.index[flags["flagged"]])
    ref = f[~f["upload_date"].isin(set(flagged_days) | {day})]
    day_df = f[f["upload_date"] == day].reset_index(drop=True)
    n = len(day_df)

    stats = _camera_stats(ref)
    z_ref = _zscores(ref, stats)
    z_day = _zscores(day_df, stats)

    shift = z_day.mean(axis=0)
    direction = shift / np.linalg.norm(shift)
    scores = z_day @ direction
    obs_gap, k_star = _gap(scores)

    rng = np.random.default_rng(seed)
    null = np.empty(n_perm)
    for i in range(n_perm):
        zs = z_ref[rng.choice(len(z_ref), size=n, replace=False)]
        d = zs.mean(axis=0)
        null[i] = _gap(zs @ (d / np.linalg.norm(d)))[0]
    p = float((np.sum(null >= obs_gap) + 1) / (n_perm + 1))

    ranked = pd.DataFrame({"image_id": day_df["image_id"], "score": scores}).sort_values(
        "score", ascending=False).reset_index(drop=True)
    value, ref_mean = float(series[day]), float(ref[stat].mean())
    where = "low" if value < ref_mean else "high"
    base = dict(day=day, stat=stat, direction=where, value=value, ref=ref_mean, n=n, p=p)

    if p < alpha:
        threshold = float(np.quantile(z_ref @ direction, 0.95))
        k_sel = max(int((scores > threshold).sum()), 2)
        selected = ranked["image_id"].head(k_sel).tolist()
        sel_df = day_df[day_df["image_id"].isin(selected)]
        conf = "high" if p < 0.01 else "moderate"
        verdict, reason = "cause_found", TEXT["found"].format(k=k_sel, conf=conf, **base)
        k_star = k_sel
        summary = summarize(sel_df, day_df)
    else:
        selected, verdict, summary = [], "no_single_cause", []
        reason = TEXT["none"].format(**base)
    return dict(verdict=verdict, p_value=p, k=k_star, ranked=ranked, selected=selected,
                reason=reason, summary=summary)


# ----------------------------------------------------------------------
# Groupe : appartenance (ex. une caméra dans la distribution du flou, C3)
# ----------------------------------------------------------------------
def _effect_lower(values: pd.Series, in_group: pd.Series) -> float:
    """2 x P(valeur du groupe < valeur hors groupe) - 1 (delta de Cliff). > 0 : le groupe est plus bas."""
    ranks = values.rank()
    n1, n2 = int(in_group.sum()), int((~in_group).sum())
    u = ranks[in_group].sum() - n1 * (n1 + 1) / 2
    return float(2 * (1 - u / (n1 * n2)) - 1)


def flag_groups(feat: pd.DataFrame, column: str = "source_camera", stat: str = "log_blur",
                min_effect: float = 0.5) -> pd.DataFrame:
    f = feat if "log_blur" in feat.columns else prepare(feat)
    rows = []
    for g, sub in f.groupby(column):
        inside = f[column] == g
        eff = _effect_lower(f[stat], inside)
        rows.append((g, int(inside.sum()), f.loc[inside, stat].median(), f.loc[~inside, stat].median(),
                     eff, abs(eff) >= min_effect))
    return pd.DataFrame(rows, columns=[column, "n", "median", "median_rest", "effect", "flagged"])


def trace_group(feat: pd.DataFrame, column: str, value, stat: str = "log_blur") -> dict:
    f = feat if "log_blur" in feat.columns else prepare(feat)
    inside = f[column] == value
    rest = f.loc[~inside, stat]
    med_rest = float(rest.median())
    mad = float((rest - med_rest).abs().median()) or 1.0
    eff = _effect_lower(f[stat], inside)
    sign = 1.0 if eff > 0 else -1.0                       # plus haut = plus loin de la normale, dans le sens du groupe
    sub = f[inside]
    ranked = pd.DataFrame({"image_id": sub["image_id"],
                           "score": sign * (med_rest - sub[stat]) / mad}).sort_values(
        "score", ascending=False).reset_index(drop=True)
    reason = TEXT["group"].format(n=len(sub), column=column, value=value, stat=stat,
                                  med=float(sub[stat].median()), med_rest=med_rest, effect=eff)
    return dict(verdict="cause_found", p_value=None, k=len(sub), ranked=ranked,
                selected=sub["image_id"].tolist(), reason=reason,
                summary=[f"The {len(sub)} images span {sub['label'].nunique()} classes "
                         f"(largest class: {sub['label'].value_counts(normalize=True).iloc[0]:.0%}): "
                         f"the cause is the {column}, not the content."])


# ----------------------------------------------------------------------
# Métriques
# ----------------------------------------------------------------------
def precision_at_k(ranked_ids, truth_ids, k: int) -> float:
    top = list(ranked_ids)[:k]
    return float(np.mean([i in set(truth_ids) for i in top])) if top else 0.0


def recall_at_k(ranked_ids, truth_ids, k: int) -> float:
    return float(sum(i in set(truth_ids) for i in list(ranked_ids)[:k]) / len(set(truth_ids)))
