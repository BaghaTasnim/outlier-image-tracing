"""
tests/test_dataset_tracing.py : tests automatiques du jeu de données v1 et du traçage.

Lancer depuis la racine du projet (le dossier qui contient data/ et scripts/) :
    pip install pytest
    python -m pytest tests -v

Ce que les tests garantissent
  A. Le jeu v1 n'a pas changé (empreintes SHA-256 du MANIFEST) et respecte son schéma.
  B. La vérité terrain est cohérente (S3 = caméra B exactement, effectifs, jours).
  C. Les fonctions de traçage donnent les résultats attendus (exemples du cours, verdicts, reproductibilité).
  D. tracing.py ne lit jamais la vérité terrain.

Les seuils des tests C viennent des résultats mesurés par 07_evaluate.py sur les vraies données
(précision@20 = 0.95, CTRL p = 0.36, aucune fausse alerte à p < 0.01). Si un test échoue, ne change pas
le seuil pour « faire passer » : cherche d'abord ce qui a changé dans les données ou dans le code.

La variable d'environnement DV_DATA permet de pointer vers un autre dossier de données.
"""

import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
DATA = Path(os.environ.get("DV_DATA", ROOT / "data"))
for p in (ROOT / "scripts", ROOT):
    sys.path.insert(0, str(p))
import tracing as T  # noqa: E402

COLUMNS = ["image_id", "filepath", "label", "width", "height", "brightness", "contrast",
           "blur_score", "upload_date", "source_camera", "emb_x", "emb_y"]
N_IMAGES = 3000
IMAGES_PER_DAY = 100
CAMERA_COUNTS = {"A": 1050, "B": 450, "C": 900, "D": 600}
EXPECTED_COUNTS = {"S1": 30, "S3": 450, "CTRL": 100}


# ----------------------------------------------------------------------
# Données partagées par tous les tests (chargées une seule fois)
# ----------------------------------------------------------------------
@pytest.fixture(scope="module")
def raw():
    return pd.read_csv(DATA / "features.csv")


@pytest.fixture(scope="module")
def truth():
    return pd.read_csv(DATA / "ground_truth.csv")


@pytest.fixture(scope="module")
def feat(raw):
    return T.prepare(raw)


@pytest.fixture(scope="module")
def flagged(feat):
    flags = T.flag_outliers(T.daily_series(feat))
    return set(flags.index[flags["flagged"]])


def planted_day(feat, truth, scenario):
    ids = truth.loc[truth["scenario_id"] == scenario, "image_id"]
    return feat.loc[feat["image_id"].isin(ids), "upload_date"].mode()[0]


@pytest.fixture(scope="module")
def s1_day(feat, truth):
    return planted_day(feat, truth, "S1")


@pytest.fixture(scope="module")
def ctrl_day(feat, truth):
    return planted_day(feat, truth, "CTRL")


@pytest.fixture(scope="module")
def s1_result(feat, flagged, s1_day):
    return T.trace_day(feat, s1_day, flagged_days=flagged)


@pytest.fixture(scope="module")
def ctrl_result(feat, flagged, ctrl_day):
    return T.trace_day(feat, ctrl_day, flagged_days=flagged)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ----------------------------------------------------------------------
# A. Jeu de données v1
# ----------------------------------------------------------------------
def test_features_schema(raw):
    assert list(raw.columns) == COLUMNS


def test_features_size_and_no_missing(raw):
    assert len(raw) == N_IMAGES
    assert not raw.isna().any().any()


def test_image_id_unique(raw):
    assert raw["image_id"].is_unique


def test_value_ranges(raw):
    assert raw["brightness"].between(0, 255).all()
    assert (raw["contrast"] >= 0).all()
    assert (raw["blur_score"] >= 0).all()
    assert (raw["width"] > 0).all() and (raw["height"] > 0).all()


def test_exactly_100_images_per_day(raw):
    counts = raw["upload_date"].value_counts()
    assert raw["upload_date"].nunique() == 30
    assert (counts == IMAGES_PER_DAY).all()


def test_camera_counts(raw):
    assert raw["source_camera"].value_counts().sort_index().to_dict() == CAMERA_COUNTS


def test_dataset_unchanged_since_freeze():
    """Les empreintes du MANIFEST doivent correspondre : le jeu v1 n'a pas été modifié.
    (Relancer 04_embedding.py sans --tsne, par exemple, ferait échouer ce test.)"""
    manifest_path = DATA / "MANIFEST.json"
    if not manifest_path.exists():
        pytest.skip("MANIFEST.json absent : jeu non gelé")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["sha256"], "MANIFEST sans empreintes"
    for name, expected in manifest["sha256"].items():
        assert sha256(DATA / name) == expected, f"{name} a changé depuis le gel"


def test_all_image_files_exist(raw):
    missing = [p for p in raw["filepath"] if not (ROOT / p).exists()]
    if len(missing) == len(raw):
        pytest.skip("dossier images/ absent sur cet ordinateur")
    assert not missing, f"{len(missing)} images introuvables, ex. {missing[:3]}"


# ----------------------------------------------------------------------
# B. Vérité terrain
# ----------------------------------------------------------------------
def test_ground_truth_ids_exist_in_features(raw, truth):
    assert set(truth["image_id"]) <= set(raw["image_id"])


def test_ground_truth_counts(truth):
    got = truth.groupby("scenario_id").size().to_dict()
    assert got == EXPECTED_COUNTS


def test_ground_truth_roles(truth):
    roles = truth.groupby("scenario_id")["role"].agg(lambda s: set(s)).to_dict()
    assert roles == {"S1": {"culprit"}, "S3": {"culprit"}, "CTRL": {"diffuse"}}


def test_s3_is_exactly_camera_b(raw, truth):
    s3 = set(truth.loc[truth["scenario_id"] == "S3", "image_id"])
    cam_b = set(raw.loc[raw["source_camera"] == "B", "image_id"])
    assert s3 == cam_b


def test_s3_expected_view_is_c3(truth):
    assert set(truth.loc[truth["scenario_id"] == "S3", "expected_view"]) == {"C3"}


def test_s1_and_ctrl_are_each_on_one_day(raw, truth):
    for scenario in ("S1", "CTRL"):
        ids = truth.loc[truth["scenario_id"] == scenario, "image_id"]
        assert raw.loc[raw["image_id"].isin(ids), "upload_date"].nunique() == 1


def test_planted_days_stand_out_in_measured_brightness(feat, s1_day, ctrl_day):
    """Mêmes seuils que le contrôle de visibilité de 03_extract_features.py."""
    series = T.daily_series(feat)
    med = series.median()
    mad = (series - med).abs().median()
    z = (series - med) / (1.4826 * mad)
    assert z[s1_day] <= -3.5
    assert z[ctrl_day] >= 3.0
    assert z.drop([s1_day, ctrl_day]).abs().max() <= 2.5


# ----------------------------------------------------------------------
# C. Traçage : exemples du cours (chapitre 2) et métriques
# ----------------------------------------------------------------------
COURSE_EXAMPLE = [2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 40]


def test_iqr_flags_only_the_value_40_in_course_example():
    s = pd.Series(COURSE_EXAMPLE, index=[f"d{i}" for i in range(len(COURSE_EXAMPLE))], dtype=float)
    flags = T.flag_outliers(s, method="iqr")
    assert list(flags.index[flags["flagged"]]) == ["d10"]          # d10 = la valeur 40


def test_robust_z_flags_only_the_value_40_in_course_example():
    s = pd.Series(COURSE_EXAMPLE, index=[f"d{i}" for i in range(len(COURSE_EXAMPLE))], dtype=float)
    flags = T.flag_outliers(s, method="rz")
    assert list(flags.index[flags["flagged"]]) == ["d10"]


def test_iqr_matches_course_example_exactly():
    """Chapitre 2 : Q1 = 4, Q3 = 10, IQR = 6, clôtures -5 et 19 (médiane de chaque moitié)."""
    s = pd.Series(COURSE_EXAMPLE, dtype=float)
    assert T.quartiles(s) == (4.0, 10.0)
    assert T.iqr_fences(s) == (-5.0, 19.0)


def test_flag_outliers_rejects_unknown_method():
    with pytest.raises(ValueError):
        T.flag_outliers(pd.Series([1.0, 2.0, 3.0]), method="inconnue")


def test_precision_and_recall_at_k_known_values():
    ranked, truth_ids = ["a", "b", "c", "d"], {"a", "c"}
    assert T.precision_at_k(ranked, truth_ids, 2) == 0.5
    assert T.recall_at_k(ranked, truth_ids, 2) == 0.5
    assert T.precision_at_k(ranked, truth_ids, 4) == 0.5
    assert T.recall_at_k(ranked, truth_ids, 4) == 1.0
    assert T.precision_at_k([], truth_ids, 5) == 0.0


# ----------------------------------------------------------------------
# C. Traçage : résultats sur le jeu v1
# ----------------------------------------------------------------------
def test_c1_flags_exactly_the_two_planted_days(feat, s1_day, ctrl_day):
    series = T.daily_series(feat)
    for method in ("iqr", "rz"):
        flags = T.flag_outliers(series, method=method)
        assert set(flags.index[flags["flagged"]]) == {s1_day, ctrl_day}, method


def test_trace_contract_keys(s1_result, ctrl_result):
    needed = {"verdict", "p_value", "k", "ranked", "selected", "reason", "summary"}
    for res in (s1_result, ctrl_result):
        assert needed <= set(res)
        assert res["verdict"] in {"cause_found", "no_single_cause"}
        assert list(res["ranked"].columns) == ["image_id", "score"]


def test_s1_cause_found(s1_result):
    assert s1_result["verdict"] == "cause_found"
    assert s1_result["p_value"] < 0.05


def test_s1_ranking_beats_threshold(s1_result, truth):
    s1_ids = set(truth.loc[truth["scenario_id"] == "S1", "image_id"])
    assert T.precision_at_k(s1_result["ranked"]["image_id"], s1_ids, 20) >= 0.80


def test_s1_selected_group_finds_all_culprits(s1_result, truth):
    s1_ids = set(truth.loc[truth["scenario_id"] == "S1", "image_id"])
    sel = s1_result["selected"]
    assert T.recall_at_k(sel, s1_ids, len(sel)) >= 0.90


def test_ctrl_has_no_single_cause(ctrl_result):
    assert ctrl_result["verdict"] == "no_single_cause"
    assert ctrl_result["selected"] == []
    assert ctrl_result["p_value"] >= 0.05


def test_s3_only_camera_b_is_flagged(feat):
    cams = T.flag_groups(feat, column="source_camera")
    assert cams.loc[cams["flagged"], "source_camera"].tolist() == ["B"]


def test_s3_no_class_is_flagged(feat):
    """Contrôle : le flou ne dépend pas de la classe, donc aucune classe ne doit ressortir."""
    assert not T.flag_groups(feat, column="label")["flagged"].any()


def test_s3_group_trace_returns_exactly_camera_b(feat, truth):
    res = T.trace_group(feat, "source_camera", "B")
    s3_ids = set(truth.loc[truth["scenario_id"] == "S3", "image_id"])
    assert set(res["selected"]) == s3_ids


@pytest.mark.parametrize("seed", [1, 2, 3, 4])
def test_verdicts_do_not_depend_on_the_random_seed(feat, flagged, s1_day, ctrl_day, seed):
    """Le verdict ne doit pas tenir à un tirage chanceux du test de permutation."""
    s1 = T.trace_day(feat, s1_day, flagged_days=flagged, n_perm=300, seed=seed)
    ctrl = T.trace_day(feat, ctrl_day, flagged_days=flagged, n_perm=300, seed=seed)
    assert s1["verdict"] == "cause_found"
    assert ctrl["verdict"] == "no_single_cause"


def test_s1_summary_does_not_invent_a_cross_view_cause(s1_result):
    """Les images S1 sont tirées au hasard parmi les caméras et les classes : aucune caractéristique
    commune ne doit être annoncée. (Si ce test échoue, lis le texte du résumé avant de toucher au test.)"""
    assert s1_result["summary"] == []


def test_tracing_is_reproducible(feat, flagged, s1_day):
    a = T.trace_day(feat, s1_day, flagged_days=flagged, n_perm=200)
    b = T.trace_day(feat, s1_day, flagged_days=flagged, n_perm=200)
    assert a["p_value"] == b["p_value"]
    assert a["ranked"]["image_id"].head(20).tolist() == b["ranked"]["image_id"].head(20).tolist()


def test_no_false_alarm_at_p01_on_normal_days(feat, flagged):
    """Mêmes réglages que 07_evaluate.py (n_perm = 300) : aucune fausse alerte à p < 0.01."""
    series = T.daily_series(feat)
    normal_days = [d for d in series.index if d not in flagged]
    pvals = {d: T.trace_day(feat, d, flagged_days=flagged, n_perm=300)["p_value"] for d in normal_days}
    alarms = [d for d, p in pvals.items() if p < 0.01]
    assert alarms == [], f"fausses alertes à p < 0.01 : {alarms}"


# ----------------------------------------------------------------------
# D. Pas de triche : l'outil ne lit pas la vérité terrain
# ----------------------------------------------------------------------
def test_tracing_module_never_reads_ground_truth():
    source = (Path(T.__file__)).read_text(encoding="utf-8")
    assert "ground_truth" not in source
