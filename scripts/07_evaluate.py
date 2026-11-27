"""
07_evaluate.py : évaluation du traçage contre la vérité terrain.

Entrées : data/features.csv, data/ground_truth.csv
Sortie  : data/evaluation_results.csv  (scénario, mesure, valeur)

Ce qui est mesuré
  C1   détection des jours aberrants : IQR (méthode principale) et z-score robuste (comparaison)
  S1   precision@k et recall@k du classement, contre deux références :
         - hasard (part des images fautives dans la journée)
         - classement naïf : les images les plus sombres de la journée
  CTRL verdict attendu : « no_single_cause » (l'outil ne doit pas inventer d'explication)
  FA   fausses alertes : verdict « cause_found » sur les jours NON signalés (attendu : ~0)
  S3   détection du groupe fautif parmi les caméras (attendu : seule B) ; les classes servent de contrôle

La vérité terrain n'est lue qu'ici, jamais par tracing.py.

Utilisation : python 07_evaluate.py
"""

from pathlib import Path

import pandas as pd

import tracing as T

DATA = Path("data")
KS = (10, 20, 30)


def mode_day(feat, truth, scenario):
    ids = truth.loc[truth["scenario_id"] == scenario, "image_id"]
    return feat.loc[feat["image_id"].isin(ids), "upload_date"].mode()[0]


def main() -> None:
    feat = T.prepare(pd.read_csv(DATA / "features.csv"))
    truth = pd.read_csv(DATA / "ground_truth.csv")
    results = []

    def add(scenario, measure, value):
        results.append((scenario, measure, value))

    s1_day, ctrl_day = mode_day(feat, truth, "S1"), mode_day(feat, truth, "CTRL")
    expected_days = {s1_day, ctrl_day}

    # ---------------- C1 : détection des jours aberrants
    series = T.daily_series(feat)
    print("C1  Détection des jours aberrants (luminosité moyenne par jour)")
    flagged_by = {}
    for method in ("iqr", "rz"):
        flags = T.flag_outliers(series, method=method)
        got = set(flags.index[flags["flagged"]])
        flagged_by[method] = got
        tp, fp, fn = len(got & expected_days), len(got - expected_days), len(expected_days - got)
        print(f"  {method:3s} : jours signalés = {sorted(got)} | vrais {tp}, faux {fp}, manqués {fn}")
        add("C1", f"{method}_true_flagged", tp)
        add("C1", f"{method}_false_flagged", fp)
        add("C1", f"{method}_missed", fn)

    flagged_days = flagged_by["iqr"]

    # ---------------- S1
    res = T.trace_day(feat, s1_day, flagged_days=flagged_days)
    s1_ids = set(truth.loc[truth["scenario_id"] == "S1", "image_id"])
    day_df = feat[feat["upload_date"] == s1_day]
    naive = day_df.sort_values("brightness")["image_id"].tolist()          # les plus sombres d'abord
    base_rate = len(s1_ids) / len(day_df)
    print(f"\nS1  {s1_day} : verdict = {res['verdict']} (p = {res['p_value']:.4f}, k = {res['k']})")
    print("  " + res["reason"])
    for line in res["summary"]:
        print("  " + line)
    print(f"  {'k':>4} | {'outil':>7} | {'naïf (sombres)':>14} | hasard | recall@k (outil)")
    add("S1", "verdict_cause_found", int(res["verdict"] == "cause_found"))
    add("S1", "p_value", res["p_value"])
    for k in KS:
        pt = T.precision_at_k(res["ranked"]["image_id"], s1_ids, k)
        pn = T.precision_at_k(naive, s1_ids, k)
        rc = T.recall_at_k(res["ranked"]["image_id"], s1_ids, k)
        print(f"  {k:>4} | {pt:>7.2f} | {pn:>14.2f} | {base_rate:>6.2f} | {rc:.2f}")
        add("S1", f"precision@{k}", pt)
        add("S1", f"precision@{k}_naive", pn)
        add("S1", f"recall@{k}", rc)
    add("S1", "chance_precision", base_rate)
    sel = res["selected"]
    sp = T.precision_at_k(sel, s1_ids, len(sel)) if sel else 0.0
    sr = T.recall_at_k(sel, s1_ids, len(sel)) if sel else 0.0
    print(f"  Groupe retenu par l'outil : {len(sel)} images, précision = {sp:.2f}, rappel = {sr:.2f}")
    add("S1", "selected_size", len(sel))
    add("S1", "selected_precision", sp)
    add("S1", "selected_recall", sr)

    # ---------------- CTRL
    res = T.trace_day(feat, ctrl_day, flagged_days=flagged_days)
    ok = res["verdict"] == "no_single_cause"
    print(f"\nCTRL {ctrl_day} : verdict = {res['verdict']} (p = {res['p_value']:.3f})  "
          f"[{'OK' if ok else 'ECHEC : cause inventée'}]")
    print("  " + res["reason"])
    add("CTRL", "verdict_no_single_cause", int(ok))
    add("CTRL", "p_value", res["p_value"])

    # ---------------- Fausses alertes sur les jours normaux
    normal_days = [d for d in series.index if d not in flagged_days]
    pvals = {d: T.trace_day(feat, d, flagged_days=flagged_days, n_perm=300)["p_value"] for d in normal_days}
    a05 = [d for d, p in pvals.items() if p < 0.05]
    a01 = [d for d, p in pvals.items() if p < 0.01]
    print(f"\nFA  Jours normaux testés : {len(normal_days)} ; fausses alertes à p<0.05 : {len(a05)} {a05} ; "
          f"à p<0.01 : {len(a01)} {a01}")
    add("FA", "false_alarms_p05", len(a05))
    add("FA", "false_alarms_p01", len(a01))
    add("FA", "days_tested", len(normal_days))

    # ---------------- S3
    s3_ids = set(truth.loc[truth["scenario_id"] == "S3", "image_id"])
    print("\nS3  Détection du groupe fautif (distribution de log10 blur_score)")
    for column in ("source_camera", "label"):
        g = T.flag_groups(feat, column=column)
        print(f"  Par {column} : signalés = {g.loc[g['flagged'], column].tolist()}")
        if column == "source_camera":
            print(g.round(2).to_string(index=False))
    cams = T.flag_groups(feat, column="source_camera")
    flagged_cams = cams.loc[cams["flagged"], "source_camera"].tolist()
    add("S3", "only_camera_B_flagged", int(flagged_cams == ["B"]))
    add("S3", "classes_flagged", int(T.flag_groups(feat, column="label")["flagged"].sum()))
    if "B" in flagged_cams:
        res = T.trace_group(feat, "source_camera", "B")
        print("  " + res["reason"])
        for line in res["summary"]:
            print("  " + line)
        add("S3", "membership_precision", T.precision_at_k(res["selected"], s3_ids, len(res["selected"])))
        add("S3", "membership_recall", T.recall_at_k(res["selected"], s3_ids, len(res["selected"])))
        print(f"  Appartenance : précision = {results[-2][2]:.2f}, rappel = {results[-1][2]:.2f}")

    pd.DataFrame(results, columns=["scenario", "measure", "value"]).to_csv(
        DATA / "evaluation_results.csv", index=False)
    print("\nRésultats écrits dans", DATA / "evaluation_results.csv")


if __name__ == "__main__":
    main()
