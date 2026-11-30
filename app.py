"""
app.py : tableau de bord « Retrouver les images derrière un outlier » (Streamlit).

Idée : chaque marque d'un graphique se souvient des images qui l'ont produite.
Parcours : 1) repérer un jour hors norme sur la courbe, 2) lire le verdict de l'outil,
           3) voir où sont ces images (embedding, flou par caméra), 4) les regarder une par une.

Lancer depuis la racine du projet (le dossier qui contient data/ et tracing.py) :
    pip install streamlit plotly
    streamlit run app.py

Fichiers lus : data/features.csv, data/images/, data/evaluation_results.csv (facultatif),
               data/data_dictionary.csv (facultatif), data/MANIFEST.json (facultatif).
Ce tableau de bord ne lit JAMAIS ground_truth.csv : l'outil ne doit pas connaître les coupables.
Toute la logique d'analyse est dans tracing.py (version corrigée recommandée, avec use_language).
"""

import html
import json
import math
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from PIL import Image

ROOT = Path(__file__).resolve().parent
for _p in (ROOT, ROOT / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
import tracing as T  # noqa: E402

if hasattr(T, "use_language"):          # phrases en français si la version corrigée de tracing.py est là
    T.use_language("fr")

DATA = ROOT / "data"
GREY, ACCENT, INK, MUTED, GRID = "#B8BDC9", "#F15E22", "#2B2D33", "#6B7080", "#EEF0F4"
PAGE_SIZE = 24
GRID_COLUMNS = 6
MONTHS = ["janv.", "févr.", "mars", "avr.", "mai", "juin", "juil.", "août", "sept.", "oct.", "nov.", "déc."]
REQUIRED = ["image_id", "filepath", "label", "width", "height", "brightness", "contrast", "blur_score",
            "upload_date", "source_camera", "emb_x", "emb_y"]


# ----------------------------------------------------------------------
# Petits outils de mise en forme (français)
# ----------------------------------------------------------------------
def fr_date(day: str) -> str:
    _, month, d = day.split("-")
    return f"{int(d)} {MONTHS[int(month) - 1]}"


def fr_num(x: float, digits: int = 1) -> str:
    return f"{x:.{digits}f}".replace(".", ",")


def fr_text(text: str) -> str:
    """Dates ISO en « 18 oct. » et virgule décimale dans les phrases produites par tracing.py."""
    text = re.sub(r"\b\d{4}-\d{2}-\d{2}\b", lambda m: fr_date(m.group(0)), text)
    return re.sub(r"(\d)\.(\d)", r"\1,\2", text)


def selected_indices(event) -> list:
    """Indices des points sélectionnés dans un évènement de graphique Plotly (liste vide si rien)."""
    if not event:
        return []
    sel = event.get("selection") if hasattr(event, "get") else getattr(event, "selection", None)
    if not sel:
        return []
    get = sel.get if hasattr(sel, "get") else (lambda k, d=None: getattr(sel, k, d))
    idx = get("point_indices") or []
    if not idx:
        idx = [p.get("point_index", p.get("point_number")) for p in (get("points") or [])]
    return [int(i) for i in idx if i is not None]


# ----------------------------------------------------------------------
# Données (mises en cache)
# ----------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def load_features():
    path = DATA / "features.csv"
    if not path.exists():
        return None
    return T.prepare(pd.read_csv(path)).reset_index(drop=True)


@st.cache_data(show_spinner=False)
def overview():
    feat = load_features()
    series = T.daily_series(feat)
    flags = T.flag_outliers(series, method="iqr")
    fences = T.iqr_fences(series) if hasattr(T, "iqr_fences") else None
    groups = T.flag_groups(feat, column="source_camera")
    return series, flags, fences, groups


@st.cache_data(show_spinner="Calcul en cours...")
def trace_day_cached(day: str):
    feat = load_features()
    _, flags, _, _ = overview()
    return T.trace_day(feat, day, flagged_days=set(flags.index[flags["flagged"]]))


@st.cache_data(show_spinner=False)
def trace_group_cached(camera: str):
    return T.trace_group(load_features(), "source_camera", camera)


@st.cache_data(show_spinner=False, max_entries=3000)
def thumbnail(filepath: str, size: int = 220):
    path = ROOT / filepath
    if not path.exists():
        return None
    with Image.open(path) as im:
        im = im.convert("RGB")
        im.thumbnail((size, size))
        return im.copy()


@st.cache_data(show_spinner=False)
def read_optional_csv(name: str):
    path = DATA / name
    return pd.read_csv(path) if path.exists() else None


@st.cache_data(show_spinner=False)
def read_manifest() -> dict:
    path = DATA / "MANIFEST.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


# ----------------------------------------------------------------------
# État partagé : une seule « cible », lue par toutes les vues
# ----------------------------------------------------------------------
def init_state() -> None:
    st.session_state.setdefault("target", None)   # None | {"kind": "day"|"camera"|"free", "value": ..., "ids": [...]}
    st.session_state.setdefault("ver", 0)         # change à chaque sélection : remet les widgets à zéro


def set_target(kind=None, value=None, ids=None) -> None:
    st.session_state["target"] = None if kind is None else {
        "kind": kind, "value": value, "ids": list(ids) if ids is not None else None}
    st.session_state["ver"] += 1
    st.rerun()


def build_view(target, groups: pd.DataFrame) -> dict:
    """Transforme la cible en ce qu'il faut afficher (verdict, phrases, images)."""
    if not target:
        return {"kind": "idle"}
    kind = target["kind"]
    if kind == "day":
        day = target["value"]
        res = trace_day_cached(day)
        scope = res["ranked"]["image_id"].tolist()
        return dict(kind="day", label=fr_date(day), verdict=res["verdict"], reason=fr_text(res["reason"]),
                    summary=[fr_text(s) for s in res["summary"]], p=res["p_value"], scope=scope,
                    designated=list(res["selected"]), ranked=res["ranked"])
    if kind == "camera":
        cam = target["value"]
        res = trace_group_cached(cam)
        row = groups.set_index("source_camera").loc[cam]
        verdict, designated = res["verdict"], list(res["selected"])
        if not bool(row["flagged"]):                      # garde-fou si tracing.py est l'ancienne version
            verdict, designated = "no_single_cause", []
        return dict(kind="camera", label=f"Caméra {cam}", verdict=verdict, reason=fr_text(res["reason"]),
                    summary=[fr_text(s) for s in res["summary"]] if designated else [], p=None,
                    scope=res["ranked"]["image_id"].tolist(), designated=designated, ranked=res["ranked"])
    ids = target["ids"] or []
    return dict(kind="free", label="Sélection libre", verdict=None, reason="", summary=[], p=None,
                scope=ids, designated=[], ranked=None)


# ----------------------------------------------------------------------
# Graphiques
# ----------------------------------------------------------------------
def fig_days(series, flags, fences, target_day):
    days = list(series.index)
    flagged = set(flags.index[flags["flagged"]])
    x = pd.to_datetime(days)
    fig = go.Figure(go.Scatter(
        x=x, y=series.to_numpy(), mode="lines+markers",
        line=dict(color=GREY, width=1.5),
        marker=dict(color=[ACCENT if d in flagged else GREY for d in days],
                    size=[13 if d in flagged else 8 for d in days],
                    line=dict(color=INK, width=[3 if d == target_day else 0 for d in days])),
        customdata=[fr_date(d) for d in days],
        hovertemplate="%{customdata}<br>luminosité moyenne : %{y:.1f}<extra></extra>"))
    median = float(series.median())
    fig.add_hline(y=median, line=dict(color=MUTED, width=1, dash="dot"),
                  annotation_text="médiane", annotation_position="top left",
                  annotation_font=dict(size=11, color=MUTED))
    if fences:
        for level in fences:
            fig.add_hline(y=level, line=dict(color=GREY, width=1, dash="dash"),
                          annotation_text="limite IQR", annotation_position="top left",
                          annotation_font=dict(size=11, color=MUTED))
    for d in flagged:
        v = float(series[d])
        fig.add_annotation(x=pd.to_datetime(d), y=v, text=fr_date(d), showarrow=False,
                           yshift=20 if v > median else -20, font=dict(color=ACCENT, size=12))
    fig.update_layout(
        height=340, margin=dict(l=10, r=10, t=10, b=10), showlegend=False,
        plot_bgcolor="white", paper_bgcolor="white", hovermode="closest",
        yaxis=dict(title="Luminosité moyenne du jour (0 à 255)", gridcolor=GRID, fixedrange=True),
        xaxis=dict(tickvals=list(x[::3]), ticktext=[fr_date(d) for d in days[::3]], showgrid=False,
                   fixedrange=True))
    return fig


def title_days(series, flags) -> str:
    flagged = sorted(flags.index[flags["flagged"]])
    if not flagged:
        return "Aucun jour ne sort de l'ordinaire"
    median = float(series.median())
    parts = [f"le {fr_date(d)} ({float(series[d]) - median:+.0f})".replace("-", "−") for d in flagged]
    n = len(flagged)
    return f"{n} jour{'s' if n > 1 else ''} sur {len(series)} sort{'ent' if n > 1 else ''} de l'ordinaire : " \
           + " et ".join(parts) + " par rapport à la médiane"


def fig_embedding(feat, scope_ids, designated_ids):
    """Gris = contexte, noir = images du jour ou de la caméra choisie, orange = images désignées par l'outil."""
    is_scope = feat["image_id"].isin(scope_ids).to_numpy()
    is_des = feat["image_id"].isin(designated_ids).to_numpy()
    level = np.where(is_des, 2, np.where(is_scope, 1, 0))
    order = np.argsort(level, kind="stable")              # le contexte d'abord, les images désignées par-dessus
    d, lv = feat.iloc[order], level[order]
    custom = np.column_stack([d["image_id"], d["upload_date"].map(fr_date), d["source_camera"], d["label"]])
    fig = go.Figure(go.Scatter(
        x=d["emb_x"], y=d["emb_y"], mode="markers", customdata=custom,
        marker=dict(color=np.array([GREY, INK, ACCENT])[lv], size=np.array([5, 6, 8])[lv],
                    opacity=np.array([0.45, 0.85, 1.0])[lv]),
        hovertemplate="%{customdata[0]}<br>%{customdata[1]} · caméra %{customdata[2]} · %{customdata[3]}"
                      "<extra></extra>"))
    fig.update_layout(
        height=340, margin=dict(l=10, r=10, t=10, b=10), showlegend=False, dragmode="lasso",
        plot_bgcolor="white", paper_bgcolor="white",
        xaxis=dict(showticklabels=False, showgrid=False, zeroline=False, title=""),
        yaxis=dict(showticklabels=False, showgrid=False, zeroline=False, title=""))
    return fig, order


def title_embedding(view, feat) -> str:
    if view["kind"] == "idle":
        return "Chaque point est une image : vue d'ensemble"
    ids = view["designated"] or view["scope"]
    n_classes = feat.loc[feat["image_id"].isin(ids), "label"].nunique()
    total = feat["label"].nunique()
    who = "désignées" if view["designated"] else "sélectionnées"
    return f"Les {len(ids)} images {who} couvrent {n_classes} classes sur {total}"


def fig_ecdf(feat, groups, target_camera):
    fig = go.Figure()
    flagged = set(groups.loc[groups["flagged"], "source_camera"])
    levels = iter([0.25, 0.5, 0.75, 0.9])
    for cam in groups["source_camera"]:
        values = np.sort(feat.loc[feat["source_camera"] == cam, "log_blur"].to_numpy())
        pick = np.linspace(0, len(values) - 1, min(400, len(values))).astype(int)
        x, y = values[pick], (pick + 1) / len(values)
        if cam in flagged:
            color, width = ACCENT, 3.5
        elif cam == target_camera:
            color, width = INK, 3
        else:
            color, width = GREY, 2
        fig.add_trace(go.Scatter(x=x, y=y, mode="lines", line=dict(color=color, width=width),
                                 hovertemplate=f"caméra {cam}<br>log10(blur_score) : %{{x:.2f}}<extra></extra>"))
        level = 0.6 if cam in flagged else next(levels, 0.9)
        j = int(np.searchsorted(y, level))
        fig.add_annotation(x=x[min(j, len(x) - 1)], y=level, text=f"caméra {cam}", showarrow=False,
                           xshift=44, font=dict(color=color if color != GREY else MUTED, size=12))
    fig.update_layout(
        height=340, margin=dict(l=10, r=10, t=10, b=10), showlegend=False,
        plot_bgcolor="white", paper_bgcolor="white",
        xaxis=dict(title="log10(blur_score)  (bas = flou)", showgrid=False, fixedrange=True),
        yaxis=dict(title="Part des images en dessous de x", gridcolor=GRID, range=[0, 1.02], fixedrange=True))
    return fig


def title_blur(groups) -> str:
    fl = groups[groups["flagged"]].copy()
    if fl.empty:
        return "Aucune caméra ne se démarque par le flou"
    row = fl.loc[fl["effect"].abs().idxmax()]
    lower = row["median"] < row["median_rest"]
    ratio = 10 ** abs(float(row["median_rest"]) - float(row["median"]))
    more = f" (et {len(fl) - 1} autre{'s' if len(fl) > 2 else ''})" if len(fl) > 1 else ""
    return (f"La caméra {row['source_camera']} ressort : son blur_score médian est {ratio:.0f} fois "
            f"{'plus bas' if lower else 'plus haut'} que celui des autres{more}")


# ----------------------------------------------------------------------
# Éléments d'interface
# ----------------------------------------------------------------------
CSS = f"""
<style>
.block-container {{ padding-top: 2.2rem; max-width: 1280px; }}
.tag {{ display:inline-block; padding:.2rem .7rem; border:1px solid #D5D8E0; border-radius:999px;
        font-size:.72rem; font-weight:700; letter-spacing:.07em; color:{MUTED}; }}
.big-title {{ font-size:2.3rem; font-weight:800; color:{INK}; line-height:1.15; margin:.5rem 0 .2rem 0; }}
.idea {{ color:{MUTED}; font-size:1.05rem; margin-bottom:1.2rem; }}
.step {{ font-size:.78rem; font-weight:700; letter-spacing:.06em; text-transform:uppercase; color:{MUTED};
         margin:.4rem 0 .1rem 0; }}
.chart-title {{ font-size:1.05rem; font-weight:700; color:{INK}; margin:0 0 .4rem 0; }}
.banner {{ border-left:6px solid {GREY}; border-radius:6px; padding:.8rem 1rem; margin-bottom:.8rem;
           background:#F3F4F7; color:{INK}; }}
.banner.found {{ border-color:{ACCENT}; background:#FFF4EE; }}
.banner.none {{ border-color:#8A90A0; background:#F3F4F7; }}
.banner-title {{ font-weight:800; margin-bottom:.25rem; }}
</style>
"""


def banner(kind: str, title: str, text: str) -> None:
    st.markdown(f"<div class='banner {kind}'><div class='banner-title'>{html.escape(title)}</div>"
                f"<div>{html.escape(text)}</div></div>", unsafe_allow_html=True)


def step(text: str) -> None:
    st.markdown(f"<div class='step'>{html.escape(text)}</div>", unsafe_allow_html=True)


def chart_title(text: str) -> None:
    st.markdown(f"<div class='chart-title'>{html.escape(text)}</div>", unsafe_allow_html=True)


def header() -> None:
    st.markdown("<span class='tag'>TRAÇAGE : OUTLIERS ET IMAGES</span>"
                "<div class='big-title'>Retrouver les images derrière un outlier</div>"
                "<div class='idea'>Chaque marque d'un graphique se souvient des images qui l'ont produite.</div>",
                unsafe_allow_html=True)


def sidebar(feat, n_days) -> bool:
    manifest = read_manifest()
    with st.sidebar:
        st.markdown("### Mode d'emploi")
        st.markdown("1. Cliquez sur un point de la courbe, en priorité un point orange.\n"
                    "2. Lisez le verdict : l'outil a-t-il trouvé une cause ?\n"
                    "3. Regardez où sont ces images dans les autres graphiques, puis ouvrez-les.")
        st.markdown("Si un clic ne marche pas, choisissez un jour ou une caméra dans les listes.")
        st.divider()
        st.markdown("### Données")
        version = manifest.get("version", "")
        method = manifest.get("embedding_method", "")
        st.markdown(f"{len(feat):,} images sur {n_days} jours".replace(",", " ")
                    + (f"  \nJeu {version}" if version else "") + (f"  \nEmbedding : ResNet-18 et {method}" if method else ""))
        st.caption("upload_date et source_camera sont synthétiques (tirées au hasard) : les anomalies sont "
                   "plantées, pas observées.")
        st.caption("Ce tableau de bord ne lit jamais ground_truth.csv.")
        st.divider()
        return st.checkbox("Mode démonstration : afficher aussi l'image d'origine", value=False,
                           help="Montre l'image avant modification. Réservé à la présentation : un vrai "
                                "utilisateur n'aurait pas les originaux.")


def kpi_row(feat, flags, view) -> None:
    n_flag = int(flags["flagged"].sum())
    verdict = {"cause_found": "Cause trouvée", "no_single_cause": "Pas de cause unique"}.get(view.get("verdict"), "Aucun")
    if view["kind"] == "idle":
        selection = "Aucune"
    elif view["kind"] == "free":
        selection = f"{len(view['scope'])} images"
    else:
        selection = f"{view['label']} : {len(view['scope'])} images"
    cols = st.columns(4)
    items = [("Images", f"{len(feat):,}".replace(",", " "), f"{flags.shape[0]} jours, {feat['source_camera'].nunique()} caméras"),
             ("Jours signalés", f"{n_flag} sur {flags.shape[0]}", "méthode IQR (1,5 × IQR)"),
             ("Sélection", selection, "ce que montrent les graphiques"),
             ("Verdict de l'outil", verdict, "cause trouvée ou pas de cause unique")]
    for col, (label, value, caption) in zip(cols, items):
        with col, st.container(border=True):
            st.metric(label, value)
            st.caption(caption)


def composition_table(feat, ids) -> pd.DataFrame:
    sub = feat[feat["image_id"].isin(ids)]
    rows = []
    for col, name in (("source_camera", "Caméra"), ("label", "Classe"), ("upload_date", "Jour")):
        shares = sub[col].value_counts(normalize=True).head(2)
        for value, share in shares.items():
            overall = float((feat[col] == value).mean())
            shown = fr_date(value) if col == "upload_date" else value
            rows.append((name, shown, f"{share:.0%}", f"{overall:.0%}"))
    return pd.DataFrame(rows, columns=["Caractéristique", "Valeur", "Dans la sélection", "Dans tout le jeu"])


def verdict_panel(view, feat) -> None:
    step("2. Ce que dit l'outil")
    kind, verdict = view["kind"], view.get("verdict")
    if kind == "idle":
        banner("idle", "Aucune sélection", "Cliquez sur un point de la courbe, choisissez une caméra, "
               "ou lancez un parcours de démonstration.")
        st.markdown("**Comment l'outil décide**  \nIl compare les images du jour à celles des jours normaux, puis "
                    "teste si un petit groupe d'images explique l'écart. Sinon, il répond qu'il n'y a pas de "
                    "cause unique.")
        return
    if kind == "free":
        banner("idle", f"Sélection libre : {len(view['scope'])} images",
               "Cette sélection vient du lasso : l'outil ne rend pas de verdict. Voici ce qui la distingue du reste.")
        if view["scope"]:
            st.dataframe(composition_table(feat, view["scope"]), hide_index=True)
        return
    if verdict == "cause_found":
        banner("found", f"Cause trouvée : {view['label']}", view["reason"])
        st.markdown(f"- **{len(view['designated'])} images désignées** sur {len(view['scope'])}")
        if view["p"] is not None:
            st.markdown(f"- Test de permutation : p = {fr_num(view['p'], 3)}")
        if view["summary"]:
            st.markdown("**Ce que ces images ont en commun**")
            for line in view["summary"]:
                st.markdown(f"- {line}")
        else:
            st.markdown("- Aucune caméra ni classe ne domine parmi ces images.")
    else:
        banner("none", f"Pas de cause unique : {view['label']}", view["reason"])
        st.markdown("L'outil ne désigne aucune image. Le classement éventuel n'est pas une liste de coupables.")


def gallery(view, feat, ver, show_original) -> None:
    step("4. Voir les images")
    if view["kind"] == "idle":
        st.info("Sélectionnez un jour, une caméra ou un groupe de points pour voir les images.")
        return
    ranked = view["kind"] in ("day", "camera")
    if view["kind"] == "free":
        options = {f"Images sélectionnées ({len(view['scope'])})": sorted(view["scope"])}
    elif view["verdict"] == "cause_found":
        options = {f"Images désignées par l'outil ({len(view['designated'])})": view["designated"],
                   f"Toutes les images ({len(view['scope'])}), classées": view["scope"]}
    else:
        options = {"Aucune image désignée": [],
                   f"Voir quand même les images ({len(view['scope'])}), classement indicatif": view["scope"]}
    choice = st.radio("Que voulez-vous voir ?", list(options), horizontal=True, key=f"scope_{ver}")
    ids = options[choice]
    if not ids:
        st.info("L'outil ne désigne aucune image. Choisissez l'autre option pour voir le classement indicatif.")
        return
    n_pages = max(1, math.ceil(len(ids) / PAGE_SIZE))
    page = st.number_input(f"Page (sur {n_pages})", min_value=1, max_value=n_pages, value=1, step=1,
                           key=f"page_{ver}_{len(ids)}")
    start = (int(page) - 1) * PAGE_SIZE
    page_ids = ids[start:start + PAGE_SIZE]
    by_id = feat.set_index("image_id", drop=False)
    for row_start in range(0, len(page_ids), GRID_COLUMNS):
        cols = st.columns(GRID_COLUMNS)
        for col, image_id in zip(cols, page_ids[row_start:row_start + GRID_COLUMNS]):
            rec = by_id.loc[image_id]
            rank = start + page_ids.index(image_id) + 1
            caption = f"{rank}. {image_id} · {rec['source_camera']} · {fr_date(rec['upload_date'])}" if ranked \
                else f"{image_id} · {rec['source_camera']} · {fr_date(rec['upload_date'])}"
            with col:
                img = thumbnail(rec["filepath"])
                if img is None:
                    st.caption(f"Image introuvable : {rec['filepath']}")
                else:
                    st.image(img, caption=caption)
    st.markdown("**Inspecter une image de cette page**")
    pick = st.selectbox("Image", page_ids, key=f"pick_{ver}_{len(ids)}_{int(page)}", label_visibility="collapsed")
    rec = by_id.loc[pick]
    left, right = st.columns([1, 1])
    with left:
        working = thumbnail(rec["filepath"], size=520)
        original_path = DATA / "originals" / f"{pick}.jpg"
        if show_original and original_path.exists():
            a, b = st.columns(2)
            with a:
                st.image(working, caption="Image de travail")
            with b:
                with Image.open(original_path) as im:
                    original = im.convert("RGB")
                    original.thumbnail((520, 520))
                    st.image(original.copy(), caption="Image d'origine")
        elif working is not None:
            st.image(working, caption=pick)
    with right:
        medians = feat[["brightness", "contrast", "blur_score"]].median()
        table = pd.DataFrame({
            "Mesure": ["Luminosité (0 à 255)", "Contraste", "Flou (blur_score, bas = flou)", "Jour", "Caméra",
                       "Classe", "Taille (pixels)"],
            "Cette image": [fr_num(rec["brightness"]), fr_num(rec["contrast"]), fr_num(rec["blur_score"]),
                            fr_date(rec["upload_date"]), rec["source_camera"], rec["label"],
                            f"{int(rec['width'])} x {int(rec['height'])}"],
            "Médiane du jeu": [fr_num(medians["brightness"]), fr_num(medians["contrast"]),
                               fr_num(medians["blur_score"]), "", "", "", ""]})
        st.dataframe(table, hide_index=True)


# ----------------------------------------------------------------------
# Onglets
# ----------------------------------------------------------------------
def analyse_tab(feat, series, flags, fences, groups, show_original) -> None:
    ver = st.session_state["ver"]
    view = build_view(st.session_state["target"], groups)
    kpi_row(feat, flags, view)

    # ---- Parcours de démonstration
    step("Parcours de démonstration")
    flagged = sorted(flags.index[flags["flagged"]])
    normal = series.drop(flagged)
    normal_day = str((normal - series.median()).abs().idxmin())
    demos = [(f"Jour signalé : {fr_date(d)}", ("day", d)) for d in flagged]
    demos += [(f"Caméra signalée : {c}", ("camera", c)) for c in groups.loc[groups["flagged"], "source_camera"]]
    demos += [(f"Jour normal : {fr_date(normal_day)}", ("day", normal_day))]
    cols = st.columns(len(demos) + 1)
    for i, (label, (kind, value)) in enumerate(demos):
        if cols[i].button(label, key=f"demo_{i}"):
            set_target(kind, value)
    if cols[-1].button("Réinitialiser", key="reset"):
        set_target()

    # ---- 1) Courbe + 2) verdict
    left, right = st.columns([3, 2])
    target = st.session_state["target"]
    with left:
        step("1. Repérer l'outlier")
        chart_title(title_days(series, flags))
        event = st.plotly_chart(fig_days(series, flags, fences, target["value"] if target and target["kind"] == "day" else None),
                                key=f"c1_{ver}", on_select="rerun", selection_mode="points",
                                config={"displayModeBar": False})
        idx = selected_indices(event)
        if idx:
            set_target("day", list(series.index)[idx[0]])
        st.caption("Chaque point est un jour (moyenne de ses images). Orange : jour signalé. Pointillés : médiane "
                   "et limites IQR.")
        pick = st.selectbox("Ou choisissez un jour dans la liste", list(series.index), index=None,
                            placeholder="Choisir un jour", format_func=fr_date, key=f"daypick_{ver}")
        if pick:
            set_target("day", pick)
    with right:
        verdict_panel(view, feat)

    # ---- 3) Vues croisées
    step("3. Voir où sont ces images")
    c2, c3 = st.columns(2)
    with c2:
        chart_title(title_embedding(view, feat))
        fig, order = fig_embedding(feat, view.get("scope", []), view.get("designated", []))
        event = st.plotly_chart(fig, key=f"c2_{ver}", on_select="rerun", selection_mode=("lasso", "box"),
                                config={"displaylogo": False, "modeBarButtonsToRemove": ["zoom2d", "pan2d", "autoScale2d", "resetScale2d"]})
        idx = selected_indices(event)
        if idx:
            set_target("free", ids=feat.iloc[order[idx]]["image_id"].tolist())
        st.caption("Gris : toutes les images. Noir : images du jour ou de la caméra choisie. Orange : images désignées "
                   "par l'outil. Entourez des points avec le lasso pour les voir dans la galerie.")
    with c3:
        chart_title(title_blur(groups))
        cam_target = target["value"] if target and target["kind"] == "camera" else None
        st.plotly_chart(fig_ecdf(feat, groups, cam_target), key=f"c3_{ver}", config={"displayModeBar": False})
        cam = st.segmented_control("Examiner une caméra", list(groups["source_camera"]), default=cam_target,
                                   key=f"cam_{ver}")
        if cam and cam != cam_target:
            set_target("camera", cam)
        if cam is None and cam_target is not None:
            set_target()
        table = groups.assign(
            **{"Caméra": groups["source_camera"], "Images": groups["n"],
               "blur_score médian": (10 ** groups["median"]).round(0).astype(int),
               "Médiane des autres": (10 ** groups["median_rest"]).round(0).astype(int),
               "Taille d'effet": groups["effect"].round(2).map(fr_num_2),
               "Signalée": np.where(groups["flagged"], "oui", "non")})[
            ["Caméra", "Images", "blur_score médian", "Médiane des autres", "Taille d'effet", "Signalée"]]
        st.dataframe(table, hide_index=True)

    gallery(view, feat, ver, show_original)


def fr_num_2(x: float) -> str:
    return fr_num(x, 2)


def evaluation_tab() -> None:
    st.markdown("### Mesures de l'outil sur des anomalies plantées")
    ev = read_optional_csv("evaluation_results.csv")
    if ev is None:
        st.info("Fichier data/evaluation_results.csv absent. Lancez python 07_evaluate.py pour le produire.")
        return
    val = {(r.scenario, r.measure): r.value for r in ev.itertuples()}

    def get(scenario, measure, default=None):
        return val.get((scenario, measure), default)

    st.caption("Ces chiffres viennent de 07_evaluate.py. La vérité terrain n'est utilisée que là, jamais pour tracer.")
    cols = st.columns(4)
    p20 = get("S1", "precision@20")
    with cols[0], st.container(border=True):
        st.metric("S1 : précision@20", fr_num(p20, 2) if p20 is not None else "n/d")
        st.caption("Objectif : 0,80. Sur les 20 premières images classées, part des images vraiment assombries.")
    with cols[1], st.container(border=True):
        ctrl = get("CTRL", "verdict_no_single_cause")
        st.metric("Cas témoin : verdict", "Pas de cause unique" if ctrl == 1 else "Cause inventée")
        p = get("CTRL", "p_value")
        st.caption(f"Attendu : pas de cause unique (p = {fr_num(p, 2)})." if p is not None else "Attendu : pas de cause unique.")
    with cols[2], st.container(border=True):
        fa, tested = get("FA", "false_alarms_p01"), get("FA", "days_tested")
        st.metric("Fausses alertes (p < 0,01)", f"{int(fa)} sur {int(tested)} jours" if fa is not None else "n/d")
        st.caption("Jours normaux où l'outil a trouvé une cause à tort. Attendu : aucun.")
    with cols[3], st.container(border=True):
        only_b = get("S3", "only_camera_B_flagged")
        st.metric("S3 : groupe fautif", "Caméra B seule" if only_b == 1 else "À vérifier")
        cls = get("S3", "classes_flagged")
        st.caption(f"Classes signalées : {int(cls)} (attendu : 0)." if cls is not None else "")
    rows = []
    for k in (10, 20, 30):
        rows.append((f"k = {k}", get("S1", f"precision@{k}"), get("S1", f"precision@{k}_naive"),
                     get("S1", "chance_precision")))
    if all(r[1] is not None for r in rows):
        st.markdown("**S1 : précision@k du classement**")
        table = pd.DataFrame(rows, columns=["k", "Outil", "Classement naïf (images les plus sombres)", "Hasard"])
        for c in table.columns[1:]:
            table[c] = table[c].map(lambda v: fr_num(v, 2) if v is not None else "")
        st.dataframe(table, hide_index=True)
        st.caption("Le classement naïf est une référence forte pour S1 (assombrissement global). La valeur ajoutée "
                   "de l'outil est surtout le verdict : cause trouvée ou pas de cause unique.")


def about_tab() -> None:
    st.markdown("### Comment l'outil décide")
    st.markdown(
        "1. **Repérer.** On calcule la luminosité moyenne de chaque jour. Un jour est signalé s'il sort des "
        "limites IQR (Q1 − 1,5 × IQR ; Q3 + 1,5 × IQR).\n"
        "2. **Comparer.** Chaque image du jour est comparée aux images des jours normaux, pour la même caméra "
        "(luminosité, contraste, flou).\n"
        "3. **Classer.** Les images qui vont le plus dans le sens de l'écart du jour passent en premier.\n"
        "4. **Tester.** Un petit groupe d'images explique-t-il l'écart ? On le compare à 1 000 jours tirés au hasard "
        "parmi les jours normaux. Si p < 0,05 : cause trouvée. Sinon : pas de cause unique.\n"
        "5. **Caméras.** On compare la distribution du flou de chaque caméra à celle des autres. Une caméra est "
        "signalée si sa taille d'effet dépasse 0,5.")
    st.markdown("### Dictionnaire des données")
    dictionary = read_optional_csv("data_dictionary.csv")
    if dictionary is not None:
        st.dataframe(dictionary, hide_index=True)
    else:
        st.info("Fichier data/data_dictionary.csv absent.")
    st.markdown("### Limites à connaître")
    st.markdown(
        "- upload_date et source_camera sont synthétiques ; les anomalies sont plantées, pas observées.\n"
        "- Le jeu est de 3 000 images et une seule graine : les résultats ne sont pas testés sur d'autres tirages.\n"
        "- L'embedding range les images surtout par contenu : la caméra B n'y forme pas un îlot unique. "
        "La vue la plus fiable pour S3 est le flou par caméra.\n"
        "- Les images modifiées sont ré-encodées en JPEG : le format et la taille de fichier ne sont pas utilisés.")


def show_missing_data() -> None:
    st.error("Le fichier data/features.csv est introuvable.")
    st.markdown("Lancez cette application depuis la racine du projet (le dossier qui contient `data/` et "
                "`tracing.py`) :\n\n```\nstreamlit run app.py\n```")


def main() -> None:
    st.set_page_config(page_title="Retrouver les images derrière un outlier", layout="wide")
    st.markdown(CSS, unsafe_allow_html=True)
    init_state()
    feat = load_features()
    if feat is None:
        header()
        show_missing_data()
        return
    missing = [c for c in REQUIRED if c not in feat.columns]
    if missing:
        header()
        st.error(f"Colonnes manquantes dans features.csv : {', '.join(missing)}")
        return
    series, flags, fences, groups = overview()
    header()
    show_original = sidebar(feat, len(series))
    tab_analyse, tab_eval, tab_about = st.tabs(["Analyser", "Évaluation", "Données et méthode"])
    with tab_analyse:
        analyse_tab(feat, series, flags, fences, groups, show_original)
    with tab_eval:
        evaluation_tab()
    with tab_about:
        about_tab()


if __name__ == "__main__":
    main()
