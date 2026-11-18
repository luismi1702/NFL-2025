# QBsTotalEPA.py
# QBs — EPA/jugada en Red Zone (X) vs 3er down (Y)
# Logo de equipo en cada punto + nombre debajo. Estilo Cuarta y Dato.

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.offsetbox import OffsetImage, AnnotationBbox
from pbp_loader import cargar_pbp, salida, season_cli

# === Config ===
SEASON           = season_cli()  # None = auto-detectar última temporada
MIN_WEEK         = 1
MAX_WEEK         = 18
MIN_QB_PLAYS_RZ  = 50   # mínimo jugadas en red zone
MIN_QB_PLAYS_3RD = 50   # mínimo jugadas en 3er down

LOGOS_DIR = "logos"

BG           = "#0f1115"
FG           = "#EDEDED"
GRID         = "#2a2f3a"
DPI          = 170

# ── HELPERS ───────────────────────────────────────────────────────────────────
def to_num(df, cols):
    for c in cols:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    return df

def pick_col(df, *candidates):
    for c in candidates:
        if c in df.columns:
            return c
    return None

def short_name(name: str) -> str:
    if not isinstance(name, str) or not name.strip():
        return ""
    sufijos = {"jr", "jr.", "sr", "sr.", "ii", "iii", "iv", "v"}
    parts = [p for p in name.replace("-", " ").split()
             if p.lower() not in sufijos] or name.split()
    if len(parts) == 1:
        return parts[0][:14]
    return (parts[0][:1] + ". " + parts[-1])[:16]

def load_logo(team, base_zoom=0.030):
    path = os.path.join(LOGOS_DIR, f"{team}.png")
    if not os.path.exists(path):
        return None
    try:
        img = plt.imread(path)
        # Recorta margenes transparentes: algunos archivos traen mucho aire
        # (NYJ: tinta 3768x1186 en lienzo 4096x4096) y sin recorte salen enanos
        if img.ndim == 3 and img.shape[2] == 4:
            ys, xs = np.where(img[:, :, 3] > 0.02)
            if len(ys):
                img = img[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
        h, w = img.shape[:2]
        # Normaliza por el area de tinta real; los wordmarks apaisados
        # pueden ensancharse hasta 1.8x para compensar su poca altura
        zoom = base_zoom * 500.0 / max((h * w) ** 0.5, 1.0)
        if w * zoom > 900.0 * (base_zoom):
            zoom = 900.0 * (base_zoom) / w
        return OffsetImage(img, zoom=zoom, resample=True)
    except Exception:
        return None

def separar_etiquetas(xs, lys, x_tol, y_tol):
    """Separa verticalmente etiquetas que caerian casi encima (los puntos
    no se mueven; solo el texto baja). lys = y iniciales de las etiquetas."""
    idx = sorted(range(len(xs)), key=lambda i: -lys[i])
    out = list(lys)
    for pos, i in enumerate(idx):
        for j in idx[:pos]:
            if abs(xs[i] - xs[j]) < x_tol and abs(out[i] - out[j]) < y_tol:
                out[i] = min(out[i], out[j] - y_tol)
    return out

# ── PLOT ──────────────────────────────────────────────────────────────────────
def plot_qb_scatter(qbs_df, team_map, title, xlabel, ylabel, outfile):
    fig, ax = plt.subplots(figsize=(13, 9), dpi=DPI)
    fig.patch.set_facecolor(BG)
    ax.set_facecolor(BG)
    for spine in ax.spines.values():
        spine.set_edgecolor(GRID)
    ax.tick_params(colors=FG, labelsize=9)
    plt.setp(ax.get_xticklabels(), color=FG)
    plt.setp(ax.get_yticklabels(), color=FG)

    # Márgenes del eje
    x_vals = qbs_df["rz_epa"].values
    y_vals = qbs_df["d3_epa"].values
    x_pad = (x_vals.max() - x_vals.min()) * 0.14
    y_pad = (y_vals.max() - y_vals.min()) * 0.14
    ax.set_xlim(x_vals.min() - x_pad, x_vals.max() + x_pad)
    ax.set_ylim(y_vals.min() - y_pad, y_vals.max() + y_pad)

    # Líneas de referencia en la media de la muestra (como ranking_wrs/rbs/tes)
    avg_rz = qbs_df["rz_epa"].mean()
    avg_d3 = qbs_df["d3_epa"].mean()
    ax.axhline(avg_d3, color=GRID, linewidth=1.0, linestyle="--", alpha=0.7, zorder=1)
    ax.axvline(avg_rz, color=GRID, linewidth=1.0, linestyle="--", alpha=0.7, zorder=1)
    ax.grid(True, linestyle="--", alpha=0.12, color=GRID, zorder=0)
    for sp in ["top", "right"]:
        ax.spines[sp].set_visible(False)

    # Etiquetas de cuadrante
    x_lo, x_hi = ax.get_xlim()
    y_lo, y_hi = ax.get_ylim()
    xm = (x_hi - x_lo) * 0.03
    ym = (y_hi - y_lo) * 0.03
    q_kw = dict(fontsize=8.5, alpha=0.30, color=FG, fontstyle="italic")
    ax.text(x_hi - xm, y_hi - ym, "Élite en ambas",        ha="right", va="top",    **q_kw)
    ax.text(x_lo + xm, y_hi - ym, "Bueno en 3ro / Malo RZ", ha="left",  va="top",    **q_kw)
    ax.text(x_hi - xm, y_lo + ym, "Bueno en RZ / Malo 3ro", ha="right", va="bottom", **q_kw)
    ax.text(x_lo + xm, y_lo + ym, "Peor en ambas",          ha="left",  va="bottom", **q_kw)

    # Offset vertical para el nombre (en unidades de datos)
    y_range      = y_hi - y_lo
    label_offset = y_range * 0.038

    # Etiquetas sin solaparse entre QBs cercanos
    lys = separar_etiquetas(
        qbs_df["rz_epa"].tolist(),
        [v - label_offset for v in qbs_df["d3_epa"]],
        (x_hi - x_lo) * 0.055, y_range * 0.034)

    # Tamaño del logo por volumen de jugadas (como ranking_wrs/rbs/tes)
    ZOOM_MIN, ZOOM_MAX = 0.030, 0.055
    n_min = qbs_df["total_n"].min() if "total_n" in qbs_df.columns else 0
    n_max = qbs_df["total_n"].max() if "total_n" in qbs_df.columns else 1

    # Logos + nombres
    for (qb_key, row), ly in zip(qbs_df.iterrows(), lys):
        x    = row["rz_epa"]
        y    = row["d3_epa"]
        name = row["label"]
        team = team_map.get(qb_key, "")

        if "total_n" in qbs_df.columns and n_max > n_min:
            t = (row["total_n"] - n_min) / (n_max - n_min)
            zoom = ZOOM_MIN + t * (ZOOM_MAX - ZOOM_MIN)
        else:
            zoom = 0.042
        logo = load_logo(team, base_zoom=zoom)
        if logo:
            ab = AnnotationBbox(logo, (x, y),
                                frameon=False, zorder=3,
                                box_alignment=(0.5, 0.5))
            ax.add_artist(ab)
        else:
            ax.scatter(x, y, s=90, color="#888888", zorder=3, alpha=0.8)

        ax.text(x, ly, name,
                ha="center", va="top",
                fontsize=7.5, color=FG, alpha=0.88, zorder=4)

    # Ejes y títulos
    ax.set_xlabel(xlabel, fontsize=11, color=FG, labelpad=7)
    ax.set_ylabel(ylabel, fontsize=11, color=FG, labelpad=7)
    ax.set_title(title, fontsize=15, pad=12, color=FG, fontweight="bold")

    week_range = f"S{MIN_WEEK}-S{MAX_WEEK}" if MAX_WEEK < 18 else "Temporada completa"
    fig.text(0.5, 0.01,
             f"Fuente: nflverse-data  ·  mín. {MIN_QB_PLAYS_RZ} jugadas en RZ y {MIN_QB_PLAYS_3RD} en 3er down  ·  "
             f"Líneas = media de la muestra  ·  Tamaño del logo = nº de jugadas  ·  {week_range}",
             ha="center", va="bottom", fontsize=7.5, color="#555555", fontstyle="italic")
    # Marca de agua fuera del área de datos (no pisa la etiqueta del cuadrante)
    fig.text(0.99, 0.01, "@CuartayDato", fontsize=9, color="#888888",
             ha="right", va="bottom", alpha=0.85, fontstyle="italic")

    plt.tight_layout(rect=[0, 0.03, 1, 1])
    plt.savefig(outfile, dpi=DPI, bbox_inches="tight", facecolor=BG)
    plt.close(fig)
    print(f"Guardado: {outfile}")


# ── MAIN ──────────────────────────────────────────────────────────────────────
def main():
    global SEASON, OUT
    df, SEASON = cargar_pbp(SEASON)
    OUT = salida(f"scatter_QB_totalEPA_RZ_vs_3rd_{SEASON}.png", SEASON)
    print(f"PBP {SEASON} semanas {MIN_WEEK}-{MAX_WEEK}: {len(df):,} jugadas REG")
    to_num(df, ["epa", "down", "yardline_100", "week"])

    passer_id_col   = pick_col(df, "passer_player_id", "passer_id")
    rusher_id_col   = pick_col(df, "rusher_player_id", "rusher_id")
    passer_name_col = pick_col(df, "passer", "passer_player_name")

    base = df[
        df["week"].between(MIN_WEEK, MAX_WEEK) &
        df["posteam"].notna() &
        (df["play_type"].isin(["pass", "run"]) & (df.get("two_point_attempt", 0) != 1))
    ].copy()

    pass_df = base[base["play_type"] == "pass"].dropna(subset=[passer_id_col]).copy()
    pass_df["qb_key"]  = pass_df[passer_id_col]
    pass_df["qb_name"] = pass_df[passer_name_col]

    id2name = (pass_df.dropna(subset=[passer_id_col, passer_name_col])
               .groupby(passer_id_col)[passer_name_col]
               .agg(lambda s: s.value_counts().idxmax()))

    # Equipo principal de cada QB
    team_map = (pass_df.dropna(subset=["qb_key", "posteam"])
                .groupby("qb_key")["posteam"]
                .agg(lambda s: s.value_counts().idxmax())
                .to_dict())

    # Carreras de QB
    qb_ids  = set(pass_df[passer_id_col].dropna().unique())
    run_df  = base[base["play_type"] == "run"].copy()
    qb_runs = run_df[run_df[rusher_id_col].isin(qb_ids)].copy()
    qb_runs["qb_key"]  = qb_runs[rusher_id_col]
    qb_runs["qb_name"] = qb_runs[rusher_id_col].map(id2name)

    cols     = ["qb_key", "qb_name", "epa", "yardline_100", "down"]
    qb_plays = pd.concat([pass_df[cols], qb_runs[cols]], ignore_index=True)
    qb_plays = qb_plays.dropna(subset=["qb_key", "epa"])
    qb_plays["is_rz"]  = qb_plays["yardline_100"] <= 20
    qb_plays["is_3rd"] = qb_plays["down"] == 3

    if qb_plays.empty:
        raise SystemExit("No se han podido construir jugadas por QB.")

    rz  = qb_plays[qb_plays["is_rz"]].groupby("qb_key").agg(rz_epa=("epa","mean"), rz_plays=("epa","size"))
    d3  = qb_plays[qb_plays["is_3rd"]].groupby("qb_key").agg(d3_epa=("epa","mean"), d3_plays=("epa","size"))
    vol = qb_plays.groupby("qb_key").size().rename("total_n")
    qbs = rz.join(d3, how="inner").join(vol, how="left")
    qbs = qbs[(qbs["rz_plays"] >= MIN_QB_PLAYS_RZ) & (qbs["d3_plays"] >= MIN_QB_PLAYS_3RD)].copy()

    name_map = (qb_plays.dropna(subset=["qb_key","qb_name"])
                .groupby("qb_key")["qb_name"]
                .agg(lambda s: s.value_counts().idxmax()))
    qbs["label"] = [short_name(name_map.get(k, str(k))) for k in qbs.index]

    if qbs.empty:
        raise SystemExit("Tras aplicar filtros de volumen no hay QBs suficientes.")

    print(f"QBs en el scatter: {len(qbs)}")
    week_label = f"S{MIN_WEEK}-S{MAX_WEEK}" if MAX_WEEK < 18 else str(SEASON)
    plot_qb_scatter(
        qbs_df   = qbs,
        team_map = team_map,
        title    = f"QBs NFL {week_label} — EPA Red Zone vs 3er down",
        xlabel   = "EPA/jugada en Red Zone",
        ylabel   = "EPA/jugada en 3er down",
        outfile  = OUT,
    )

if __name__ == "__main__":
    main()
