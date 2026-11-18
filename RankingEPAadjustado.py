# RankingEPAadjustado.py
# Ranking ofensivo y defensivo con EPA/play ajustado — logos, color por rendimiento y marca @CuartayDato

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pbp_loader import cargar_pbp, salida, season_cli
from matplotlib.offsetbox import OffsetImage, AnnotationBbox
from matplotlib.colors import LinearSegmentedColormap

# === Config ===
SEASON    = season_cli()  # None = auto-detectar última temporada
MIN_WEEK  = 1     # semana inicial del rango analizado
MAX_WEEK  = 18    # semana final   (18 = temporada completa; ajustar mid-season)
MIN_PLAYS = 100   # mínimo de jugadas para incluir un equipo en el ranking

LOGOS_DIR = "logos"

# Tema oscuro
BG, FG, GRID = "#0f1115", "#EDEDED", "#2a2f3a"
# Paleta rojo → amarillo → verde
RYG = LinearSegmentedColormap.from_list("ryg", ["#d84a4a", "#ffd166", "#06d6a0"])


def to_num(df, cols):
    for c in cols:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    return df


def add_logos_to_positions(ax, teams, y_positions,
                           base_zoom=0.045,
                           x_offset_fraction=0.10):
    """Dibuja logos a la izquierda (sin texto) ajustando tamaño según aspecto."""
    xmin, xmax = ax.get_xlim()
    xrng = xmax - xmin if xmax > xmin else 1.0
    x_logo = xmin - x_offset_fraction * xrng

    hard_penalty = {"NYJ": 4.5}  # Jets muy ancho

    for team, y in zip(teams, y_positions):
        path = os.path.join(LOGOS_DIR, f"{team}.png")
        if not os.path.exists(path):
            continue
        try:
            img = plt.imread(path)
            # Recorta margenes transparentes: algunos archivos traen mucho aire
            # (NYJ: tinta 3768x1186 en lienzo 4096x4096) y sin recorte salen enanos
            if img.ndim == 3 and img.shape[2] == 4:
                ys, xs = np.where(img[:, :, 3] > 0.02)
                if len(ys):
                    img = img[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
            h, w = img.shape[:2]
            aspect = (w / float(h)) if h else 1.0

            # Normaliza por el area de tinta real; los wordmarks apaisados
            # pueden ensancharse hasta 1.8x para compensar su poca altura
            zoom = base_zoom * 500.0 / max((h * w) ** 0.5, 1.0)
            if w * zoom > 900.0 * (base_zoom):
                zoom = 900.0 * (base_zoom) / w

            ab = AnnotationBbox(
                OffsetImage(img, zoom=zoom, resample=True),
                (x_logo, y),
                frameon=False,
                xycoords=("data", "data"),
                box_alignment=(0.5, 0.5),
                pad=0
            )
            ax.add_artist(ab)
        except Exception:
            pass

    ax.set_xlim(x_logo - 0.02 * xrng, xmax)


def colors_by_percentile(values: np.ndarray, higher_is_better: bool) -> list:
    """Colores R→Y→G por percentil; invertidos si lower-is-better."""
    vals = np.asarray(values, dtype=float)
    ranks = vals.argsort().argsort()
    p = ranks / max(len(vals) - 1, 1)
    if not higher_is_better:
        p = 1.0 - p
    return [RYG(pi) for pi in p]


def plot_ranking(data_df, title, subtitle, outfile, higher_is_better=True):
    """Genera el gráfico de ranking EPA/play ajustado."""
    fig, ax = plt.subplots(figsize=(14, 10), dpi=170)
    fig.patch.set_facecolor(BG)
    ax.set_facecolor(BG)
    fig.subplots_adjust(left=0.0, right=1.0, top=0.87, bottom=0.05)

    for spine in ax.spines.values():
        spine.set_edgecolor(GRID)
    ax.tick_params(colors=FG)
    ax.xaxis.label.set_color(FG)
    ax.yaxis.label.set_color(FG)

    dfp = data_df.sort_values("EPA_ajustado", ascending=not higher_is_better)
    y_pos = np.arange(len(dfp))
    bar_colors = colors_by_percentile(dfp["EPA_ajustado"].values, higher_is_better=higher_is_better)

    vmin, vmax = float(dfp["EPA_ajustado"].min()), float(dfp["EPA_ajustado"].max())
    rng = max(vmax - vmin, 1e-6)
    left_pad = 0.012 * rng
    right_pad = 0.11 * rng
    ax.set_xlim(vmin - left_pad, vmax + right_pad)

    ax.barh(y_pos, dfp["EPA_ajustado"], color=bar_colors, height=0.54)
    ax.set_yticks([])
    ax.set_xlabel("EPA/play ajustado", fontsize=12, color=FG, labelpad=8)

    ax.grid(axis="x", linestyle="--", alpha=0.25, color=GRID)
    ax.axvline(0, color=GRID, linewidth=1)

    # Valores al lado de cada barra (negativos a la izquierda, fuera de la barra)
    x_right = ax.get_xlim()[1]
    for y, v in zip(y_pos, dfp["EPA_ajustado"]):
        if v >= 0:
            ax.text(min(v + 0.004 * rng, x_right - 0.01 * rng), y, f"{v:+.3f}",
                    va="center", ha="left", fontsize=10, color=FG)
        else:
            ax.text(v - 0.004 * rng, y, f"{v:+.3f}",
                    va="center", ha="right", fontsize=10, color=FG)

    # Logos
    add_logos_to_positions(ax, dfp["Equipo"], y_pos,
                           base_zoom=0.045, x_offset_fraction=0.09)
    ax.invert_yaxis()

    # Título y subtítulo
    fig.text(0.5, 0.97, title,
             ha="center", va="top",
             fontsize=17, fontweight="bold", color=FG)
    fig.text(0.5, 0.92, subtitle,
             ha="center", va="top",
             fontsize=9.5, color="#888888", fontstyle="italic")

    # Fuente
    fig.text(0.01, 0.01,
             "Fuente: nflverse-data (nflverse)  ·  Solo jugadas de pase y carrera",
             ha="left", va="bottom",
             fontsize=7.5, color="#555555", fontstyle="italic")

    # Firma
    fig.text(0.99, 0.01, "@CuartayDato",
             ha="right", va="bottom",
             color="#888888", fontsize=9, alpha=0.85, fontstyle="italic")

    plt.savefig(outfile, bbox_inches="tight", facecolor=BG)
    plt.close(fig)


def main():
    global SEASON, OUT_OFF, OUT_DEF
    df, SEASON = cargar_pbp(SEASON)
    OUT_OFF = salida(f"ranking_ofensivo_ajustado_{SEASON}.png", SEASON)
    OUT_DEF = salida(f"ranking_defensivo_ajustado_{SEASON}.png", SEASON)
    print(f"PBP {SEASON} semanas {MIN_WEEK}-{MAX_WEEK}: {len(df):,} jugadas REG")
    to_num(df, ["epa", "week"])

    # Filtro de semana y jugadas válidas
    df = df[
        df["week"].between(MIN_WEEK, MAX_WEEK) &
        (df["play_type"].isin(["pass", "run"]) & (df.get("two_point_attempt", 0) != 1)) &
        df["posteam"].notna() &
        df["defteam"].notna()
    ].copy()

    # Filtro de muestra mínima
    off_counts = df.groupby("posteam")["epa"].count()
    def_counts = df.groupby("defteam")["epa"].count()
    valid_off = off_counts[off_counts >= MIN_PLAYS].index
    valid_def = def_counts[def_counts >= MIN_PLAYS].index
    print(f"Equipos con >={MIN_PLAYS} jugadas — ataque: {len(valid_off)}, defensa: {len(valid_def)}")

    # Baselines sin ajuste
    off_mean = df.groupby("posteam")["epa"].mean()
    def_mean = df.groupby("defteam")["epa"].mean()

    # Ajuste ofensivo
    df["opp_def_allow_mean"] = df["defteam"].map(def_mean)
    df["epa_off_adj"] = df["epa"] - df["opp_def_allow_mean"]
    off_rank = (df[df["posteam"].isin(valid_off)]
                .groupby("posteam")["epa_off_adj"].mean()
                .sort_values(ascending=False))
    off_df = off_rank.to_frame(name="EPA_ajustado").reset_index(names="Equipo")

    # Ajuste defensivo
    df["opp_off_gen_mean"] = df["posteam"].map(off_mean)
    df["epa_def_adj"] = df["epa"] - df["opp_off_gen_mean"]
    def_rank = (df[df["defteam"].isin(valid_def)]
                .groupby("defteam")["epa_def_adj"].mean()
                .sort_values(ascending=True))
    def_df = def_rank.to_frame(name="EPA_ajustado").reset_index(names="Equipo")

    # Gráficos
    week_range = f"S{MIN_WEEK}-S{MAX_WEEK}" if MAX_WEEK < 18 else "Temporada completa"
    plot_ranking(
        data_df=off_df,
        title=f"Ranking ofensivo NFL {SEASON} — EPA/play ajustado  |  {week_range}",
        subtitle="EPA por jugada ajustado por la calidad de la defensa rival  ·  Más alto = mejor ataque",
        outfile=OUT_OFF,
        higher_is_better=True
    )
    print(f"Guardado: {OUT_OFF}")

    plot_ranking(
        data_df=def_df,
        title=f"Ranking defensivo NFL {SEASON} — EPA/play ajustado  |  {week_range}",
        subtitle="EPA por jugada ajustado por la calidad del ataque rival  ·  Más bajo = mejor defensa",
        outfile=OUT_DEF,
        higher_is_better=False
    )
    print(f"Guardado: {OUT_DEF}")


if __name__ == "__main__":
    main()
