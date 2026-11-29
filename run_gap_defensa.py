"""
run_gap_defensa.py
- Sin equipo (Enter): heatmap 32 equipos (EPA cedido — menor es mejor)
- Con equipo (ej: SF): fan chart defensivo por equipo
NFL 2025
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.path import Path as MPath
from matplotlib.colors import Normalize
from matplotlib.cm import ScalarMappable
from matplotlib.offsetbox import OffsetImage, AnnotationBbox
from pbp_loader import cargar_pbp, salida, season_cli, sello

# ── CONFIG ─────────────────────────────────────────────────────────────────────
SEASON   = season_cli()   # None = auto-detectar última temporada
BG       = "#0f1115"
FG       = "#EDEDED"
GRID     = "#2a2f3a"
DPI      = 170
LOGOS_DIR    = "logos"
MIN_CARRIES  = 15

GAP_ORDER  = ["LE", "LT", "LG", "C", "RG", "RT", "RE"]
GAP_LABELS = {
    "LE": "LE\nLeft End",
    "LT": "LT\nLeft Tackle",
    "LG": "LG\nLeft Guard",
    "C":  "C\nCenter",
    "RG": "RG\nRight Guard",
    "RT": "RT\nRight Tackle",
    "RE": "RE\nRight End",
}

# Círculos de referencia OL
OL_POS = {
    "LT": (-2.8, 2.5),
    "LG": (-1.5, 2.5),
    "C":  ( 0.0, 2.5),
    "RG": ( 1.5, 2.5),
    "RT": ( 2.8, 2.5),
}
OL_R = 0.37

# Nombres defensivos para los círculos OL de referencia
DL_DISPLAY = {"LT": "RE", "LG": "DT", "C": "NT", "RG": "DT", "RT": "LE"}

# Endpoints de los huecos entre los OL
GAP_XY = {
    "LE": (-4.0,  2.5),
    "LT": (-2.15, 3.0),
    "LG": (-0.94, 3.0),
    "C":  ( 0.0,  3.3),
    "RG": ( 0.94, 3.0),
    "RT": ( 2.15, 3.0),
    "RE": ( 4.0,  2.5),
}
RB_XY        = (0.0, 0.55)
RB_R         = 0.42
ARROW_LEN    = 0.30
ARROW_W      = 0.15
CTRL_FACTOR  = 0.85
CTRL_Y       = 0.95

# En defensa: verde = EPA BAJO cedido (buena defensa), rojo = EPA ALTO cedido (mala)
COL_GOOD = "#06d6a0"   # verde — EPA < 0 (buena defensa)
COL_BAD  = "#d84a4a"   # rojo  — EPA > 0 (mala defensa)
COL_RB   = "#E5C070"


# ── HELPERS ────────────────────────────────────────────────────────────────────
def load_logo(team, base_zoom=0.038):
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


def classify_gap(loc, gap):
    if pd.isna(loc):
        return None
    if loc == "middle":
        return "C"
    if pd.isna(gap):
        return None
    if loc == "left":
        if gap == "end":    return "LE"
        if gap == "tackle": return "LT"
        if gap == "guard":  return "LG"
    if loc == "right":
        if gap == "guard":  return "RG"
        if gap == "tackle": return "RT"
        if gap == "end":    return "RE"
    return None


def get_dl_starters(team):
    """Devuelve jersey numbers para los círculos DL: keys = OL_POS keys (LT,LG,C,RG,RT)."""
    try:
        url = (f"https://github.com/nflverse/nflverse-data/releases/download/"
               f"depth_charts/depth_charts_{SEASON}.csv")
        dc = pd.read_csv(url, low_memory=False)
        dl_pos = {"DE", "DT", "NT"}
        team_col = next((c for c in dc.columns if "club" in c.lower() or c == "team"), None)
        pos_col  = next((c for c in dc.columns if c in ("position", "depth_chart_position")), None)
        if team_col is None or pos_col is None:
            return {}
        sub = dc[(dc[team_col] == team) & (dc[pos_col].isin(dl_pos))].copy()
        if "depth_team" in sub.columns:
            sub = sub[sub["depth_team"] == 1]
        if "week" in sub.columns:
            sub = sub[sub["week"] == sub["week"].max()]
        result = {}
        # NT → círculo C
        nt = sub[sub[pos_col] == "NT"]
        if not nt.empty:
            j = nt.iloc[0].get("jersey_number", np.nan)
            if pd.notna(j): result["C"] = int(j)
        # DT (hasta 2) → círculos LG y RG
        dt_rows = sub[sub[pos_col] == "DT"].reset_index(drop=True)
        if len(dt_rows) >= 1:
            j = dt_rows.iloc[0].get("jersey_number", np.nan)
            if pd.notna(j): result["LG"] = int(j)
        if len(dt_rows) >= 2:
            j = dt_rows.iloc[1].get("jersey_number", np.nan)
            if pd.notna(j): result["RG"] = int(j)
        # DE (hasta 2) → círculos LT (LE) y RT (RE)
        de_rows = sub[sub[pos_col] == "DE"].reset_index(drop=True)
        if len(de_rows) >= 1:
            j = de_rows.iloc[0].get("jersey_number", np.nan)
            if pd.notna(j): result["LT"] = int(j)
        if len(de_rows) >= 2:
            j = de_rows.iloc[1].get("jersey_number", np.nan)
            if pd.notna(j): result["RT"] = int(j)
        return result
    except Exception:
        return {}


# ── FAN CHART DEFENSIVO ────────────────────────────────────────────────────────
def draw_fan_chart(plays_team, team):
    carries = len(plays_team)
    if carries == 0:
        print(f"No hay datos de carrera cedida para {team}")
        return

    yards = plays_team["yards_gained"].sum()
    ypc   = yards / carries if carries > 0 else 0.0
    tds   = int(plays_team["rush_touchdown"].fillna(0).sum()) \
            if "rush_touchdown" in plays_team.columns else 0
    bigs  = int((plays_team["yards_gained"] >= 10).sum())
    fums  = int(plays_team["fumble"].fillna(0).sum()) \
            if "fumble" in plays_team.columns else 0

    gap_data = {}
    for gap in GAP_ORDER:
        sub = plays_team[plays_team["gap"] == gap]["epa"]
        n   = len(sub)
        gap_data[gap] = {"epa": sub.mean() if n >= MIN_CARRIES else np.nan, "n": n}

    fig, ax = plt.subplots(figsize=(11, 7.5), facecolor=BG)
    ax.set_facecolor(BG)
    ax.axis("off")
    ax.set_xlim(-4.8, 4.8)
    ax.set_ylim(-0.6, 5.0)

    rx, ry = RB_XY

    # Etiquetas de los huecos exteriores (las flechas LE/RE no tienen circulo OL)
    for _gap in ("LE", "RE"):
        _gx, _gy = GAP_XY[_gap]
        ax.text(_gx, _gy - 0.55, _gap, ha="center", va="top",
                color="#8a93a6", fontsize=9, fontweight="bold", zorder=6)

    ol_numbers = get_dl_starters(team)

    # ── Curvas Bézier RB → base de flecha ────────────────────────────────────
    for gap in GAP_ORDER:
        px, py = GAP_XY[gap]
        epa = gap_data[gap]["epa"]
        col = COL_GOOD if (not np.isnan(epa) and epa <= 0) else COL_BAD
        if np.isnan(epa):
            col = GRID
        ctrl_x  = rx + (px - rx) * CTRL_FACTOR
        ctrl_y  = CTRL_Y
        tan_x, tan_y = px - ctrl_x, py - ctrl_y
        tan_len = np.hypot(tan_x, tan_y)
        ux, uy  = tan_x / tan_len, tan_y / tan_len
        bx, by  = px - ux * ARROW_LEN, py - uy * ARROW_LEN
        lw      = 3.5 if gap not in ("LE", "RE") else 2.2
        verts   = [(rx, ry), (ctrl_x, ctrl_y), (bx, by)]
        codes   = [MPath.MOVETO, MPath.CURVE3, MPath.CURVE3]
        patch   = mpatches.PathPatch(
            MPath(verts, codes),
            facecolor="none", edgecolor=col,
            linewidth=lw, zorder=2, capstyle="round"
        )
        ax.add_patch(patch)

    # ── Círculos OL de referencia ─────────────────────────────────────────────
    for pos, (cx, cy) in OL_POS.items():
        ol_circle = plt.Circle((cx, cy), OL_R,
                               facecolor="#1c2535", edgecolor=GRID,
                               linewidth=1.2, zorder=5)
        ax.add_patch(ol_circle)
        label  = DL_DISPLAY.get(pos, pos)
        jersey = ol_numbers.get(pos)
        if jersey:
            ax.text(cx, cy + 0.10, label, ha="center", va="center",
                    color=FG, fontsize=9, fontweight="bold", zorder=6)
            ax.text(cx, cy - 0.11, f"#{jersey}", ha="center", va="center",
                    color="#aaaaaa", fontsize=7, zorder=6)
        else:
            ax.text(cx, cy, label, ha="center", va="center",
                    color=FG, fontsize=10, fontweight="bold", zorder=6)

    # ── Flechas (triángulos) + valores EPA ────────────────────────────────────
    for gap in GAP_ORDER:
        px, py = GAP_XY[gap]
        epa    = gap_data[gap]["epa"]
        n      = gap_data[gap]["n"]
        col    = COL_GOOD if (not np.isnan(epa) and epa <= 0) else COL_BAD
        if np.isnan(epa):
            col = "#3a4050"

        ctrl_x  = rx + (px - rx) * CTRL_FACTOR
        tan_x, tan_y = px - ctrl_x, py - CTRL_Y
        tan_len = np.hypot(tan_x, tan_y)
        ux, uy  = tan_x / tan_len, tan_y / tan_len
        perp = np.array([-uy, ux])
        tip  = np.array([px, py])
        base = tip - np.array([ux, uy]) * ARROW_LEN
        v1   = base + perp * ARROW_W
        v2   = base - perp * ARROW_W
        ax.add_patch(plt.Polygon([tip, v1, v2], color=col, zorder=7))

        if not np.isnan(epa):
            sign = "+" if epa >= 0 else ""
            ax.text(px, py + 0.20, f"{sign}{epa:.2f}",
                    ha="center", va="bottom",
                    color=col, fontsize=9.5, fontweight="bold", zorder=8)
        else:
            ax.text(px, py + 0.16, "N/D",
                    ha="center", va="bottom",
                    color="#555555", fontsize=8, zorder=8)

        if n > 0:
            ax.text(px, base[1] - 0.10, f"n={n}",
                    ha="center", va="top",
                    color="#666666", fontsize=6.5, zorder=8)

    # ── Círculo RB (rival) ────────────────────────────────────────────────────
    rb_circle = plt.Circle(RB_XY, RB_R, color=COL_RB, zorder=8)
    ax.add_patch(rb_circle)
    ax.text(rx, ry, "RB", ha="center", va="center",
            color=BG, fontsize=12, fontweight="bold", zorder=9)

    # ── Logo del equipo defensor ──────────────────────────────────────────────
    logo = load_logo(team, base_zoom=0.075)
    if logo:
        ab = AnnotationBbox(logo, (rx - 1.6, ry),
                            frameon=False, zorder=3,
                            box_alignment=(0.5, 0.5))
        ax.add_artist(ab)
    else:
        ax.text(rx - 1.6, ry, team, ha="center", va="center",
                color=FG, fontsize=13, fontweight="bold")

    # Barra de stats (parte superior)
    STATS = [
        (f"{carries}",    "CAR"),
        (f"{int(yards)}", "YDS"),
        (f"{ypc:.1f}",    "YPC"),
        (f"{tds}",        "TD"),
        (f"{bigs}",       "BIG"),
        (f"{fums}",       "FUM"),
    ]
    xs = np.linspace(-3.3, 3.3, len(STATS))
    sy = 4.55
    for i, (val, lbl) in enumerate(STATS):
        ax.text(xs[i], sy + 0.18, val,
                ha="center", va="bottom",
                color=FG, fontsize=11, fontweight="bold", zorder=5)
        ax.text(xs[i], sy + 0.02, lbl,
                ha="center", va="top",
                color="#888888", fontsize=8, zorder=5)
        if i < len(STATS) - 1:
            xsep = (xs[i] + xs[i + 1]) / 2
            ax.plot([xsep, xsep], [sy - 0.12, sy + 0.45],
                    color=GRID, linewidth=0.8, zorder=3)

    # Títulos
    fig.text(0.5, 0.97,
             f"Run Gap Defensivo — {team} | NFL {SEASON}",
             ha="center", va="top", fontsize=14, fontweight="bold", color=FG)
    fig.text(0.5, 0.945,
             "EPA cedido/acarreo por hueco  |  Verde = EPA negativo (buena defensa)  |  n = acarreos cedidos  |  Excluye scrambles QB",
             ha="center", va="top", fontsize=8, color="#888888", fontstyle="italic")
    fig.text(0.01, 0.01, f"Fuente: nflverse-data  |  {sello(SEASON)}",
             ha="left", va="bottom", fontsize=7.5, color="#555555", fontstyle="italic")
    fig.text(0.99, 0.01, "@CuartayDato",
             ha="right", va="bottom", fontsize=9, color="#888888",
             alpha=0.85, fontstyle="italic")

    outfile = salida(f"run_gap_def_{team}_{SEASON}.png", SEASON)
    fig.savefig(outfile, dpi=DPI, facecolor=BG, bbox_inches="tight")
    plt.close(fig)
    print(f"Guardado: {outfile}")


# ── HEATMAP 32 EQUIPOS ─────────────────────────────────────────────────────────
def draw_heatmap(epa_piv, n_piv):
    teams   = epa_piv.index.tolist()
    n_teams = len(teams)
    n_cols  = len(GAP_ORDER)
    cell_w  = 1.4
    cell_h  = 0.52
    logo_w  = 1.2
    fig_w   = logo_w + n_cols * cell_w + 1.2
    fig_h   = max(8, n_teams * cell_h + 2.5)

    fig, ax = plt.subplots(figsize=(fig_w, fig_h), facecolor=BG)
    ax.set_facecolor(BG)
    ax.axis("off")
    ax.set_xlim(-logo_w, n_cols)
    ax.set_ylim(-1, n_teams + 0.8)

    valid = epa_piv.values[~np.isnan(epa_piv.values)]
    v_abs = max(abs(valid.min()), abs(valid.max()), 0.05) if len(valid) else 0.3
    norm  = Normalize(vmin=-v_abs, vmax=v_abs)
    cmap  = plt.cm.RdYlGn_r   # invertido: verde = EPA bajo cedido

    for row_i, team in enumerate(teams):
        y = n_teams - row_i - 1
        for col_j, gap in enumerate(GAP_ORDER):
            val = epa_piv.loc[team, gap]
            n   = n_piv.loc[team, gap]
            x   = col_j
            bg_color = cmap(norm(val)) if not np.isnan(val) else "#1e2430"
            rect = plt.Rectangle((x, y), 1, 1, color=bg_color,
                                  linewidth=0.4, edgecolor=BG, zorder=1)
            ax.add_patch(rect)
            if not np.isnan(val):
                sign      = "+" if val >= 0 else ""
                _r, _g, _b = bg_color[0], bg_color[1], bg_color[2]
                txt_color = "#0a0e13" if (0.299*_r + 0.587*_g + 0.114*_b) > 0.45 else FG
                ax.text(x + 0.5, y + 0.60, f"{sign}{val:.3f}",
                        ha="center", va="center",
                        color=txt_color, fontsize=8, fontweight="bold", zorder=2)
                ax.text(x + 0.5, y + 0.25, f"n={n}",
                        ha="center", va="center",
                        color=txt_color, fontsize=6.5, zorder=2)
            else:
                ax.text(x + 0.5, y + 0.5, "—",
                        ha="center", va="center",
                        color="#444444", fontsize=10, zorder=2)

    for row_i, team in enumerate(teams):
        y   = n_teams - row_i - 1
        img = load_logo(team, base_zoom=0.036)
        if img is not None:
            ab = AnnotationBbox(img, (-logo_w / 2, y + 0.5),
                                frameon=False, zorder=3,
                                box_alignment=(0.5, 0.5))
            ax.add_artist(ab)
        else:
            ax.text(-logo_w / 2, y + 0.5, team,
                    ha="center", va="center",
                    color=FG, fontsize=7.5, fontweight="bold")

    for col_j, gap in enumerate(GAP_ORDER):
        ax.text(col_j + 0.5, n_teams + 0.35,
                GAP_LABELS[gap],
                ha="center", va="center",
                color=FG, fontsize=8, fontweight="bold", linespacing=1.3)
    ax.axhline(n_teams, color=GRID, linewidth=0.8, zorder=3)

    sm = ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    cbar_ax = fig.add_axes([0.92, 0.12, 0.02, 0.70])
    cb = fig.colorbar(sm, cax=cbar_ax)
    cb.set_label("EPA cedido\n(- = mejor defensa)", color=FG, fontsize=8)
    cb.ax.yaxis.set_tick_params(color=FG, labelsize=7)
    plt.setp(cb.ax.yaxis.get_ticklabels(), color=FG)
    cb.outline.set_edgecolor(GRID)

    fig.text(0.5, 0.99,
             f"Eficiencia defensiva contra la carrera por hueco | NFL {SEASON}",
             ha="center", va="top", fontsize=14, fontweight="bold", color=FG)
    fig.text(0.5, 0.975,
             "EPA cedido por direccion de hueco  |  Ordenado por EPA global cedido (mejor defensa arriba)  |  Excluye scrambles QB  |  — = menos de 15 acarreos",
             ha="center", va="top", fontsize=8.5, color="#888888", fontstyle="italic")
    fig.text(0.01, 0.005, f"Fuente: nflverse-data  |  {sello(SEASON)}",
             ha="left", va="bottom", fontsize=7.5, color="#555555", fontstyle="italic")
    fig.text(0.90, 0.005, "@CuartayDato",
             ha="right", va="bottom", fontsize=9, color="#888888",
             alpha=0.85, fontstyle="italic")

    outfile = salida(f"run_gap_defensa_{SEASON}.png", SEASON)
    fig.savefig(outfile, dpi=DPI, facecolor=BG, bbox_inches="tight")
    plt.close(fig)
    print(f"Guardado: {outfile}")


# ── INPUT ──────────────────────────────────────────────────────────────────────
team_input = input("Equipo (siglas, ej: SF — Enter = todos los equipos): ").strip().upper()

# ── CARGA DE DATOS ─────────────────────────────────────────────────────────────
pbp, SEASON = cargar_pbp(SEASON, columns=["play_type", "defteam", "epa",
                                          "run_location", "run_gap", "qb_scramble",
                                          "yards_gained", "rush_touchdown", "fumble",
                                          "two_point_attempt"])
# Sin conversiones de dos puntos: nflverse les da EPA de +-1 (regla del 18-nov-2026)
pbp = pbp[pbp["two_point_attempt"] != 1].copy()
for col in ["epa", "qb_scramble", "yards_gained", "rush_touchdown", "fumble"]:
    pbp[col] = pd.to_numeric(pbp[col], errors="coerce")
pbp["qb_scramble"] = pbp["qb_scramble"].fillna(0)
print(f"PBP filas: {len(pbp):,}")

plays = pbp[
    (pbp["play_type"] == "run") &
    (pbp["qb_scramble"] == 0) &
    pbp["defteam"].notna() &
    pbp["epa"].notna() &
    pbp["run_location"].notna()
].copy()
print(f"Acarreos diseñados: {len(plays):,}")

plays["gap"] = plays.apply(
    lambda r: classify_gap(r["run_location"], r["run_gap"]), axis=1
)
plays = plays[plays["gap"].isin(GAP_ORDER)].copy()
print(f"Con hueco clasificado: {len(plays):,}")

# ── MODO SINGLE TEAM → FAN CHART ──────────────────────────────────────────────
if team_input:
    all_teams = plays["defteam"].dropna().unique()
    if team_input not in all_teams:
        print(f"Equipo '{team_input}' no encontrado. Disponibles: {', '.join(sorted(all_teams))}")
    else:
        draw_fan_chart(plays[plays["defteam"] == team_input].copy(), team_input)

# ── MODO TODOS → HEATMAP ──────────────────────────────────────────────────────
else:
    grp     = plays.groupby(["defteam", "gap"])["epa"].agg(
                  epa_mean="mean", n_carries="count").reset_index()
    epa_piv = grp.pivot(index="defteam", columns="gap", values="epa_mean")
    n_piv   = grp.pivot(index="defteam", columns="gap", values="n_carries").fillna(0).astype(int)

    for col in GAP_ORDER:
        if col not in epa_piv.columns: epa_piv[col] = np.nan
        if col not in n_piv.columns:   n_piv[col]   = 0
    epa_piv = epa_piv[GAP_ORDER]
    n_piv   = n_piv[GAP_ORDER]
    epa_piv = epa_piv.where(n_piv >= MIN_CARRIES)

    overall_epa      = plays.groupby("defteam")["epa"].mean()
    epa_piv["_sort"] = overall_epa
    epa_piv          = epa_piv.sort_values("_sort", ascending=True).drop(columns="_sort")
    n_piv            = n_piv.loc[epa_piv.index]

    # Consola
    print(f"\n{'='*70}")
    print(f"  EPA cedido en carrera por hueco | NFL {SEASON}  (- = mejor defensa)")
    print(f"{'='*70}")
    header = f"{'Def':<5}" + "".join(f"  {g:>8}" for g in GAP_ORDER)
    print(header); print("-" * len(header))
    for tm in epa_piv.index:
        row  = epa_piv.loc[tm]
        vals = "".join(
            f"  {row[g]:+7.3f}" if not np.isnan(row[g]) else f"  {'N/D':>7}"
            for g in GAP_ORDER
        )
        print(f"{tm:<5}{vals}")

    draw_heatmap(epa_piv, n_piv)
