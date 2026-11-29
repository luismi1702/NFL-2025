"""
target_share.py
Para un equipo elegido por el usuario: distribución de blancos y air yards
por receptor. Barras horizontales lado a lado.
NFL 2025
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pbp_loader import cargar_pbp, salida, season_cli, sello
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.offsetbox import OffsetImage, AnnotationBbox

# ── Style constants ─────────────────────────────────────────────────────────
SEASON       = season_cli()   # None = auto-detectar última temporada
BG           = "#0f1115"
FG           = "#EDEDED"
GRID         = "#2a2f3a"
DPI          = 170
LOGOS_DIR    = "logos"
RYG          = LinearSegmentedColormap.from_list("ryg", ["#d84a4a", "#ffd166", "#06d6a0"])

# ── Helpers ──────────────────────────────────────────────────────────────────
def to_num(df, cols):
    for c in cols:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    return df


def pick_col(df, *cands):
    for c in cands:
        if c and c in df.columns:
            return c
    return None


def load_logo(team, base_zoom=0.055):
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


def short_name(full_name):
    if not isinstance(full_name, str):
        return str(full_name)
    parts = full_name.strip().split()
    if len(parts) == 1:
        return parts[0]
    return f"{parts[0][0]}. {' '.join(parts[1:])}"


# ── User input ───────────────────────────────────────────────────────────────
team = input("Equipo (siglas, p.ej. KC): ").strip().upper()

# ── Load data ────────────────────────────────────────────────────────────────
df, SEASON = cargar_pbp(SEASON)
# Sin conversiones de dos puntos: nflverse les da EPA de +-1 (regla del 18-nov-2026)
df = df[df["two_point_attempt"] != 1].copy()
print(f"PBP {SEASON}: {len(df):,} jugadas REG")
to_num(df, ["epa", "air_yards", "yards_gained", "complete_pass"])

# ── Filter ───────────────────────────────────────────────────────────────────
df = df[(df["play_type"] == "pass") & (df["posteam"] == team)].copy()

if df.empty:
    raise SystemExit(f"No se encontraron jugadas de pase para el equipo {team}.")

receiver_col = pick_col(df, "receiver", "receiver_player_name")
if receiver_col is None:
    raise SystemExit("No se encontró columna de receptor en los datos.")

# ── Totals ───────────────────────────────────────────────────────────────────
total_targets = len(df[df[receiver_col].notna()])
total_air     = df["air_yards"].sum() if "air_yards" in df.columns else 0

# ── Aggregate per receiver ────────────────────────────────────────────────────
targeted = df[df[receiver_col].notna()].copy()
grp = (
    targeted.groupby(receiver_col, group_keys=False)
    .agg(
        targets=("epa", "count"),
        air_yards_sum=("air_yards", lambda x: x.sum()),
    )
    .reset_index()
)

# Receiving yards (completions only) for RACR
completions = targeted[targeted["complete_pass"] == 1].copy()
rec_grp = (completions.groupby(receiver_col)["yards_gained"]
           .sum().reset_index()
           .rename(columns={"yards_gained": "rec_yards_sum"}))
grp = grp.merge(rec_grp, on=receiver_col, how="left")
grp["rec_yards_sum"] = grp["rec_yards_sum"].fillna(0)

grp["target_share"]    = grp["targets"] / total_targets * 100
grp["air_yards_share"] = grp["air_yards_sum"] / total_air * 100 if total_air else 0.0

# WOPR: Weighted Opportunity Rating = 1.5 × TGT% + 0.7 × AY% (en decimal)
grp["wopr"] = 1.5 * (grp["target_share"] / 100) + 0.7 * (grp["air_yards_share"] / 100)
# RACR: Receiver Air Conversion Ratio = rec_yards / air_yards
grp["racr"] = np.where(grp["air_yards_sum"] > 0,
                        grp["rec_yards_sum"] / grp["air_yards_sum"], np.nan)

grp = grp.sort_values("targets", ascending=False).reset_index(drop=True)

# ── Top-8 + Otros ─────────────────────────────────────────────────────────────
TOP = 8
if len(grp) > TOP:
    top8  = grp.iloc[:TOP].copy()
    otros = grp.iloc[TOP:].copy()
    _ts  = otros["target_share"].sum()
    _ays = otros["air_yards_share"].sum()
    _ry  = otros["rec_yards_sum"].sum()
    _ay  = otros["air_yards_sum"].sum()
    otros_row = pd.DataFrame([{
        receiver_col:      "Otros",
        "targets":         otros["targets"].sum(),
        "air_yards_sum":   _ay,
        "rec_yards_sum":   _ry,
        "target_share":    _ts,
        "air_yards_share": _ays,
        "wopr":            1.5 * (_ts / 100) + 0.7 * (_ays / 100),
        "racr":            _ry / _ay if _ay > 0 else np.nan,
    }])
    grp_plot = pd.concat([top8, otros_row], ignore_index=True)
else:
    grp_plot = grp.copy()

# Etiquetas con WOPR y RACR para el eje Y
def make_label(row):
    name  = short_name(row[receiver_col])
    racr_s = f"{row['racr']:.2f}" if not pd.isna(row['racr']) else "N/D"
    return f"{name}  WOPR {row['wopr']:.2f} · RACR {racr_s}"

grp_plot["label"] = grp_plot.apply(make_label, axis=1)

# ── Print to console ──────────────────────────────────────────────────────────
print(f"\n{'Receptor':<22} {'Targets':>7}  {'Target %':>9}  {'Air Yds %':>10}  {'WOPR':>6}  {'RACR':>6}")
print("-" * 72)
for _, row in grp_plot.iterrows():
    racr_s = f"{row['racr']:.2f}" if not pd.isna(row['racr']) else " N/D"
    print(f"{row['label']:<22} {row['targets']:>7.0f}  {row['target_share']:>9.1f}%  "
          f"{row['air_yards_share']:>9.1f}%  {row['wopr']:>6.3f}  {racr_s:>6}")

# ── Colors ────────────────────────────────────────────────────────────────────
def bar_colors(series, cmap):
    vmin, vmax = series.min(), series.max()
    norm = Normalize(vmin=vmin, vmax=vmax if vmax != vmin else vmin + 1)
    return [cmap(norm(v)) for v in series]

ts_colors  = bar_colors(grp_plot["target_share"],    RYG)
ay_colors  = bar_colors(grp_plot["air_yards_share"], RYG)

# ── Plot ──────────────────────────────────────────────────────────────────────
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 7), facecolor=BG)

n_rows = len(grp_plot)
y_pos  = np.arange(n_rows)

for ax in (ax1, ax2):
    ax.set_facecolor(BG)
    for spine in ax.spines.values():
        spine.set_edgecolor(GRID)
    ax.tick_params(colors=FG, labelsize=9)
    ax.grid(axis="x", color=GRID, linewidth=0.5, alpha=0.6, zorder=0)

# Left panel — target share
bars1 = ax1.barh(y_pos, grp_plot["target_share"], color=ts_colors, height=0.6, zorder=3)
ax1.set_yticks(y_pos)
ax1.set_yticklabels(grp_plot["label"], color=FG, fontsize=10)
ax1.invert_yaxis()
ax1.set_xlabel("Target share (%)", color=FG, fontsize=10)
ax1.set_title("Target Share", color=FG, fontsize=12, pad=6)
for bar, val in zip(bars1, grp_plot["target_share"]):
    ax1.text(
        bar.get_width() + 0.3,
        bar.get_y() + bar.get_height() / 2,
        f"{val:.1f}%",
        va="center", ha="left", color=FG, fontsize=9, zorder=4,
    )

# Right panel — air yards share
bars2 = ax2.barh(y_pos, grp_plot["air_yards_share"], color=ay_colors, height=0.6, zorder=3)
ax2.set_yticks(y_pos)
ax2.set_yticklabels([""] * n_rows)
ax2.invert_yaxis()
ax2.set_xlabel("Air Yards share (%)", color=FG, fontsize=10)
ax2.set_title("Air Yards Share", color=FG, fontsize=12, pad=6)
for bar, val in zip(bars2, grp_plot["air_yards_share"]):
    ax2.text(
        bar.get_width() + 0.3,
        bar.get_y() + bar.get_height() / 2,
        f"{val:.1f}%",
        va="center", ha="left", color=FG, fontsize=9, zorder=4,
    )

# Titles & credits
fig.text(0.5,  0.97, f"Distribución de blancos — NFL {SEASON}",
         ha="center", va="top", fontsize=16, fontweight="bold", color=FG)
fig.text(0.5,  0.92,
         "Target share (%) y Air Yards share (%) por receptor | Toda la temporada",
         ha="center", va="top", fontsize=10, color="#888888", fontstyle="italic")
fig.text(0.01, 0.01, f"Fuente: nflverse-data  ·  {sello(SEASON)}",
         ha="left", va="bottom", fontsize=7.5, color="#555555", fontstyle="italic")
fig.text(0.99, 0.01, "@CuartayDato",
         ha="right", va="bottom", fontsize=9, color="#888888", alpha=0.85, fontstyle="italic")

fig.tight_layout(rect=[0, 0.03, 1, 0.91])

# Logo del equipo en el área del título (después de tight_layout para no interferir)
logo = load_logo(team, base_zoom=0.09)
if logo:
    logo_ax = fig.add_axes([0.87, 0.905, 0.10, 0.085])
    logo_ax.set_facecolor(BG)
    logo_ax.axis("off")
    ab = AnnotationBbox(logo, (0.5, 0.5), frameon=False,
                        xycoords="axes fraction", box_alignment=(0.5, 0.5))
    logo_ax.add_artist(ab)

out = salida(f"target_share_{team}_{SEASON}.png", SEASON)
fig.savefig(out, dpi=DPI, bbox_inches="tight", facecolor=BG)
plt.close(fig)
print(f"\nGuardado: {out}")
