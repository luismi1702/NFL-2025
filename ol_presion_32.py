"""
ol_presion_32.py
Las 32 líneas ofensivas en una sola imagen: cuánta presión ceden y de dónde
les llega. Hermana de run_gap_32.py (mismo formato de rejilla 4 x 8).

- Banda de cada equipo: % de dropbacks con presión (PFR semanal: hurries,
  golpes y sacks del QB), puesto de menos a más.
- Diagrama: el bolsillo (5 OL y el QB) y la presión que entra:
    FUERA  = edges (DE/OLB), dos flechas rodeando a los tackles
    DENTRO = interiores (DT/NT, y DE de 280 lb o más), por los guards
    BLITZ  = linebackers y secundaria, por el centro desde la 2ª línea
  Cifra = sacks + golpes al QB de ese origen por cada 100 dropbacks. Solo
  sacks y golpes traen autor en los datos públicos (los hurries no), así que
  los tres orígenes NO suman la presión total de la banda.
  Los datos públicos no dicen el LADO del defensor: las dos flechas de fuera
  son la misma cifra (los dos edges juntos).
- Color SOLO en los extremos: top 5 de la NFL en ese origen (menos presión)
  verde, últimos 5 rojo, resto gris (regla RYG).

Se cuenta solo en los partidos que ya están en el PFR semanal (el PBP llega
antes), para que presión y dropbacks salgan del mismo conjunto.
Uso: python ol_presion_32.py [--season S] [--week W]
"""

import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.path import Path as MPath
from pbp_loader import (cargar_pbp, cargar_rosters, cargar_stats, cargar_pfr, salida,
                        season_cli, week_cli)
import estilo as E

sys.stdout.reconfigure(encoding="utf-8")
SEASON = season_cli()
HASTA = week_cli()
DPI = 380
ORIG = ["EXT", "INT", "BLZ"]
ORIG_TXT = {"EXT": "fuera", "INT": "dentro", "BLZ": "blitz"}

# Misma clasificación que oline_presion_origen.py / dline_presion_origen.py
MAPA_DEPTH = {
    "DT": "INT", "NT": "INT",
    "DE": "EXT", "OLB": "EXT", "EDGE": "EXT", "RUSH": "EXT", "JACK": "EXT", "LEO": "EXT",
    "LB": "BLZ", "ILB": "BLZ", "MLB": "BLZ", "WLB": "BLZ", "SLB": "BLZ",
    "MIKE": "BLZ", "WILL": "BLZ", "SAM": "BLZ",
    "CB": "BLZ", "DB": "BLZ", "S": "BLZ", "FS": "BLZ", "SS": "BLZ", "NB": "BLZ",
}
MAPA_POS = {"DT": "INT", "NT": "INT", "DE": "EXT", "OLB": "EXT", "EDGE": "EXT",
            "LB": "BLZ", "ILB": "BLZ", "MLB": "BLZ",
            "CB": "BLZ", "S": "BLZ", "FS": "BLZ", "SS": "BLZ", "DB": "BLZ"}
PESO_INTERIOR = 280


def clasificar(depth, pos, peso=None):
    d = depth.strip().upper() if isinstance(depth, str) else ""
    if d == "DE" and peso and float(peso) >= PESO_INTERIOR:
        return "INT"
    if d in MAPA_DEPTH:
        return MAPA_DEPTH[d]
    if isinstance(pos, str) and pos.strip().upper() in MAPA_POS:
        return MAPA_POS[pos.strip().upper()]
    return None


# ── Datos ─────────────────────────────────────────────────────────────────────
# Presión: el acumulado oficial de PFR, si va por delante de la suma semanal.
# El 04-dic-2026 el semanal traía la sem. 12 a medias (17,9% de presión frente
# al 21-24% de las demás; la mitad de los golpes del PBP) y el acumulado la
# traía entera (2.963 presiones frente a 2.915). Si el acumulado se queda
# PARADO (pasó en oct-2026), cargar_pfr lo reconstruye desde el semanal.
pfr_w, _ = cargar_pfr("pass", SEASON, semanal=True)
semana = int(pfr_w.week.max())
if HASTA and HASTA < semana:
    sys.exit("Con --week anterior a la última de PFR no hay acumulado: no implementado")
pfr_a, _ = cargar_pfr("pass", SEASON)
pfr_a = pfr_a[~pfr_a.team.isin(["2TM", "3TM", "4TM"])]
press_a = pd.to_numeric(pfr_a.times_pressured, errors="coerce").groupby(pfr_a.team).sum()
press_w = pfr_w.groupby("team").times_pressured.sum()
print(f"PFR presión: acumulado {press_a.sum():.0f} · semanal hasta sem. {semana} {press_w.sum():.0f}")
PRESS = press_a if press_a.sum() >= press_w.sum() else press_w
por_sem = pfr_w.groupby("week").times_pressured.sum()
print("  semanal por semana:", por_sem.astype(int).to_dict())

df, SEASON = cargar_pbp(SEASON)
df = df[(df.week <= semana) & (df.two_point_attempt != 1)]   # sin conversiones de 2
for col in ["qb_dropback", "sack", "qb_hit"]:
    df[col] = pd.to_numeric(df[col], errors="coerce")
drops = df[(df.qb_dropback == 1) & df.posteam.notna()].copy()
print(f"Partidos PBP hasta sem. {semana}: {df.game_id.nunique()} · en PFR semanal: "
      f"{pfr_w.game_id.nunique()} · dropbacks: {len(drops):,}")

ros, _ = cargar_rosters(SEASON)
id2 = {}
for r in ros.itertuples():
    if pd.notna(r.gsis_id):
        cl = clasificar(r.depth_chart_position, r.position, r.weight)
        if cl:
            id2[r.gsis_id] = cl
st, _ = cargar_stats(SEASON)
for r in st.drop_duplicates("player_id").itertuples():
    if pd.notna(r.player_id) and r.player_id not in id2:
        cl = clasificar(None, r.position)
        if cl:
            id2[r.player_id] = cl

ev = []
for col in ["sack_player_id", "half_sack_1_player_id", "half_sack_2_player_id",
            "qb_hit_1_player_id", "qb_hit_2_player_id"]:
    sub = drops[drops[col].notna()]
    ev += [(t, id2.get(p)) for t, p in zip(sub.posteam, sub[col])]
ev = pd.DataFrame(ev, columns=["posteam", "o"])
print(f"Sacks y golpes con autor: {len(ev):,} · sin clasificar: {ev.o.isna().sum()}")
ev = ev.dropna()

T = pd.DataFrame({"db": drops.groupby("posteam").size()})
T["press"] = PRESS.reindex(T.index)
T["p"] = T.press / T.db
for o in ORIG:
    T[o] = ev[ev.o == o].groupby("posteam").size().reindex(T.index).fillna(0) / T.db * 100
    T[o + "_rk"] = T[o].rank(method="min").astype(int)
T["rk"] = T.p.rank(method="min").astype(int)
T = T.sort_values(["rk", "db"])
liga = {o: ev[ev.o == o].shape[0] / len(drops) * 100 for o in ORIG}
liga_p = T.press.sum() / T.db.sum()

print(f"\n{'':4}{'Eq':5}{'Pres%':>7}{'db':>5}" + "".join(f"{o:>11}" for o in ORIG))
for t, r in T.iterrows():
    print(f"{r.rk:>3} {t:5}{r.p:7.1%}{int(r.db):>5}"
          + "".join(f"{r[o]:6.1f}({int(r[o + '_rk']):>2})" for o in ORIG))
print(f"Liga: presión {liga_p:.1%} · " + " · ".join(f"{o} {v:.1f}" for o, v in liga.items()))


# ── Dibujo ────────────────────────────────────────────────────────────────────
OL_X = [-2.8, -1.4, 0.0, 1.4, 2.8]
OL_Y, OL_R = 1.9, 0.42
QB = (0.0, 0.55)
ARROW_LEN, ARROW_W = 0.42, 0.26


def flecha(ax, pts, col, lw, al=1.0, ls="-"):
    """Curva cuadrática pts[0] -> pts[2] con control pts[1] y punta en pts[2]."""
    (x0, y0), (cx, cy), (px, py) = pts
    tx, ty = px - cx, py - cy
    tl = np.hypot(tx, ty)
    ux, uy = tx / tl, ty / tl
    bx, by = px - ux * ARROW_LEN, py - uy * ARROW_LEN
    ax.add_patch(mpatches.PathPatch(MPath([(x0, y0), (cx, cy), (bx, by)],
                                          [MPath.MOVETO, MPath.CURVE3, MPath.CURVE3]),
                                    fc="none", ec=col, lw=lw, alpha=al, zorder=2,
                                    capstyle="round", ls=ls))
    perp = np.array([-uy, ux])
    tip = np.array([px, py])
    base = tip - np.array([ux, uy]) * ARROW_LEN
    ax.add_patch(plt.Polygon([tip, base + perp * ARROW_W, base - perp * ARROW_W], color=col,
                             alpha=al, zorder=3, lw=0))


RUTAS = {   # de dónde sale cada flecha y dónde muere (junto al QB)
    "EXT": [[(-4.3, 4.0), (-4.3, 0.9), (-0.55, 0.62)], [(4.3, 4.0), (4.3, 0.9), (0.55, 0.62)]],
    "INT": [[(-0.95, 4.0), (-0.75, 2.2), (-0.32, 1.02)], [(0.95, 4.0), (0.75, 2.2), (0.32, 1.02)]],
    "BLZ": [[(0.0, 4.6), (0.0, 3.0), (0.0, 1.07)]],
}
LABEL_XY = {"EXT": (-3.55, 4.15), "INT": (-1.5, 4.55), "BLZ": (1.35, 4.55)}


def color(rk):
    return E.RYG[2] if rk <= 5 else E.RYG[0] if rk > 27 else E.NEUTRO


def bolsillo(ax, vals, col_qb, size=5.6, lw_max=3.0, leyenda=False, colores=None):
    for o in ORIG:
        v = vals[o]
        c = colores[o] if colores else E.ACCENT
        lw = 0.6 + lw_max * min(v / 14, 1)
        for ruta in RUTAS[o]:
            flecha(ax, ruta, c, lw, ls=(0, (2, 1.2)) if o == "BLZ" else "-")
        lx, ly = LABEL_XY[o]
        ax.text(lx, ly, E.num(v, 1, signo=False), ha="center", va="bottom", family=E.DISP,
                weight=800, size=size, color=E.FG, zorder=8)
        ax.text(lx, ly - 0.08, ORIG_TXT[o].upper(), ha="center", va="top", family=E.TXT,
                weight="semibold", size=size * 0.5, color=E.GRIS1, zorder=8)
        if o == "EXT":   # la misma cifra vale para los dos edges
            ax.text(-lx, ly, E.num(v, 1, signo=False), ha="center", va="bottom",
                    family=E.DISP, weight=800, size=size, color=E.FG, zorder=8)
            ax.text(-lx, ly - 0.08, "FUERA", ha="center", va="top", family=E.TXT,
                    weight="semibold", size=size * 0.5, color=E.GRIS1, zorder=8)
    for x, p in zip(OL_X, ["LT", "LG", "C", "RG", "RT"]):
        ax.add_patch(plt.Circle((x, OL_Y), OL_R, fc="#1c2230", ec=E.GRID, lw=0.4, zorder=5))
        if leyenda:
            ax.text(x, OL_Y, p, ha="center", va="center", family=E.TXT, weight="bold",
                    size=3.6, color=E.GRIS1, zorder=6)
    ax.add_patch(plt.Circle(QB, 0.42, color=col_qb, zorder=8))
    if leyenda:
        ax.text(*QB, "QB", ha="center", va="center", family=E.TXT, weight="bold", size=3.6,
                color="white", zorder=9)


def lista(ts):
    n = [E.nombre_equipo(t) for t in ts]
    return n[0] if len(n) == 1 else ", ".join(n[:-1]) + " y " + n[-1]


fig = E.lienzo()
cap = lambda t: t[:1].upper() + t[1:]   # noqa: E731
# Titular automático: quién cede menos y quién más (empate práctico: < 1 punto)
arriba = [t for t in T.index if T.p[t] <= T.p.iloc[0] + 0.01]
abajo = [t for t in T.index if T.p[t] >= T.p.iloc[-1] - 0.01]
na, nb = lista(arriba), lista(abajo)
v1 = "protegen" if len(arriba) > 1 or na.lower().startswith("los ") else "protege"
tit = f"{cap(na)} {v1} mejor que nadie; {nb}, peor."
E.antetitulo(fig, "Líneas ofensivas · presión cedida y de dónde llega", y=0.965)
y = E.titular(fig, tit, y=0.948, size=18, ancho=0.57)


def cifras(ts):
    out = []
    for i, t in enumerate(ts):
        if i:
            out.append((" y" if i == len(ts) - 1 else ",", E.GRIS1, "normal"))
        out += [(E.nombre_equipo(t), E.FG, "bold"), (f"({E.pct(T.p[t])})", E.GRIS1, "normal")]
    return out


y = E.texto_rico(fig, E.L, y - 0.008,
                 [("% de dropbacks con presión:", E.GRIS1, "normal")] + cifras(arriba)
                 + [("frente a", E.GRIS1, "normal")] + cifras(abajo)
                 + [(f". Media de la NFL: {E.pct(liga_p)}.", E.GRIS1, "normal")],
                 size=7, ancho=0.57)
print("y bajo el contexto:", round(y, 3))

axl = fig.add_axes([0.665, 0.835, 0.285, 0.13])
axl.axis("off")
axl.set_xlim(-4.9, 4.9)
axl.set_ylim(0.0, 5.3)
bolsillo(axl, liga, E.ACCENT, size=6.5, leyenda=True)
fig.text(0.8075, 0.972, "MEDIA DE LA NFL · POR 100 DROPBACKS", ha="center", va="center",
         family=E.TXT, weight="semibold", size=5, color=E.GRIS1)

x0, x1, y_top, y_bot = 0.035, 0.965, 0.805, 0.075
cw, ch = (x1 - x0) / 4, (y_top - y_bot) / 8
banda = 0.018
for i, (t, r) in enumerate(T.iterrows()):
    fi, co = divmod(i, 4)
    cx0 = x0 + co * cw + 0.003
    cy1 = y_top - fi * ch - 0.003
    w, h = cw - 0.006, ch - 0.006
    E.tarjeta(fig, cy1 - h, cy1, cx0, cx0 + w)
    col = E.color_equipo(t)
    fig.add_artist(mpatches.FancyBboxPatch((cx0, cy1 - banda), w, banda,
                                           boxstyle="round,pad=0,rounding_size=0.004",
                                           transform=fig.transFigure, fc=col, ec="none", zorder=1))
    tc = "white" if E.contraste(col, "#ffffff") >= E.contraste(col, "#111111") else "#111111"
    fig.text(cx0 + 0.006, cy1 - banda / 2, f"{int(r.rk)}º", ha="left", va="center",
             family=E.DISP, weight=800, size=6.2, color=tc, zorder=3)
    fig.text(cx0 + 0.034, cy1 - banda / 2, E.nombre_equipo(t).upper(), ha="left", va="center",
             family=E.TXT, weight="bold", size=4.6, color=tc, zorder=3)
    fig.text(cx0 + w - 0.027, cy1 - banda / 2, E.pct(r.p), ha="right", va="center",
             family=E.DISP, weight=800, size=6.2, color=tc, zorder=3)
    E.poner_logo(fig, t, cx0 + w - 0.013, cy1 - banda / 2, zoom=0.0055)
    ax = fig.add_axes([cx0 + 0.004, cy1 - h + 0.002, w - 0.008, h - banda - 0.004])
    ax.axis("off")
    ax.set_xlim(-4.9, 4.9)
    ax.set_ylim(0.0, 5.3)
    bolsillo(ax, {o: r[o] for o in ORIG}, col,
             colores={o: color(int(r[o + "_rk"])) for o in ORIG})

fig.text(E.L - 0.02, 0.058,
         "Banda: % de dropbacks con presión (hurries, golpes y sacks; PFR). Flechas: sacks y golpes al QB "
         "por cada 100 dropbacks según quién los dio (los hurries no traen autor).\n"
         "Fuera = edges (DE/OLB); dentro = DT/NT; blitz = LB y secundaria. Sin lado: las dos flechas "
         "de fuera son la misma cifra. Verde: top 5 (menos); rojo: últimos 5.",
         family=E.TXT, size=4.9, color=E.GRIS2, fontstyle="italic", va="center", linespacing=1.4)
E.pie(fig, None, f"NFL {SEASON} · datos hasta sem. {semana} · PFR y nflverse PBP", y=0.03)
E.guardar(fig, salida(f"ol_presion_32_{SEASON}.png", SEASON), dpi=DPI)
