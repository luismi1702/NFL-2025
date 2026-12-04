"""
run_gap_32.py
Los 32 ataques en una sola imagen: por dónde corren sus RB y con qué éxito.
Un abanico por equipo (RB -> 7 huecos), grosor = carreras por ese hueco,
cifra = % de éxito (EPA > 0). Color SOLO en los extremos de cada hueco:
top 5 de la liga en verde, últimos 5 en rojo, resto gris (regla RYG).
Ordenados por % de éxito global de sus RB. Arriba a la derecha, la media de
la liga por hueco, que hace de leyenda.

Solo carreras diseñadas de RB/FB (sin QB: los sneaks inflan el centro), sin
scrambles ni conversiones de dos puntos. Lado = el del ataque (nflverse).
Uso: python run_gap_32.py [--season S] [--week W]
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.path import Path as MPath
from pbp_loader import cargar_pbp, cargar_rosters, salida, season_cli, sello, week_cli
import estilo as E

SEASON = season_cli()
HASTA = week_cli()
MIN_VISIBLE = 10          # menos carreras por un hueco: flecha apagada y sin color
DPI = 380                 # lienzo 4:5 a 2052x2565: se amplía en el móvil

GAP_ORDER = ["LE", "LT", "LG", "C", "RG", "RT", "RE"]
GAP_TXT = {"LE": "por fuera, a la izquierda", "LT": "por el tackle izquierdo",
           "LG": "por el guard izquierdo", "C": "por el centro", "RG": "por el guard derecho",
           "RT": "por el tackle derecho", "RE": "por fuera, a la derecha"}
OL_POS = {"LT": -2.8, "LG": -1.5, "C": 0.0, "RG": 1.5, "RT": 2.8}
GAP_X = {"LE": -4.0, "LT": -2.15, "LG": -0.94, "C": 0.0, "RG": 0.94, "RT": 2.15, "RE": 4.0}
GAP_Y = {"LE": 2.5, "LT": 3.0, "LG": 3.0, "C": 3.3, "RG": 3.0, "RT": 3.0, "RE": 2.5}
RB_XY = (0.0, 0.75)
OL_Y, OL_R = 2.5, 0.36
ARROW_LEN, ARROW_W = 0.42, 0.24
CTRL_FACTOR, CTRL_Y = 0.85, 0.95


def classify_gap(loc, gap):
    if loc == "middle":
        return "C"
    lado = {"left": "L", "right": "R"}.get(loc)
    tipo = {"end": "E", "tackle": "T", "guard": "G"}.get(gap)
    return lado + tipo if lado and tipo else None


# ── Datos ─────────────────────────────────────────────────────────────────────
pbp, SEASON = cargar_pbp(SEASON, columns=["play_type", "posteam", "epa", "week", "run_location",
                                          "run_gap", "qb_scramble", "two_point_attempt",
                                          "rusher_player_id"])
pbp = pbp[pbp["two_point_attempt"] != 1]
if HASTA:
    pbp = pbp[pbp["week"] <= HASTA]
ros, _ = cargar_rosters(SEASON)
pos = ros.drop_duplicates("gsis_id").set_index("gsis_id")["position"]

c = pbp[(pbp.play_type == "run") & (pd.to_numeric(pbp.qb_scramble, errors="coerce").fillna(0) == 0)
        & pbp.posteam.notna() & pbp.epa.notna() & pbp.run_location.notna()].copy()
c["pos"] = c.rusher_player_id.map(pos)
print(f"Carreras diseñadas: {len(c):,} · posiciones: {c.pos.value_counts().to_dict()}")
c = c[c.pos.isin(["RB", "FB"])].copy()
c["gap"] = [classify_gap(l, g) for l, g in zip(c.run_location, c.run_gap)]
c = c[c.gap.isin(GAP_ORDER)]
c["exito"] = (c.epa > 0).astype(float)
semana = int(c.week.max())
print(f"Carreras de RB/FB con hueco: {len(c):,} (hasta sem. {semana})")

eq = c.groupby("posteam").exito.agg(["mean", "size"]).rename(columns={"mean": "e", "size": "n"})
eq["rk"] = eq.e.rank(ascending=False, method="min").astype(int)
eq = eq.sort_values(["rk", "n"], ascending=[True, False])

g = c.groupby(["posteam", "gap"]).exito.agg(["mean", "size"]).rename(
    columns={"mean": "e", "size": "n"}).reset_index()
# puesto por hueco solo entre los equipos con muestra suficiente en ese hueco
g["rk"] = np.nan
m = g.n >= MIN_VISIBLE
g.loc[m, "rk"] = g[m].groupby("gap").e.rank(ascending=False, method="min")
nvalidos = g[m].groupby("gap").size()
G = {(r.posteam, r.gap): r for r in g.itertuples()}
liga = c.groupby("gap").exito.mean()
uso_liga = c.groupby("gap").size()

print(f"\n{'':4}{'Equipo':6}{'Éxito':>7}{'n':>5}  " + "".join(f"{x:>11}" for x in GAP_ORDER))
for t, r in eq.iterrows():
    fila = []
    for x in GAP_ORDER:
        d = G.get((t, x))
        fila.append(f"{d.e:5.0%}({'' if np.isnan(d.rk) else int(d.rk)},{d.n})" if d else "-")
    print(f"{r.rk:>3} {t:6}{r.e:7.1%}{r.n:5}  " + "".join(f"{s:>11}" for s in fila))
print("Liga: " + " ".join(f"{x} {liga[x]:.1%} ({uso_liga[x]})" for x in GAP_ORDER))


# ── Dibujo ────────────────────────────────────────────────────────────────────
def color_hueco(d, gap):
    if d is None or d.n < MIN_VISIBLE or np.isnan(d.rk):
        return E.NEUTRO
    n = int(nvalidos[gap])
    rk = int(d.rk)
    return E.RYG[2] if rk <= 5 else E.RYG[0] if rk > n - 5 else E.NEUTRO


def abanico(ax, datos, col_rb, size_pct=5.6, max_n=60, lw_max=3.4, liga_modo=False):
    """datos: {gap: (exito, n, color, apagado)}"""
    rx, ry = RB_XY
    for gap in GAP_ORDER:
        if gap not in datos:
            continue
        e, n, col, apagado = datos[gap]
        px, py = GAP_X[gap], GAP_Y[gap]
        cx = rx + (px - rx) * CTRL_FACTOR
        tx, ty = px - cx, py - CTRL_Y
        tl = np.hypot(tx, ty)
        ux, uy = tx / tl, ty / tl
        bx, by = px - ux * ARROW_LEN, py - uy * ARROW_LEN
        al = 0.35 if apagado else 1.0
        lw = 0.5 + lw_max * min(n / max_n, 1)
        ax.add_patch(mpatches.PathPatch(MPath([(rx, ry), (cx, CTRL_Y), (bx, by)],
                                              [MPath.MOVETO, MPath.CURVE3, MPath.CURVE3]),
                                        fc="none", ec=col, lw=lw, alpha=al, zorder=2,
                                        capstyle="round"))
        perp = np.array([-uy, ux])
        tip = np.array([px, py])
        base = tip - np.array([ux, uy]) * ARROW_LEN
        ax.add_patch(plt.Polygon([tip, base + perp * ARROW_W, base - perp * ARROW_W], color=col,
                                 alpha=al, zorder=3, lw=0))
        ax.text(px, py + 0.32, f"{e * 100:.0f}", ha="center", va="bottom", family=E.DISP,
                weight=800 if not apagado else "normal", size=size_pct,
                color=E.FG if not apagado else E.GRIS2, zorder=8)
    for p, x in OL_POS.items():
        ax.add_patch(plt.Circle((x, OL_Y), OL_R, fc="#1c2230", ec=E.GRID, lw=0.4, zorder=5))
        if liga_modo:
            ax.text(x, OL_Y, p, ha="center", va="center", family=E.TXT, weight="bold",
                    size=3.6, color=E.GRIS1, zorder=6)
    ax.add_patch(plt.Circle(RB_XY, 0.40, color=col_rb, zorder=8))
    if liga_modo:
        ax.text(*RB_XY, "RB", ha="center", va="center", family=E.TXT, weight="bold", size=3.6,
                color="white", zorder=9)


fig = E.lienzo()
cap = lambda t: t[:1].upper() + t[1:]   # noqa: E731
# Titular automático: los que mejor y peor corren. Si hay empate práctico
# (menos de 1 punto con el primero o el último) van juntos: nada de
# "mejor que nadie" con una décima de ventaja.
arriba = [t for t in eq.index if eq.e[t] >= eq.e.iloc[0] - 0.01]
abajo = [t for t in eq.index[::-1] if eq.e[t] <= eq.e.iloc[-1] + 0.01][::-1]


def lista(ts):
    n = [E.nombre_equipo(t) for t in ts]
    return n[0] if len(n) == 1 else ", ".join(n[:-1]) + " y " + n[-1]


na, nb = lista(arriba), lista(abajo)
verbo = "corren" if len(arriba) > 1 or na.lower().startswith("los ") else "corre"
tit = f"{cap(na)} {verbo} mejor que nadie; {nb}, peor."
E.antetitulo(fig, "Líneas ofensivas · carrera por hueco", y=0.965)
y = E.titular(fig, tit, y=0.948, size=18, ancho=0.57)


def cifras(ts):
    out = []
    for i, t in enumerate(ts):
        if i:
            out.append((" y" if i == len(ts) - 1 else ",", E.GRIS1, "normal"))
        out += [(E.nombre_equipo(t), E.FG, "bold"), (f"({E.pct(eq.e[t])})", E.GRIS1, "normal")]
    return out


y = E.texto_rico(fig, E.L, y - 0.008,
                 [("% de éxito de las carreras de sus RB:", E.GRIS1, "normal")] + cifras(arriba)
                 + [("frente a", E.GRIS1, "normal")] + cifras(abajo)
                 + [(f". Media de la NFL: {E.pct(c.exito.mean())}.", E.GRIS1, "normal")],
                 size=7, ancho=0.57)
print("y bajo el contexto:", round(y, 3))

# Leyenda: la media de la liga en un abanico grande, arriba a la derecha
axl = fig.add_axes([0.665, 0.835, 0.285, 0.135])
axl.axis("off")
axl.set_xlim(-4.7, 4.7)
axl.set_ylim(0.2, 4.6)
abanico(axl, {x: (liga[x], uso_liga[x] / 32, E.ACCENT, False) for x in GAP_ORDER}, E.ACCENT,
        size_pct=6.5, max_n=60, lw_max=3.4, liga_modo=True)
fig.text(0.8075, 0.972, "MEDIA DE LA NFL · % DE ÉXITO", ha="center", va="center", family=E.TXT,
         weight="semibold", size=5, color=E.GRIS1)

# Rejilla 4 x 8
x0, x1, y_top, y_bot = 0.035, 0.965, 0.805, 0.075
ncol, nfil = 4, 8
cw, ch = (x1 - x0) / ncol, (y_top - y_bot) / nfil
gap_x, gap_y = 0.006, 0.006
banda = 0.018
for i, (t, r) in enumerate(eq.iterrows()):
    fi, co = divmod(i, ncol)
    cx0 = x0 + co * cw + gap_x / 2
    cy1 = y_top - fi * ch - gap_y / 2
    w, h = cw - gap_x, ch - gap_y
    E.tarjeta(fig, cy1 - h, cy1, cx0, cx0 + w)
    col = E.color_equipo(t)
    fig.add_artist(mpatches.FancyBboxPatch((cx0, cy1 - banda), w, banda,
                                           boxstyle="round,pad=0,rounding_size=0.004",
                                           transform=fig.transFigure, fc=col, ec="none", zorder=1))
    txt_col = "white" if E.contraste(col, "#ffffff") >= E.contraste(col, "#111111") else "#111111"
    fig.text(cx0 + 0.006, cy1 - banda / 2, f"{int(r.rk)}º", ha="left", va="center", family=E.DISP,
             weight=800, size=6.2, color=txt_col, zorder=3)
    fig.text(cx0 + 0.034, cy1 - banda / 2, E.nombre_equipo(t).upper(), ha="left", va="center",
             family=E.TXT, weight="bold", size=4.6, color=txt_col, zorder=3)
    fig.text(cx0 + w - 0.027, cy1 - banda / 2, E.pct(r.e), ha="right", va="center",
             family=E.DISP, weight=800, size=6.2, color=txt_col, zorder=3)
    E.poner_logo(fig, t, cx0 + w - 0.013, cy1 - banda / 2, zoom=0.0055)
    ax = fig.add_axes([cx0 + 0.004, cy1 - h + 0.002, w - 0.008, h - banda - 0.004])
    ax.axis("off")
    ax.set_xlim(-4.7, 4.7)
    ax.set_ylim(0.2, 4.35)
    datos = {}
    for x in GAP_ORDER:
        d = G.get((t, x))
        if d is None:
            continue
        datos[x] = (d.e, d.n, color_hueco(d, x), d.n < MIN_VISIBLE)
    abanico(ax, datos, col)

sello_txt = f"NFL {SEASON} · datos hasta sem. {HASTA}" if HASTA else sello(SEASON)
fig.text(E.L - 0.02, 0.058, "% de éxito (EPA > 0) de las carreras diseñadas de RB por cada hueco, visto desde el ataque."
         f" Verde: top 5 de la NFL en ese hueco; rojo: últimos 5.\nGrosor = carreras."
         f" Apagado: menos de {MIN_VISIBLE} carreras. Sin QB ni scrambles.",
         family=E.TXT, size=5.2, color=E.GRIS2, fontstyle="italic", va="center", linespacing=1.4)
E.pie(fig, None, f"{sello_txt} · nflverse PBP", y=0.03)
E.guardar(fig, salida(f"run_gap_32_{SEASON}.png", SEASON), dpi=DPI)
