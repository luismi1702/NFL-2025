"""
ol_carrera_vs_pase.py
Las 32 líneas ofensivas en un solo gráfico: X = cómo corren (% de éxito de las
carreras de sus RB), Y = cómo protegen (% de dropbacks con presión, eje
invertido: arriba = menos presión). Cuadrantes cortados en la media de la NFL.
Cierra la serie de run_gap_32.py (carrera por hueco) y ol_presion_32.py
(presión y origen) con las mismas definiciones:
- carrera: carreras diseñadas de RB/FB, sin QB, scrambles ni conversiones de
  dos; éxito = EPA > 0 (aquí sin exigir hueco: cuenta toda carrera de RB).
- presión: PFR (hurries, golpes y sacks), acumulado oficial si va por delante
  del semanal; dropbacks del PBP sin conversiones de dos.
Los dos ejes, mismas semanas: hasta la última semana del PFR semanal.
Titular automático con los que están en el top 5 (o los últimos 5) de las dos.
Uso: python ol_carrera_vs_pase.py [--season S]
"""

import sys
import pandas as pd
from matplotlib.offsetbox import AnnotationBbox
from pbp_loader import cargar_pbp, cargar_rosters, cargar_pfr, salida, season_cli
import estilo as E

sys.stdout.reconfigure(encoding="utf-8")
SEASON = season_cli()

# ── Presión (misma lógica que ol_presion_32.py)
pfr_w, _ = cargar_pfr("pass", SEASON, semanal=True)
semana = int(pfr_w.week.max())
pfr_a, _ = cargar_pfr("pass", SEASON)
pfr_a = pfr_a[~pfr_a.team.isin(["2TM", "3TM", "4TM"])]
press_a = pd.to_numeric(pfr_a.times_pressured, errors="coerce").groupby(pfr_a.team).sum()
press_w = pfr_w.groupby("team").times_pressured.sum()
PRESS = press_a if press_a.sum() >= press_w.sum() else press_w
print(f"PFR presión: acumulado {press_a.sum():.0f} · semanal {press_w.sum():.0f} (sem. {semana})")

df, SEASON = cargar_pbp(SEASON)
df = df[(df.week <= semana) & (df.two_point_attempt != 1)]
drops = df[(df.qb_dropback == 1) & df.posteam.notna()]
T = pd.DataFrame({"db": drops.groupby("posteam").size()})
T["p"] = PRESS.reindex(T.index) / T.db

# ── Carrera
ros, _ = cargar_rosters(SEASON)
rb = set(ros[ros.position.isin(["RB", "FB"])].gsis_id)
c = df[(df.play_type == "run") & (pd.to_numeric(df.qb_scramble, errors="coerce").fillna(0) == 0)
       & df.rusher_player_id.isin(rb) & df.epa.notna()]
T["e"] = (c.epa > 0).groupby(c.posteam).mean()
T["n"] = c.groupby("posteam").size()
T["rk_e"] = T.e.rank(ascending=False, method="min").astype(int)
T["rk_p"] = T.p.rank(method="min").astype(int)
liga_e = (c.epa > 0).mean()
liga_p = PRESS.reindex(T.index).sum() / T.db.sum()

print(f"\nSem. 1-{semana} · liga: carrera {liga_e:.1%} · presión {liga_p:.1%}")
for t, r in T.sort_values("rk_e").iterrows():
    print(f"  {t:4} carrera {r.e:6.1%} ({r.rk_e:>2}º, {int(r.n)})   presión {r.p:6.1%} ({r.rk_p:>2}º)")
cuad = {
    "buenas en todo": T[(T.e >= liga_e) & (T.p <= liga_p)].index.tolist(),
    "solo protegen": T[(T.e < liga_e) & (T.p <= liga_p)].index.tolist(),
    "solo corren": T[(T.e >= liga_e) & (T.p > liga_p)].index.tolist(),
    "malas en todo": T[(T.e < liga_e) & (T.p > liga_p)].index.tolist(),
}
for k, v in cuad.items():
    print(f"  {k}: {len(v)} {v}")
top = T[(T.rk_e <= 5) & (T.rk_p <= 5)].index.tolist()
bot = T[(T.rk_e > 27) & (T.rk_p > 27)].index.tolist()
print("  top 5 en las dos:", top, "· últimos 5 en las dos:", bot)


# ── Dibujo
def lista(ts):
    n = [E.nombre_equipo(t) for t in ts]
    return n[0] if len(n) == 1 else ", ".join(n[:-1]) + " y " + n[-1]


cap = lambda t: t[:1].upper() + t[1:]   # noqa: E731
fig = E.lienzo()
E.antetitulo(fig, "Líneas ofensivas · carrera y protección del pase")
if top and bot:
    tit = f"{cap(lista(top))}, top 5 en las dos cosas. {cap(lista(bot))}, últimos 5."
elif top:
    tit = f"{cap(lista(top))}, {'la única' if len(top) == 1 else 'las únicas'} en el top 5 de las dos cosas."
else:
    tit = f"Solo {len(cuad['buenas en todo'])} líneas corren y protegen mejor que la media."
y = E.titular(fig, tit, y=0.93, size=21)
y = E.contexto(fig, [(f"Por encima de la media en las dos cosas:", None),
                     (f"{len(cuad['buenas en todo'])} de 32.", "fuerte"),
                     ("Por debajo en las dos:", None), (f"{len(cuad['malas en todo'])}.", "fuerte")],
               y=y - 0.012)

ax = fig.add_axes([E.L + 0.05, 0.155, E.R - E.L - 0.06, y - 0.205])
ax.set_facecolor(E.CARD)
E.estilo_ejes(ax, x=True, y=True)
pad_x = (T.e.max() - T.e.min()) * 0.09
pad_y = (T.p.max() - T.p.min()) * 0.09
ax.set_xlim(T.e.min() - pad_x, T.e.max() + pad_x)
ax.set_ylim(T.p.max() + pad_y, T.p.min() - pad_y)     # invertido: arriba, menos presión
ax.axvline(liga_e, color=E.GRIS2, lw=0.8, ls=(0, (4, 3)), zorder=1)
ax.axhline(liga_p, color=E.GRIS2, lw=0.8, ls=(0, (4, 3)), zorder=1)
x0, x1 = ax.get_xlim()
y0, y1 = ax.get_ylim()      # y0 = abajo (más presión), y1 = arriba
kw = dict(family=E.TXT, weight="semibold", size=6.8, color=E.GRIS1, zorder=2)
ax.text(x1 - pad_x * 0.15, y1 + pad_y * 0.25, "CORREN Y PROTEGEN", ha="right", va="top", **kw)
ax.text(x0 + pad_x * 0.15, y1 + pad_y * 0.25, "SOLO PROTEGEN", ha="left", va="top", **kw)
ax.text(x1 - pad_x * 0.15, y0 - pad_y * 0.25, "SOLO CORREN", ha="right", va="bottom", **kw)
ax.text(x0 + pad_x * 0.15, y0 - pad_y * 0.25, "NI CORREN NI PROTEGEN", ha="left", va="bottom", **kw)
for t, r in T.iterrows():
    im = E.logo(t, zoom=0.022)
    if im is not None:
        ax.add_artist(AnnotationBbox(im, (r.e, r.p), frameon=False, zorder=5))
from matplotlib.ticker import MultipleLocator
ax.xaxis.set_major_locator(MultipleLocator(0.02))
ax.yaxis.set_major_locator(MultipleLocator(0.02))
ax.xaxis.set_major_formatter(lambda v, _: E.pct(v))
ax.yaxis.set_major_formatter(lambda v, _: E.pct(v))
ax.tick_params(labelsize=7, colors=E.GRIS1)
ax.set_xlabel("Carrera: % de éxito de sus RB (a la derecha, mejor)", family=E.TXT, size=7.5, color=E.GRIS1,
              labelpad=6)
ax.set_ylabel("Protección: % de dropbacks con presión (arriba, mejor)", family=E.TXT, size=7.5,
              color=E.GRIS1, labelpad=6)
E.pie(fig, f"Carrera: éxito (EPA > 0) de las carreras diseñadas de RB. Protección: presión de PFR. "
           f"Líneas: media de la NFL ({E.pct(liga_e)} y {E.pct(liga_p)})",
      f"NFL {SEASON} · datos hasta sem. {semana} · nflverse PBP y PFR")
E.guardar(fig, salida(f"ol_carrera_vs_pase_{SEASON}.png", SEASON))
