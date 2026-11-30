"""
guion_partidos.py
El guion de cada partido de una jornada: como se fue moviendo el marcador y
las jugadas que lo explican. Es el material con el que el redactor cuenta la
historia de un partido sin inventarla (tono del 30-nov-2026: primero la
historia, menos cifras).

De cada partido: final, marcador al final de cada cuarto, la mayor desventaja
del ganador y, en orden, anotaciones, perdidas de balon y field goals fallados
o bloqueados. Todo sale del play-by-play.

Salida por consola (el batch la vuelca a guion_partidos.txt). NO genera PNG.

Uso:
  python guion_partidos.py [--season N] [--week N]
"""

import sys

import pandas as pd

from pbp_loader import (cargar_pbp, season_cli, week_cli, sello, ultima_semana,
                        orden_partido)

SEASON = season_cli()


def _uno(fila, col):
    return col in fila.index and pd.notna(fila[col]) and fila[col] == 1


def _etiqueta(fila, anota):
    """Que tiene de importante la jugada, o '' si no es de las que se cuentan."""
    e = []
    if anota:
        e.append("ANOTA")
    if _uno(fila, "interception"):
        e.append("INTERCEPCION")
    if _uno(fila, "fumble_lost"):
        e.append("FUMBLE PERDIDO")
    fg = fila.get("field_goal_result")
    if fg == "missed":
        e.append("FG FALLADO")
    elif fg == "blocked":
        e.append("FG BLOQUEADO")
    return " + ".join(e)


def _marcador(vis, loc, a, h):
    return f"{vis} {int(a)}-{int(h)} {loc}"


def guion(d):
    orden = "order_sequence" if "order_sequence" in d.columns else "play_id"
    d = d.sort_values(orden)
    vis, loc = d["away_team"].iloc[0], d["home_team"].iloc[0]
    d = d[d["total_away_score"].notna() & d["total_home_score"].notna()]
    fa, fh = d["away_score"].iloc[0], d["home_score"].iloc[0]

    lineas = [f"FINAL: {_marcador(vis, loc, fa, fh)}"]
    # Si el ultimo marcador del PBP no es el final, el guion esta incompleto
    ua, uh = d["total_away_score"].iloc[-1], d["total_home_score"].iloc[-1]
    if (ua, uh) != (fa, fh):
        lineas.append(f"!! OJO: el PBP acaba {_marcador(vis, loc, ua, uh)}: "
                      f"guion incompleto, NO usarlo")

    nombres = {1: "1er cuarto", 2: "descanso", 3: "3er cuarto", 4: "4º cuarto"}
    cortes = []
    for q, g in d.groupby("qtr", sort=True):
        u = g.iloc[-1]
        cortes.append(f"{nombres.get(int(q), 'prorroga')} "
                      f"{int(u['total_away_score'])}-{int(u['total_home_score'])}")
    lineas.append(f"Marcador ({vis}-{loc}) al final de cada periodo: " + " · ".join(cortes))

    if fa == fh:
        lineas.append("EMPATE: no hay ganador")
    else:
        gana = vis if fa > fh else loc
        dif = d["total_home_score"] - d["total_away_score"]
        desv = dif if gana == vis else -dif        # > 0: el ganador va por detras
        if desv.max() > 0:
            f = d.loc[desv.idxmax()]
            lineas.append(f"GANA {gana}. Su mayor desventaja: {int(desv.max())} puntos "
                          f"({_marcador(vis, loc, f['total_away_score'], f['total_home_score'])}, "
                          f"Q{int(f['qtr'])} {f['time']})")
        else:
            lineas.append(f"GANA {gana}, que nunca fue por detras en el marcador")

    previo = (0, 0)
    for _, r in d.iterrows():
        ahora = (r["total_away_score"], r["total_home_score"])
        et = _etiqueta(r, ahora != previo)
        if et:
            equipo = r["posteam"] if pd.notna(r["posteam"]) else "-"
            reloj = r["time"] if isinstance(r["time"], str) else "--:--"
            lineas.append(f"  Q{int(r['qtr'])} {reloj} | {int(ahora[0])}-{int(ahora[1])} | "
                          f"posteam {equipo} | {et} | {str(r['desc'])[:400]}")
        previo = ahora
    return vis, loc, lineas


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    df, season = cargar_pbp(SEASON)
    semana = week_cli() or ultima_semana(season)
    jornada = df[df["week"] == semana]
    if jornada.empty:
        sys.exit(f"Sin partidos de la semana {semana} en el PBP de {season}")

    partidos = []
    for _, d in jornada.groupby("game_id"):
        vis, loc, lineas = guion(d)
        o = orden_partido(season, semana, vis, loc)
        partidos.append((o[0] if o else 99, vis, loc, lineas))

    print("=" * 74)
    print(f"  GUION DE LOS PARTIDOS — semana {semana} de la NFL {season}")
    print(f"  {sello(season)} · {len(partidos)} partidos con datos")
    print("=" * 74)
    print("  Sale del play-by-play. Marcadores siempre VISITANTE-LOCAL.")
    print("  - El reloj es el del INICIO de la jugada (ESPN pone el del final).")
    print("  - El touchdown y su extra point son dos lineas: el marcador de la del")
    print("    touchdown todavia no lleva el extra point.")
    print("  - posteam = quien ataca; en los kickoffs, el equipo que RECIBE, y en")
    print("    los punts, el que despeja. Quien anota se lee en la descripcion.")
    print("  - Los nombres vienen abreviados (9-J.Burrow): el nombre completo se")
    print("    confirma en web.")
    print("  - No salen los turnovers on downs ni las jugadas que no anotan: lo que")
    print("    no este aqui ni en las demas fuentes no se cuenta.")
    for nn, vis, loc, lineas in sorted(partidos):
        print(f"\n== {nn:02d} {vis} @ {loc}")
        for linea in lineas:
            print(linea)


if __name__ == "__main__":
    main()
