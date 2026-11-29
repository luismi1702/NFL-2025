"""
auditoria_datos.py — compara con ESPN, partido a partido y para TODA la
temporada, las definiciones únicas de pbp_loader.py (29-nov-2026).

Por qué: la red zone, las pérdidas, el 3er down o las series se calculaban de
forma distinta en cada script, y solo se cruzaba con ESPN lo que pintaban
Previas.py y resumen_partido.py. Aquí se comprueba la definición, que es la
misma para todos.

Se comparan, por equipo y partido y EXACTOS: red zone (TD/visitas), 3er down,
4º down, pérdidas, INT, fumbles perdidos, sacks recibidos, completos/intentos,
carreras, yardas de carrera, yardas totales, marcador y field goals.
No hay fuente externa para EPA, % de éxito ni explosivas (son de nflverse): eso
lo vigilan revisar_epa.py y cruce_externo.py. Tampoco cubre las métricas
propias de cada script, ni FTN, PFR, NGS o las tablas web.

    python auditoria_datos.py --season 2026      # código de salida 1 si algo no cuadra
"""
import argparse
import sys

import pandas as pd

from cruce_externo import boxscore, calendario, par, puntos_y_fg
from pbp_loader import cargar_pbp, intentos_pase, perdidas, series, sin_2pt, tercer_down, yardas

# Diferencias revisadas a mano: (partido, equipo, dato): motivo
REVISADAS = {
    ("2025_02_CLE_BAL", "CLE", "yardas totales"):
        "error de ESPN (323): el boxscore oficial de clevelandbrowns.com da 322, y en la propia "
        "ESPN los pasadores suman 218 (218 + 115 - 11 = 322), no los 219 que harían falta",
}


def auditar(season, hasta=None):
    """(nº de cifras comparadas, diferencias ya revisadas, las que no cuadran)."""
    d, _ = cargar_pbp(season, avisar=False)
    cal = calendario(season)
    cal = cal[(cal.season == season) & (cal.game_type == "REG") & cal.result.notna()]
    if hasta is not None:
        cal = cal[cal.week <= hasta]
    rz = series(d)
    rz = rz[rz.rz].groupby(["game_id", "posteam"]).td.agg(["sum", "size"])
    d3, d4 = (tercer_down(d, ["game_id", "posteam"], k) for k in (3, 4))
    per = perdidas(d).groupby(["game_id", "equipo", "tipo"]).size()
    n, revisadas, malas = 0, [], []
    for g in cal.itertuples():
        x = d[d.game_id == g.game_id]
        if x.empty:
            malas.append(f"{g.game_id}: jugado y sin PBP")
            continue
        box, pf = boxscore(int(g.espn)), puntos_y_fg(int(g.espn))
        for t in (g.home_team, g.away_team):
            e, k = box[t], (g.game_id, t)
            ints, fum = (int(per.get((*k, tipo), 0)) for tipo in ("INT", "fumble"))
            o = sin_2pt(x[x.posteam == t])
            y = yardas(o)
            fg = o.loc[o.play_type == "field_goal", "field_goal_result"]   # como Previas.py
            pares = [
                ("red zone", tuple(rz.loc[k]) if k in rz.index else (0, 0), par(e["redZoneAttempts"])),
                ("3er down", tuple(d3.loc[k, ["hechos", "intentos"]]), par(e["thirdDownEff"])),
                ("4º down", tuple(d4.loc[k, ["hechos", "intentos"]]), par(e["fourthDownEff"])),
                ("INT", (ints,), (int(e["interceptions"]),)),
                ("fumbles perdidos", (fum,), (int(e["fumblesLost"]),)),
                ("pérdidas", (ints + fum,), (int(e["turnovers"]),)),
                ("sacks recibidos", (int((pd.to_numeric(o.sack, errors="coerce") == 1).sum()),),
                 (par(e["sacksYardsLost"])[0],)),
                ("completos/intentos", intentos_pase(x[x.posteam == t]), par(e["completionAttempts"])),
                ("carreras/yardas", (y["carreras"], y["yds_carrera"]),
                 (e["rushingAttempts"], e["rushingYards"])),
                ("yardas totales", (y["total"],), (e["totalYards"],)),
                ("marcador", (g.home_score if t == g.home_team else g.away_score,), (pf[t][0],)),
                ("field goals", (int((fg == "made").sum()), len(fg)), pf[t][1:]),
            ]
            for nombre, nuestro, espn in pares:
                n += 1
                nuestro, espn = [int(v) for v in nuestro], [int(v) for v in espn]
                if nuestro != espn:
                    txt = (f"{g.game_id} {t} {nombre}: nuestro {'/'.join(map(str, nuestro))} · "
                           f"ESPN {'/'.join(map(str, espn))}")
                    motivo = REVISADAS.get((g.game_id, t, nombre))
                    if motivo:
                        revisadas.append(f"{txt} ({motivo})")
                    else:
                        malas.append(txt)
    return n, revisadas, malas


def resumen(n, revisadas, malas):
    txt = f"{n - len(malas) - len(revisadas)} de {n} cifras iguales a ESPN"
    if revisadas:
        txt += f"; {len(revisadas)} diferencia(s) ya revisada(s): " + " | ".join(revisadas)
    return txt


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--season", type=int, required=True)
    a = ap.parse_args()
    n, rev, malas = auditar(a.season)
    for m in malas:
        print("❌ " + m)
    print(("" if malas else "OK: ") + resumen(n, rev, malas))
    sys.exit(1 if malas else 0)
