"""
qbs_titulares.py — quién jugó de QB en cada equipo, semana a semana (22-nov-2026)

Nace del tuit "Minnesota (7-2) llega sin Kyler Murray" del hilo de previas de
la w11: Murray estaba fuera, sí, pero Cousins (traspasado el 10-nov) ya había
sido titular en la semana 10, así que la baja no era noticia. El redactor
verificó la lesión en web y no miró quién había jugado la semana anterior.

Este script lo saca del PBP, no de la memoria: por equipo, el QB con más
dropbacks en cada una de las últimas semanas jugadas y su reparto en la
temporada. Marca CAMBIO cuando el de la última semana no es el que más ha
jugado en el año (el dato de temporada de ese equipo es, sobre todo, de otro
QB). Lo leen los redactores de previas y el verificador antes de nombrar a un
QB o contar una baja.

Uso:  python qbs_titulares.py [--season S] [--week W]
      (W = la jornada que se va a previsualizar; se usan las semanas < W.
       Sin --week, hasta la última con datos.)
Salida: salidas/{S}/wNN/textos/qbs_titulares_{S}_wNN.txt
"""
import io
import sys

import pandas as pd

from pbp_loader import cargar_pbp, salida, season_cli, week_cli, ultima_semana

ULTIMAS = 3


def main():
    season = season_cli()
    df, season = cargar_pbp(season, solo_reg=True)
    w_pedida = week_cli()
    hasta = (w_pedida - 1) if w_pedida else int(df.week.max())
    d = df[(df.week <= hasta) & (df.qb_dropback == 1) & df.posteam.notna()].copy()
    # en los scrambles el QB es el rusher
    d["qb"] = d.passer_player_name.fillna(d.rusher_player_name)
    d = d[d.qb.notna()]

    por_sem = d.groupby(["posteam", "week", "qb"]).size().rename("n").reset_index()
    temp = d.groupby(["posteam", "qb"]).size().rename("n").reset_index()

    lineas = [f"QB por equipo — NFL {season}, semanas 1-{hasta} (PBP, dropbacks con scrambles)",
              "Cada semana: el QB con más dropbacks (entre paréntesis, los suyos y los del total).",
              "CAMBIO = el QB de la última semana NO es el que más dropbacks lleva en el año:",
              "  el dato de temporada del equipo es sobre todo de OTRO QB, y su baja NO es",
              "  novedad de esta semana si el sustituto ya jugó la anterior.",
              "OJO: esto dice quién JUGÓ; quién jugará esta jornada se confirma en web",
              "  (parte de lesiones final). Nunca se nombra a un QB contra esta tabla.", ""]
    cambios = []
    for team in sorted(d.posteam.unique()):
        ps = por_sem[por_sem.posteam == team]
        semanas = sorted(ps.week.unique())[-ULTIMAS:]
        trozos = []
        for w in semanas:
            s = ps[ps.week == w].sort_values("n", ascending=False)
            top = s.iloc[0]
            extra = f", también {s.iloc[1].qb} ({s.iloc[1].n})" if len(s) > 1 and s.iloc[1].n >= 5 else ""
            trozos.append(f"w{w:02d} {top.qb} ({top.n}/{s.n.sum()}{extra})")
        t = temp[temp.posteam == team].sort_values("n", ascending=False)
        total = t.n.sum()
        reparto = ", ".join(f"{r.qb} {100 * r.n / total:.0f}%" for r in t.itertuples() if r.n >= 5)
        ultimo = ps[ps.week == semanas[-1]].sort_values("n", ascending=False).iloc[0].qb
        lider = t.iloc[0].qb
        marca = ""
        if ultimo != lider:
            marca = f"  << CAMBIO: en w{semanas[-1]:02d} jugó {ultimo}; el año es sobre todo de {lider}"
            cambios.append(f"{team}: {ultimo} (el año, {lider})")
        lineas.append(f"{team:4} " + " · ".join(trozos) + f" | temporada: {reparto}{marca}")

    lineas += ["", "Equipos con CAMBIO: " + ("; ".join(cambios) if cambios else "ninguno")]
    texto = "\n".join(lineas) + "\n"
    ruta = salida(f"qbs_titulares_{season}.txt", season, w_pedida or ultima_semana(season))
    io.open(ruta, "w", encoding="utf-8").write(texto)
    sys.stdout.reconfigure(encoding="utf-8")
    print(texto)
    print(f"-> {ruta}")


if __name__ == "__main__":
    main()
