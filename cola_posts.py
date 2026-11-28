# cola_posts.py — convierte los borradores de la semana en una pagina de
# copiar y pegar. Nivel 2.5: no publica nada (eso sigue siendo manual, y asi
# nos ahorramos la API de X), solo deja el trabajo hecho a un clic.
#
#   python cola_posts.py                      # ultima semana jugada
#   python cola_posts.py --season 2025 --week 18
#
# Lee  salidas/{season}/w{NN}/textos/borradores_lunes.md y borradores_posts.md
# Deja salidas/{season}/w{NN}/cola_posts.html (arriba del todo de la semana)
# Las imagenes se buscan por nombre en los cajones previas/, partidos/ y
# liga/ de esta semana y de la siguiente, y se enlazan con ruta relativa.
#
# El markdown lo escribe Claude Code con el formato fijado en
# borradores_prompt.md: seccion "## ", linea "IMAGEN: fichero.png" y cada
# alternativa dentro de un bloque cercado ```post. IMAGEN admite varias
# separadas por comas. Si el redactor se sale del
# formato, aqui se nota: la seccion sale sin tarjetas y se avisa por consola.

import argparse
import html
import io
import json
import os
import re
import sys

RAIZ = os.path.dirname(os.path.abspath(__file__))
LIMITE = 280
# Orden en la pagina de los que existan; cualquier otro borradores_*.md entra detras
ORIGENES = ["borradores_lunes.md", "borradores_posts.md", "borradores_domingo.md"]

BG, CARD, FG, GRID, ACCENT = "#0f1115", "#151924", "#EDEDED", "#2a2f3a", "#2d6cdf"
OK, AVISO, MAL = "#06d6a0", "#ffd166", "#d84a4a"

RE_POST = re.compile(
    r"^\*\*\[(?P<letra>[A-Z])\]\*\*[^\n]*\n+```post\r?\n(?P<texto>.*?)\r?\n```",
    re.MULTILINE | re.DOTALL)
RE_POST_SUELTO = re.compile(r"^```post\r?\n(.*?)\r?\n```", re.MULTILINE | re.DOTALL)


def parsear(md):
    """Devuelve (banner, [ {titulo, imagen, posts:[{letra, texto}]} ])."""
    banner = "DATOS SIN VERIFICAR" in md.split("\n", 3)[0].upper() or \
             md.lstrip().startswith("⛔")
    secciones = []
    # split conservando el titulo de cada seccion "## ..."
    trozos = re.split(r"^## +", md, flags=re.MULTILINE)[1:]
    for trozo in trozos:
        titulo, _, cuerpo = trozo.partition("\n")
        m = re.search(r"^IMAGEN:\s*(.+?)\s*$", cuerpo, re.MULTILINE)
        # Una o varias imagenes separadas por comas (X admite hasta 4): los
        # posts de partido llevan resumen + ficha, en ese orden
        imagen = m.group(1) if m else ""
        if imagen.lower() in ("ninguna", "none", "-", ""):
            imagen = ""
        imagenes = [i.strip() for i in imagen.split(",") if i.strip()]
        posts = [{"letra": g.group("letra"), "texto": g.group("texto").strip()}
                 for g in RE_POST.finditer(cuerpo)]
        if not posts:
            # Una seccion con un solo post puede venir sin **[A]** (los tuits
            # 2/3 y 3/3 del duelo del 03-oct-2026 no salian en la cola)
            posts = [{"letra": "A", "texto": g.group(1).strip()}
                     for g in RE_POST_SUELTO.finditer(cuerpo)]
        secciones.append({"titulo": titulo.strip(), "imagenes": imagenes,
                          "posts": posts})
    return banner, secciones


def indexar(carpetas, dir_html):
    """{nombre de fichero en minusculas: src relativo a la pagina}.

    Desde el 21-sep-2026 los PNG viven en cajones (previas/, partidos/,
    liga/) y los de viernes, sabado y domingo estan ademas en la carpeta de
    la jornada SIGUIENTE, asi que la cola busca en las dos semanas y en
    todos los cajones, y escribe la ruta relativa que necesita el <img>.
    """
    idx = {}
    for carpeta in carpetas:
        for raiz, _, ficheros in os.walk(carpeta):
            for f in ficheros:
                idx.setdefault(f.lower(), os.path.relpath(
                    os.path.join(raiz, f), dir_html).replace(os.sep, "/"))
    return idx


def numero_png(sec):
    """El NN_ del PNG delante del titulo, para encontrar la imagen en la
    carpeta sin buscar (Luis, 27-sep-2026). Si el titulo ya lo lleva, nada."""
    m = re.match(r"(\d\d)_", sec["imagenes"][0]) if sec["imagenes"] else None
    if not m or f" {m.group(1)} " in f" {sec['titulo']} ":
        return ""
    return f'<span class="letra">{m.group(1)}</span> · '


# REGLA (Luis, 30-sep-2026): ninguna previa ni post de la jornada sale sin
# haber leido antes el boletin de SumerSports ("Stats & Scheme"). La Preview
# (jueves) desbloquea viernes, sabado, domingo y la previa del MNF; la Review
# (lunes) desbloquea de lunes a jueves. Hasta que existe su
# textos/ideas_boletin_{tipo}.md, la tarjeta sale sin boton de copiar.
BOLETIN_DESDE = (2026, 3)   # las semanas archivadas antes de la regla, libres


def boletin_que_falta(sec, dir_semana, season, week):
    """'Preview' o 'Review' si a esa tarjeta le falta su boletin; si no, ''."""
    if (season, week) < BOLETIN_DESDE:
        return ""
    d = dia_de(sec)
    if d == JUEVES:
        # El jueves sale antes de la Preview (llega a las 14:00-15:00) y habla
        # de lo jugado: lo desbloquea la Review del lunes, que vive en la
        # carpeta de la jornada ANTERIOR
        tipo = "review"
        dir_semana = os.path.join(os.path.dirname(dir_semana), f"w{week - 1:02d}")
    else:
        tipo = ("preview" if d in (VIERNES, SABADO, DOMINGO)
                or "previa" in sec["titulo"].lower() else "review")
    ok = os.path.exists(os.path.join(dir_semana, "textos", f"ideas_boletin_{tipo}.md"))
    return "" if ok else tipo.capitalize()


# REGLA (Luis, 13-oct-2026, tras publicarse "Seattle perdió cinco balones" y
# ser cuatro): NINGUN borrador se puede copiar, lleve o no el banner ⛔, hasta
# que sus cifras se pasan por el PBP y se apunta en la cabecera del fichero,
# antes de la primera seccion, una linea "VERIFICADO: fecha — que se comprobo"
# (o una por seccion, dentro de ella: ver secciones_sin_verificar).
# SIN_VERIFICAR guarda los titulos de las secciones pendientes; lo rellena main()
SIN_VERIFICAR = set()
RE_VERIFICADO = re.compile(r"^VERIFICADO:\s*\S", re.MULTILINE)
PENDIENTE = "sin verificar"
VERIFICAR_DESDE = (2026, 5)   # las semanas archivadas antes de la regla, libres


def pendiente_de_verificar(trozo):
    cabecera = re.split(r"(?m)^## +", trozo, maxsplit=1)[0]
    return not RE_VERIFICADO.search(cabecera)


# Por seccion (14-oct-2026): el revisor del batch (semana_auto.verificar)
# apunta "VERIFICADO: ..." dentro de cada seccion que pasa, y lo que no pasa
# se queda bloqueado sin arrastrar al resto del fichero. La linea en la
# cabecera sigue valiendo para el fichero entero
def secciones_sin_verificar(trozo):
    if not pendiente_de_verificar(trozo):
        return set()
    fuera = set()
    for sec in re.split(r"(?m)^## +", trozo)[1:]:
        titulo, _, cuerpo = sec.partition(chr(10))
        if not RE_VERIFICADO.search(cuerpo):
            fuera.add(titulo.strip())
    return fuera


def bloqueo_de(sec, dir_semana, season, week):
    """Por que no se puede copiar esa tarjeta: 'Preview', 'Review',
    PENDIENTE o ''. Lo primero que falta es el boletin."""
    return (boletin_que_falta(sec, dir_semana, season, week)
            or (PENDIENTE if sec["titulo"] in SIN_VERIFICAR else ""))


def tarjeta(sec, post, idx, imagenes, falta=""):
    texto = post["texto"]
    n = len(texto)
    color = OK if n <= LIMITE else MAL
    img = ""
    for nombre in sec["imagenes"]:
        src = imagenes.get(nombre.lower())
        if src:
            img += (f'<img class="shot" src="{html.escape(src)}" '
                    f'alt="{html.escape(nombre)}">')
        else:
            img += (f'<p class="falta">No se encuentra la imagen '
                    f'<code>{html.escape(nombre)}</code> en la semana</p>')
    return f"""
  <article class="card">
    <header>
      <h2>{numero_png(sec)}{html.escape(sec["titulo"])} <span class="letra">[{post["letra"]}]</span></h2>
      {'<span class="bloqueo">⛔ SIN VERIFICAR</span>' if falta == PENDIENTE else '<span class="bloqueo">🔒 BLOQUEADO</span>' if falta else f'<button class="copiar" data-id="p{idx}">Copiar</button>'}
    </header>
    {img}
    <pre class="post" id="p{idx}">{html.escape(texto)}</pre>
    <footer>
      <span class="chars" style="color:{color}">{n}/{LIMITE} caracteres</span>
      {'<span class="img-nombre">' + html.escape(" · ".join(sec["imagenes"])) + '</span>' if sec["imagenes"] else ''}
    </footer>
  </article>"""


# La semana de publicacion de una jornada, en el orden del calendario
# (docs/calendario-posts.md): va de JUEVES a MIERCOLES (Luis, 01-oct-2026).
# Empieza con la previa del TNF y los picks del bot de ESA jornada y acaba el
# miercoles con rankings y MVPs. Hasta entonces iba de viernes a jueves y el
# jueves, que ya habla de la jornada siguiente, caia en la carpeta anterior.
# Cada dia sale SIEMPRE: con sus posts o con una tarjeta PENDIENTE.
DIAS = [(("jueves",), "JUEVES"), (("viernes",), "VIERNES"),
        (("sábado", "sabado"), "SÁBADO"), (("domingo",), "DOMINGO"),
        (("lunes",), "LUNES"), (("martes",), "MARTES"), (("mi",), "MIÉRCOLES")]
JUEVES, VIERNES, SABADO, DOMINGO, LUNES = 0, 1, 2, 3, 4

# Que toca cada dia (calendario-posts.md) y que PNG de la carpeta lo ilustran
CALENDARIO = [
    "Previa del TNF (la 01_preview de Previas.py) + picks del bot de esta jornada "
    "(y balance de la anterior). Los picks los redacta el batch del martes de la "
    "semana anterior; la previa, a mano en textos/borradores_jueves.md.",
    "Análisis del TNF jugado el jueves: resumen + ficha del partido 01 (manual).",
    "Pieza de DUELO: un partido del domingo a fondo, en hilo (manual, lab/). "
    "Ese partido no abre el hilo de previas.",
    "HILO de la jornada: una previa por partido, abre el gordo. PNG en previas/; "
    "el texto va en textos/borradores_domingo.md.",
    "Un post por partido jugado, sin el MNF (batch lunes 10:00).",
    "Monday Night, un post desde el ganador (batch martes 8:00). El dato de la semana "
    "sale el día que FTN complete la jornada (tarea NFL2025 dato semana).",
    "Power Rankings + hilo de MVPs de la jornada (batch martes).",
]
PNG_DEL_DIA = [r"^(01_preview_|manning_picks_)", r"^01_\d_(ficha|resumen)_", r"^duelo_", None, None,
               None, r"^power_rankings"]


# Lo que construir() acaba de ordenar, para textos/cola_posts.json: la misma
# cola que la pagina, pero legible por la skill /publicar (12-oct-2026)
COLA = []


def partidos_raros(season, week):
    """Partidos de la jornada que no caen en jueves, domingo ni lunes
    (miercoles, viernes, sabado...), con el dia de la cola de su PREVIA y el
    de su POST del ganador (28-nov-2026: la previa del DEN @ PIT del Black
    Friday no salio porque la cola solo tenia huecos fijos y nadie la vio;
    en diciembre vienen los sabados). Sin calendario, lista vacia."""
    try:
        from pbp_loader import cargar_calendario
        sch, _ = cargar_calendario(season)
    except Exception:
        return []
    sch = sch[(sch["week"] == week) & (sch["game_type"] == "REG")]
    if sch.empty:
        return []
    domingo = sch.loc[sch["weekday"] == "Sunday", "gameday"].min()
    previa = {"Tuesday": MARTES_, "Friday": VIERNES, "Saturday": SABADO}
    post = {"Tuesday": MIERCOLES_, "Friday": SABADO, "Saturday": LUNES}
    out = []
    for f in sch.itertuples(index=False):
        dia = f.weekday
        if dia in ("Thursday", "Sunday", "Monday"):
            continue
        if dia == "Wednesday":
            # antes del domingo: el de Thanksgiving (va con el jueves); despues,
            # el de Navidad u otro, el miercoles de la cola
            antes = isinstance(domingo, str) and f.gameday < domingo
            d_previa = d_post = JUEVES if antes else MIERCOLES_
        else:
            d_previa, d_post = previa.get(dia, SABADO), post.get(dia, LUNES)
        out.append({"vis": f.away_team, "loc": f.home_team, "fecha": f.gameday,
                    "dia_es": DIA_ES.get(dia, dia), "previa": d_previa, "post": d_post})
    return out


DIA_ES = {"Tuesday": "martes", "Wednesday": "miércoles", "Friday": "viernes",
          "Saturday": "sábado"}
MARTES_, MIERCOLES_ = 5, 6


def dia_de(sec):
    """Indice del dia de publicacion segun el titulo. Las tarjetas 'SIN POST'
    son partidos: el 01 es el TNF (viernes) y el resto van con el lunes."""
    if "dia" in sec:
        return sec["dia"]
    if sec.get("hueco"):
        return VIERNES if sec["imagenes"][0].startswith("01_") else LUNES
    t = sec["titulo"].lower()
    return next((k for k, (d, _) in enumerate(DIAS) if t.startswith(d)), len(DIAS))


def orden(indexada):
    """Agrupada por DIA de publicacion (pedido por Luis el 15-sep-2026) y,
    dentro de cada dia, en el orden de la carpeta de la semana (por nombre de
    fichero: 01_, 02_... por kickoff, luego dato_semana, power_rankings...).
    Los posts sin imagen van al final de su dia, en el orden del markdown."""
    i, sec = indexada
    # El post del Monday Night abre SIEMPRE el martes, delante de Contenders
    # y de lo que haya (Luis, 24-nov-2026)
    if "monday night" in sec["titulo"].lower() and not sec.get("hueco"):
        return (dia_de(sec), -1, "", i)
    # Hilo numerado ("Manning Bot 1/7", "2/7"...) con imagen en algun tuit:
    # todos juntos, donde caeria su imagen, y en el orden de su numero
    # (01-oct-2026: si no, los tuits sin imagen se iban al final del dia)
    if "grupo" in sec:
        return (dia_de(sec), 0, sec["grupo"], sec["k"])
    # Un hilo va en el orden de sus PNG (01_, 02_... por kickoff), igual que
    # la carpeta, y la presentacion, que no lleva imagen, delante (Luis,
    # 27-sep-2026: no quiere buscar el PNG de cada tarjeta)
    if "hilo" in sec["titulo"].lower():
        return (dia_de(sec), 0, sec["imagenes"][0].lower() if sec["imagenes"] else "", i)
    if not sec["imagenes"]:
        return (dia_de(sec), 1, "", i)
    return (dia_de(sec), 0, sec["imagenes"][0].lower(), i)


def solo_jueves(md, quedarse):
    """Las secciones '## JUEVES ...' del markdown (quedarse=True) o todo lo
    demas (False). La cabecera de antes de la primera seccion va con 'todo
    lo demas', que es donde estaba."""
    trozos = re.split(r"(?m)^(?=## +)", md)
    es_jueves = [t.lower().startswith("## jueves") for t in trozos]
    return "".join(t for t, j in zip(trozos, es_jueves) if j == quedarse)


def construir(md, dir_semana, season, week, imagenes=None):
    if imagenes is None:
        imagenes = indexar([dir_semana], dir_semana)
    banner, secciones = parsear(md)
    for sec in secciones:
        # tambien dentro del post: 01_1_resumen antes que 01_2_ficha, como en la carpeta
        sec["imagenes"] = sorted(sec["imagenes"], key=str.lower)
    # Todo partido de la carpeta tiene tarjeta, aunque nadie le haya escrito
    # post: la cola es un espejo de la carpeta (el 15-sep-2026 faltaba el
    # BAL@IND por estar ya publicado y no habia forma de saberlo mirando)
    usadas = {i.lower() for s in secciones for i in s["imagenes"]}
    raros = {(p["vis"], p["loc"]): p for p in partidos_raros(season, week)}
    for f in sorted((os.path.basename(v) for v in imagenes.values()), key=str.lower):
        m = re.match(r"(\d\d)_2_ficha_([A-Z]+)_vs_([A-Z]+)_", f)
        if not m or f.lower() in usadas:
            continue
        resumen = f.replace("_2_ficha_", "_1_resumen_")
        titulo = (f"Análisis del TNF — {m.group(2)} vs {m.group(3)}"
                  if m.group(1) == "01" else f"SIN POST — {m.group(2)} vs {m.group(3)}")
        hueco = {"titulo": titulo, "imagenes": [resumen, f], "posts": [], "hueco": True}
        raro = raros.get((m.group(2), m.group(3)))
        if raro:
            # partido de miercoles/viernes/sabado: su post, el dia que toca
            hueco["dia"] = raro["post"]
            hueco["titulo"] = (f"{DIAS[raro['post']][1]} — PENDIENTE: post del ganador "
                               f"de {m.group(2)} @ {m.group(3)} ({raro['dia_es']} {raro['fecha']})")
            hueco["nota"] = ("Partido fuera de jueves/domingo/lunes: ningún batch le "
                             "escribe el post. Un post desde el ganador (resumen + ficha), "
                             "verificado como siempre.")
        secciones.append(hueco)
    # La PREVIA de cada partido de miercoles/viernes/sabado: tarjeta PENDIENTE
    # el dia que toca mientras ningun borrador use su PNG (28-nov-2026)
    for (vis, loc), raro in raros.items():
        pngs = sorted((os.path.basename(v) for v in imagenes.values()
                       if re.match(rf"\d\d_preview_{vis}_vs_{loc}_", os.path.basename(v))),
                      key=str.lower)
        if any(p.lower() in usadas for p in pngs):
            continue
        secciones.append({
            "titulo": f"{DIAS[raro['previa']][1]} — PENDIENTE: previa de {vis} @ {loc} "
                      f"({raro['dia_es']} {raro['fecha']})",
            "imagenes": pngs, "posts": [], "hueco": True, "dia": raro["previa"],
            "nota": ("Partido fuera de jueves/domingo/lunes: ningún batch le escribe "
                     "la previa (ni el hilo del domingo). Se prepara a mano con la "
                     "Preview de SumerSports leída y sale antes del kickoff.")})
    # Cada dia del calendario tiene al menos una tarjeta: si nadie ha escrito
    # su post, sale PENDIENTE con lo que toca y los PNG que ya haya. Las
    # respuestas a podcasts y lo de los partidos raros no cuentan como la pieza
    # del dia (28-nov-2026: la del podcast del sabado tapaba el DUELO, y el
    # sabado solo cuenta como hecho si hay duelo)
    def es_pieza(s):
        t = s["titulo"].lower()
        if "respuesta a" in t or "pendiente:" in t:
            return False
        if s.get("dia", dia_de(s)) == SABADO and not s.get("hueco"):
            return "duelo" in t or any(i.lower().startswith("duelo_") for i in s["imagenes"])
        return bool(s["posts"] or s.get("hueco"))
    ocupados = {dia_de(s) for s in secciones if es_pieza(s)}
    for k, (_, nombre) in enumerate(DIAS):
        if k in ocupados:
            continue
        pat = PNG_DEL_DIA[k]
        fotos = sorted((os.path.basename(v) for v in imagenes.values()
                        if pat and re.match(pat, os.path.basename(v))
                        and v.lower().endswith(".png")), key=str.lower)
        secciones.append({"titulo": f"{nombre} — PENDIENTE", "imagenes": fotos,
                          "posts": [], "hueco": True, "dia": k,
                          "nota": CALENDARIO[k]})
    hilos = {}
    for sec in secciones:
        m = re.match(r"(.*?)(\d+)/(\d+)", sec["titulo"])
        if m:
            sec["k"] = int(m.group(2))
            hilos.setdefault((dia_de(sec), m.group(1)), []).append(sec)
    for tuits in hilos.values():
        fotos = sorted(i.lower() for t in tuits for i in t["imagenes"])
        for t in tuits:
            if fotos:              # sin ninguna imagen, el orden de siempre
                t["grupo"] = fotos[0]
    secciones = [s for _, s in sorted(enumerate(secciones), key=orden)]
    tarjetas, idx, vacias = [], 0, []
    bloqueadas = set()
    del COLA[:]
    dia_actual = None
    n_tarjetas = 0
    por_dia = {}            # dia -> nº de posts para copiar (para la barra de dias)
    for sec in secciones:
        # El rotulo del dia solo sale si ese dia tiene alguna tarjeta (el jueves
        # sin post del bot no deja un titulo vacio)
        d = dia_de(sec)
        if d != dia_actual and (sec.get("hueco") or sec["posts"]):
            dia_actual = d
            nombre = DIAS[d][1] if d < len(DIAS) else "OTROS"
            tarjetas.append(f'<h2 class="dia" data-dia="{d}">{nombre}</h2>')
            por_dia.setdefault(d, 0)
        if sec.get("hueco"):
            n_tarjetas += 1
            fotos = "".join(
                f'<img class="shot" src="{html.escape(imagenes[n.lower()])}" '
                f'alt="{html.escape(n)}">'
                for n in sec["imagenes"] if n.lower() in imagenes)
            tarjetas.append(f"""
  <article class="card" data-dia="{d}">
    <header><h2>{numero_png(sec)}{html.escape(sec["titulo"])}</h2></header>
    {fotos}
    <p class="falta">{html.escape(sec.get("nota", "Este partido no tiene post en los borradores."))}</p>
  </article>""")
            continue
        if not sec["posts"]:
            if dia_de(sec) < len(DIAS):
                vacias.append(sec["titulo"])
            continue
        COLA.append({
            "dia": DIAS[d][1] if d < len(DIAS) else "OTROS",
            "titulo": sec["titulo"],
            "bloqueado": bloqueo_de(sec, dir_semana, season, week),
            "imagenes": [os.path.normpath(os.path.join(dir_semana, imagenes[n.lower()]))
                         if n.lower() in imagenes else None for n in sec["imagenes"]],
            "posts": [{"letra": p_["letra"], "texto": p_["texto"],
                       "caracteres": len(p_["texto"])} for p_ in sec["posts"]]})
        for post in sec["posts"]:
            falta = bloqueo_de(sec, dir_semana, season, week)
            if falta and falta != PENDIENTE:
                bloqueadas.add(falta)
            tarjetas.append(tarjeta(sec, post, idx, imagenes, falta)
                            .replace('<article class="card"', f'<article class="card" data-dia="{d}"', 1))
            por_dia[d] = por_dia.get(d, 0) + 1
            idx += 1
            n_tarjetas += 1

    aviso = ""
    aviso_bloq = ""
    for tipo in sorted(bloqueadas):
        aviso_bloq += (f'<div class="banner">🔒 BLOQUEADO: falta leer la {tipo} de '
                  f'SumerSports. Sin ella no se publica nada de su parte de la '
                  f'semana (tarjetas sin boton de copiar). Se desbloquea sola '
                  f'cuando la rutina deja textos/ideas_boletin_{tipo.lower()}.md</div>')
    if banner:
        aviso = ('<div class="banner">⛔ DATOS SIN VERIFICAR — las tarjetas '
                 'marcadas salen sin boton de copiar. Se desbloquean al '
                 'pasar sus cifras por el PBP y apuntar "VERIFICADO: fecha — '
                 'que se comprobo" en la cabecera del borrador</div>')
    if vacias:
        aviso += ('<div class="banner suave">Secciones sin borrador: '
                  + html.escape(", ".join(vacias)) +
                  ' — el redactor no las escribio (mira la nota de verificacion '
                  'en los borradores)</div>')
    if not n_tarjetas:
        tarjetas.append('<article class="card"><p class="falta">No se encontro '
                        'ningun borrador con el formato esperado en '
                        '<code>borradores_lunes.md</code> ni <code>borradores_posts.md</code>.</p></article>')

    # Barra de dias (05-oct-2026, Luis: "quiero poder organizarla por dia"):
    # un boton por dia con sus posts; al abrir, el dia de hoy
    botones = ['<button class="tab" data-dia="todos">Todos</button>']
    for d in sorted(por_dia):
        nombre = DIAS[d][1] if d < len(DIAS) else "OTROS"
        botones.append(f'<button class="tab" data-dia="{d}">{nombre.capitalize()}'
                       f'<span class="n">{por_dia[d]}</span></button>')
    barra = f'<nav class="dias">{"".join(botones)}</nav>'

    return f"""<!doctype html>
<html lang="es">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Cola de posts — NFL {season} semana {week}</title>
<style>
  * {{ box-sizing: border-box; }}
  body {{ margin:0; padding:24px; background:{BG}; color:{FG};
         font-family:"Segoe UI",system-ui,sans-serif; }}
  h1 {{ font-size:20px; margin:0 0 4px; }}
  .sub {{ color:#888; font-size:13px; margin:0 0 20px; }}
  .banner {{ background:{MAL}; color:#1a1a1a; font-weight:600; padding:10px 14px;
             border-radius:8px; margin-bottom:16px; }}
  .banner.suave {{ background:{AVISO}; }}
  .grid {{ display:grid; gap:16px; grid-template-columns:repeat(auto-fill,minmax(380px,1fr)); }}
  .dia {{ grid-column:1/-1; margin:14px 0 0; padding-bottom:6px; font-size:16px;
          letter-spacing:.08em; color:{ACCENT}; border-bottom:1px solid {GRID}; }}
  .card {{ background:{CARD}; border:1px solid {GRID}; border-radius:10px; padding:14px; }}
  .card header {{ display:flex; align-items:center; justify-content:space-between; gap:10px; }}
  .card h2 {{ font-size:14px; margin:0; font-weight:600; }}
  .letra {{ color:{ACCENT}; }}
  .copiar {{ background:{ACCENT}; color:#fff; border:0; border-radius:6px;
             padding:6px 14px; font-size:13px; cursor:pointer; flex:0 0 auto; }}
  .copiar:hover {{ filter:brightness(1.15); }}
  .copiar.hecho {{ background:{OK}; color:#10241d; }}
  .copiar.manual {{ background:{AVISO}; color:#2a2410; }}
  .post::selection, .post ::selection {{ background:{ACCENT}; color:#fff; }}
  .shot + .shot {{ margin-top:8px; }}
  .shot {{ display:block; width:100%; height:auto; border-radius:6px;
           margin:12px 0; border:1px solid {GRID}; }}
  .post {{ white-space:pre-wrap; word-wrap:break-word; font-family:inherit;
           font-size:14px; line-height:1.45; background:{BG}; border:1px solid {GRID};
           border-radius:6px; padding:12px; margin:12px 0 8px; }}
  .card footer {{ display:flex; justify-content:space-between; gap:10px;
                  font-size:12px; color:#888; }}
  .chars {{ font-weight:600; }}
  .img-nombre {{ font-family:ui-monospace,monospace; }}
  .falta {{ color:{AVISO}; font-size:13px; }}
  .bloqueo {{ background:{MAL}; color:#1a1a1a; font-weight:700; border-radius:6px;
              padding:6px 12px; font-size:12px; flex:0 0 auto; }}
  .pie {{ color:#888; font-size:12px; margin-top:24px; font-style:italic; }}
  .dias {{ position:sticky; top:0; z-index:5; display:flex; flex-wrap:wrap; gap:8px;
           background:{BG}; padding:10px 0 12px; margin-bottom:8px; }}
  .tab {{ background:{CARD}; color:{FG}; border:1px solid {GRID}; border-radius:999px;
          padding:7px 14px; font-size:14px; cursor:pointer; }}
  .tab.activo {{ background:{ACCENT}; border-color:{ACCENT}; color:#fff; }}
  .tab .n {{ margin-left:7px; font-size:12px; opacity:.75; }}
  .oculto {{ display:none !important; }}
</style>
</head>
<body>
<h1>Cola de posts — NFL {season}, semana {week}</h1>
<p class="sub">Copiar, pegar en X y arrastrar la imagen desde esta misma carpeta.
Los borradores son borradores: la verificacion triple sigue siendo tuya.</p>
{aviso_bloq}{aviso}
{barra}
<div class="grid">{"".join(tarjetas)}
</div>
<p class="pie">Generado por cola_posts.py desde borradores_posts.md — @CuartayDato</p>
<script>
// Barra de dias: #lunes, #martes... en la URL; si no, el dia de hoy (la
// semana de la cola va de jueves=0 a miercoles=6); si hoy no hay nada, todos
var NOMBRES = ["jueves","viernes","sabado","domingo","lunes","martes","miercoles"];
function mostrar(dia) {{
  document.querySelectorAll(".tab").forEach(function (t) {{
    t.classList.toggle("activo", t.dataset.dia === dia); }});
  document.querySelectorAll(".grid > [data-dia]").forEach(function (e) {{
    e.classList.toggle("oculto", dia !== "todos" && e.dataset.dia !== dia); }});
  if (dia !== "todos") history.replaceState(null, "", "#" + (NOMBRES[+dia] || "otros"));
  else history.replaceState(null, "", "#todos");
}}
document.querySelectorAll(".tab").forEach(function (t) {{
  t.addEventListener("click", function () {{ mostrar(t.dataset.dia); window.scrollTo(0, 0); }}); }});
(function () {{
  var h = location.hash.slice(1), dia = null;
  if (h === "todos") dia = "todos";
  else if (NOMBRES.indexOf(h) >= 0) dia = String(NOMBRES.indexOf(h));
  if (dia === null) dia = String((new Date().getDay() + 3) % 7);
  if (!document.querySelector('.tab[data-dia="' + dia + '"]')) dia = "todos";
  mostrar(dia);
}})();
document.querySelectorAll(".copiar").forEach(function (b) {{
  b.addEventListener("click", function () {{
    var t = document.getElementById(b.dataset.id).textContent;
    var fin = function () {{
      var antes = b.textContent;
      b.textContent = "Copiado";
      b.classList.add("hecho");
      setTimeout(function () {{ b.textContent = antes; b.classList.remove("hecho"); }}, 1400);
    }};
    if (navigator.clipboard && navigator.clipboard.writeText) {{
      navigator.clipboard.writeText(t).then(fin, function () {{ manual(t, fin, b); }});
    }} else {{ manual(t, fin, b); }}
  }});
}});
function manual(t, fin, b) {{
  // Abierto con doble clic (file://) no hay navigator.clipboard: se copia con
  // execCommand y, si tampoco puede, se selecciona el texto para un Ctrl+C.
  var a = document.createElement("textarea");
  a.value = t;
  a.style.cssText = "position:fixed;top:-1000px;left:-1000px";
  document.body.appendChild(a);
  a.focus(); a.select();
  var ok = false;
  try {{ ok = document.execCommand("copy"); }} catch (e) {{ ok = false; }}
  document.body.removeChild(a);
  if (ok) {{ fin(); return; }}
  seleccionar(b);
}}
function seleccionar(b) {{
  // Ultimo recurso: dejar el post seleccionado y decirlo.
  var pre = document.getElementById(b.dataset.id);
  var r = document.createRange();
  r.selectNodeContents(pre);
  var sel = window.getSelection();
  sel.removeAllRanges(); sel.addRange(r);
  var antes = b.textContent;
  b.textContent = "Pulsa Ctrl+C";
  b.classList.add("manual");
  setTimeout(function () {{ b.textContent = antes; b.classList.remove("manual"); }}, 2500);
}}
</script>
</body>
</html>
"""


def main():
    ap = argparse.ArgumentParser(
        description="Pagina de copiar y pegar a partir de borradores_posts.md",
        add_help=True)
    ap.add_argument("--season", type=int, default=None)
    ap.add_argument("--week", type=int, default=None)
    ap.add_argument("--raiz", action="store_true", help=argparse.SUPPRESS)
    args, _ = ap.parse_known_args()

    season, week = args.season, args.week
    if season is None or week is None:
        from pbp_loader import ultima_semana, temporada_actual
        season = season if season is not None else temporada_actual()
        week = week if week is not None else ultima_semana(season)
    if not week:
        print("Sin semana jugada: nada que preparar.")
        return 1

    def carpeta(w):
        return os.path.join(RAIZ, "salidas", str(season), f"w{int(w):02d}")

    dir_semana = carpeta(week)
    # UNA cola por semana, en su carpeta (Luis, 27-sep-2026): w04/cola_posts.html
    # lleva de jueves a domingo de la jornada 4 (previa del TNF y bot, analisis
    # del TNF, duelo, hilo de previas) y de lunes a miercoles despues de
    # jugarla (01-oct-2026). Entra cualquier textos/borradores_*.md (lunes, posts, domingo,
    # los que vengan) menos las copias _previo. La ruta plana sigue valiendo
    # para las semanas archivadas antes del 21-sep-2026.
    origenes = []
    for sub in ("textos", ""):
        d = os.path.join(dir_semana, sub)
        if not os.path.isdir(d):
            continue
        propios = sorted(f for f in os.listdir(d)
                         if f.startswith("borradores_") and f.endswith(".md")
                         and "_previo" not in f and "_prompt" not in f)
        # lunes y posts primero, como siempre; el resto detras
        propios.sort(key=lambda f: (ORIGENES.index(f) if f in ORIGENES else 99, f))
        origenes += [os.path.join(d, f) for f in propios]
    if not origenes:
        # Sin textos todavia la pagina se genera igual: es el espejo de la
        # carpeta y cada partido sale con su tarjeta SIN POST
        print(f"Sin borradores en {dir_semana}: pagina solo con las imagenes.")

    # Jueves a miercoles (01-oct-2026): el batch del martes de la jornada N-1
    # deja el post del bot (picks de N) en la carpeta de N-1, porque es la
    # ultima jugada. Ese JUEVES se publica en la semana N: aqui se trae el de
    # la carpeta anterior y se quita el de esta, que es el de la siguiente.
    # Lo que se escriba a mano en borradores_jueves.md se queda donde esta.
    # El dato de la semana (06-oct-2026) se escribe ya en la carpeta del dia
    # en que se publica, aunque sea jueves: se queda donde esta
    # La serie de mitad de temporada (12-nov-2026) deja su JUEVES ya en la
    # carpeta de la semana en que se publica: también se queda donde está
    QUIETOS = ("borradores_jueves.md", "borradores_dato.md", "borradores_mitad_temporada.md")
    # Las respuestas a podcasts (22-oct-2026) las deja podcasts_auto.py ya en la
    # carpeta de la cola de HOY: un jueves, su "## JUEVES" es de esta semana
    def quieto(f):
        # Previas sueltas de un partido de miércoles (GB @ LA, 25-nov-2026):
        # su "## JUEVES" es de esta semana, como el de borradores_jueves.md
        return (f in QUIETOS or f.startswith("borradores_podcast_")
                or f.startswith("borradores_previa_")
                # y el post del ganador de ese partido de miércoles (26-nov-2026)
                or f.startswith("borradores_partido_"))
    trozos = [solo_jueves(io.open(o, encoding="utf-8").read(), False)
              if not quieto(os.path.basename(o))
              else io.open(o, encoding="utf-8").read() for o in origenes]
    anterior = os.path.join(carpeta(int(week) - 1), "textos")
    if os.path.isdir(anterior):
        for f in sorted(os.listdir(anterior)):
            if (f.startswith("borradores_") and f.endswith(".md")
                    and "_previo" not in f and not quieto(f)):
                entero = io.open(os.path.join(anterior, f), encoding="utf-8").read()
                jue = solo_jueves(entero, True)
                if jue.strip():
                    # la cabecera (banner y VERIFICADO) se queda en el fichero
                    # de origen: se le repone para que el jueves herede su estado
                    if not pendiente_de_verificar(entero):
                        jue = "VERIFICADO: en su fichero" + chr(10) + jue
                    trozos.append(jue)
                    origenes.append(os.path.join(anterior, f) + " (jueves)")
    # El banner de datos sin verificar de cualquiera de los dos va arriba
    # y solo si alguno sigue pendiente (los que llevan su linea VERIFICADO, no)
    SIN_VERIFICAR.clear()
    for t in trozos:
        if (season, int(week)) >= VERIFICAR_DESDE:
            SIN_VERIFICAR.update(secciones_sin_verificar(t))
    banner = bool(SIN_VERIFICAR)
    # El banner propio de cada fichero se quita: quedaria en medio del markdown
    trozos = [re.sub(r"\A\s*⛔[^\n]*\n", "", t) for t in trozos]
    md = ("⛔ DATOS SIN VERIFICAR" + chr(10) if banner else "") + (2 * chr(10)).join(trozos)
    print("Borradores: " + ", ".join(
        os.path.join(os.path.basename(os.path.dirname(o)), os.path.basename(o))
        for o in origenes))
    # La carpeta de la jornada siguiente nace aqui el martes, con el jueves
    os.makedirs(dir_semana, exist_ok=True)
    destino = os.path.join(dir_semana, "cola_posts.html")
    io.open(destino, "w", encoding="utf-8", newline="\n").write(
        construir(md, dir_semana, season, int(week)))
    os.makedirs(os.path.join(dir_semana, "textos"), exist_ok=True)
    with io.open(os.path.join(dir_semana, "textos", "cola_posts.json"), "w",
                 encoding="utf-8", newline="\n") as f:
        json.dump({"season": season, "week": int(week),
                   "sin_verificar": md.lstrip().startswith("⛔"), "cola": COLA},
                  f, ensure_ascii=False, indent=1)

    banner, secciones = parsear(md)
    n = sum(len(s["posts"]) for s in secciones)
    print(f"{n} borradores -> {destino}")
    largos = [(s["titulo"], p["letra"], len(p["texto"]))
              for s in secciones for p in s["posts"] if len(p["texto"]) > LIMITE]
    for titulo, letra, n_ in largos:
        print(f"  AVISO: {titulo} [{letra}] se pasa de 280: {n_} caracteres")
    if banner:
        print("  AVISO: el markdown trae el banner de datos sin verificar")
    return 0


if __name__ == "__main__":
    sys.exit(main())
