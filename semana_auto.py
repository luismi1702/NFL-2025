# semana_auto.py — Nivel 1 de la automatizacion del calendario de posts.
# La maquina GENERA; los posts los revisa y publica Luis (regla del proyecto:
# verificacion triple antes de publicar — esto no publica nada).
#
#   python semana_auto.py --dia lunes     # manana siguiente a la jornada
#   python semana_auto.py --dia martes    # tras la jornada (datos completos)
#   python semana_auto.py --dia domingo   # sabado noche: previas de la jornada
#
# lunes   -> visuales de TODOS los partidos del domingo (resumenes + fichas
#            tacticas + bajo centro), destacados.txt con lo que merece post y
#            los borradores de esos posts. El Monday Night no esta: se juega esa
#            noche y entra en el batch del martes.
# martes  -> dato de la semana, power rankings, MVPs (TXT), contenders (desde
#            la semana 5), bot: balance de la semana jugada + picks de la
#            proxima (TXT). Para los posts de
#            martes (MNF+contenders), miercoles (PR+MVPs) y jueves (bot).
# domingo -> previas de TODOS los partidos de la proxima jornada (PNGs + PDF)
#            para el hilo del domingo por la manana.
#
# Los resumenes de partido SI estan aqui, y de TODOS los partidos: generarlos
# no es editorial, elegir cual se publica si. Salen numerados por orden de
# kickoff, asi que la carpeta de la semana se lee como se jugo la jornada.
# Cada paso es independiente: si uno falla, los demas siguen y el log lo dice.

import argparse
import io
import os
import re
import subprocess
import sys
from datetime import datetime

RAIZ = os.path.dirname(os.path.abspath(__file__))
LOG  = os.path.join(RAIZ, "salidas", "auto_log.txt")
# Primera jornada jugada con la que el batch del martes saca contenders_tracker
CONTENDERS_DESDE = 5


def log(msg):
    linea = f"[{datetime.now():%Y-%m-%d %H:%M:%S}] {msg}"
    try:
        print(linea, flush=True)
    except UnicodeEncodeError:      # consola cp1252: el log en disco va entero
        print(linea.encode("ascii", "replace").decode(), flush=True)
    os.makedirs(os.path.dirname(LOG), exist_ok=True)
    with io.open(LOG, "a", encoding="utf-8") as f:
        f.write(linea + "\n")


# Candados (20-oct-2026). Ese dia el PC estaba apagado a las 8:00: al
# encenderlo, "recuperar batch" lanzo el batch del martes (12:33) y dos
# minutos despues Windows lanzo tambien la tarea atrasada "batch martes".
# Dos redactores escribieron el mismo borradores_posts.md y dos verificadores
# lo editaban a la vez, pisandose las marcas VERIFICADO. Ahora cada trabajo
# coge su candado (fichero creado con O_EXCL, atomico) y una segunda copia
# del mismo trabajo sale sin hacer nada. Un candado de un proceso muerto, o de
# mas de CANDADO_MAX_H horas, se da por caducado y se quita.
CANDADOS = os.path.join(RAIZ, "salidas", ".candados")
CANDADO_MAX_H = 6


def _proceso_vivo(pid):
    if pid <= 0:
        return False
    if os.name == "nt":
        # os.kill(pid, 0) en Windows MATA el proceso: se pregunta por ctypes
        import ctypes
        from ctypes import wintypes
        k = ctypes.WinDLL("kernel32", use_last_error=True)
        k.OpenProcess.restype = wintypes.HANDLE
        k.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
        h = k.OpenProcess(0x1000, False, pid)   # QUERY_LIMITED_INFORMATION
        if not h:
            return ctypes.get_last_error() == 5  # acceso denegado = existe
        try:
            code = wintypes.DWORD()
            ok = k.GetExitCodeProcess(h, ctypes.byref(code))
            return bool(ok) and code.value == 259  # STILL_ACTIVE
        finally:
            k.CloseHandle(h)
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def _leer_candado(ruta):
    """(pid, desde, quien) o None si no se puede leer."""
    try:
        partes = io.open(ruta, encoding="utf-8").read().split(maxsplit=2)
        return int(partes[0]), float(partes[1]), (partes[2] if len(partes) > 2 else "")
    except (OSError, ValueError, IndexError):
        return None


def coger_candado(nombre, quien=""):
    """Devuelve la ruta del candado si se consigue, o None si otro proceso
    vivo ya hace ese trabajo (y lo apunta en el log)."""
    import time
    os.makedirs(CANDADOS, exist_ok=True)
    ruta = os.path.join(CANDADOS, nombre + ".lock")
    for _ in range(3):
        try:
            fd = os.open(ruta, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            info = _leer_candado(ruta)
            try:
                edad = time.time() - (info[1] if info else os.path.getmtime(ruta))
            except OSError:
                continue                       # lo acaban de soltar: reintenta
            if info is None and edad < 60:
                # Recien creado y aun sin escribir: es de otro que va delante
                log(f"-> {nombre}: otro proceso lo esta arrancando ahora — este sale")
                return None
            if info and _proceso_vivo(info[0]) and edad < CANDADO_MAX_H * 3600:
                log(f"-> {nombre}: ya lo esta haciendo otro proceso (pid {info[0]}, "
                    f"desde las {datetime.fromtimestamp(info[1]):%H:%M}"
                    + (f", {info[2]}" if info[2] else "") + ") — este sale sin hacer nada")
                return None
            log(f"   candado {nombre} caducado (proceso muerto o > {CANDADO_MAX_H} h): se quita")
            try:
                os.remove(ruta)
            except OSError:
                pass
            continue
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(f"{os.getpid()} {time.time()} {quien}")
        return ruta
    log(f"-> {nombre}: no se pudo coger el candado — este sale")
    return None


def soltar_candado(ruta):
    if not ruta:
        return
    info = _leer_candado(ruta)
    if info and info[0] != os.getpid():
        return                                 # ya no es nuestro
    try:
        os.remove(ruta)
    except OSError:
        pass


def paso(nombre, args, stdin_text=None, captura=None, timeout=1200,
         sin_muestra=None):
    """Ejecuta un script del proyecto. Si `captura`, vuelca stdout a ese TXT.

    sin_muestra: codigo de salida que significa "aun no hay datos para esto"
    (el bot en las primeras jornadas). Se registra aparte y no cuenta como fallo.
    """
    log(f"-> {nombre}: {' '.join(args)}")
    try:
        r = subprocess.run([sys.executable] + args, cwd=RAIZ,
                           input=stdin_text, capture_output=True,
                           text=True, encoding="utf-8", errors="replace",
                           timeout=timeout)
        if captura:
            os.makedirs(os.path.dirname(captura), exist_ok=True)
            with io.open(captura, "w", encoding="utf-8") as f:
                f.write(r.stdout)
            log(f"   salida -> {captura}")
        if sin_muestra is not None and r.returncode == sin_muestra:
            cola = [l.strip() for l in (r.stdout or "").splitlines()
                    if l.strip()][-2:]
            log("   SIN MUESTRA (no es fallo): " + " | ".join(cola))
            return True
        if r.returncode != 0:
            cola = (r.stderr or r.stdout or "").strip().splitlines()[-3:]
            log(f"   FALLO (exit {r.returncode}): " + " | ".join(cola))
            return False
        log(f"   OK")
        return True
    except subprocess.TimeoutExpired:
        log(f"   FALLO: timeout de {timeout}s")
        return False
    except Exception as e:
        log(f"   FALLO: {type(e).__name__}: {e}")
        return False


def borradores(txt_dir, W, prompt_file="borradores_prompt.md", extra=None):
    """Redaccion de borradores con `claude -p` (sin publicar nada).

    prompt_file: el lunes usa `borradores_prompt_lunes.md` (posts de partido a
    partir de destacados.txt); el martes, el de siempre.
    extra: {marcador: texto} que se sustituye ademas en el prompt (el viernes,
    {PARTIDOS}: la lista de partidos de anoche).
    """
    import shutil
    from datetime import date
    exe = shutil.which("claude")
    if not exe:
        log("-> borradores: claude CLI no encontrado — paso omitido")
        return False
    plantilla = io.open(os.path.join(RAIZ, prompt_file),
                        encoding="utf-8").read()
    prompt = (plantilla.replace("{DIR}", txt_dir.replace(os.sep, "/"))
                       .replace("{W}", str(W))
                       .replace("{FECHA}", str(date.today())))
    for marca, valor in (extra or {}).items():
        prompt = prompt.replace("{" + marca + "}", valor)
    # Si queda un borrador de una corrida anterior de esta misma semana, fuera:
    # su mera existencia contaria como exito aunque claude no escribiera nada
    # Cada dia en su fichero: cuando compartian borradores_posts.md, el batch
    # del martes borraba los posts de partido del lunes antes de publicarlos
    # borradores_prompt_{dia}.md escribe borradores_{dia}.md (lunes, viernes,
    # domingo); el prompt de siempre, el del martes, borradores_posts.md
    dia_prompt = os.path.basename(prompt_file)[len("borradores_prompt"):-3].lstrip("_")
    destino = os.path.join(txt_dir, f"borradores_{dia_prompt or 'posts'}.md")
    # No se borra: se aparta a _previo.md. Ahora que un batch muerto se
    # relanza (21-sep-2026), lo que hubiera ahi puede ser trabajo verificado
    # a mano, y el relanzamiento no puede llevarselo por delante
    if os.path.exists(destino):
        previo = destino.replace(".md", "_previo.md")
        if os.path.exists(previo):
            os.remove(previo)
        os.replace(destino, previo)
        log(f"   el borrador anterior se aparta en {os.path.basename(previo)}")
    log("-> borradores: claude -p (Read/Glob/Grep/Write/WebSearch)")
    try:
        # El prompt va por STDIN, nunca como argumento: en Windows `claude` es
        # claude.CMD y cmd.exe corta el argumento en el primer salto de linea.
        # Asi fallaron el 08-sep y el 15-sep ("esto es una ORDEN DE...").
        r = subprocess.run(
            [exe, "-p",
             "--allowedTools", "Read", "Glob", "Grep", "Write", "WebSearch"],
            cwd=RAIZ, input=prompt, capture_output=True, text=True,
            encoding="utf-8", errors="replace", timeout=3600)
        with io.open(destino.replace(".md", "_stdout.log"), "w",
                     encoding="utf-8") as f:
            f.write(r.stdout or "")
            if r.stderr:
                f.write("\n--- STDERR ---\n" + r.stderr)
        if r.returncode == 0 and os.path.exists(destino):
            log(f"   OK -> {destino}")
            # El paso cuenta como hecho con el borrador escrito: lo que no
            # pase la verificacion se queda bloqueado en la cola, que es su
            # sitio, pero no tumba el batch
            verificar(destino)
            # (La cola la regenera el paso siguiente del batch; el desbloqueo
            # tras leer el boletin vive en boletin(). Aqui SEASON no existe:
            # el 02-oct-2026 este paso marcaba FALLO con el borrador ya escrito)
            return True
        cola = (r.stderr or r.stdout or "").strip().splitlines()[-3:]
        log(f"   FALLO (exit {r.returncode}): " + " | ".join(cola))
        return False
    except subprocess.TimeoutExpired:
        log("   FALLO: timeout de 3600s")
        return False
    except Exception as e:
        log(f"   FALLO: {type(e).__name__}: {e}")
        return False


# Verificacion (14-oct-2026, Luis: "¿por que no se verifican antes de que
# salgan en la cola?"). Un SEGUNDO claude -p, con prompt de revisor y Python,
# rehace cada cifra con el PBP, busca nombres y resultados en la web y apunta
# "VERIFICADO: ..." en cada seccion que pasa (cola_posts.py la desbloquea) o
# "❌ SIN VERIFICAR: motivo". Va aparte del redactor porque el redactor se
# revisa mal a si mismo: el "+13,5 EPA, el mejor partido de un QB del año"
# de Maye llevaba su propia nota explicando que eso era otra metrica.
VERIFICAR_TOOLS = ["Read", "Glob", "Grep", "Edit", "Write", "WebSearch",
                   "Bash(python:*)", "Bash(mkdir:*)"]


def verificar(destino):
    # Un verificador por fichero: dos a la vez se pisan las marcas VERIFICADO
    cand = coger_candado("verificar_" + os.path.basename(destino), destino)
    if not cand:
        return False
    try:
        return _verificar(destino)
    finally:
        soltar_candado(cand)


def cruce_externo(destino):
    """Lanza cruce_externo.py para la semana del borrador y devuelve, para el
    prompt del verificador, dónde está el resultado y qué dice.

    13-nov-2026: la red zone del resumen y de las previas salió mal desde
    agosto (contaba el extra point como visita) y el verificador no lo vio en
    tres meses: comprobaba cada texto contra NUESTRO script, que daba el mismo
    número equivocado. Este cruce compara lo que pintan los scripts con el
    boxscore de ESPN, una fuente que no es nuestra."""
    m = re.search(r"salidas[\\/](\d{4})[\\/]w(\d{2})", destino)
    if not m:
        return "(no aplica: el fichero no es de una semana de salidas/)"
    season, week = m.group(1), str(int(m.group(2)))
    try:
        r = subprocess.run([sys.executable, "cruce_externo.py", "--season", season,
                            "--week", week], cwd=RAIZ, capture_output=True, text=True,
                           encoding="utf-8", errors="replace", timeout=900)
    except Exception as e:
        log(f"   cruce externo: FALLO {type(e).__name__}: {e}")
        return f"(el cruce externo FALLÓ: {type(e).__name__}. Las cifras de boxscore se cruzan a mano con la web)"
    ruta = f"salidas/{season}/w{int(week):02d}/textos/cruce_externo_{season}_w{int(week):02d}.txt"
    res = next((l for l in (r.stdout or "").splitlines() if l.startswith("RESULTADO")), "")
    log(f"   cruce externo sem. {week}: {res or 'sin resultado'}")
    if not res:
        return ("(el cruce externo no dio resultado: "
                + " | ".join((r.stderr or r.stdout or "").strip().splitlines()[-2:])
                + ". Las cifras de boxscore se cruzan a mano con la web)")
    return f"`{ruta}` — {res}"


def _verificar(destino):
    import shutil
    from datetime import date
    exe = shutil.which("claude")
    if not exe:
        log("-> verificacion: claude CLI no encontrado — el borrador queda bloqueado")
        return False
    plantilla = io.open(os.path.join(RAIZ, "verificar_prompt.md"),
                        encoding="utf-8").read()
    rel = os.path.relpath(destino, RAIZ).replace(os.sep, "/")
    prompt = (plantilla.replace("{FICHERO}", rel)
                       .replace("{FECHA}", str(date.today()))
                       .replace("{CRUCE}", cruce_externo(destino)))
    log(f"-> verificacion de {os.path.basename(destino)}: claude -p (PBP + web)")
    try:
        # Prompt por STDIN, como en borradores()
        r = subprocess.run(
            [exe, "-p", "--allowedTools", *VERIFICAR_TOOLS],
            cwd=RAIZ, input=prompt, capture_output=True, text=True,
            encoding="utf-8", errors="replace", timeout=3600)
        with io.open(destino.replace(".md", "_verificacion.log"), "w",
                     encoding="utf-8") as f:
            f.write(r.stdout or "")
            if r.stderr:
                f.write("\n--- STDERR ---\n" + r.stderr)
        texto = io.open(destino, encoding="utf-8").read()
        secs = len(re.findall(r"(?m)^## ", texto))
        ok = len(re.findall(r"(?m)^VERIFICADO:\s*\S", texto))
        log(f"   {ok}/{secs} secciones verificadas (exit {r.returncode})"
            + ("" if r.returncode == 0 else ": " + " | ".join(
                (r.stderr or r.stdout or "").strip().splitlines()[-3:])))
        return r.returncode == 0
    except subprocess.TimeoutExpired:
        log("   FALLO: timeout de 3600s — el borrador queda bloqueado")
        return False
    except Exception as e:
        log(f"   FALLO: {type(e).__name__}: {e}")
        return False


# Boletin de SumerSports (24-sep-2026). Envios vistos: la Review los lunes a
# las 14:02 (14 y 21-sep) y la Preview los jueves a las 14:03 y 15:04 (17 y
# 24-sep; la de la semana 1 fue el miercoles, con el TNF de apertura el
# jueves). Se lee una hora despues y la tarea reintenta dos horas mas tarde.
# Review: llega los lunes entre las 13:00 y las 16:00 (05-oct-2026: 15:38; la tarea reintenta a las 15:30, 17:00 y 19:00) y los
# posts del lunes salen a las 14:00 y NO pueden salir sin leerla (regla del
# 30-sep-2026), asi que se busca a las 14:15
# Preview: el 01-oct-2026 llego a las 14:03 y a las 14:54 la tarea aun daba
# por buena la Review del lunes; se busca a las 15:00 (reintento a las 17:00)
# OJO (02-nov-2026): estas horas solo deciden QUE boletin se busca sin
# --tipo, no cuando se lanza la tarea. Antes eran las de la tarea (lunes
# 14:15, jueves 15:00) y cada semana que el correo llegaba antes, el lanzamiento
# a mano buscaba el boletin anterior (ya leido) y no hacia nada. Desde las 00:00
# del lunes manda la Review, y desde las 00:00 del jueves la Preview; si aun no
# ha llegado, el prompt responde SIN CORREO y no se usa uno viejo
BOLETIN_HORAS = {"review": (0, 0, 0), "preview": (3, 0, 0)}    # (dia, h, m)
BOLETIN_TOOLS = ["Read", "Glob", "Grep", "Write", "WebSearch",
                 "mcp__claude_ai_Gmail__search_threads",
                 "mcp__claude_ai_Gmail__get_thread"]


# Barrido de borradores sin revisar (11-nov-2026). El verificador solo se
# lanzaba tras un redactor que acababa bien: el 10-nov el de los posts del
# martes murio por el limite de uso, el borrador se escribio luego a mano y
# nadie lo verifico (Power Rankings y 4 MVPs bloqueados sin motivo a la
# vista). Esto busca secciones que no tengan ni "VERIFICADO:" ni "❌ SIN
# VERIFICAR" (las que el revisor nunca vio) y le pasa el fichero. Lo que el
# revisor ya bloqueo con su ❌ no se reintenta: eso lo mira Luis.
RE_REVISADA = re.compile(r"(?m)^(VERIFICADO:\s*\S|❌ SIN VERIFICAR)")


def secciones_sin_revisar(ruta):
    texto = io.open(ruta, encoding="utf-8", errors="replace").read()
    cabecera, *secs = re.split(r"(?m)^## +", texto)
    if re.search(r"(?m)^VERIFICADO:\s*\S", cabecera):
        return []          # la cabecera desbloquea el fichero entero
    return [s.partition("\n")[0].strip() for s in secs
            if not RE_REVISADA.search(s.partition("\n")[2])]


def verificar_pendientes(SEASON, seco=False, dias=8, reposo_min=10):
    """Verifica los borradores recientes con secciones que nadie ha revisado
    y rehace la cola de su semana. seco=True solo lista."""
    import glob
    import time
    ahora = time.time()
    semanas = set()
    for ruta in sorted(glob.glob(os.path.join(RAIZ, "salidas", str(SEASON),
                                              "w*", "textos", "borradores_*.md"))):
        nombre = os.path.basename(ruta)
        if nombre.startswith("borradores_prompt") or nombre.endswith("_previo.md"):
            continue
        edad = ahora - os.path.getmtime(ruta)
        # Solo lo de esta semana de cola; y nada que se este escribiendo ahora
        if edad > dias * 86400 or edad < reposo_min * 60:
            continue
        faltan = secciones_sin_revisar(ruta)
        if not faltan:
            continue
        w = os.path.basename(os.path.dirname(os.path.dirname(ruta)))
        log(f"-> sin revisar en {w}/{nombre}: {len(faltan)} seccion(es) "
            f"({'; '.join(faltan[:4])}{'...' if len(faltan) > 4 else ''})")
        if seco:
            continue
        verificar(ruta)
        semanas.add(int(w[1:]))
    for w in sorted(semanas):
        paso(f"cola de posts w{w:02d}", ["cola_posts.py", "--season", str(SEASON),
                                         "--week", str(w)])
    return True


def _ultimo_boletin(ahora=None):
    """('review'|'preview', hora) del ultimo boletin que ya deberia haber llegado."""
    from datetime import timedelta
    ahora = ahora or datetime.now()
    horas = {}
    for tipo, (wd, h, m) in BOLETIN_HORAS.items():
        t = ahora.replace(hour=h, minute=m, second=0, microsecond=0)
        t -= timedelta(days=(ahora.weekday() - wd) % 7)
        if t > ahora:
            t -= timedelta(days=7)
        horas[tipo] = t
    tipo = max(horas, key=horas.get)
    return tipo, horas[tipo]


def boletin(SEASON, tipo=None):
    """Lee el ultimo boletin de SumerSports con `claude -p` y deja
    `ideas_boletin.md` en textos/: que angulos se pueden rehacer con nuestros
    datos y cuales no. No redacta posts ni toca el buzon (solo buscar y leer).

    La Review (lunes) habla de la jornada jugada y va a su carpeta; la Preview
    (jueves) alimenta el duelo del sabado y va a la de la jornada que viene,
    como el resto de piezas de viernes a domingo. Si el fichero ya existe no se
    repite, asi que la recuperacion al iniciar sesion puede llamarlo sin miedo.
    """
    import shutil
    from datetime import date
    from pbp_loader import ultima_semana, proxima_semana
    # tipo forzado: el correo llega antes de su hora (15-oct-2026, Preview
    # antes de las 13:24 con la tarea programada a las 15:00)
    if tipo is None:
        tipo, _ = _ultimo_boletin()
    W = ultima_semana() if tipo == "review" else (proxima_semana()
                                                  or (ultima_semana() or 0) + 1)
    if not W:
        log("-> boletin: sin jornada a la que asignarlo — paso omitido")
        return True
    txt_dir = os.path.join(RAIZ, "salidas", str(SEASON), f"w{W:02d}", "textos")
    # Uno por tipo: con un solo ideas_boletin.md la Review del lunes veia el
    # fichero de la Preview del jueves (misma jornada) y no se leia nunca
    # (paso el 28-sep-2026)
    destino = os.path.join(txt_dir, f"ideas_boletin_{tipo}.md")
    if os.path.exists(destino):
        log(f"-> boletin {tipo}: ya estaba hecho ({destino})")
        return True
    exe = shutil.which("claude")
    if not exe:
        log("-> boletin: claude CLI no encontrado — paso omitido")
        return False
    os.makedirs(txt_dir, exist_ok=True)
    prompt = (io.open(os.path.join(RAIZ, "ideas_boletin_prompt.md"),
                      encoding="utf-8").read()
              .replace("{DIR}", txt_dir.replace(os.sep, "/"))
              .replace("{TIPO}", tipo.capitalize())
              .replace("{tipo}", tipo)
              .replace("{FECHA}", str(date.today())))
    log(f"-> boletin {tipo} (semana {W}): claude -p con Gmail en solo lectura")
    try:
        # Prompt por STDIN, como en borradores(): cmd.exe corta argumentos
        r = subprocess.run([exe, "-p", "--allowedTools"] + BOLETIN_TOOLS,
                           cwd=RAIZ, input=prompt, capture_output=True,
                           text=True, encoding="utf-8", errors="replace",
                           timeout=1800)
        with io.open(os.path.join(txt_dir, f"ideas_boletin_{tipo}_stdout.log"), "w",
                     encoding="utf-8") as f:
            f.write(r.stdout or "")
            if r.stderr:
                f.write("\n--- STDERR ---\n" + r.stderr)
        if r.returncode == 0 and os.path.exists(destino):
            log(f"   OK -> {destino}")
            # Los borradores del lunes se escriben AQUI, con la Review ya
            # leida (04-oct-2026): a las 10:00 solo salen los visuales. Si el
            # batch del lunes aun no ha corrido (sin destacados.txt), los
            # escribira el, que ya encontrara la Review
            if tipo == "review" and os.path.exists(os.path.join(txt_dir, "destacados.txt")):
                borradores(txt_dir, W, "borradores_prompt_lunes.md")
            # La Preview dispara la previa del TNF (15-oct-2026; antes se
            # escribia a mano): los PNG de la jornada y el borrador, que
            # borradores() manda al verificador. Si ya hay un
            # borradores_jueves.md (escrito a mano, con respuestas a podcasts)
            # no se toca
            if tipo == "preview":
                if os.path.exists(os.path.join(txt_dir, "borradores_jueves.md")):
                    log("   previa del TNF: ya hay borradores_jueves.md — no se rehace")
                else:
                    paso(f"previas semana {W} (PNG del TNF)",
                         ["Previas.py", "--season", str(SEASON), "--week", str(W)],
                         stdin_text="j\n\n\n")
                    # Quien jugo de QB cada semana, del PBP (22-nov-2026, tras
                    # "Minnesota llega sin Kyler Murray" con Cousins ya titular)
                    paso(f"QB por equipo semana {W}",
                         ["qbs_titulares.py", "--season", str(SEASON), "--week", str(W)])
                    borradores(txt_dir, W, "borradores_prompt_jueves.md")
            # Desbloquea su cola; la Review, ademas, el JUEVES de la jornada
            # siguiente, que ya vive en la cola de W+1 (01-oct-2026)
            for w in ([W, W + 1] if tipo == "review" else [W]):
                paso(f"cola de posts w{w:02d} (desbloqueo)",
                     ["cola_posts.py", "--season", str(SEASON), "--week", str(w)])
            return True
        if r.returncode == 0 and "SIN CORREO" in (r.stdout or ""):
            # Aun no ha llegado: sin fichero, asi el reintento o la
            # recuperacion al iniciar sesion lo vuelven a buscar
            log(f"   la {tipo} aun no ha llegado — se reintenta mas tarde")
            return True
        cola = (r.stderr or r.stdout or "").strip().splitlines()[-3:]
        log(f"   FALLO (exit {r.returncode}): " + " | ".join(cola))
        return False
    except subprocess.TimeoutExpired:
        log("   FALLO: timeout de 1800s")
        return False
    except Exception as e:
        log(f"   FALLO: {type(e).__name__}: {e}")
        return False


def resumenes(SEASON, W):
    """Los 2 PNGs de resumen de CADA partido de la jornada jugada.

    Un partido caido no tumba a los demas: se anota en el log y el paso termina
    diciendo cuantos salieron. Los nombres llevan delante el orden de kickoff
    (ver orden_partido en pbp_loader), asi que no hace falta ordenarlos luego.
    """
    from pbp_loader import cargar_pbp
    try:
        df, _ = cargar_pbp(SEASON, columns=["week", "game_id", "home_team",
                                            "away_team"],
                           solo_reg=False, avisar=False)
    except Exception as e:
        log(f"-> resumenes: no se pudo leer el PBP ({type(e).__name__}) — omitido")
        return False

    jornada = df[df["week"] == W].drop_duplicates("game_id").sort_values("game_id")
    if jornada.empty:
        log(f"-> resumenes: sin partidos con datos en la semana {W}")
        return False

    log(f"-> resumenes de partido: {len(jornada)} partidos de la semana {W}")
    fallos = []
    for fila in jornada.itertuples(index=False):
        vis, loc = fila.away_team, fila.home_team
        try:
            r = subprocess.run(
                [sys.executable, "resumen_partido.py",
                 "--season", str(SEASON), "--week", str(W)],
                cwd=RAIZ, input=f"{vis}\n{loc}\n", capture_output=True,
                text=True, encoding="utf-8", errors="replace", timeout=600)
            hechos = [l for l in (r.stdout or "").splitlines()
                      if l.startswith("Guardado")]
            if r.returncode == 0 and len(hechos) == 2:
                log(f"   OK {vis}@{loc}")
                continue
            cola = (r.stderr or r.stdout or "").strip().splitlines()[-1:]
            log(f"   FALLO {vis}@{loc}: " + " | ".join(cola))
        except subprocess.TimeoutExpired:
            log(f"   FALLO {vis}@{loc}: timeout de 600s")
        except Exception as e:
            log(f"   FALLO {vis}@{loc}: {type(e).__name__}: {e}")
        fallos.append(f"{vis}@{loc}")

    log(f"   {len(jornada) - len(fallos)}/{len(jornada)} resumenes generados")
    return not fallos


def fichas(SEASON, W):
    """La ficha tactica de CADA partido de la jornada (cara a cara de facetas).

    Misma mecanica que resumenes(): un partido caido no tumba a los demas.
    """
    from pbp_loader import cargar_pbp
    try:
        df, _ = cargar_pbp(SEASON, columns=["week", "game_id", "home_team",
                                            "away_team"],
                           solo_reg=False, avisar=False)
    except Exception as e:
        log(f"-> fichas: no se pudo leer el PBP ({type(e).__name__}) — omitido")
        return False

    jornada = df[df["week"] == W].drop_duplicates("game_id").sort_values("game_id")
    if jornada.empty:
        log(f"-> fichas: sin partidos con datos en la semana {W}")
        return False

    log(f"-> fichas tacticas: {len(jornada)} partidos de la semana {W}")
    fallos = []
    for fila in jornada.itertuples(index=False):
        vis, loc = fila.away_team, fila.home_team
        try:
            r = subprocess.run(
                [sys.executable, "ficha_tactica.py",
                 "--season", str(SEASON), "--week", str(W)],
                cwd=RAIZ, input=f"{vis}\n{loc}\n", capture_output=True,
                text=True, encoding="utf-8", errors="replace", timeout=600)
            if r.returncode == 0 and any(l.startswith("Guardado")
                                         for l in (r.stdout or "").splitlines()):
                log(f"   OK {vis}@{loc}")
                continue
            cola = (r.stderr or r.stdout or "").strip().splitlines()[-1:]
            log(f"   FALLO {vis}@{loc}: " + " | ".join(cola))
        except subprocess.TimeoutExpired:
            log(f"   FALLO {vis}@{loc}: timeout de 600s")
        except Exception as e:
            log(f"   FALLO {vis}@{loc}: {type(e).__name__}: {e}")
        fallos.append(f"{vis}@{loc}")

    log(f"   {len(jornada) - len(fallos)}/{len(jornada)} fichas generadas")
    return not fallos


# Hora de cada tarea programada: (dia de la semana, hora, minuto). El batch
# "domingo" se lanza el SABADO por la noche.
HORARIO = {"lunes": (0, 10, 0), "martes": (1, 8, 0), "viernes": (4, 9, 0),
           "domingo": (5, 23, 0)}


INTENTOS_MAX = 2   # el original y UN relanzamiento: ni bucle ni gasto doble


def _lineas_desde(hora, marca):
    """Cuantas lineas del log con esa marca hay desde `hora`."""
    if not os.path.exists(LOG):
        return 0
    n = 0
    for linea in io.open(LOG, encoding="utf-8", errors="replace"):
        if marca in linea:
            try:
                ts = datetime.strptime(linea[1:20], "%Y-%m-%d %H:%M:%S")
            except ValueError:
                continue
            if ts >= hora:
                n += 1
    return n


def batch_pendiente(ahora=None):
    """El batch programado mas reciente, si no llego a TERMINAR; si no, None.

    Las tareas son de tipo Interactive (sin admin no se pueden cambiar): si a
    su hora no hay sesion iniciada, Windows las salta y StartWhenAvailable no
    las recupera. Paso el 15-sep-2026, tras un reinicio de Windows Update.
    Solo se recupera el ULTIMO: el martes regenera lo del lunes, y relanzar uno
    viejo pisaria borradores_posts.md de uno posterior.

    Desde el 21-sep-2026 lo que se busca es la linea de FIN, no la de inicio:
    ese dia el batch arranco, murio dentro del paso de borradores y se quedo
    sin escribir ni FALLO ni FIN, asi que contaba como hecho y nadie se entero.
    Un batch que empezo y no termino tambien es un batch pendiente. Para que
    eso no se convierta en un bucle, como mucho se relanza una vez
    (INTENTOS_MAX): si el segundo intento tampoco cierra, el log lo dice y lo
    miras tu.
    """
    from datetime import timedelta
    ahora = ahora or datetime.now()
    ultimos = {}
    for dia, (wd, h, m) in HORARIO.items():
        t = ahora.replace(hour=h, minute=m, second=0, microsecond=0)
        t -= timedelta(days=(ahora.weekday() - wd) % 7)
        if t > ahora:
            t -= timedelta(days=7)
        ultimos[dia] = t
    dia = max(ultimos, key=ultimos.get)
    hora = ultimos[dia]

    if _lineas_desde(hora, f"===== FIN BATCH {dia.upper()}"):
        return None                                   # cerrado: nada que hacer
    if _lineas_desde(hora, f"===== BATCH {dia.upper()} ") >= INTENTOS_MAX:
        log(f"RECUPERACION: el batch {dia} ya se intento {INTENTOS_MAX} veces "
            f"sin cerrar — no se relanza, revisalo a mano")
        return None
    return dia




DIAS_ES = ["LUNES", "MARTES", "MIÉRCOLES", "JUEVES", "VIERNES", "SÁBADO", "DOMINGO"]


def dato(SEASON):
    """Dato de la semana en cuanto el charting de FTN de la jornada esta
    completo (06-oct-2026: Luis prefiere esperar a tener las formaciones).
    Lo lanza la tarea "NFL2025 dato semana" varias veces al dia y la
    recuperacion al iniciar sesion: si ya esta hecho o FTN no ha acabado, sale
    sin hacer nada. Busca la jornada completa mas reciente sin dato.

    El borrador va a la carpeta de la cola del dia en que se escribe: martes o
    miercoles, la de la jornada; de jueves en adelante, la de la siguiente
    (la semana de la cola va de jueves a miercoles), con una copia del PNG."""
    import re
    import shutil
    from datetime import date
    from pbp_loader import cargar_pbp, cargar_calendario, ultima_semana
    W = ultima_semana()
    if not W:
        return True
    pbp, _ = cargar_pbp(SEASON, columns=["week", "game_id"], solo_reg=False, avisar=False)
    cal, _ = cargar_calendario(SEASON)
    cal = cal[cal.game_type == "REG"]
    # SOLO la jornada completa mas reciente (W, o W-1 si W es la del TNF en
    # curso). Nunca una anterior: el 06-oct-2026, en la prueba, esto regenero
    # el dato ya publicado de la semana 3 porque su TXT era del formato viejo
    completas = [w for w in (W, W - 1) if w >= 1
                 and pbp[pbp.week == w].game_id.nunique() >= (cal.week == w).sum()]
    for w in completas[:1]:
        txt = os.path.join(RAIZ, "salidas", str(SEASON), f"w{w:02d}", "textos", "dato_semana.txt")
        if os.path.exists(txt) and "CANDIDATOS" in io.open(txt, encoding="utf-8", errors="replace").read():
            log(f"-> dato semana {w}: ya estaba hecho")
            return True
        excl = []
        previo = txt.replace(f"w{w:02d}", f"w{w - 1:02d}")
        if os.path.exists(previo):
            hits = re.findall(r"(?:-> |defensa: )([A-Z]{2,3}) en",
                              io.open(previo, encoding="utf-8", errors="replace").read())
            if hits:
                excl = ["--excluir", hits[-1]]
        r = subprocess.run([sys.executable, "DatoSemana.py", "--season", str(SEASON), "--week", str(w)]
                           + excl, cwd=RAIZ, capture_output=True, text=True, encoding="utf-8",
                           errors="replace", timeout=3600,
                           env=dict(os.environ, PYTHONIOENCODING="utf-8"))
        salida_txt = (r.stdout or "") + (r.stderr or "")
        if "FTN aún no está completo" in salida_txt:
            linea = [l for l in salida_txt.splitlines() if l.startswith("Charting de FTN")]
            log(f"-> dato semana {w}: espera a FTN ({linea[0] if linea else '?'})")
            return True
        if r.returncode != 0:
            log(f"-> dato semana {w}: FALLO " + " | ".join((r.stderr or r.stdout).strip().splitlines()[-3:]))
            return False
        os.makedirs(os.path.dirname(txt), exist_ok=True)
        io.open(txt, "w", encoding="utf-8").write(r.stdout)
        log(f"-> dato semana {w}: OK ({txt})")
        hoy = date.today().weekday()                    # lunes = 0
        w_cola = w if hoy in (1, 2) else w + 1
        dir_txt = os.path.join(RAIZ, "salidas", str(SEASON), f"w{w_cola:02d}", "textos")
        os.makedirs(dir_txt, exist_ok=True)
        if w_cola != w:
            png = re.search(r"Guardado: (.+\.png)", r.stdout)
            if png:
                origen = os.path.join(RAIZ, png.group(1).strip())
                destino = os.path.join(RAIZ, "salidas", str(SEASON), f"w{w_cola:02d}", "liga")
                os.makedirs(destino, exist_ok=True)
                shutil.copy2(origen, destino)
        # El prompt sabe que dia es y de que jornada habla
        plantilla = io.open(os.path.join(RAIZ, "borradores_prompt_dato.md"), encoding="utf-8").read()
        io.open(os.path.join(dir_txt, "borradores_prompt_dato.md"), "w", encoding="utf-8").write(
            plantilla.replace("{DIA}", DIAS_ES[hoy]).replace("{WD2}", f"{w:02d}").replace("{WD}", str(w))
                     .replace("{AÑO}", str(SEASON))
                     .replace("{DIR_DATO}", os.path.dirname(txt).replace(os.sep, "/")))
        borradores(dir_txt, w, os.path.join(dir_txt, "borradores_prompt_dato.md"))
        paso(f"cola de posts w{w_cola:02d}", ["cola_posts.py", "--season", str(SEASON),
                                              "--week", str(w_cola)])
        return True
    return True


def pasos_del_dia(dia, SEASON, W, txt_dir, ok):
    """Los pasos de ese dia, apilando su resultado en `ok` (que es del
    llamante a proposito: si esto revienta a mitad, main sigue sabiendo
    cuantos pasos habian salido bien y puede cerrar el log)."""
    if dia == "lunes":
        # LUNES: la jornada del domingo ya esta publicada. Visuales de todos los
        # partidos, rastreo de lo destacado y borradores de posts de partido.
        ok.append(paso("estado de datos", ["estado_datos.py"],
                       captura=os.path.join(txt_dir, "estado_datos.txt")))
        ok.append(resumenes(SEASON, W))
        ok.append(fichas(SEASON, W))
        ok.append(paso("bajo centro", ["under_center.py", "--season", str(SEASON),
                                       "--week", str(W)]))
        ok.append(paso("destacados de la jornada",
                       ["destacados.py", "--season", str(SEASON), "--week", str(W)],
                       captura=os.path.join(txt_dir, "destacados.txt")))
        # Con el guion el redactor cuenta la historia sin inventarla (tono
        # del 30-nov-2026). Tambien el martes (MNF) y el viernes (TNF)
        ok.append(paso("guion de los partidos",
                       ["guion_partidos.py", "--season", str(SEASON), "--week", str(W)],
                       captura=os.path.join(txt_dir, "guion_partidos.txt")))
        # Los posts se escriben con la Review de SumerSports leida (llega
        # hacia las 14:00): si aun no esta, los escribe boletin() al leerla
        if os.path.exists(os.path.join(txt_dir, "ideas_boletin_review.md")):
            ok.append(borradores(txt_dir, W, "borradores_prompt_lunes.md"))
        else:
            log("-> borradores: esperan a la Review de SumerSports (14:15)")
        # La cola se rehace SIEMPRE: sin borradores sale igual, como espejo de
        # la carpeta (27-sep-2026)
        ok.append(paso("cola de posts (copiar y pegar)",
                       ["cola_posts.py", "--season", str(SEASON),
                        "--week", str(W)]))

    elif dia == "viernes":
        # VIERNES (27-sep-2026): el TNF de anoche. A esta hora la jornada W
        # solo tiene ese partido en el PBP, asi que resumenes() y fichas()
        # sacan solo el 01_ y destacados rastrea solo el TNF. El lunes se
        # regenera todo con la jornada entera. FTN no esta todavia.
        # Si nflverse aun no ha subido el TNF, W es la jornada ANTERIOR entera
        # y esto la rehace y escribe el viernes en su carpeta: se para.
        # THANKSGIVING (26-nov-2026): el control era "si la semana W tiene mas
        # de 2 partidos, el TNF no ha llegado", y en Thanksgiving la semana
        # trae 4 (miercoles + tres del jueves) y el batch se paraba sin hacer
        # nada. Ahora manda el calendario: el ultimo dia con partidos antes de
        # hoy tiene que ser de la semana W y TODOS sus partidos tienen que
        # estar ya en el PBP. Esos son "los de anoche": uno un jueves normal,
        # tres en Thanksgiving. El redactor escribe un post por cada uno.
        from datetime import date
        from pbp_loader import cargar_pbp, cargar_calendario, orden_partido
        pbp_w, _ = cargar_pbp(SEASON, columns=["week", "game_id"],
                              solo_reg=False, avisar=False)
        en_pbp = set(pbp_w.loc[pbp_w["week"] == W, "game_id"])
        sch, _ = cargar_calendario(SEASON)
        sch = sch[(sch["game_type"] == "REG")
                  & (sch["gameday"] < date.today().isoformat())]
        if sch.empty:
            log("-> viernes: el calendario no tiene partidos jugados — no se genera nada")
            ok.append(False)
            return
        ultimo = sch["gameday"].max()
        anoche = sch[sch["gameday"] == ultimo]
        faltan = sorted(set(anoche["game_id"]) - en_pbp)
        if int(anoche["week"].iloc[0]) != W or faltan:
            log(f"-> viernes: los partidos del {ultimo} (semana "
                f"{int(anoche['week'].iloc[0])}) no estan todos en el PBP de la "
                f"semana {W} (faltan: {', '.join(faltan) or '-'}) — no se genera nada")
            ok.append(False)
            return
        lineas = []
        for fila in anoche.itertuples(index=False):
            o = orden_partido(SEASON, W, fila.away_team, fila.home_team)
            nn = f"{o[0]:02d}" if o else "??"
            marcador = ""
            if fila.home_score == fila.home_score and fila.away_score == fila.away_score:
                marcador = (f" ({fila.away_team} {fila.away_score:.0f} - "
                            f"{fila.home_team} {fila.home_score:.0f})")
            lineas.append(f"- `{nn}_` {fila.away_team} @ {fila.home_team}{marcador}")
        partidos_anoche = "\n".join(sorted(lineas))
        log(f"-> viernes: {len(anoche)} partido(s) del {ultimo}:\n" + partidos_anoche)
        ok.append(paso("estado de datos", ["estado_datos.py"],
                       captura=os.path.join(txt_dir, "estado_datos.txt")))
        ok.append(resumenes(SEASON, W))
        ok.append(fichas(SEASON, W))
        ok.append(paso("destacados del TNF",
                       ["destacados.py", "--season", str(SEASON), "--week", str(W)],
                       captura=os.path.join(txt_dir, "destacados_tnf.txt")))
        ok.append(paso("guion de los partidos",
                       ["guion_partidos.py", "--season", str(SEASON), "--week", str(W)],
                       captura=os.path.join(txt_dir, "guion_partidos.txt")))
        ok.append(borradores(txt_dir, W, "borradores_prompt_viernes.md",
                             extra={"PARTIDOS": partidos_anoche}))
        # Cruces de la jornada (03-oct-2026): los choques y ventajas de cada
        # partido con el charting de FTN, para elegir el duelo del sabado. El
        # PNG del duelo se saca a mano con --partido VIS LOC
        ok.append(paso("cruces de la jornada",
                       ["cruces.py", "--season", str(SEASON), "--week", str(W)]))
        ok.append(paso("cola de posts (copiar y pegar)",
                       ["cola_posts.py", "--season", str(SEASON),
                        "--week", str(W)]))

    elif dia == "martes":
        # Semaforo de fuentes primero: si algo esta caido, que quede en el log
        ok.append(paso("estado de datos", ["estado_datos.py"],
                       captura=os.path.join(txt_dir, "estado_datos.txt")))
        # MARTES: los resumenes de TODA la jornada. El dato de la semana ya no
        # va aqui: sale cuando el charting de FTN de la jornada esta completo
        # (dato(), tarea "NFL2025 dato semana"; decision de Luis, 06-oct-2026)
        # Se regeneran resumenes Y fichas: el lunes faltaba el Monday Night, que
        # a estas horas ya esta publicado. Los demas partidos salen identicos.
        ok.append(resumenes(SEASON, W))
        ok.append(fichas(SEASON, W))
        ok.append(paso("guion de los partidos",
                       ["guion_partidos.py", "--season", str(SEASON), "--week", str(W)],
                       captura=os.path.join(txt_dir, "guion_partidos.txt")))
        # MIERCOLES: power rankings + MVPs de la jornada (TXT para el post)
        ok.append(paso("power rankings", ["power_rankings.py", "--week", str(W)],
                       captura=os.path.join(txt_dir, "power_rankings.txt")))
        ok.append(paso("MVPs de la jornada", ["MVPsSemana.py", "--week", str(W)],
                       stdin_text="s\n",
                       captura=os.path.join(txt_dir, "mvps_semana.txt")))
        # Contenders (formula del campeon): desde la semana 5. Antes, los 12
        # umbrales prorrateados a 17 partidos son ruido (decidido 24-sep-2026)
        if W >= CONTENDERS_DESDE:
            ok.append(paso("contenders (formula del campeon)",
                           ["contenders_tracker.py", "--season", str(SEASON),
                            "--week", str(W)],
                           captura=os.path.join(txt_dir, "contenders.txt")))
            # Se publica el MARTES, con el MNF (Luis, 03-nov-2026): el PNG se
            # queda en la cola de esta semana, ya no se copia a W+1
        else:
            log(f"-> contenders: se salta hasta la semana {CONTENDERS_DESDE} "
                f"(jugadas {W})")
        # JUEVES: bot — balance de la jugada y picks de la proxima, a TXT
        ok.append(paso("bot: balance semana jugada",
                       ["Manning_bot.py", "--no-retrain", "--week", str(W)],
                       captura=os.path.join(txt_dir, "bot_balance.txt"),
                       sin_muestra=3))
        ok.append(paso("bot: picks proxima jornada",
                       ["Manning_bot.py", "--no-retrain"],
                       captura=os.path.join(txt_dir, "bot_picks.txt"),
                       sin_muestra=3))
        # PNG de los picks para el post del jueves (01-oct-2026). Lee el TXT
        # de arriba; el dia de cada partido sale si ya estan las previas, y
        # si no, se puede relanzar el jueves tras Previas.py
        if os.path.exists(os.path.join(txt_dir, "bot_picks.txt")):
            ok.append(paso("bot: PNG de los picks",
                           ["manning_picks.py", "--season", str(SEASON),
                            "--week", str(W + 1)]))
        # NIVEL 2: Claude Code headless redacta los borradores a partir de lo
        # generado. Solo puede leer, buscar en web y escribir; la publicacion
        # sigue siendo de Luis (verificacion triple del CLAUDE.md)
        hay_borradores = borradores(txt_dir, W)
        ok.append(hay_borradores)
        # NIVEL 2.5: pagina de copiar y pegar. Se rehace SIEMPRE, con o sin
        # borradores (27-sep-2026)
        ok.append(paso("cola de posts (copiar y pegar)",
                       ["cola_posts.py", "--season", str(SEASON),
                        "--week", str(W)]))
        # La semana de la cola va de jueves a miercoles (01-oct-2026): el
        # post del bot que se acaba de redactar es el JUEVES de la jornada
        # W+1, asi que su carpeta y su cola nacen hoy
        ok.append(paso("cola de la jornada siguiente (jueves)",
                       ["cola_posts.py", "--season", str(SEASON),
                        "--week", str(W + 1)]))

    else:  # domingo (se lanza el sabado por la noche)
        # Previas de TODA la proxima jornada para el hilo del domingo.
        # La semana NO es W+1: con el TNF del jueves ya jugado, W es la jornada
        # EN CURSO y salian las previas de la siguiente (paso el 19-sep-2026,
        # previas de la 3 la noche antes de la 2). Se pregunta al calendario
        # cual es la primera jornada con partidos por jugar.
        from pbp_loader import proxima_semana
        WP = proxima_semana() or (W + 1)
        log(f"previas: jornada por jugar = {WP} (ultima jugada: {W})")
        ok.append(paso("previas de la jornada",
                       ["Previas.py", "--week", str(WP)],
                       stdin_text="j\n\n\n", timeout=2400))
        # El texto del hilo (27-sep-2026): claude -p lee los numeros que deja
        # Previas.py en previas_numeros_*.txt y busca las bajas en web
        txt_wp = os.path.join(RAIZ, "salidas", str(SEASON), f"w{WP:02d}", "textos")
        os.makedirs(txt_wp, exist_ok=True)
        # Quien jugo de QB cada semana, del PBP (22-nov-2026: "Minnesota llega
        # sin Kyler Murray" salio con Cousins ya titular la semana anterior)
        ok.append(paso("QB por equipo",
                       ["qbs_titulares.py", "--season", str(SEASON), "--week", str(WP)]))
        ok.append(borradores(txt_wp, WP, "borradores_prompt_domingo.md"))
        # Cada jornada tiene su cola en su carpeta (Luis, 27-sep-2026): nace
        # aqui con las previas y el hilo, y la completan los batch del lunes
        # y el martes
        ok.append(paso("cola de posts de la jornada",
                       ["cola_posts.py", "--season", str(SEASON),
                        "--week", str(WP)]))


def main():
    ap = argparse.ArgumentParser(description="Batch semanal de generacion de PNGs")
    ap.add_argument("--dia", choices=["lunes", "martes", "viernes", "domingo", "boletin", "dato"])
    ap.add_argument("--tipo", choices=["review", "preview"],
                    help="con --dia boletin: fuerza cual leer (si el correo llega antes de su hora)")
    ap.add_argument("--recuperar", action="store_true",
                    help="al iniciar sesion: lanza el ultimo batch si se salto")
    ap.add_argument("--verificar", metavar="BORRADOR",
                    help="solo verifica ese borradores_*.md (y rehace la cola a mano)")
    ap.add_argument("--pendientes", action="store_true",
                    help="verifica los borradores recientes con secciones sin revisar")
    ap.add_argument("--seco", action="store_true",
                    help="con --pendientes: solo lista, no verifica")
    args = ap.parse_args()
    if args.verificar:
        sys.exit(0 if verificar(os.path.abspath(args.verificar)) else 1)
    if args.pendientes:
        from pbp_loader import temporada_actual
        sys.exit(0 if _con_candado("pendientes", verificar_pendientes,
                                   temporada_actual(), args.seco) else 1)
    if args.dia == "boletin":
        from pbp_loader import temporada_actual
        sys.exit(0 if _con_candado("boletin", boletin, temporada_actual(), args.tipo) else 1)
    if args.dia == "dato":
        # La tarea del dato corre 3 veces al dia: de paso, el barrido de
        # borradores sin revisar (si un redactor murio a medias, aqui se cura)
        from pbp_loader import temporada_actual
        ok_dato = _con_candado("dato", dato, temporada_actual())
        _con_candado("pendientes", verificar_pendientes, temporada_actual())
        sys.exit(0 if ok_dato else 1)
    if args.recuperar:
        # El boletin va aparte del batch: no cuenta para batch_pendiente y se
        # salta solo si su fichero ya existe
        from pbp_loader import temporada_actual
        _con_candado("boletin", boletin, temporada_actual())
        _con_candado("dato", dato, temporada_actual())
        _con_candado("pendientes", verificar_pendientes, temporada_actual())
        args.dia = batch_pendiente()
        if not args.dia:
            return
    elif not args.dia:
        ap.error("hace falta --dia o --recuperar")

    # Un solo batch de cada dia a la vez (20-oct-2026): la recuperacion al
    # encender el PC y la tarea atrasada de Windows arrancaban los dos. Se
    # coge ANTES de escribir "===== BATCH", para que la copia que sale no
    # cuente como intento en batch_pendiente
    cand = coger_candado(f"batch_{args.dia}", "recuperacion" if args.recuperar else "tarea/mano")
    if not cand:
        return
    try:
        if args.recuperar:
            log(f"RECUPERACION: el batch {args.dia} no llego a arrancar a su hora")
        _batch(args)
    finally:
        soltar_candado(cand)


def _con_candado(nombre, fn, *a):
    cand = coger_candado(nombre)
    if not cand:
        return True        # otro proceso ya lo hace: no es un fallo
    try:
        return fn(*a)
    finally:
        soltar_candado(cand)


def _batch(args):

    # Semana jugada segun schedules (la fuente de verdad del proyecto)
    from pbp_loader import ultima_semana, temporada_actual
    W = ultima_semana()
    SEASON = temporada_actual()
    if not W:
        log(f"Sin jornadas jugadas en {SEASON} todavia — nada que generar.")
        return
    # Los TXT y los borradores viven en el cajon `textos/` de la semana
    # (21-sep-2026); los PNG estan en previas/, partidos/ y liga/
    txt_dir = os.path.join(RAIZ, "salidas", str(SEASON), f"w{W:02d}", "textos")
    os.makedirs(txt_dir, exist_ok=True)

    log(f"===== BATCH {args.dia.upper()} — NFL {SEASON}, semana jugada {W} =====")
    ok = []
    # El FIN se escribe SIEMPRE, tambien si un paso lanza: el 21-sep-2026 el
    # batch se fue dentro del paso de borradores sin dejar ni FALLO ni FIN, y
    # la recuperacion lo dio por hecho. Un kill duro sigue sin dejar rastro,
    # pero de eso ya se encarga batch_pendiente: sin FIN, pendiente.
    try:
        pasos_del_dia(args.dia, SEASON, W, txt_dir, ok)
        # Lo que un redactor dejara a medias en este batch (o en otro)
        # se verifica al cerrar; no cuenta como paso: no tumba el batch
        _con_candado("pendientes", verificar_pendientes, SEASON)
    finally:
        buenos = sum(1 for x in ok if x)
        log(f"===== FIN BATCH {args.dia.upper()}: {buenos}/{len(ok)} pasos OK =====")
    if buenos < len(ok):
        sys.exit(1)


if __name__ == "__main__":
    main()
