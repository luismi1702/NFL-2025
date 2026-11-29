"""
revisar_epa.py — ¿algún script calcula EPA sin quitar las conversiones de dos
puntos? (29-nov-2026)

Por qué: el 18-nov se dio por arreglado "todo el repo" buscando el texto
["pass", "run"]. Se escaparon Previas.py (lo escribe sin espacio),
resumen_partido.py (en varias líneas) y los scripts que filtran de otra forma
(play_type == "pass", pass_attempt == 1...), y las previas salieron mal once
días más. Esto lee el CÓDIGO (ast), no el texto: da igual cómo esté escrito.

Reglas, para cada script de la raíz que carga el PBP y usa el EPA:
  1. Tiene que comparar `two_point_attempt` en algún sitio (un comentario o el
     nombre en una lista de columnas no cuenta).
  2. Si no filtra el PBP entero después de cargarlo, cada sentencia que elija
     pases y carreras lleva el filtro dentro.
No comprueba que pase = dropbacks: en las previas eso lo mira cruce_externo.py,
que recalcula sus puestos. Código de salida 1 si hay fallos.

    python revisar_epa.py
"""
import ast
import glob
import os
import sys

RAIZ = os.path.dirname(os.path.abspath(__file__))
# (fichero, comienzo de la sentencia): por qué no necesita el filtro
EXENTAS = {
    ("MVPsSemana.py", "grandes = "): "recibe `d`, ya filtrado en main()",
    ("cuarto_down.py", "df4['went']"): "4º down: una conversión de dos no tiene down",
}
FILTROS = {"sin_2pt", "jugadas_epa"}
BLOQUES = (ast.FunctionDef, ast.ClassDef, ast.If, ast.For, ast.While, ast.With, ast.Try)


def _nombra(n, texto):
    return any((isinstance(x, ast.Constant) and x.value == texto)
               or (isinstance(x, ast.Attribute) and x.attr == texto) for x in ast.walk(n))


def _filtra(n):
    """¿Hay una comparación con two_point_attempt o una llamada a un filtro?"""
    for x in ast.walk(n):
        if isinstance(x, ast.Compare) and _nombra(x, "two_point_attempt"):
            return True
        if isinstance(x, ast.Call) and isinstance(x.func, ast.Name) and x.func.id in FILTROS:
            return True
    return False


def _pase_y_carrera(n):
    return any(isinstance(x, (ast.List, ast.Tuple, ast.Set)) and len(x.elts) == 2
               and {e.value for e in x.elts if isinstance(e, ast.Constant)} == {"pass", "run"}
               for x in ast.walk(n))


def _es_cargar_pbp(n):
    return any(isinstance(x, ast.Call) and isinstance(x.func, ast.Name)
               and x.func.id == "cargar_pbp" for x in ast.walk(n))


def revisar_codigo(nombre, codigo):
    arbol = ast.parse(codigo)
    if not (_es_cargar_pbp(arbol) and _nombra(arbol, "epa")):
        return []
    if not _filtra(arbol):
        return [f"{nombre}: usa el EPA y no quita las conversiones de dos puntos"]
    sentencias = [s for s in ast.walk(arbol)
                  if isinstance(s, ast.stmt) and not isinstance(s, BLOQUES)]
    cargados = set()
    for s in sentencias:
        if isinstance(s, ast.Assign) and _es_cargar_pbp(s.value):
            for t in s.targets:
                cargados |= {x.id for x in ast.walk(t) if isinstance(x, ast.Name)}
    for s in sentencias:
        if not (isinstance(s, ast.Assign) and isinstance(s.targets[0], ast.Name)):
            continue
        destino = s.targets[0].id
        if (destino in cargados and _filtra(s.value)
                and any(isinstance(x, ast.Name) and x.id == destino for x in ast.walk(s.value))):
            return []   # filtra el PBP entero
    fallos = []
    for s in sentencias:
        if _pase_y_carrera(s) and not _filtra(s):
            txt = ast.unparse(s)
            if any(f == nombre and txt.startswith(ini) for f, ini in EXENTAS):
                continue
            fallos.append(f"{nombre}:{s.lineno}: pases y carreras con conversiones de dos puntos")
    return fallos


def revisar():
    fallos = []
    for ruta in sorted(glob.glob(os.path.join(RAIZ, "*.py"))):
        nombre = os.path.basename(ruta)
        if nombre in ("pbp_loader.py", "revisar_epa.py"):
            continue
        with open(ruta, encoding="utf-8-sig") as f:
            fallos += revisar_codigo(nombre, f.read())
    return fallos


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    malos = revisar()
    print("\n".join("❌ " + x for x in malos) if malos
          else "OK: ningún script calcula EPA con conversiones de dos puntos")
    sys.exit(1 if malos else 0)
