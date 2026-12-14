# NFL 2025 — @CuartayDato

**IDIOMA: TODO en castellano, SIEMPRE** (respuestas, preguntas, resúmenes, pies de captura, mensajes de commit). Nunca en inglés, aunque el contexto o las herramientas vengan en inglés (Luis, 25-nov-2026).

Análisis estadístico NFL para redes sociales. Scripts Python independientes, generan PNGs.
Repo: https://github.com/luismi1702/NFL-2025

## Stack
pandas · numpy · xgboost · scikit-learn · matplotlib únicamente (no Plotly, no Seaborn)
Datos nflverse: PBP, stats, games — cache en pbp_cache/ (parquet)
Logos en logos/{SIGLA}.png (ej: logos/SF.png)
Datos de participación (FTN) disponibles 2016-2025: rutas, presión, coberturas, personal

## Carga de datos — usar SIEMPRE pbp_loader.py
from pbp_loader import cargar_pbp, cargar_stats, cargar_participation, cargar_ftn
SEASON = season_cli()             # respeta --season; None = auto-detecta
df, SEASON = cargar_pbp(SEASON)   # cache local; solo REG; avisa si hay poca muestra
- cargar_ftn: FTN charting (is_play_action, blitzers...) — solo 2022+
- AVISO FTN: el charting llega PARTIDO A PARTIDO, no por semanas completas, y
  tarda dias. El 22-sep-2026 la semana 2 tenia 1 partido de 16 y `estado_datos`
  lo daba por OK (solo comprueba que la semana existe, no cuenta partidos como
  hace con PFR). Antes de usar FTN para una pieza, contar partidos:
  `ftn.groupby("week").nflverse_game_id.nunique()`
  OJO (13-oct-2026): contar partidos TAMPOCO basta. La semana 5 traía los 15
  partidos, pero 14 eran filas de relleno con todo a cero (`n_blitzers`,
  `is_play_action`, `n_defense_box`, `n_pass_rushers`); solo estaba charteado
  el del jueves, y `estado_datos` y `DatoSemana` lo daban por completo. Contar
  los partidos CON datos: `ftn[ftn.n_pass_rushers > 0].groupby("week").nflverse_game_id.nunique()`
- solo_reg=False solo en scripts de partido/semana concreta (resumen, previas, semanales)
- No usar pd.read_csv contra URLs de nflverse en scripts nuevos
- `player_stats/player_stats.csv.gz` se congeló en 2024 y sigue descargando sin
  error: usar `stats_player_week_{season}` (no trae `dakota`; sí `passing_cpoe`)
- Los datos auxiliares (participacion, FTN, stats) tardan dias o semanas en
  publicarse al arrancar la temporada. Envolver su carga en
  `try/except DatosNoDisponibles` explicando que necesita el visual
- AVISO: `pbp_participation` (cobertura, personal, rutas) NO existe en temporada.
  Desde 2024 la cede FTN gratis SOLO al terminar la temporada (2025 se publico
  el 10-feb-2026; confirmado por nflverse en nflverse-data#88 y #51). No viene
  con otro nombre ni dentro de otro fichero (revisado 17-sep-2026). Sustitutos
  en temporada: FTN (qb_location, n_offense_backfield, n_defense_box, motion,
  play action, n_blitzers, n_pass_rushers) y PFR semanal (blitz, presiones).
  En nflverse no hay personal (nº de TE) ni coberturas hasta febrero, PERO SÍ
  están gratis en webs públicas, actualizadas cada semana (comprobado el
  03-oct-2026, datos de 2026): Sharp Football Analysis (% man/zone y middle
  open/closed por defensa: sharpfootballanalysis.com/stats-nfl/nfl-coverage-schemes;
  uso de 11/12/13/21/22 por ataque con EPA: .../nfl-offensive-personnel) y
  SumerSports (tendencias de personal por equipo: sumersports.com/teams/offensive/personnel-tendency).
  Son tablas web: se copian a datos_web/ citando la fuente y la hora (a mano,
  o con `copiar_personal_web.py` para el personal, que lee la página una vez).
  OJO: SumerSports sirve a veces una versión vieja de la tabla (05-oct: la de
  las 01:04 o la de las 01:55, con otro EPA); el copiador se queda la más nueva.
  Un post sale SIEMPRE del mismo CSV que su PNG.
  PERSONAL A DEMANDA (decisión de Luis, 05-oct-2026): no va en el batch. Los
  scripts de personal refrescan solos datos_web/ al lanzarse, y cuando Luis
  pregunte algo de personal ("¿qué tal X con dos TE?", "¿quién frena mejor el
  13?"), se responde lanzando `python copiar_personal_web.py` y consultando
  los CSV de datos_web/ (sumersports_personal_ataque/_defensa, sharp_personal_ataque),
  citando fuente, semana y nº de jugadas. "¿Alguien destrozó a otro con un
  personal esta jornada?" -> `python personal_jornada.py` (Sharp, desde el
  martes, a hora variable: 29-sep a las 16:32 y 06-oct a las 06:19 de Madrid; ordena por % de éxito, no por EPA)
  REVISADO A FONDO el 05-oct-2026 (lo del 03-oct tenía dos errores):
  · SumerSports SÍ se actualiza (cada noche: el 05-oct ya traía la semana 4,
    cuadra con nuestro PBP). Gratis, ataque Y defensa: personal
    (/teams/offensive/personnel-tendency y /teams/defensive/...) y formación
    2x2, 3x1, etc. (/teams/{offensive,defensive}/formation-tendency), con uso,
    EPA total y su puesto, EPA por pase y por carrera. Sin % de éxito
  · Sharp (/stats-nfl/nfl-offensive-personnel, botón "Efficiency" o ratón
    sobre la celda): EPA, yardas y % de ÉXITO por personal y equipo con su
    puesto, filtrable por down, zona y tipo de jugada (mín. 20 jugadas). Solo
    ataque. Se publica el martes, a hora variable (29-sep 16:32, 06-oct 06:19 de Madrid). Trae temporadas desde 2021
  · Las tablas de Sharp (coberturas, tendencias, OL, DL) son de 2026 aunque la
    descripción diga "2025" (cuadran con nuestro FTN de 2026: blitz de MIN
    68% en Sharp, 73% nuestro, 51% en 2025). Actualizadas el 29-sep
  · NFL NEXT GEN TRENDS (gratis, desde el 12-nov-2026: nfl.com/stats/ngs/trends): `python copiar_ngs_trends.py` lee el HTML de la portada y de los 32 equipos (sin navegador) y deja en datos_web/ `ngs_trends_equipos_` (28 tendencias por equipo con uso, puesto, EPA, % de éxito y big plays. Ataque: 11/12/13/21, motion, play action, pase pedido, tempo, quick passing, rutas dentro/fuera, 10+ yardas, bloqueo man/gap/inside/outside zone. Defensa: base/nickel/dime, man/zone/press, single-high/split-safety, Cover 0, blitz, presión con/sin blitz), `_partidos_` (EPA de pase y carrera, % de éxito y big plays por partido), `_temporada_` (playoffs con si gana/si pierde, equipos parecidos), `_entrenadores_` (quién llama las jugadas), `_liga_` (medias desde 2018) e `_insights_` (datos de partido redactados por NGS; se ACUMULAN porque la web solo enseña los últimos: son ideas, como el boletín, nunca se copian). OJO: su EPA es el modelo de NGS, NO el de nflverse (BUF w09: +0,107 frente a +0,140): no mezclarlo con nuestro PBP en la misma frase o gráfico; el % de uso sí se puede citar junto a lo nuestro, nombrando la fuente. Las jugadas cuadran (±6 por equipo). Desde el 13-nov-2026 también copia la evolución semana a semana (con la temporada anterior), el cuadro de playoffs por conferencia y el resumen de cambios de la liga; se carga con `cargar_ngs_trends(tipo)` y lo usan los `ngs_*.py`, el bloque NGS de los TXT de `Previas.py` y `cruces.py` (solo % de uso y puesto) e `informe_equipo.py`. `partidos` dice cuántos lleva cada uno; `semana` es su última semana con datos (solo quien descansó en la última jornada se queda una por detrás). Temporadas anteriores por equipo y gráficos de dispersión van por una API con token: NO se copian. Sus gráficos (uso frente a eficacia) están a un clic: no se rehacen tal cual; se usan para ángulos de previas, informes y duelos. A DEMANDA, no en el batch (las condiciones de nfl.com piden permiso para sacar datos de forma sistemática). Su API (`api.nfl.com/.../ngs-trends`) NO se usa: el token es de sesión, no hay acceso para terceros (Luis, 13-nov-2026). HISTORIA 2018-2025 con lo nuestro: `python tendencias_historicas.py` -> `pbp_cache/tendencias_equipo_hist.parquet`, las mismas tendencias por equipo y temporada con participación + FTN y EPA de nflverse; `comparable_ngs` dice si esa métrica y año cuadra con la media de la web (±3 puntos). Cuadran personal, base/nickel/dime, pase pedido, 10+ yardas, Cover 0 y single-high en todos los años; desde 2023 (la participación pasa de NGS a FTN) NO cuadran man/zone (2023-24), quick passing, motion ni presión: esos se cuentan como "según FTN", nunca junto a la cifra de la web
  · TIPO de cobertura (Cover 1-6) de 2026: SOLO de pago (el personal defensivo con EPA y el Cover 0 ya están gratis en Next Gen Trends). Desde el 09-nov-2026 salen de SumerBrain (prueba de SumerLive, preguntando por chat) a `datos_web/sumerpass_*`; PFF NO los tiene (revisado entero). Detalle en docs/pff-wishlist.md
  Más gratis en 2026: ESPN (win rates de cada liniero y rusher, % de dobles
  equipos: artículo "2026 win rates" en espn.com), Sharp (presión cedida por OL:
  .../nfl-offensive-line-stats), YPRR estimado (sticktothemodel.com,
  sumersports.com/players/wide-receiver). Mapa completo: docs/pff-wishlist.md
- REGLA (03-oct-2026): antes de decir que un dato "no existe" o "no está hasta
  X", buscar FUERA de nflverse (Sharp, SumerSports, FTN, PFR, NGS, TruMedia...).
  El 17-sep se dio por inexistente lo de coberturas mirando solo nflverse y casi
  se paga una suscripción por algo que estaba gratis. Y revisar HASTA EL FONDO
  (05-oct-2026, tras dar por no disponible el EPA por personal que Sharp tiene
  en su modo "Efficiency"): abrir la página de verdad, cada modo, pestaña,
  tooltip y filtro, ataque y defensa, y hasta qué semana llega. Lo no revisado
  se dice "no comprobado", nunca "no existe"
- Fuentes verificadas que SI se actualizan en temporada (cada 6h o a diario):
  cargar_pfr (cobertura CB/S, presiones, placajes fallados; en curso
  cargar_pfr reconstruye el acumulado desde el semanal: ±1-3% del oficial,
  sin pocket time. OJO 14-oct-2026: nflverse ya publica el acumulado en
  temporada pero se queda PARADO (iba por la sem. 3 con el semanal en la 5;
  185 jugadores no cuadraban). cargar_pfr lo detecta y reconstruye, avisando
  con "!! PFR ... se reconstruye". Y al revés (04-dic-2026): el SEMANAL puede
  traer la última semana a medias (sem. 12: 17,9% de presión frente a 21-24%;
  el acumulado iba por delante). Para rankings de 32, usar el que sume más
  `times_pressured` (receta en `ol_presion_32.py`)),
  cargar_ngs (separacion, YAC sobre esperado, RYOE), cargar_snaps,
  cargar_lesiones, cargar_qbr (Total QBR de ESPN), cargar_stats_equipo,
  cargar_contratos (OverTheCap, para offseason)

## Salidas — nunca guardar con un nombre fijo
from pbp_loader import salida, season_cli, week_cli
plt.savefig(salida(f"mi_grafico_{SEASON}.png", SEASON), ...)
- salida() archiva en salidas/{año}/w{semana}/ y estampa _wNN en el nombre
- Dentro de la semana hay CUATRO cajones, y salida() elige por el nombre:
  `previas/` (previas + PDF), `partidos/` (resúmenes, claves y fichas),
  `liga/` (power rankings, dato de la semana, bajo centro, piezas temáticas)
  y `textos/` (borradores, destacados, estado de datos, logs). `cola_posts.html`
  se queda en la raíz de la semana: es la puerta de entrada
- Los PNG de partido se llaman `NN_1_resumen`, `NN_2_ficha` y `NN_3_resumen_claves` (12-oct-2026): ese es el orden en que Luis los quiere en la carpeta y en la cola
- Publicar en X: skill `/publicar` (`.claude/skills/publicar/`), que lee la cola con `publicar_cola.py`. En los hilos, cada respuesta desmarca "Otros en esta conversación" ANTES de escribir el texto (desde el 01-nov-2026 X hereda las menciones del tuit anterior; receta en las notas de campo de la skill)
- La semana de la cola va de JUEVES a MIÉRCOLES (oct-2026): el jueves (previa
  del TNF + picks del bot) vive en la carpeta de la jornada que se juega
- La semana por defecto es hasta donde llegan los DATOS (ultima_semana()), no
  una pedida por teclado; los scripts de semana concreta la pasan explicita
- Estampar `sello(SEASON)` en el pie del PNG ("NFL 2026 · datos hasta sem. 7")
- Todos los scripts aceptan --season / --week / --raiz via cli()

## Logos — recorte por tinta obligatorio
Normalizar por el area de tinta REAL, no por el lienzo: hay logos con mucho
margen transparente (NYJ es un wordmark 3768x1186 dentro de 4096x4096) que sin
recortar salen aplastados. Implementacion de referencia: load_logo en
ranking_wrs.py. Nunca reducir el zoom a mano para compensar.

## Estilo visual — obligatorio en todos los scripts
Guía completa: `docs/estilo-visual.md` (02-oct-2026). Se aplica importando
`estilo.py` (`from estilo import *`): fuentes Barlow/Barlow Condensed de
`fonts/`, lienzo 4:5 (`lienzo()`), `titular()`, `contexto()`, `tarjeta()`,
`color_equipo()`/`colores_pareja()`, `color_rango()`, `num()` (coma decimal),
`pista32()`, `pie()` y `guardar()` (sin `bbox_inches="tight"`: descoloca los logos).
Piezas de uno o dos equipos (11-oct-2026): abren con `cabecera()`, la banda con el color del equipo y su logo en grande; en rankings de 32 y piezas de liga, no.
BG="#0f1115" · CARD="#151924" · FG="#EDEDED" · GRID="#2a2f3a" · ACCENT="#2d6cdf"
RYG=["#d84a4a","#ffd166","#06d6a0"] — SOLO para los extremos de un ranking (1º-5º verde, 28º-32º rojo). El color del equipo, solo para identificarlo; los números resaltados del texto, en FG negrita
Títulos en los PNG (02-oct-2026, sustituye a la regla "sin título" de sep-2026): SÍ, pero solo un TITULAR CON LA CONCLUSIÓN, al estilo de SumerSports ("Both defenses give up big plays. Both offenses score on them."). Nunca un título descriptivo ("Intel de Matchup · SF vs SEA · NFL 2025", "Baltimore: carrera por formación"), que es lo que Luis no quería. Si no hay una conclusión que contar, sin título. En los scripts semanales el titular es AUTOMÁTICO (decisión de Luis): plantillas que solo afirman hechos que el script calcula
Migración: los 7 semanales ya están; el resto se migra unos cuantos CADA SEMANA (lista de seguimiento al final de `docs/estilo-visual.md`)

Marca de agua — SIEMPRE esquina inferior derecha (en los scripts migrados la pone `pie()`):
ax.text(0.99, 0.01, "@CuartayDato", transform=ax.transAxes, ha="right", va="bottom", color="#888888", fontsize=9, alpha=0.8, fontstyle="italic")

## Reglas
- OL es ATAQUE — nunca en grupos de defensa o trincheras
- CB y S van separados — no agrupar como "DB" (POS_MAP: "CB":"CB", "S":"S")
- EPA de "pase y carrera": SIEMPRE sin conversiones de dos puntos (`two_point_attempt != 1`): nflverse las da como pass/run con EPA de ±1 (18-nov-2026, movían puestos del Power Ranking). Pase frente a carrera: pase = dropbacks (con scrambles), carrera = carreras diseñadas. 3er down: `third_down_converted`/`third_down_failed` (cuadran con ESPN). CONTROL (29-nov-2026): "todo el repo" se dio por arreglado buscando un texto y quedaron 22 scripts fuera, `Previas.py` y `resumen_partido.py` entre ellos. Un arreglo general no está hecho hasta que pasa `python revisar_epa.py` (lee el código, no el texto; solo mira las conversiones de dos puntos) y `cruce_externo.py`, que lo lanza y compara los puestos de las previas con un recálculo aparte. Si una imagen pinta una cifra mala, se arregla y se regenera ANTES de avisar a Luis, sin preguntarle, aunque el texto aguante
- DEFINICIONES ÚNICAS (29-nov-2026): red zone (`red_zone`, `series`), 3er y 4º down (`tercer_down`), pérdidas (`perdidas`), completos/intentos (`intentos_pase`), carreras y yardas (`yardas`), `es_dropback` y `sin_2pt` viven en `pbp_loader.py` y NO se reescriben en los scripts: cada uno las calculaba a su manera y se arreglaba uno mientras los demás seguían mal. `python auditoria_datos.py --season S` las compara con ESPN partido a partido, sin márgenes (2026 hasta la sem. 12: 4.032 de 4.032; 2025: 6.527 de 6.528, y la otra es un error de ESPN, en `REVISADAS` con su fuente); `cruce_externo.py` la lanza con cada borrador. Una diferencia solo entra en `REVISADAS` con una fuente oficial que nos dé la razón. Red zone = de la yarda 19 hacia dentro (`< 20`), también en el EPA. NO cubre lo que no está en el boxscore de equipo de ESPN (EPA, éxito, explosivas, datos de jugadores) ni FTN, PFR, NGS y las tablas web
- set_yticklabels no acepta lista de colores — iterar sobre ax.get_yticklabels()
- Jugadores: agrupar SIEMPRE por `id`, nunca por `name` (09-dic-2026: dos "J.Daniels", WAS y TB, se mezclaron en un ranking de QBs)
- Scripts independientes — no crear módulos compartidos salvo que se pida (excepciones: pbp_loader.py para datos y estilo.py para diseño, aprobada el 02-oct-2026)
- Experimentos temporales van en lab/ (crearla si hace falta); solo lo definitivo vive en la raíz
- CRUCE EXTERNO (13-nov-2026, Luis: "¿qué cojones has estado revisando?"): la red zone del resumen y de las previas salió MAL desde agosto (contaba el extra point, desde la 15, como visita: SF 25/28 y era 20/23) y nadie lo vio porque cada cifra se verificaba contra el MISMO script que la calculaba. Nuestro script NUNCA es prueba suficiente de una cifra básica. `python cruce_externo.py --season S --week W` compara lo que pintan `resumen_partido.py` (su `resumen_numeros_*.json`) y `Previas.py` (`previas_numeros_*.txt`) con el boxscore de ESPN (caché en pbp_cache/espn_box/) y deja `textos/cruce_externo_*.txt`; el verificador lo lanza solo y una cifra con ❌ no se publica. Lo de boxscore que el cruce no cubre se cruza con ESPN/NFL.com/PFR por web. Red zone = alguna jugada de scrimmage (castigos incluidos) de la 19 hacia dentro, sin nada posterior al TD: cuadra con ESPN en 272/272 equipo-partido (sem. 1-9 de 2026)
- VERIFICACIÓN OBLIGATORIA antes de proponer un post: (1) cada número, contra el script que genera el visual Y, si es de boxscore, contra una fuente externa (ver CRUCE EXTERNO), no contra el doc ni contra el PNG a ojo; (2) cada atribución ataque/defensa, contra la clasificación real de la métrica (sacks permitidos = ATAQUE); (3) cada nombre, récord, traspaso o resultado, con búsqueda web; (4) que la métrica MIDA lo que la frase dice: mismo conjunto de jugadas y mismo sujeto. Un post no se propone hasta que las cuatro pasen
- El punto (4) nació de dos cifras falsas el mismo día (sep-2026), las dos con el número bien calculado: "Green Bay ganó 8 de las 11 facetas" (eran 6, contadas a ojo sobre el PNG) y "Lamar jugó el 33% de sus snaps bajo centro" (ese 33% excluía las carreras de los RB, snaps en los que él también estaba; era 55%, y encima el hilo llevaba al lado un gráfico que decía 55%). Si el post lleva visual, comprobar que el número del texto y el de la imagen son el mismo
- La línea "QB" del PNG de `resumen_partido.py` NO siempre es el titular (sep-2026: HOU salía con K.Kroeger jugando Stroud; WAS, con Mariota siendo Daniels el titular). Quién jugó de quarterback se mira en el PBP (`passer_player_name`), nunca en esa línea. Antes de nombrar a un QB o contar una baja en un post: `python qbs_titulares.py --season S --week W` (quién jugó cada semana; `CAMBIO` = el año es de otro QB). Una baja solo entra si es NUEVA esa semana (22-nov-2026: "Minnesota llega sin Kyler Murray" con Cousins titular ya la anterior)
- Antes de proponer una pieza nueva: la pregunta no es "¿falta esto en el
  catálogo?" sino "¿lo tiene alguien más?". Si el lector lo encuentra a un clic
  en cualquier web generalista, no aporta (así se descartó la clasificación, el
  parte de lesiones y el QBR). Ver docs/backlog.md
- REGLA (13-oct-2026, tras publicarse "Seattle perdió cinco balones" y ser cuatro): TODO borrador, lleve o no el banner ⛔, sale en la cola SIN botón de copiar (`bloqueado: "sin verificar"`). Se desbloquea pasando cada cifra de sus textos por el PBP y apuntando `VERIFICADO: fecha — qué se comprobó` en la cabecera del fichero (lo desbloquea entero) o debajo del `## ...` de una sección (solo esa); luego `python cola_posts.py`. Desde el 14-oct-2026 lo hace el batch solo: tras cada borrador, `semana_auto.verificar()` lanza un segundo `claude -p` revisor (`verificar_prompt.md`, con Python y web) que verifica, corrige o deja `❌ SIN VERIFICAR: motivo` sección a sección (log en `borradores_*_verificacion.log`). A mano: `python semana_auto.py --verificar <borrador>`. Desde el 11-nov-2026 (el 10-nov el redactor murió por límite de uso, el borrador se escribió a mano y nadie lo verificó) hay además un barrido, `--pendientes` (`--seco` solo lista): verifica los borradores de los últimos 8 días con secciones sin `VERIFICADO` ni `❌`; corre en la tarea del dato (9:30, 19:00, 21:30), en la recuperación y al cerrar cada batch. Esa línea no se escribe sin haber hecho la comprobación. Y cuando se corrige un cálculo, se busca la cifra vieja en todos los borradores de la semana y se rehacen en el momento
- SIEMPRE buscar web antes de escribir cualquier post — nunca asumir datos del modelo actualizados
- REGLA (30-sep-2026): ninguna previa ni post de la jornada se propone ni se publica sin haber leído el boletín de SumerSports ("Stats & Scheme"): la Preview del jueves (desde el 29-oct-2026 se llama "Sunday Setup" y su asunto NO dice "Preview": buscar por remitente) (`textos/ideas_boletin_preview.md`) para la previa del TNF (08-oct-2026: no se prepara hasta que llega ese correo), viernes-domingo y la previa del MNF (15-oct-2026: TODA previa se escribe con la Preview leída; no tiene por qué salir nada de ella, pero si trae un ángulo importante no se puede escapar, y se cuenta con nuestros números; EXCEPCIÓN, 25-nov-2026: un partido de MIÉRCOLES sale sin ella, en `textos/borradores_previa_*.md`, sección JUEVES), la Review del lunes (`ideas_boletin_review.md`) para lunes-jueves. La cola los marca BLOQUEADO sin botón de copiar hasta que existe el fichero. Si falta, leerlo antes (`python semana_auto.py --dia boletin`; si Claude Code lo mata por falta de memoria, `schtasks /Run /TN "NFL2025 boletin SumerSports"`, que va fuera, 10-dic-2026)

## Posts X (@CuartayDato) — 280 chars máximo
TONO (Luis, 30-nov-2026, definitivo, tras probarlo en el hilo de la w12: "cambia todo para que tenga este tono definitivamente"): primero la historia y menos cifras. Un dato principal como mucho, fácil de entender; EPA, facetas, porcentajes y conteos se quedan en la imagen salvo que sean la noticia. Las piezas de DATOS (dato de la semana, Power Ranking, Contenders, bot, duelos y respuestas a podcasts) conservan sus números, explicados en cristiano; las previas, los posts de partido y los MVPs, no. La verificación NO se relaja: una afirmación sin cifra ("la peor", "nunca fue por detrás") se comprueba igual y se apunta el número que la sostiene ("una de las mejores/peores" = entre los 5 primeros/últimos). Las jugadas salen de `guion_partidos.txt` (`guion_partidos.py`, en los batch de lunes, martes y viernes). Ejemplos en docs/post-ejemplos.md. Manda sobre los ejemplos anteriores
Estructura (TEMPORADA, lo que se publica hoy): [gancho: historia, nombres propios] → [un dato principal, si hace falta] → [cierre corto con opinión] → [#NFL | #Equipo | @cuentas]
Estructura (DRAFT, solo en la ventana de abril): [historia del equipo] → [dato como revelación] → [pregunta ilusionante 🤔] → [#NFLDraft #Equipo]
- No empezar con números en bruto
- Todo HILO abre con una pequeña presentación (qué se cuenta y el gancho, 2-3 frases), SIEMPRE con dos opciones para que Luis elija; el hilo de previas, sin imagen y con 🧵. Ver docs/post-ejemplos.md
- No centrar en el QB salvo que el visual sea de QBs
- Cierre ilusionante: en draft es pregunta (el draft vende ilusión); en temporada, frase corta con opinión
- No usar "jugadores de franquicia"
- Sin rastro de IA (09-dic-2026): los 5 prompts de borradores llevan la sección "Sin rastro de IA" (prueba del copia-pega, fuera "no es X, es Y", listas de tres y "clave/crucial", conectar frases sueltas, una idea discutible por post). Basado en "Good writing" de Addy Osmani
- Tono humano, no robótico: el cierre ilusionante NO tiene por qué ser una pregunta. Prohibidas las preguntas retóricas de relleno ("¿Cuánto dura la era?", "¿Quién cierra la grieta?") — si el cierre no aporta, mejor terminar en el dato o en una frase corta con opinión
- Cada tuit de un hilo se entiende SOLO (14-nov-2026, cierre del hilo de ataques borrado): nada de "arriba/abajo" ni "ese ranking" si el gráfico va en otro tuit; se nombra la métrica en la frase, sin repetir una imagen del hilo. Antes de pedir el visto bueno, releer cada tuit suelto, sobre todo los que no llevan imagen
- Terminología: "3er down"/"4º down", nunca "bajada". "Field goal(s)" o "punt(s)", según cuál sea, NUNCA "patada(s)" (Luis, 15-nov-2026). Equipos y ciudades en inglés (New England, no Nueva Inglaterra)
- Menciones: SOLO de docs/cuentas-fans.md, nunca inventadas ni deducidas. Manda el tema del post, no el script del PNG. Máximo 2-3
- Se etiqueta SIEMPRE a la afición del equipo del que va el post, gane o pierda. Excepciones: los equipos marcados *(pendiente)* en la tabla, que no tienen cuenta conocida, y el POWER RANKING, que va sin hashtags ni menciones, ni `#NFL` (Luis, 14-oct-2026; solo esa pieza), y el MANNING BOT, que va sin menciones ni `#Equipo`, solo `#NFL` (Luis, 15-oct-2026)
- Terminología de jugadas: "proteger al QB" / "mejorar la protección de pase" / "pass pro", NUNCA "proteger al pasador". "Forzar turnovers", NUNCA "robar balones". "Big play(s)", NUNCA "jugada grande" (12-oct-2026). "Screen(s)", NUNCA "pantalla(s)" (23-nov-2026). "Special Teams", NUNCA "especiales" ni "equipos especiales" (30-nov-2026)
- Reacción a podcasts (sep-2026): su ángulo, nuestros números recalculados con el PBP. UNA sola pieza por programa, y solo si de verdad mola. Mejor completar lo que dicen que corregirles. Los podcasts no están en `docs/cuentas-fans.md`: los etiqueta Luis a mano. Ver `docs/decisiones.md` (21-sep-2026)
- Respuesta a podcasts (05-oct-2026): se responde al TUIT DEL EPISODIO, escrito como respuesta directa: sin "En 100 Yardas…", sin hashtags ni menciones. Y siempre con las opciones [A]/[B] ya redactadas, no solo las ideas
- REGLA (01-oct-2026): antes de transcribir un episodio, comprobar en `docs/podcasts_revisados.md` que no se ha escuchado ya (programa + fecha + título o ID de YouTube; 100 Yardas saca varios por semana). Al terminar de revisarlo, añadir su fila aunque no salga pieza
- PODCASTS AUTOMÁTICOS (19-oct-2026, Luis: "no puede ser que tenga que estar pendiente de todo"): la tarea "NFL2025 podcasts" lanza `podcasts_auto.py` una vez al día, a las 23:05 (04-nov-2026; antes cada hora); cada episodio nuevo se transcribe, `claude -p` (`podcasts_prompt.md`) deja la respuesta [A]/[B] en `textos/borradores_podcast_*.md`, pasa el verificador y entra en la cola como tarjeta manual. Consultar o forzar: skill `/podcasts`. Si Claude Code mata la corrida por falta de memoria (13-nov-2026), lanzarla con `schtasks /Run /TN "NFL2025 podcasts"`, que va fuera de Claude Code; un episodio que quedó "en curso" se pasa a "error" en `salidas/podcasts/estado.json` para que se reintente

## Docs (leer cuando se necesiten)
- Catálogo de scripts: docs/scripts-catalog.md
- Calendario de posts y automatizacion (batch, borradores, cola de copiar y pegar): docs/calendario-posts.md
- Cambios equipos NFL 2026: docs/nfl2026-changes.md
- Ejemplos de posts: docs/post-ejemplos.md
- Pendientes para cuando se suscriba a PFF+: docs/pff-wishlist.md
- Hilos de la fórmula del campeón (dos ángulos, ambos verificados): docs/hilo_formula_campeon.md (retrospectivo) y docs/hilo_deberes_2026.md (prescriptivo, 31 tuits, pendiente de publicar)
