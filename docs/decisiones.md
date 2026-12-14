# Decisiones técnicas — NFL 2025

---

## [2026-11-30] — Tono de los posts: primero la historia, menos cifras

**Decisión:** los textos cuentan una historia con un dato principal como mucho.
EPA, facetas, porcentajes y conteos se quedan en las imágenes salvo que sean la
noticia. Dato de la semana, Power Ranking, Contenders, bot, duelos y respuestas
a podcasts conservan sus números, explicados en cristiano. "Special Teams"
sustituye a "especiales" y "equipos especiales".

**Motivo:** Luis preguntó por qué no crecía la cuenta (41 seguidores, mediana de
52 visualizaciones en 433 posts). Probó el tono en el hilo de la w12 ("me gusta
más así") y pidió: "cambia todo para que tenga este tono definitivamente". Es
una decisión de estilo: aún no hay datos que prueben que dé más alcance.

**Qué NO cambia:** la verificación. Una afirmación sin cifra se comprueba igual
y se apunta el número que la sostiene. "Una de las mejores/peores" = entre los
5 primeros/últimos.

**Guion:** el redactor automático solo tenía cifras e imágenes. `guion_partidos.py`
le da la historia de cada partido desde el PBP (`textos/guion_partidos.txt`, en
los batch de lunes, martes y viernes). Las anotaciones cuadraron con ESPN en
43 de 43 partidos (w05, w11 y w12 de 2026, `lab/verificacion/guion_vs_espn.py`).
Las pérdidas y los field goals fallados no entran en ese contraste: el
verificador los cruza con ESPN cuando un post los cita.

**Alcance:** los seis `borradores_prompt*.md`, `podcasts_prompt.md`,
`verificar_prompt.md`, `semana_auto.py`, `CLAUDE.md` y `docs/post-ejemplos.md`.

---

## [2026-10-27] — Un solo post por partido, también en primetime, y del ganador

**Decisión:** TNF, SNF, MNF y cualquier partido marcado como grande llevan
**un post**, como el resto, contado desde el equipo que **ganó** (sus dos
alternativas también). Se acaba el post del perdedor.

**Motivo:** Luis: "la regla de hablar de los dos equipos en partidos marcados
mejor la quitamos, solo hablamos del ganador". Ya se hacía así en los partidos
normales del lunes desde el 19-oct.

**Deroga:** la decisión del 18-sep-2026 (dos posts en primetime, más abajo).

**Alcance:** `borradores_prompt.md` (MNF: sección `## MARTES — Monday Night`),
`borradores_prompt_lunes.md` (SNF), `borradores_prompt_viernes.md` (TNF),
`docs/calendario-posts.md` y el texto del calendario de `cola_posts.py`. Las
previas siguen llevando a los dos equipos y sus cuentas.

---

## [2026-09-20] — Cada pieza vive en la carpeta de la jornada de la que habla

**Decisión:** Los borradores de lunes a jueves van en `w{N}` (hablan de la jornada
jugada) y los de viernes, sábado y domingo en `w{N+1}`, junto a los PNG que usan
(análisis del TNF, pieza de duelo y hilo de previas). `cola_posts.py` lee las dos
carpetas y sigue montando una sola página, en la de `w{N}`.

**Motivo:** Al abrir tres días nuevos de publicación, los textos quedaron en `w01`
apuntando a imágenes de `w02`. No rompía nada (la cola solo escribe el nombre del
PNG), pero era confuso y el martes habría mezclado la jornada 2 con las previas de
la 3.

**Alternativas descartadas:** Renombrar las carpetas al ciclo de publicación
(`publicacion_w01`) → obliga a tocar `salida()` y todos los scripts, y separa cada
texto de su imagen, que es justo lo que se quería evitar.

---

## [2026-09-18] — Dos posts en los partidos de primetime (DEROGADA el 27-oct-2026)

**Decisión:** En TNF, SNF, MNF y en cualquier partido que Luis marque como
grande se publican **dos posts, uno por equipo**, cada uno desde su lado y con
las cuentas de ese equipo. El resto de partidos siguen con uno solo.

**Motivo:** Son los partidos que más audiencia tienen y los que más aficionados
de los dos equipos están mirando la etiqueta. Con un solo post, la mitad del
partido se queda sin contar.

**Deroga:** la parte de la decisión del 15-sep-2026 que descartaba «el mix de
dos posts en TNF/SNF/MNF». Sigue en pie lo demás de aquel día: NO se hace un
post por equipo en los partidos normales (serían 32 a la semana).

**Alcance:** `docs/calendario-posts.md`, `borradores_prompt.md` (el MNF pasa a
dos secciones, local y visitante), `borradores_prompt_lunes.md` (el SNF, que es
el `NN` más alto de la carpeta del lunes) y el análisis del TNF de los viernes,
que es manual.

---

## [2026-08-16] — El criterio para proponer contenido: «¿lo tiene alguien más?»

**Decisión:** Antes de construir una pieza nueva se comprueba que el dato no
esté ya a un clic en cualquier web generalista. La pregunta no es «¿falta esto
en el catálogo?» sino «¿lo tiene alguien más?».

**Motivo:** Se construyó `clasificacion.py` (cuadro de playoffs con los
desempates oficiales de la NFL implementados y verificados) y Luis lo mandó
borrar el mismo día: *"eso no me parece relevante, quien quiera verlo entra a
cualquier página y lo ve"*. Tenía razón — la clasificación es el dato más
disponible que existe. El error al proponerla fue valorarla por tamaño del
hueco y facilidad de construcción, no por si aportaba algo exclusivo.

**Alcance:** El filtro se llevó por delante también el parte de lesiones y el
QBR de ESPN. Corolario útil: a veces no descarta la idea sino que la reencuadra
— los datos de snaps en bruto son consulta, pero filtrados a posiciones de
balón y contados como «quién se ganó un puesto» son análisis.

**Alternativas descartadas:** Mantener `clasificacion.py` «porque ya está
hecho» → el coste hundido no cambia si aporta o no. Está en el historial
(`git show 6e461c9`) por si algún día se recupera.

---

## [2026-08-16] — Reparto porcentual vs tasa: el reparto engaña

**Decisión:** El origen de la presión y la carrera por hueco se miden en **tasa
por 100 dropbacks**, no como porcentaje del total del equipo.

**Motivo:** Luis lo detectó: *"si la media de la liga es 54% por el exterior y
el de SF 100%, ¿eso quiere decir que presionan mejor por el exterior? No,
quiere decir que está peor repartido, porque igual ese 100% son 2 presiones"*.
Comprobado sobre 2025 y las dos lecturas salen **opuestas**: por reparto SF es
«60% exterior contra 49% de la liga» (+11, parece bueno); por tasa es «10,1
contra 11,4» (−1,3, presiona MENOS por fuera). Por tasa, SF está por debajo de
la liga en los cuatro orígenes, coherente con ser 31º de 32 en volumen; el
reparto le pintaba dos en verde.

**Ventaja añadida:** las cuatro tasas SUMAN el KPI del bloque, así que «de esa
presión, el 60% viene por fuera» pasa a ser literalmente cierto.

**Alternativas descartadas:** Mantener el reparto añadiendo el volumen al lado
→ obliga al lector a hacer la corrección mental que el gráfico debería hacer.

---

## [2026-08-16] — Qué puede entrar en DONDE DOMINA / DONDE SUFRE

**Decisión:** Solo entran métricas donde **un ranking signifique mejor o peor**.
Quedan excluidas las de identidad (PROE, pass rate, uso de personal), que van a
la sección IDENTIDAD.

**Motivo:** Ser 1º en PROE no es bueno ni malo, es una forma de jugar. Si se
cuelan, la tarjeta acaba diciendo «domina en: pasar mucho», que no significa
nada. Todo lo que hay en el pool va contra EPA o contra una tasa de conversión,
que sí tienen dirección.

**Alcance:** El pool pasó de 4 secciones visibles a 19 candidatos, la mayoría
**ocultos** — no se dibujan en ninguna sección y solo aparecen si el equipo es
extremo. Antes el resumen era un resumen de lo que ya estaba a la vista y por
tanto no aportaba información nueva; peor, al mover la presión al bloque de la
derecha y meter los huecos como franja, la tarjeta mostraba dos cosas que su
propio resumen no veía.

---

## [2026-08-16] — Edge vs interior: depth chart y un corte de peso

**Decisión:** La clasificación de un rusher como interior o exterior sale de
`depth_chart_position` del roster, afinada con el peso: un DE de **280 libras o
más** cuenta como interior.

**Motivo:** Ni PFR ni nflverse sirven — Micah Parsons es `DL` para PFR y `LB`
para nflverse, y con esas etiquetas Green Bay salía como una defensa que
presiona por dentro cuando genera el 77% por fuera. El depth chart sí acierta
(le da OLB), pero no distingue el DE de un 4-3 (edge) del de un 3-4 (juega por
dentro): Zach Allen salía como exterior. El corte de 280 lb no es arbitrario —
sobre los 60 DE con ≥8 presiones en 2025, por debajo son edges sin discusión
(Will Anderson 243, Leonard Floyd 240) y por encima interiores puros (Leonard
Williams 302, Derrick Brown 318). Reclasifica 14 de 60.

**Alcance:** La misma regla en `dline_presion_origen` y `oline_presion_origen`,
que clasifican a los mismos defensores y tienen que coincidir o el «exterior»
de uno no es el del otro.

---

## [2026-08-15] — `pbp_participation` no se actualiza en temporada: hay que vigilarlo

**Decisión:** Se añade `estado_datos.py`, un semáforo que reporta qué fuentes
hay publicadas para una temporada, hasta qué semana llegan y cuánto retraso
llevan respecto a la liga. Se lanza cada martes antes de producir.

**Motivo:** Al auditar la cadencia real de nflverse (leyendo los `cron` de
`nflverse-pfr`, `ngs-data`, `nflverse-rosters` y `nflverse-ftn`, y contando
ejecuciones) apareció que **`update_participation.yaml` no tiene `schedule`: es
`workflow_dispatch`**. En todo el historial disponible hay 8 ejecuciones y una
sola durante la temporada 2025 — el 10-feb-2026, ya acabada, que rellenó las 22
semanas de golpe. De `pbp_participation` salen cobertura, personal, presión y
rutas, que alimentan 13 scripts. `ftn_charting` sí corre cada 6 h pero **no
contiene esas columnas** (comprobado: 29 columnas, ninguna de cobertura ni
personal), así que no sirve de sustituto.

El fallo que esto puede producir es del tipo peligroso: el gráfico sale
perfecto y los datos son de la temporada pasada. Por eso la respuesta no es
solo un `try/except` —que ya existe y cubre el caso de "no existe"— sino una
comprobación explícita de **hasta qué semana llega cada fuente**.

**Alternativas descartadas:**
- Migrar los 13 scripts a `ftn_charting` → no tiene las columnas necesarias
- Confiar en el `try/except` de DatosNoDisponibles → solo cubre el caso ruidoso
  (no publicado), no el silencioso (publicado pero congelado)

**Pendiente:** confirmar en la semana 2 de sep-2026 si `pbp_participation_2026`
aparece. Si no, cobertura y personal quedan sin fuente gratuita y PFF pasa de
lujo a plan B.

---

## [2026-08-15] — `pfr_advstats` cubre media wishlist de PFF, gratis

**Decisión:** Se añaden 7 cargadores a `pbp_loader` para fuentes que el
proyecto no usaba: `cargar_pfr`, `cargar_ngs`, `cargar_snaps`,
`cargar_lesiones`, `cargar_qbr`, `cargar_stats_equipo` y `cargar_contratos`.

**Motivo:** La auditoría de agosto fue centrada en el código y no revisó el
universo de datos disponible; Luis lo señaló. Al hacerlo apareció
`pfr_advstats` (190 assets, estadísticas avanzadas de Pro Football Reference,
cada 6 h en temporada) que cubre **los items 3 y 6 de `docs/pff-wishlist.md`
exactamente como estaban especificados**: placajes fallados (`m_tkl`,
`m_tkl_percent`) y cobertura por defensor (`tgt`, `cmp_percent`, `yds_tgt`,
`rat`, `dadot`). También trae presiones por jugador (`prss`, `hrry`, `qbkd`),
que la wishlist daba por imposible sin pagar.

Siguen siendo propietarios de PFF los items 1 y 8 —presión cedida por liniero
concreto y grades de bloqueo por hueco—, que son los que motivaron la lista.

**Alcance:** No cancela la suscripción; recomienda retrasarla para llegar a
ella sabiendo qué falta de verdad. Además apareció QBR semanal de ESPN
(`espn_data`, 2006-2025) y contratos de OverTheCap (51.952 filas con `apy`,
`apy_cap_pct` y enlace por `gsis_id`), ninguno usado.

**Lección de método:** «qué falta» no se responde inventariando scripts. El
catálogo estaba bien construido sobre las 4 fuentes que usaba; el hueco estaba
en las 21 que no. Una auditoría de cobertura tiene que empezar por los datos
disponibles, no por el código existente.

---

## [2026-08-15] — Las métricas defensivas de DatoSemana eran código muerto: reencuadre en vez de evaluación

**Decisión:** `DatoSemana.py` evalúa solo métricas ofensivas y de equipos
especiales. Las tres defensivas se eliminan de la lista de candidatas y pasan a
`ESPEJO_DEF`, que se usa para **reencuadrar** el titular cuando el outlier es
negativo: un ataque hundido se cuenta como la gran actuación de la defensa rival.

**Motivo:** No era una preferencia editorial sino una imposibilidad matemática.
En una semana cada equipo juega un partido y toda jugada tiene `posteam` y
`defteam`, así que los 32 valores de `off_epa` y los de `def_epa_allowed` son el
mismo conjunto repermutado: idéntica mediana, idéntica MAD, idéntico max|z|
(verificado en la semana 9: 1.771 y 1.771). Con el ataque evaluado primero y
desempate `>` estricto, la defensa no podía ganar jamás — 0 de 18 semanas de
2025. Con el reencuadre, 8 de 18 dan titular defensivo.

**Alternativas descartadas:**
- Invertir el orden de la lista → simetría al revés, ahora nunca ganaría el ataque
- Desempatar al azar → el resultado dejaría de ser reproducible semana a semana

---

## [2026-08-15] — El z-score se encoge por tamaño de muestra

**Decisión:** `penalizacion_muestra(n, k=15)` multiplica el z robusto por
`sqrt(n/(n+k))`, y el mínimo de jugadas de equipos especiales sube de 6 a 10.

**Motivo:** Con `min_plays=6`, equipos especiales ganaba 6 de 18 semanas de 2025.
Una media de EPA sobre 6-10 jugadas la decide un punt bloqueado; sobre 65 jugadas
ofensivas, no. El z bruto no distingue entre las dos y premiaba sistemáticamente
al estimador más ruidoso. Tras el cambio ST gana 5/18, pero todas con n=11-15 y
EPA de -0.7 a -0.95: días de teams genuinamente históricos, que sí son noticia.

**Alternativas descartadas:**
- Penalizar con `sqrt(n/n_referencia)` → demasiado agresivo, ST no ganaría nunca
  (el mismo error de simetría que teníamos con la defensa, en el otro sentido)
- Excluir equipos especiales → hay semanas en que es la mejor historia

---

## [2026-08-15] — Un cache servido sin verificar tiene que gritar

**Decisión:** Cuando `_info_schedules()` falla, `pbp_loader` imprime un aviso en
bloque y `sello()` estampa "frescura sin verificar" en el pie del PNG. Se añade
`DatosNoDisponibles` + un `sys.excepthook` para que un dataset que aún no existe
no salga como traceback de `urllib`.

**Motivo:** El fallo más peligroso del proyecto era silencioso: si la consulta a
`nfldata/games.csv` fallaba, `necesita` se quedaba en `False` y se servía el
cache viejo sin decir nada. El gráfico salía perfecto —logos, colores, marca de
agua— con datos de hace semanas. Todos los demás fallos son ruidosos; este era el
único capaz de llevar a publicar un dato falso, que es justo lo que la regla de
verificación en tres frentes intenta evitar.

**Alcance:** El aviso por consola es la red de seguridad; el sello en la imagen es
la que aguanta, porque sobrevive a que el aviso pase desapercibido.

---

## [2026-08-15] — La semana va en el nombre del fichero, y es la semana de los DATOS

**Decisión:** `salida()` archiva en `salidas/{año}/w{NN}/{nombre}_w{NN}.png`. La
semana por defecto no la elige el usuario: es `ultima_semana()`, hasta donde
llegan los datos. Con `--raiz` se conserva el comportamiento antiguo.

**Motivo:** Solo 4 de ~50 salidas llevaban la semana, así que cada jornada
borraba la anterior y no quedaba archivo — justo lo que hace falta en diciembre
para contar la evolución de la temporada. Además las previas no llevaban semana,
y los duelos de división se juegan dos veces: la segunda pisaba la primera.
Usar la semana de los datos (y no una pedida por teclado) hace que el nombre del
fichero sea una afirmación verificable sobre su contenido, en la misma línea que
el sello del pie.

**Alternativas descartadas:**
- Dejar los PNG en la raíz con sufijo → resuelve el archivo pero no el desorden;
  ya había 32 PNGs versionados y cada jornada tocaría ~50 binarios en git
- Timestamp en vez de semana → ordena, pero no dice nada sobre los datos

---

## [2026-08-15] — Manning_bot deriva la temporada del calendario, no de una constante

**Decisión:** `resolver_temporadas()` toma la temporada a predecir como la máxima
de `schedules` y entrena con todas las anteriores con resultados. Los folds
walk-forward se derivan igual. `manning_bot_model.meta` guarda la última
temporada usada para detectar un modelo caducado.

**Motivo:** `SEASON_PRED = 2025` convertía el predictor en un backtest en cuanto
pasaba un verano, sin avisar: habría dado pronósticos de partidos jugados hacía un
año con aspecto de funcionar bien. Usar el máximo de schedules y no
`temporada_actual()` es deliberado: en agosto la primera devuelve 2026 (el
calendario ya está publicado) y la segunda todavía 2025.

**Coste aceptado:** hay que reentrenar una vez para incorporar 2025; el aviso de
modelo caducado lo recuerda al arrancar.

---

## [2026-07-19] — discriminacion_total.py eliminado del repo

**Decisión:** Borrar `discriminacion_total.py`. Su conclusión (la fórmula de
2 reglas: Wins≥11 + Top-7 anotados O Top-7 cedidos) ya vive documentada aquí
mismo y ya no se ejecuta como script — `contenders_tracker.py` es el que se
usa activamente para el seguimiento semanal.

**Motivo:** Petición directa del usuario ("bórrala, nos quedamos con el
otro"). El script no tenía ejecuciones programadas ni el dashboard lo exponía
(no estaba en galeria.html); su único consumidor real era un comentario en el
docstring de `generar_caches.py`, que además ya mencionaba un `contenders.py`
inexistente — estaba desfasado.

**Alternativas descartadas:**
- Mantenerlo en `lab/` "por si acaso" → rechazado, no hay lab/ en este
  proyecto (se eliminó en una limpieza anterior, ver entrada 2026-06-11) y
  reintroducirla solo para un script parking no aporta valor

**Coste aceptado:** si algún día se quiere re-validar la fórmula desde cero
contra más métricas (p.ej. al incorporar datos de PFF), habrá que
reconstruir ese análisis — no quedó guardado en ningún sitio ejecutable.
Ver `docs/pff-wishlist.md` item 2.

---

## [2026-07-19] — Presión por línea ofensiva: origen del rusher, no proxy con/sin

**Decisión:** `oline_presion_origen.py` atribuye la presión cedida al ORIGEN del
rusher (interior/exterior/blitz LB/blitz DB vía sacks+QB hits del PBP y
posiciones del roster), pero NO muestra qué liniero concreto (LT vs RT) fue
batido. Se probó un proxy "presión del equipo con/sin cada titular en campo"
y se descartó a petición del usuario.

**Motivo:** El usuario rechazó explícitamente el proxy: "no es lo que quería...
si no se puede pagar dímelo". La presión por liniero individual es charting
propietario (PFF Premium Stats y equivalentes) — no existe en datos públicos
reproducibles. Precio verificado: PFF+ $9.99/mes o $79.99/año.

**Alternativas descartadas:**
- Proxy con/sin titular en campo (splits de equipo) → implementado y luego
  retirado del diagrama por decisión del usuario, no es lo mismo que la
  atribución real por jugador
- Scraping de ESPN Pass Block Win Rate → solo publica top-10 por artículo, no
  dataset completo ni reproducible semana a semana

**Ver también:** `docs/pff-wishlist.md` — script `dline_presion_origen.py`
(espejo defensivo) pospuesto deliberadamente hasta tener datos PFF completos,
en vez de construir una v1 a medias con solo datos públicos.

---

## [2026-07-19] — Denominador de "% uso" en informe_equipo.py

**Decisión:** `snap_pct()` calcula el % sobre las jugadas CON dato en esa
faceta (p. ej. pases con cobertura charteada), no sobre el total de jugadas
del equipo (que incluye carreras sin charting de cobertura).

**Motivo:** Con el total de jugadas como denominador, "Ve zona" salía 41%
para un equipo que en realidad ve zona el ~70% de sus pases — dato diluido y
que no cuadraba con el desglose de coberturas de la misma página. El usuario
detectó la inconsistencia al leer el gráfico.

---

## [2026-07-19] — informe_equipo.py: "Identidad" solo con decisiones propias

**Decisión:** En el lado ofensivo, "Ve zona"/"Sufre presión" se sustituyen por
Shotgun%/Bajo centro%/No-huddle%/Play-action%. En el lado defensivo, "Juega
zona"/"Genera presión" NO se tocan.

**Motivo:** "Ve zona" y "Sufre presión" describen lo que el RIVAL le hace al
ataque, no una decisión propia — encajaban mal en una sección llamada
"Identidad" y además duplicaban el desglose de Hombre/Zona y Presión de la
columna izquierda de la misma página. "Juega zona"/"Genera presión" en
defensa SÍ son decisiones propias del equipo (qué cobertura eligen jugar, si
generan presión), así que ahí no había el mismo problema. Confirmado con el
usuario vía pregunta directa antes de tocar el código.

**Alternativas descartadas:**
- Mantener ve zona/presión y añadir las nuevas encima → rechazado, eran
  redundantes con otra sección de la misma página
- Enseñar ambas versiones para decidir mirando → el usuario prefirió ir
  directo a la opción recomendada

---

## [2026-05-20] — Fórmula del campeón: métricas y umbrales definitivos

**Decisión:** La fórmula se reduce a 2 reglas universales (11/11 campeones, 0 excepciones):
1. Wins ≥ 11 en temporada regular
2. Top-7 en puntos anotados OR Top-7 en puntos cedidos (ambos ≤ #20)

**Motivo:** Análisis exhaustivo de 20+ métricas sobre 11 temporadas (2015-2025). Estas 2 son las únicas con 100% de cumplimiento y buena discriminación real (~26% de la liga califica, no 50%+). Métricas como EPA def < 0, TO diff > 0 o sack rate son universales pero triviales (≥49% de la liga las cumple). Sacks DEF > 50 completamente refutada (0/11 campeones).

**Alternativas descartadas:**
- Umbral único de EPA defensivo < -0.05 → solo 7/11 campeones
- Regla de sacks > 50 (propuesta por herramienta externa "SumerBrain") → 0/11, basada en solo 4 temporadas
- Success rate DEF como requisito único → 10/11 pero 67% de la liga también califica
- Métricas PFF (missed tackles, pressure rate real) → datos propietarios, no disponibles en nflverse

---

## [2026-05-20] — Tracker semanal: fuente de datos sin descargar PBP

**Decisión:** El tracker (`formula_tracker.py`) usa exclusivamente `schedules.parquet` y `game_logs_all.parquet` — sin descargar PBP completo cada semana.

**Motivo:** El PBP completo pesa ~50MB por temporada y tarda 30-60s en descargar. Las métricas de la fórmula (wins, pts_scored_rank, pts_allowed_rank, EPA) están todas disponibles en los dos parquets ya cacheados, que nflverse actualiza semanalmente de forma ligera.

**Alternativas descartadas:** Descarga semanal de PBP completo para calcular yds/play DEF con más precisión → latencia inaceptable para uso rutinario semanal.

---

## [2026-06-11] — Tracker autosuficiente con umbrales recalibrados (sustituye la decisión del 20-05)

**Decisión:** `contenders_tracker.py` descarga sus propios datos frescos (schedules + PBP con cache incremental por semana) y calcula las 12 métricas directamente del PBP. Umbrales recalibrados al peor campeón con estas definiciones (def_epa ≤-0.015, pts cedidos pace ≤378, 3er down ≤0.415, sacks pace ≤45.5, yds/jugada ≤5.85). Re-verificado 11/11 campeones 2015-2025.

**Motivo:** Los caches congelados (game_logs, player_stats, newmetrics) no se actualizaban nunca → el tracker habría dicho "sin datos" en 2026. Además las filas QB 2025 de player_stats tenían `sacks=0.0`, lo que invalidaba el criterio de sacks. La latencia ya no es problema: el PBP se cachea y solo se re-descarga con jornadas nuevas.

**Alternativas descartadas:** Script semanal separado de actualización de caches (`actualizar_semana.py`) → el usuario prefirió apilar todo en el script original. Mantener umbrales antiguos → 6/11 campeones fallaban por centésimas con las definiciones corregidas.

---

## [2026-06-12] — pbp_loader.py: única excepción a "scripts independientes"

**Decisión:** Módulo común `pbp_loader.py` (`cargar_pbp/cargar_stats/cargar_participation`) que todos los scripts importan. Cache local del parquet oficial de nflverse, filtro REG por defecto, auto-detección de temporada.

**Motivo:** 45 scripts duplicaban el mismo bloque de carga con 3 defectos sistémicos (playoffs mezclados en stats de temporada, re-descarga de 90MB por ejecución, año hardcodeado). Arreglarlo en un solo sitio frente a mantener 45 copias.

**Alternativas descartadas:** Copiar el bloque corregido en cada script (mantenía la independencia total pero multiplicaba el mantenimiento ×45). Los scripts de partido/semana concreta usan `solo_reg=False` para no perder acceso a playoffs.

---

## [2026-07-27] — Terminología del proyecto: "down" y equipos en inglés

**Decisión:** En todo texto de cara al público (posts, etiquetas de visuales, docs) se escribe **"3er down" / "4º down"**, nunca "3ª bajada"; y los equipos y sus ciudades van **en inglés** (New England, no "Nueva Inglaterra"). Aplicado también a las etiquetas de `contenders_tracker.py`, que obligó a regenerar `contenders_s2025_w18.png`.

**Motivo:** Es la terminología que usa la audiencia hispanohablante de NFL. Luis lo corrigió dos veces (jul-2026), así que queda fijado aquí y en CLAUDE.md para no volver a discutirlo.

**Alternativas descartadas:** Traducir todo al castellano ("bajada", "Nueva Inglaterra") → suena ajeno al aficionado real. Mezclar criterios según el contexto → inconsistencia entre visual y post.

---

## [2026-08-13] — Cierre de los posts: nada de preguntas retóricas de relleno

**Decisión:** El cierre ilusionante **no tiene por qué ser una pregunta**. Quedan prohibidas las preguntas retóricas genéricas que valdrían para cualquier equipo ("¿Cuánto dura la era?", "¿Quién cierra la grieta?", "¿Quién da el salto en 2026?"). Si el cierre no aporta información ni opinión, el post termina en el dato o en una frase corta y afirmativa.

**Motivo:** Luis rechazó el cierre del post de SEA por sonar robótico. La plantilla [historia → dato → pregunta → hashtags] estaba produciendo el mismo final intercambiable en todos los posts, y el patrón se nota cuando se publican seguidos.

**Alcance:** Aplicado al post de SEA (versión B, publicable) y reescritos los cierres del post de los 32 equipos y del tuit 34 del mega-hilo, que arrastraban el mismo vicio. Fijado en CLAUDE.md.

**Alternativas descartadas:** Prohibir las preguntas del todo → una pregunta genuina, con contenido propio, sigue siendo un buen cierre (el tuit 9 del hilo original funciona). Lo que se prohíbe es la pregunta de relleno.

---

## [2026-08-13] — El doc del hilo no es fuente de verdad: verificación en tres frentes

**Decisión:** Ningún post se propone para publicar sin pasar tres verificaciones: (1) **los números**, ejecutando el script que genera el visual (`contenders_tracker.py`), nunca leyendo el doc ni el PNG a ojo; (2) **la atribución ataque/defensa** de cada métrica contra su categoría real — sacks permitidos es línea ofensiva = ATAQUE, y victorias y diferencial de puntos son globales, no defensivas; (3) **nombres, récords, traspasos y resultados**, con búsqueda web.

**Motivo:** Se publicó un tuit de SEA afirmando que las cuatro casillas arregladas eran defensivas cuando solo una lo era. El error estaba en el borrador de `docs/hilo_formula_campeon.md` desde julio y se propagó al reescribir el post porque se tomó el doc como fuente. Un dato falso publicado no se puede deshacer. La auditoría posterior de los 34 tuits pendientes destapó tres errores más (DEN, NYG, IND), lo que confirma que no era un caso aislado sino un fallo de método.

**Alcance:** Fijado en CLAUDE.md como regla dura y en memoria como feedback `verificar-posts`. `docs/hilo_formula_campeon.md` queda explícitamente degradado a **borrador**, no a referencia.

**Alternativas descartadas:** Verificar solo los posts nuevos → los errores vivían justamente en el material ya escrito y dado por bueno. Confiar en el PNG como fuente → la etiqueta correcta puede convivir con una lectura equivocada de la categoría de la métrica, que es exactamente lo que pasó.

---

## [2026-08-14] — Victorias y diferencial son consecuencia, no deberes

**Decisión:** En cualquier texto sobre la fórmula del campeón, las casillas de **Victorias** y **Diferencial de puntos** no se cuentan ni se presentan como tareas a arreglar: son el resultado de arreglar las causas (EPA defensivo, protección, pase, etc.). En el hilo "Deberes 2026" solo se listan como deberes las métricas causales, y victorias/diferencial aparecen únicamente como resultado.

**Motivo:** La formulación "cumplían 8 de 12 y arreglaron 2" no cuadraba — daba 10, no 12 — porque las otras dos casillas se pusieron verdes solas. Luis lo detectó al leer el borrador. El problema no era de redacción sino conceptual: tratar consecuencias como si fueran palancas.

**Alcance:** Aplicado al hilo de SEA publicado y a los 31 tuits de `docs/hilo_deberes_2026.md`. La excepción documentada es Philadelphia, cuyo único fallo *es* el diferencial: su tuit dice "ninguno técnico".

**Alternativas descartadas:** Contar las cuatro casillas como deberes → es lo que producía la aritmética imposible. Omitir el conteo por completo → se pierde el gancho de "cuántos deberes tiene cada equipo", que es la columna vertebral del hilo.

---

## [2026-08-14] — Dos hilos con el mismo dato y distinto ángulo

**Decisión:** Mantener **dos hilos completos y verificados** sobre la temporada 2025 en vez de sustituir uno por otro: el retrospectivo de julio (`hilo_formula_campeon.md`, qué le pasó a cada equipo, 34 tuits) y el prescriptivo de agosto (`hilo_deberes_2026.md`, qué tiene que hacer cada equipo, 31 tuits). Los cuatro equipos de 12/12 van agrupados en un solo tuit en el prescriptivo.

**Motivo:** Son productos distintos, no versiones. El prescriptivo es más escaneable en un hilo largo porque el patrón "Deberes:" se reconoce a partir del tercer tuit, y encaja mejor en agosto, con la temporada a tres semanas. El retrospectivo sigue siendo útil si en algún momento se quiere contar la temporada cerrada.

**Alternativas descartadas:** Reescribir el de julio y perderlo → estaba auditado dato a dato, tirarlo era desperdiciar la verificación. Repartir el hilo en 17 días a 2 tuits/día hasta el arranque → Luis quiere hilo único; además, publicado en serie, cada tuit pierde el hilo narrativo y el tuit 1 tendría que anunciar una serie, no un hilo.

---

## [2026-08-24] — Copiar y pegar en vez de publicador automático

**Decisión:** No se construye el nivel 3 (publicador contra la API de X). En su
lugar, `cola_posts.py` deja los posts de la semana listos en una página HTML con
botón Copiar y el PNG a la vista; publicar sigue siendo copiar, pegar y arrastrar.

**Motivo:** La API de X es pay-per-use desde feb-2026 ($0.015/post, sin tier
gratis) y no aporta nada que el trabajo manual no dé: la verificación triple
antes de publicar es de Luis igualmente, o sea que el cuello de botella nunca
fue el clic de publicar, era buscar el texto y el PNG entre ~140 ficheros.

**Alternativas descartadas:** API de X → se paga por algo que no quita trabajo
real. TXT plano con separadores → hay que seleccionar a mano. Carpeta
`publicar/` con un fichero por post → empareja texto e imagen pero no ahorra el
copiado. Botón "Copiar imagen" → usa `navigator.clipboard.write`, que no existe
al abrir el HTML con doble clic (`file://`), justo el modo de uso previsto.

---

## [2026-08-24] — El formato de los borradores es un contrato, no prosa

**Decisión:** `borradores_prompt.md` obliga al redactor a un formato fijo
(sección `## `, línea `IMAGEN:`, cada alternativa dentro de un bloque cercado
`post`). `cola_posts.py` lo parsea con eso; si el redactor se desvía, la página
sale vacía y lo dice por consola en vez de fallar en silencio.

**Motivo:** El markdown libre de la primera versión no se podía parsear con
fiabilidad, y un parser que adivina produce tarjetas a medias — lo peor posible
en algo que existe para publicar sin releer.

**Alternativas descartadas:** Que el propio `claude -p` escriba el HTML → gasta
tokens en maquetar, es irrepetible entre corridas y no se puede verificar de
antemano. Parsear el markdown libre con heurísticas → falla en silencio.

**Coste:** El prompt y el parser quedan atados: tocar uno obliga a tocar el
otro. Anotado en `docs/calendario-posts.md`.

---

## [2026-08-24] — Ángulo negativo, sin mención  ·  DEROGADA el 14-sep-2026

> Sustituida por la entrada del 14-sep-2026: ahora se etiqueta siempre. Se
> conserva para saber qué se pensaba antes y por qué cambió.

**Decisión:** Si un post cuenta la caída, la mala racha o el fracaso de un
equipo, van los hashtags pero ninguna mención a su afición.

**Motivo:** Las menciones existen como palanca de alcance — se etiqueta para que
la afición comparta. Nadie comparte el post que certifica su hundimiento, así
que la mención no solo no suma: se lee como pulla.

**Alcance:** Regla general en `CLAUDE.md`, `borradores_prompt.md` (regla 9),
`docs/cuentas-fans.md` y `docs/post-ejemplos.md`. **Excepción decidida por Luis:**
el hilo "Deberes 2026" se etiqueta entero, negativos incluidos, porque el hilo
es prescriptivo de cabo a rabo; queda escrito en la cabecera del propio hilo.

---

## [2026-09-11] — Al arrancar la temporada, la norma es el año anterior

**Decisión:** Las "Claves del partido" de `resumen_partido.py` comparan el
partido con el resto de la temporada, pero si el equipo lleva menos de 3
partidos (semanas 1-3) la norma pasa a ser la temporada regular anterior
completa. El PNG lo rotula en el subtítulo ("vs su temporada 2025") y en el pie
("plantillas cambian"), y cada línea mantiene su `n`.

**Motivo:** En la semana 1 el "resto de la temporada" está vacío y los dos PNGs
salían enteros con "Sin desviaciones con muestra suficiente" — el peor
resultado posible en la pieza que el calendario manda publicar el martes. La
alternativa de no comparar deja el visual sin la mitad de su contenido justo en
la semana con más audiencia del año.

**Coste aceptado:** entre años cambian plantillas y entrenadores, así que la
desviación mezcla "hicieron algo distinto" con "ya no son el mismo equipo".
Por eso el año va rotulado en la imagen y no escondido en el código: el lector
ve contra qué se compara. En el partido SEA-NE la norma de Seattle es de un
equipo que aún tenía a Darnold de titular.

**Alternativas descartadas:** Comparar con la media de la liga → mide algo
distinto (bueno/malo, no "distinto a lo suyo"), que es justo lo que el resto de
la pieza ya cuenta. Dejar el hueco vacío hasta la semana 4 → tres semanas sin
segundo PNG. Bajar el mínimo de jugadas de la norma → con un partido la
"norma" es ruido presentado como costumbre.

**Alcance:** En la misma sesión, `resumen_partido.py` acepta siglas
alternativas (`LAR`→`LA`, `JAC`, `WSH`, `LVR`…) porque desde la galería web
`LAR` moría con "No se encontro el partido"; el error lista ahora los partidos
disponibles de la semana.

---

## [2026-09-14] — Los resúmenes se nombran por orden de kickoff

**Decisión:** Los PNGs de `resumen_partido.py` pasan a llamarse
`NN_resumen_VIS_vs_LOC_{año}_wNN.png`, donde NN es el orden de kickoff de la
jornada según el calendario (01 = partido inaugural del miércoles, 15 = Sunday
Night) y los equipos van siempre visitante_vs_local. Lo resuelve
`orden_partido(season, week, *equipos)` en `pbp_loader`; si el calendario no se
puede consultar, se cae al nombre de siempre en vez de fallar.

**Motivo:** Con 16 partidos por jornada son 32 PNGs sueltos en la carpeta de la
semana, y el orden alfabético los baraja: el Monday Night podía salir el
primero. Luis lo pidió explícitamente — que la carpeta se lea como se jugó la
jornada, con los dos PNGs de cada partido juntos. El orden fijo
visitante/local arregla de paso que el nombre dependiera de en qué orden se
tecleaban las siglas: convivían `resumen_LA_vs_SF` y `resumen_SF_vs_LA` del
mismo partido, o sea dos ficheros para un solo análisis.

**Alternativas descartadas:** Una subcarpeta por partido → agrupa mejor, pero
obliga a entrar y salir de 16 carpetas para arrastrar imágenes a X, que es el
trabajo manual que el nivel 2.5 existe para recortar. Prefijo con día y hora
(`dom1300_…`) → más informativo pero más largo, y el número ya da el orden.

**Alcance:** Solo `resumen_partido.py`, que es el único script con un PNG por
partido. `salida()` no se toca: el prefijo lo construye quien llama.

---

## [2026-09-14] — Se etiqueta siempre (deroga "ángulo negativo, sin mención")

**Decisión:** Todo post sobre un equipo concreto lleva la mención a su afición,
gane o pierda, también cuando cuenta la derrota o la mala racha. Queda una
sola excepción: los equipos marcados *(pendiente)* en `docs/cuentas-fans.md`
(hoy ATL e IND), que no tienen cuenta conocida — y ahí sigue en pie que no se
inventan ni se deducen handles.

**Motivo:** Petición directa de Luis: *"Quita esa norma, se etiqueta siempre"*.
Es su cuenta y su criterio editorial. La regla de agosto nació de una hipótesis
razonable —nadie comparte el post que certifica su hundimiento— pero nunca se
midió: las visualizaciones que la justificaban comparaban tuits CON y SIN
mención, no tuits positivos contra negativos.

**Lo que se pierde:** el argumento de agosto sigue siendo plausible, así que
conviene mirar el rendimiento de los posts negativos etiquetados de la semana 1
antes de darlo por bueno del todo. Si una cuenta se queja, la decisión se
revisa; con 32 aficiones el coste de equivocarse es reputacional, no de
alcance.

**Alcance:** `CLAUDE.md`, `borradores_prompt.md` (regla 9), `docs/cuentas-fans.md`,
`docs/post-ejemplos.md` y la entrada del 24-ago-2026, marcada como derogada
pero conservada: el registro existe para saber qué se pensaba antes.

---

## [2026-09-14] — Qué se copia de un boletín de pago y qué no

**Decisión:** De la newsletter de SumerSports se toman **ideas y ángulos**, nunca
cifras. Cualquier dato que se publique se recalcula con nuestro PBP; lo que no
se pueda recalcular, o se cita como suyo o no se usa. No se paga SumerPass
(100 $/año): se mantiene el plan de PFF+ anual.

**Motivo:** Dos hallazgos al contrastar sus 14 fichas contra nuestros datos.
Primero, **usan su propio modelo de EPA**: en los 18 ataques comparados el
nuestro sale siempre más alto, entre 0,009 y 0,080. No es ruido, es otro
modelo, así que mezclar sus cifras con las nuestras produciría un gráfico
incoherente consigo mismo. Segundo, **no documentan exportación** de datos en
ninguna parte de su web, y el flujo del proyecto es CSV → `pff_data/` →
scripts. Sin exportación, 100 $/año compran lectura, no datos. PFF+ cuesta lo
mismo (99,99 $, no los 79,99 $ que decía la wishlist) pero sí exporta CSV.

**Lo que sí se replicó:** de las 28 casillas de sus fichas reproducimos 17 con
nflverse. Ocho son imposibles sin charting (presión, YPRR, play action,
personal, yardas antes del contacto, cobertura por defensor) y tres tienen
definición divergente que no conviene imitar a ciegas: PASS OE (su modelo de
pase esperado no es el `xpass` de nflverse), NEG% y MOF% (el nuestro sale justo
el doble: ellos miden por posición del receptor, no por `pass_location`).

**Alternativas descartadas:** Pagar el mensual de 20 $ para "ir mirando" → son
240 $ por temporada, más caro que el anual y sin resolver la exportación.
Copiar sus números citando la fuente → rompe la verificación en tres frentes
del `CLAUDE.md`, que exige poder reproducir cada cifra.

**Consecuencia:** nacen `under_center.py` y `ficha_tactica.py`, que cubren con
datos propios lo mejor de su producto. Las métricas de identidad (bajo centro,
scrambles) van sin ganador ni color, por la regla de jul-2026: solo se juzga lo
que tiene dirección.

**Corrección del mismo día — fuera los percentiles:** la ficha nació copiando
los percentiles de SumerSports (contra los 544 partidos de equipo de 2025) y
Luis los mandó quitar. Se sustituyen por la comparación del propio partido, un
equipo contra el otro, que es la única que el lector puede comprobar mirando la
imagen. Tres efectos: la barra pasa a medir el VALOR (los % sobre 0-100 y el
EPA sobre ±0,8) en vez de un percentil invisible; el color pasa a decir el
signo (rojo = EPA negativo aunque gane la fila, porque si no el -0,80 en Red
Zone salía como la barra más larga de la ficha); y el script deja de cargar la
temporada anterior entera, con lo que baja de ~40 s a 2 s. Límite asumido: el
verde marca quién gana el duelo, no quién jugó bien — en un partido malo se
pinta de verde un 21% en tercer down.

---

## [2026-09-14] — El lunes lo genera la máquina, y un aviso sobre contar a ojo

**Decisión:** Se añade un tercer batch, `semana_auto.py --dia lunes` (lunes
8:00): resúmenes y fichas tácticas de todos los partidos del domingo, bajo
centro, `destacados.txt` y tres borradores de posts de partido escritos con
`borradores_prompt_lunes.md`. El Monday Night no entra —se juega esa noche— y
lo recoge el batch del martes, que no cambia.

**Motivo:** Petición de Luis: *"que las fichas tácticas salgan solas los lunes y
se me generen post automáticos sobre las cosas más destacadas"*. El lunes es el
día con la jornada fresca y es cuando se publica el post de partido; hasta
ahora todo eso era manual.

**La pieza que faltaba era `destacados.py`.** El redactor no puede mirar un PNG:
su regla número uno es que cada número salga de un fichero. Así que hacía falta
algo que rastreara la jornada y ordenara los hallazgos en texto. Las cuatro
familias las eligió Luis: extremos, contradicciones, identidad y jugadores.

**Aviso escrito en sangre, del mismo día:** el primer borrador del post de los
Packers decía que Green Bay "ganó 8 de las 11 facetas". Eran **6 de 11**. El
número salió de contar a ojo sobre el PNG de la ficha, que es exactamente lo
que la verificación en tres frentes del `CLAUDE.md` prohíbe: los números se
comprueban contra el script, no contra la imagen. Lo destapó `destacados.py`
al no listar ese partido entre las contradicciones. Por eso el redactor del
lunes tiene prohibido leer cifras de un PNG, y así está escrito en su prompt.

**Y un segundo caso el mismo día, que obligó a ampliar la regla:** el post de
los Ravens decía que Lamar Jackson jugó "el 33% de sus snaps bajo centro, su
récord". El 33% estaba bien calculado, pero contaba solo sus pases y sus
carreras, dejando fuera los 24 acarreos de Henry — snaps en los que él también
estaba en el campo. Con el conjunto correcto son **55,0%, su segundo registro**
desde 2018 (el máximo es 60,4% ante Denver en la semana 9 de 2024). Lo vio Luis
porque el hilo llevaba al lado el gráfico de bajo centro, que decía 55%.

**Consecuencia — cuarto punto de la verificación**, ya en `CLAUDE.md`: no basta
con que el número exista y salga del script; hay que comprobar que **la métrica
mide lo que la frase dice**, mismo conjunto de jugadas y mismo sujeto. Y si el
post lleva visual, que el número del texto y el de la imagen sean el mismo. Los
dos fallos del día tenían el dato bien y la frase mal.

**Alternativas descartadas:** Mover las fichas al batch del martes → el post de
partido se publica el lunes, llegaba tarde. Que el redactor leyera los PNG →
es justo el error que acaba de costar un dato falso.

**Coste:** una segunda corrida semanal de `claude -p`, o sea más consumo del
plan. Asumido a cambio de no escribir los posts de partido a mano.


## [2026-09-15] — Recuperar el batch al iniciar sesión, no cambiar el tipo de tarea

**Decisión:** las tareas programadas siguen siendo *Interactive* y se añade una
cuarta, "NFL2025 recuperar batch", que al iniciar sesión lanza el último batch
programado si no llegó a arrancar (lo mira en `auto_log.txt`). Solo el último:
el del martes regenera lo del lunes y relanzar uno viejo pisaría borradores.

**Motivo:** el batch del martes 15-sep se saltó sin dejar rastro. Windows Update
reinició a las 2:29 y no hubo sesión hasta las 10:47; `StartWhenAvailable` solo
recupera si el equipo estaba apagado, no si no hay sesión.

**Alternativas descartadas:** pasar las tareas a S4U ("ejecutar aunque no haya
sesión") → Windows devuelve acceso denegado sin admin, y además no está claro
que `claude -p` encuentre sus credenciales en esa sesión. `WakeToRun` → no
resuelve la falta de sesión.

## [2026-09-15] — Un post por partido, con ficha y resumen, desde el lado con mejor historia

**Decisión:** el lunes se escribe UN post por partido jugado (antes, las tres
mejores historias), contado desde el lado que tenga mejor historia, gane o
pierda. Todos llevan las dos imágenes del partido, ficha y resumen. Menciones a
las aficiones de los equipos que nombra el post, también en power rankings
(máximo 3). Los MVPs son un hilo de 5: apertura + ataque, defensa, especiales
y rookie.

**Motivo:** Luis quería publicar todos los partidos. Elegir entre ficha o
resumen caso por caso dejaba números del texto que no se veían en la imagen
(Bills, Rams, Jets, Patriots, Bucs); con las dos, casi todos se ven. Los MVPs
en hilo permiten etiquetar a cada equipo sin pasar de 3 menciones por tuit.

**Alternativas descartadas:** un post por equipo (32 a la semana: satura y la
mitad serían flojos); solo el punto de vista del ganador (los mejores posts de
la semana 1 eran de perdedores: Saints, Packers, Carolina, Tampa Bay); dos
posts solo en TNF/SNF/MNF (propuesto y descartado por Luis: prefiere uno por
partido). No volver a proponerlo.

## [2026-09-16] — Equipos especiales en el power ranking

**Decisión:** el compuesto pasa a 35% EPA ofensivo + 35% defensivo + 10% equipos
especiales + 20% tendencia. Especiales = EPA neto por partido (como posteam menos
como defteam) en kickoff, punt, field_goal y extra_point.

**Motivo:** Luis vio que el ranking ignoraba los especiales, que afectan aunque
sea poco. Por partido y no por jugada porque cuántas jugadas de ST hay depende
del marcador, no del acierto.

**Alternativas descartadas:** más peso (un bloqueo o un retorno de TD mueve
mucho la cifra con pocas semanas); media por jugada (premia o castiga el volumen
de patadas).

## [2026-09-21] — Carpetas de la semana por cajones

**Decisión:** dentro de cada `salidas/{año}/w{NN}/` hay cuatro cajones:
`previas/`, `partidos/`, `liga/` y `textos/`, con `cola_posts.html` en la raíz
de la semana. Los reparte `pbp_loader.salida()` por el nombre del fichero, así
que ningún script elige carpeta a mano. `cola_posts.py` indexa las dos semanas
(la jugada y la siguiente) y todos sus cajones.

**Motivo:** la carpeta plana mezclaba 16 previas, 45 PNG de partido, los
gráficos de liga y los TXT, y Luis se liaba. De paso salió un bug: la cola no
encontraba las imágenes de viernes, sábado y domingo, que viven en `w{N+1}`.

**Alternativas descartadas:** un `INDICE.md` automático por semana (no ordena
nada, solo lo describe); prefijo del día en el nombre del fichero (`dom_`,
`vie_`), que obligaba a tocar cinco scripts y la galería. Luis eligió cajones.
`liga/` no estaba en su propuesta: se añadió porque el power ranking o el dato
de la semana no son ni previas ni de un partido.

## [2026-09-21] — La recuperación del batch exige la línea de FIN

**Decisión:** `semana_auto.py` escribe `===== FIN BATCH {DÍA}` desde un
`finally`, y `batch_pendiente()` da un batch por hecho solo si ve esa línea, no
la de inicio. Como mucho se relanza una vez (`INTENTOS_MAX = 2`). El paso de
borradores ya no borra el borrador anterior: lo aparta a `_previo.md`.

**Motivo:** el 21-sep el batch del lunes murió dentro del paso de borradores
sin escribir ni FALLO ni FIN, y como se miraba el inicio, contaba como hecho.
Mismo agujero que el 15-sep. Y ahora que un batch muerto se relanza, borrar el
borrador podía llevarse por delante trabajo verificado a mano.

**Alternativas descartadas:** solo el `finally` o un `atexit` (un kill duro no
ejecuta ninguno de los dos; lo que lo cubre es exigir el FIN); relanzar sin tope
(un fallo que se repite entra en bucle y gasta el plan dos veces).

## [2026-09-21] — Reacción a podcasts: su ángulo, nuestros números

**Decisión:** nuevo formato. De cada episodio se sacan las afirmaciones
comprobables y se miden con nuestro PBP; se propone UNA sola pieza por programa
y solo si de verdad mola. Luis etiqueta a mano a los podcasts. Los de pago, solo
con su sesión y su permiso.

**Motivo:** generar interacción con programas que ya tienen audiencia. La regla
es la misma que con SumerSports (14-sep): se toma la idea, nunca la cifra. El
listón lo puso Luis con ejemplos: Waddle y Johnson sí; Mahomes, Houston (16
series sin TD) y Arizona no, aunque los tres datos eran ciertos.

**Alternativas descartadas:** corregirles en público (el zasca da un pico y
cierra la puerta del programa; mejor completar lo que dicen); una pieza por dato
("no hace falta ser pesados"); etiquetar deduciendo handles (prohibido por
`cuentas-fans.md`); Spotify (no hay forma de sacar el audio).

## [2026-09-22] — El EPA de equipos especiales no mide al retornador

**Decisión:** `calc_st` (en `MVPsSemana.py`) acredita al retornador el EPA de la
JUGADA ENTERA, y eso no es lo que hizo él. El arreglo vive en
`lab/mvps_st_fix.py` (`calc_st_v2`) y descarta tres casos, sin repartir EPA
dentro de la jugada: fair catch / touchback / downed / fuera (eso mide al
PATEADOR rival), fumble del propio retornador que recupera un compañero (la
ganancia posterior no es suya; si lo PIERDE se le deja entero, que ahí sí es
suyo) y penalty APLICADA (las declinadas y compensadas, con `penalty_yards` 0,
se mantienen). Kickers y punters no se tocan: su EPA es suyo.

**Motivo:** el redactor de borradores avisó de que 76 yardas en cinco
devoluciones no explican +6,7 EPA, y tenía razón. De los +6,731 de R.Shaheed
(SEA, sem. 2), +2,56 son un kickoff que él FUMBLEÓ y remató Surratt hasta la
ARI 37, +2,34 un retorno de 14 yardas con 15 de unnecessary roughness del rival,
y ~+1,6 cuatro punts que solo hizo fair catch. Con el arreglo se queda en +0,924
y el líder de la semana 2 pasa a ser S.Moore (GB, +5,402). La semana 1 no cambia
de líder (E.McPherson, kicker). Otros afectados: D.Meyers (CIN) +3,927 → +0,870
y J.Coker (CAR) +2,480 → −0,093.

**Alternativas descartadas:** repartir el EPA dentro de la jugada (hace falta un
modelo de EP propio); descartar solo las penalties del equipo que patea (las que
inflan) y quedarse las del suyo — queda pendiente de decidir, ahora el criterio
es simétrico; dejarlo y avisar en el post (el número se publica como elogio, y
elogiar a alguien por su propio fumble no se sostiene).

**Pendiente:** portar `calc_st_v2` a `MVPsSemana.py`. Mientras no se haga, el
batch del martes vuelve a sacar el líder inflado cada semana.

## [2026-09-22] — Ni el z ni los diagnósticos internos salen en el texto del post

**Decisión:** reglas 10 y 11 de `borradores_prompt.md` (añadidas al final, sin
tocar la numeración de la 9, que `CLAUDE.md` referencia). La 10 prohíbe sacar al
texto el `z`, tamaños de muestra, percentiles y nombres de columna: van a la
nota de verificación. La 11 obliga a desglosar en el PBP de qué jugadas sale el
total de un líder de `mvps_semana.txt` antes de convertirlo en elogio, con las
dos trampas de especiales escritas explícitas.

**Motivo:** el `z` de `dato_semana.txt` es ROBUSTO (mediana y MAD), no el
clásico: en la semana 2 de 2026 el robusto daba +2,52 y el clásico +2,66 para el
mismo dato. El redactor lo metía en el tuit como si fuera un z normal. Al lector
no le dice nada y invita a leerlo mal. La 11 nace del caso Shaheed de arriba.

**Alternativas descartadas:** cambiar `DatoSemana.py` al z clásico (el robusto
es mejor para detectar outliers, que es su trabajo); etiquetarlo en el tuit
("z robusto") — gasta caracteres en metodología, justo lo que la regla 8 evita.

## [2026-09-22] — `estado_datos.txt` da por bueno el FTN sin contar partidos

**Decisión:** pendiente de arreglar. El semáforo debe contar PARTIDOS del FTN,
como ya hace con PFR (`17/32 p.`), y no solo comprobar que la semana existe.

**Motivo:** el 22-sep decía `ftn_charting OK 1-2 al dia` cuando la semana 2
tenía 1 partido charteado de 16 (la semana 1 sí tenía los 16). Cualquier pieza
de play action, blitz o pass rush de esa jornada saldría perfecta y sería falsa
— exactamente lo que advierte el pie del propio fichero. Se detectó al intentar
comprobar un dato de blitz de T.Shough que dio el podcast Ecos de la NFL: el
NO@BAL no estaba charteado y el dato no se pudo verificar ni completar.

**Alternativas descartadas:** fiarse del recuento de semanas (es lo que falla);
avisar solo en los scripts que usan FTN (el semáforo existe justo para que el
aviso esté en un sitio).

## [2026-09-22] — Transcribir podcasts con Whisper `base`, y por Bash

**Decisión:** el modelo por defecto para transcribir podcasts es `base`, no
`small` (Luis, 22-sep). El MCP `video-analyzer__get_transcript` no sirve:
rechaza las URL `.mp3` por validación y, con el fichero local ya convertido, el
Whisper CLI se queda sin tiempo y devuelve `transcript: []`. La receta es
`curl` del enclosure del RSS y `whisper --model base --language es --fp16 False`
con un `--initial_prompt` de vocabulario NFL, lanzado en segundo plano.

**Motivo:** en CPU, `small` tarda 30-60 min con un episodio de 45 min y la
espera no compensa. `base` va unas tres veces más rápido.

**Consecuencia asumida:** `base` destroza los nombres propios — en el episodio
2x19 de Ecos de la NFL salieron "Acovidin" (Nakobe Dean), "procbahuas" (Brock
Bowers), "Justin Gerber" (Herbert), "David Daniels" (Jayden) y "Tyler Sox"
(Shough). No importa, porque la transcripción se usa para sacar el ÁNGULO y
todos los nombres se verifican por web antes de publicar (punto 3 de la
verificación obligatoria). Si alguna vez hace falta fiarse de los nombres del
propio texto, ahí sí compensa el `small`.

## [2026-09-22] — `lab/` no se commitea, y ahora lo impone el `.gitignore`

**Decisión:** `lab/` entra en el `.gitignore`. Los experimentos viven en disco
y no en el repo, como ya se había decidido el 21-sep. Los 11 ficheros de `lab/`
trackeados de antes se quedan donde están: `.gitignore` no desregistra lo ya
trackeado, y sacarlos es otra decisión que no se ha tomado.

**Motivo:** la decisión del 21-sep solo vivía como una línea del CHANGELOG, así
que no la cumplía nadie: un `git add -A` del 22-sep metió 54 ficheros de `lab/`
(Johnson, Waddle y el proyecto Remotion). Una convención que depende de
acordarse no es una convención.

**Alternativas descartadas:** confiar en el criterio de cada sesión (es lo que
acaba de fallar); `git rm --cached` también de los 11 antiguos (no se pidió, y
alguno puede estar referenciado); commitear `lab/` y filtrar solo
`node_modules/` y `out/` (contradice la decisión del 21-sep).

## [2026-09-24] — Manning bot v7: reentrenar en temporada en vez de parchear

**Decisión:** Arreglar a la vez los dos fallos del bot (features de partidos sin
jugar y QB congelado en 2024) y reentrenar, con `passing_cpoe` en lugar de
`dakota`, que ya no se publica. El estreno público pasa a la semana 4.

**Motivo:** Luis eligió la opción B. El benchmark walk-forward se repitió antes
de dar el modelo por bueno: 69,2 % frente a 68,2 % del mercado, Brier 0,2117
(v6: 68,9 % y 0,2112). Es equivalente, no mejor, pero el modelo ya no se
entrena con el QB de 2025 a cero. Se estrena en la 4 para que el primer
balance público sea de picks que se publicaron.

**Alternativas descartadas:** (a) arreglar solo las filas futuras y dejar el
QB a cero (el modelo medido, pero con una feature muerta); arreglar solo el
filtro de MIN_GAMES (habría sacado picks con Elo 0,5 y QB 0 sin avisar);
calcular dakota a mano (no es pública su fórmula exacta); publicar los picks de
la semana 3 el mismo jueves del TNF.

## [2026-09-24] — Leer el boletín de SumerSports con `claude -p` y Gmail en solo lectura

**Decisión:** una tarea programada lanza `semana_auto.py --dia boletin`, que abre
Claude headless con el conector de Gmail limitado a buscar y leer
(`search_threads`, `get_thread`) y escribe `textos/ideas_boletin.md`: qué ángulos
se rehacen con nuestros datos, top 3 y hechos verificados en web. No redacta posts.

**Motivo:** Luis quería dejar de leer el boletín a mano. Las horas salen de los
envíos reales (Review lunes 14:02; Preview jueves 14:00-15:00). Es idempotente:
si el fichero existe no repite, y si el correo no ha llegado no escribe nada y lo
retoma el segundo disparador o la recuperación al iniciar sesión.

**Alternativas descartadas:** una hora fija sin comprobar el tipo de boletín (con la
Preview retrasada habría reprocesado la Review del lunes); integrarlo en
`batch_pendiente` (el boletín no debe tapar la recuperación de un batch saltado);
darle permiso de enviar o etiquetar correo (no hace falta y el contenido del
correo es dato no fiable).

## [2026-09-27] — La cola de posts se organiza por jornada y por el orden de los PNG

**Decisión:** cada `wNN` tiene su propia `cola_posts.html` con SOLO lo de su carpeta, ordenada como el calendario de esa jornada (viernes TNF → sábado duelo → domingo hilo → lunes → martes → miércoles → jueves), con tarjeta PENDIENTE para cada día sin post y el número del PNG delante de cada tarjeta. Dentro de cada día, y también en los hilos, manda el orden de los PNG (`NN_` = kickoff). Los textos de viernes y domingo los redacta el batch (`claude -p`), igual que lunes y martes; el duelo del sábado sigue siendo manual.
**Motivo:** Luis perdía tiempo buscando: la página de la semana 3 vivía en w02, el hilo del domingo no entraba en ninguna cola y las tarjetas no seguían el orden de la carpeta. "Cada semana un problema distinto".
**Alternativas descartadas:** una sola página por semana de publicación en `w{N}` leyendo también `w{N+1}` (lo que había desde el 20-sep: la página no estaba donde se buscaba); que el partido gordo abra el hilo (rompía el orden de los PNG; su gancho pasa a la presentación); meter el MNF en el hilo del domingo (se publica el lunes).

## [2026-09-30] — Nada de la jornada sin leer el boletín de SumerSports

**Decisión:** ninguna previa ni post de la jornada se propone ni se publica sin haber leído su boletín de SumerSports: la Preview del jueves (`ideas_boletin_preview.md`) para viernes-domingo y la previa del MNF, la Review del lunes (`ideas_boletin_review.md`) para lunes-jueves. Se aplica en `cola_posts.py`: las tarjetas salen BLOQUEADAS, sin botón de copiar, hasta que existe el fichero, y la rutina del boletín rehace la cola al terminar. Rige desde la semana 3 de 2026.
**Motivo:** Luis quiere que el boletín ("Stats & Scheme") informe cada pieza antes de salir. Al montarlo apareció que la Review del 28-sep no se había leído: Preview y Review de una misma jornada compartían `ideas_boletin.md` y la segunda se daba por hecha.
**Alternativas descartadas:** solo avisar con un banner amarillo sin bloquear (Luis eligió bloquear previas y posts); bloquear solo las previas; mantener la Review a las 15:00 (llega entre las 13:00 y las 14:00 y los posts del lunes salen a las 14:00: se pasó a 14:15 y 15:30).

## [2026-09-30] — Crédito de equipos especiales en los MVPs

**Decisión:** en `MVPsSemana.py`, un TD de retorno del propio retornador cuenta aunque la jugada lleve una penalty aplicada (si la penalty hubiera anulado el retorno no habría TD: es posterior), y el punter no recibe el EPA de un punt que el retornador rival suelta y recupera su equipo (muff).
**Motivo:** en la semana 3 el líder de especiales era Gillikin (ARI) por un muff de SF (+5.96 de sus +6.67) y el punt return TD de 86 yds de M.Price (MIN) quedaba fuera por una antideportiva cobrada después de anotar. La semana 2 no cambia.
**Alternativas descartadas:** repartir el EPA dentro de la jugada (haría falta un modelo de EP propio, como ya se descartó el 22-sep); elegir a mano otro protagonista cada semana sin tocar el script.

## [2026-10-01] — La semana de la cola va de jueves a miércoles

**Decisión:** cada `wNN/cola_posts.html` empieza el jueves (previa del TNF + picks del bot de esa jornada) y acaba el miércoles (rankings y MVPs). `cola_posts.py` toma las secciones `## JUEVES` del batch del martes de la carpeta anterior y las quita de la suya; lo escrito a mano en `borradores_jueves.md` se queda donde está. El batch del martes crea la carpeta y la cola de la jornada siguiente.
**Motivo:** Luis: el jueves de la previa del TNF la w04 no existía y el post del bot caía en la w03. El jueves ya habla de la jornada que se juega.
**Alternativas descartadas:** que el batch del martes escriba directamente en `w{N+1}` (el bot y `salida()` usan la última semana jugada y habría que tocar todos los scripts del martes); mantener vie→jue y crear solo la carpeta.

## [2026-10-01] — Manning Bot en público: PNG, mascota y aviso de no apostar

**Decisión:** el post del jueves lleva un PNG con los 16 picks (`manning_picks.py`, lee `bot_picks.txt` para que el número del PNG y el del post sean el mismo) con la mascota de portada al pie, y debajo, cada semana, una respuesta fija copiada tal cual: cómo funciona y por qué no sirve para apostar. La mascota se dibuja en SVG (`marca/manning_bot/render.py`) con rasgos de la caricatura de Manning y sin marcas de los Colts ni los Broncos. El modelo no se reentrena en temporada.
**Motivo:** la transparencia es el contenido: el bot empata con el mercado (69,2% vs 68,2% walk-forward 2022-2025, Brier 0,2117 vs 0,2083) y usa las cuotas como su variable de más peso. Reentrenar cada semana añadiría ~48 partidos a 2.536 y el bot publicado dejaría de ser el que se validó.
**Alternativas descartadas:** un sello con solo la cabeza (no le gustó a Luis); que la respuesta la reescriba el batch cada semana (podría tocar los números); generar la mascota con una IA de imágenes (no hay generador fiable en el entorno); reentrenar con los partidos de 2026 sin repetir el benchmark.


## [2026-10-02] — Títulos en los PNG: titular con la conclusión, no descripción

**Decisión:** los PNG vuelven a llevar título, pero solo un titular con la conclusión, al estilo de SumerSports ("Both defenses give up big plays. Both offenses score on them."). Los descriptivos ("Intel de Matchup · SF vs SEA · NFL 2025") siguen fuera. Si no hay conclusión, sin título.
**Motivo:** Luis comparó nuestros visuales con dos de SumerSports (TNF PIT @ CLE). Lo que rechazó en septiembre eran los títulos descriptivos; el titular-conclusión es la mitad de lo que hace que los suyos se lean.
**Alternativas descartadas:** seguir sin título y conseguir la jerarquía solo con tamaños y color.
**Contexto:** abre una revisión del diseño de todos los visuales (tipografía, unidades legibles, color solo en los extremos, n visible). Lo primero que se probará será `Previas.py`, porque es la única pieza de cruce que se puede generar en temporada: `matchup_intel.py` e `informe_equipo.py` necesitan `pbp_participation`, que no sale hasta febrero.

## [2026-10-02] — Rediseño visual: estilo.py y lanzamiento de los semanales

**Decisión:** guía `docs/estilo-visual.md` y módulo `estilo.py`, excepción a la regla de scripts independientes. Los 7 scripts semanales (Previas, resumen_partido, ficha_tactica, DatoSemana, power_rankings, manning_picks, contenders_tracker) se rediseñaron en la rama `rediseno-visual` (worktree aparte para no tocar los batch) y se lanzaron juntos el 02-oct. Titulares automáticos. El resto se migra unos cuantos cada semana.
**Motivo:** Luis comparó con SumerSports: una idea por imagen, conclusión arriba, color con significado y muestra visible. Con 56 scripts, copiar las funciones en cada uno haría que un ajuste fuesen 56 ediciones.
**Alternativas descartadas:** copiar las funciones en cada script; meterlas en pbp_loader; titular propuesto con fichero para sobrescribirlo (Luis eligió solo automático); lanzar también las temáticas a la vez.
**Contexto:** el prompt del domingo solo usa las 6 métricas de cruce y el FG% que salen en la previa (la regla de que el número del texto y el de la imagen sean el mismo). matchup_intel e informe_equipo siguen sin poder generarse hasta febrero (pbp_participation).

## [2026-10-03] — Suscripciones de datos: PFF Pro descartado

**Decisión:** se descarta PFF Pro ($199,99/año) por precio. Sigue POR DECIDIR si se contrata PFF+ ($99,99/año, Premium Stats con CSV a mano) y cuál sería el segundo servicio (FTN Stats iQ desde $109,99, que dice exportar; SumerPass $100, cuyas tablas no se exportan).
**Motivo:** precio.
**Contexto:** comparativa de precios y exportación del 03-oct-2026 (pff.com/subscribe; The Analytics Say, "2026 Update: the state of public facing NFL analytics").

## [2026-10-03] — Sin suscripción: primero las fuentes gratuitas

**Decisión:** no se paga PFF+, FTN ni SumerPass por ahora. Se usan fuentes gratuitas: ESPN (win rates de cada jugador), Sharp (presión cedida por OL, coberturas, personal), SumerSports (personal, YPRR) y PFR (ya en uso). Solo si una pieza necesita grades, BTT/TWP, presiones contadas por liniero, bloqueo por hueco o la alineación del rusher se volvería a plantear PFF+.
**Motivo:** al verificarlo, casi toda la lista de `docs/pff-wishlist.md` y las coberturas/personal en temporada están gratis con datos de 2026.
**Alternativas descartadas:** PFF Pro (precio); PFF+, FTN y SumerPass (lo diferencial ya es gratis).
**Contexto:** mapa completo en `docs/pff-wishlist.md`. Lección: el 17-sep se dio lo de coberturas por inexistente mirando solo nflverse.


## [2026-10-06] — Dato de la semana: más espectro, historia y espera a FTN

Luis: "es muy poco espectro... si algún equipo destaca un día porque con
formación de tres TE generó el mayor EPA histórico, quiero saberlo".
`DatoSemana.py` pasa de 5 métricas contra la jornada a 21 situaciones (equipo,
situación, formación, charting de FTN, personal de Sharp, especiales), cada una
comparada con la jornada y con todos los partidos de equipo desde 2016. Se
ordena por la rareza histórica (la de la semana exageraba con 31 equipos) y el
TXT deja 8 candidatos para elegir.
Elegida la opción (b): el dato espera a que el charting de FTN de la jornada
esté completo (llega partido a partido y tarda días), en vez de salir el martes
sin formaciones. Lo lanza la tarea "NFL2025 dato semana" (10:30, 20:00 y 22:30). FTN completó la semana 3 el miércoles hacia las 19:00; la 4 tenía el martes 15 de 16 (falta el MNF).


## [2026-10-07] — Dato de la semana: martes, sin esperar al Monday Night

**Decisión:** el dato sale el martes en cuanto el charting de FTN tiene todos los partidos de la jornada menos el MNF (`ftn_completo` da por lista la jornada si solo falta el del lunes). La tarea "NFL2025 dato semana" mira a las 10:30, 20:00 y 22:30 y solo genera la jornada completa más reciente, una vez.
**Motivo:** esperar a la jornada entera lo llevaba al jueves, que ya va cargado (Luis: "publicarlo el jueves es poco viable"). FTN tenía 15 de 16 el martes a las 13:02.
**Alternativas descartadas:** sacarlo el martes sin charting (pierde formaciones y personal); esperar al jueves con la jornada completa.



## [2026-10-08] — La previa del TNF espera a la Preview del jueves

**Decisión:** el jueves no se prepara ni se ofrece la previa del TNF (ni `Previas.py`, ni `borradores_jueves.md`) hasta que existe `w{N}/textos/ideas_boletin_preview.md`. La Review de `w{N-1}` solo desbloquea el post del bot.
**Motivo:** la Preview es el boletín que habla de la jornada que se juega; la Review mira hacia atrás (Luis: "esperamos al correo que es lo que hemos dicho").
**Alternativas descartadas:** sacar la previa por la mañana con la Review, como decía `docs/calendario-posts.md` desde el 01-oct.
**Pendiente de código:** `cola_posts.py` sigue desbloqueando el jueves con la Review y el disparador del boletín está a las 15:00 (el correo llegó a las 13:02).


## [2026-10-10] — El duelo del sábado: el cruce que decide el partido, a fondo

**Decisión:** el hilo del sábado se hace siempre como el de SF @ SEA de la jornada 5 (Luis: "podemos hacer así todos los sábados"). El ángulo lo marca el partido: en SF @ SEA fue un solo sentido (ataque de SF contra defensa de Seattle) porque se cruzaban dos unidades de élite, el 1er ataque y la 2ª defensa. NO es regla que sea siempre un ataque contra una defensa (Luis, 10-oct): otro sábado puede pedir los dos sentidos u otro cruce. Lo que se mantiene es la profundidad. Orden que se siguió, para un ataque contra una defensa:
1. Presentación [A]/[B], sin imagen, con los dos entrenadores si hay historia entre ellos.
2. El antecedente: sus cruces anteriores partido a partido (PBP con `solo_reg=False`; quién jugó de QB, por `passer_player_name`).
3. Cómo defiende esa defensa: zona/hombre, dos safeties profundos, 5+ DB, caja, blitz y presión sin blitz (`copiar_sharp_defensa.py`, Sharp).
4. Qué consigue con eso y qué deja (pase por profundidad y zona, PBP).
5. Lo que el ataque hace mejor justo ahí.
6. A quién va el pase (posición del receptor) frente a lo que la defensa concede a cada posición.
7. La carrera, partida por la caja (FTN `n_defense_box`).
8. El personal ofensivo y lo que la defensa hace contra él (`copiar_personal_web.py`), con las bajas del parte del viernes.
9. Cierre con opinión, sin imagen.
Plantillas: `lab/sf_sea_carrera.py` y `lab/sf_sea_cobertura.py` (exploración, solo texto) y `lab/sf_sea_png.py`, `_png2.py`, `_png3.py` (los cinco PNG).
**Motivo:** la primera versión (3 tuits, solo el pase corto) se quedaba corta; Luis pidió la carrera, el personal, cómo defiende el rival y el duelo de entrenadores, siempre "centrado en ataque SF vs defensa de Seattle".
**Lecciones del primero:**
- Antes de escribir, mirar si el dato de una defensa sale de un solo partido. "A Seattle se le corre con seis en la caja" (4,4 yardas, 14ª) eran 10 carreras de los Chargers; sin ellas, 3,3. Se descartó el titular y el PNG se apoyó en el dato del ataque, que sí era estable en los cuatro partidos.
- El personal defensivo (sub package) y las coberturas SÍ están gratis en Sharp ("Defensive Tendencies" y "Coverage Schemes"). Sharp no separa cover 2 de cover 4: se dice "dos safeties profundos".
- El parte del viernes puede cambiar el hilo entero (Juszczyk, baja, con SF jugando el 42% en 21 personnel).
- "Running backs" o "RB", nunca "corredores".
**Alternativas descartadas (solo en este partido):** meter también el ataque de Seattle contra la defensa de SF: se calculó y se dejó fuera porque el partido estaba en el otro cruce.

## [2026-10-11] — Las previas, como tarjeta de cruce (idea de SumerSports)

**Decisión:** desde la jornada 5 de 2026, `Previas.py` dibuja cada previa como tarjeta de cruce (Luis: "Este es el modelo que quiero para las previas a partir de hoy"). Cabecera con los dos logos en grande, cada mitad teñida con el color de su equipo, siglas y récord; y los dos cruces con el ataque a la izquierda, la defensa a la derecha y la métrica en el centro. El valor va en grande y su muestra (27/57) en pequeño al lado.

**Qué no cambia:** los datos. Las 7 métricas de cada cruce, los field goals, los rangos, la fila resaltada y el titular automático salen de las mismas funciones (`previas_numeros` de la jornada 5 quedó idéntico tras el cambio).

**Contexto:** Luis enseñó una tarjeta de SumerSports (una situación, ataque contra defensa en espejo, con foto de jugador y entrenador) y pidió imitarla con logos en vez de fotos. La primera prueba copió también lo de "una sola situación" (3er down de CHI @ GB, con blitz, sacks, targets y cobertura) y le pareció corta de datos: quería el diseño, no perder la previa. Esa prueba queda en `lab/previa_cruce_ejemplo.py` por si sirve para el duelo del sábado.

**De Sumer no se copia:** el título descriptivo (el nuestro es la conclusión, o ninguno) ni el verde en todos los números (color solo en los 5 mejores y los 5 peores). Concepto de carrera, frente, stunt y press son charting suyo: no están en nuestras fuentes, y no se ha comprobado si los publican en abierto.

**Pendiente:** el logo de NYG (azul oscuro) se ve poco sobre el fondo; ya pasaba con el diseño anterior.

## [2026-10-11] — Cada previa, dos PNG: la tarjeta de cruce y las claves del partido

**Decisión:** `Previas.py` saca dos PNG por partido (Luis: "hacemos dos pngs en las previas en vez de uno"). El primero es la tarjeta de cruce de siempre. El segundo, `NN_preview_X_vs_Y_claves_...png`, son las 5 claves del partido: un radar repasa unas 45 situaciones y se queda con los cruces más desiguales entre un ataque y la defensa de enfrente, en los dos sentidos. Una de las cinco es siempre el receptor más buscado contra lo que concede el rival a su posición. Las claves van también al PDF y a `previas_numeros`.

**Motivo:** un tuit con los screens de San Francisco (1º) contra Seattle (29ª). El dato estaba en FTN y con nuestros números salía igual (3º contra 29ª), pero la previa solo miraba 7 métricas fijas y se nos escapó en el duelo del sábado. Luis: "Estos son los datos que no se nos pueden escapar en una previa".

**Qué mira el radar:** down y distancia, zona roja, formación, profundidad y zona del pase, hueco de la carrera, sin huddle y últimos 2 minutos (PBP); screens, play action, motion, RPO, backfield vacío, blitz, rushers y caja (FTN); three-and-outs, pérdidas, sacks y series con puntos; pases a WR, TE y RB (roster); presión y placajes fallados (PFR semanal); personal (SumerSports); yardas antes del contacto y carreras frenadas (Sharp). Las coberturas (% de man, y el slot si es extremo) van como línea de contexto: de Sharp solo hay el lado de la defensa.

**Reglas:** mínimo 10 jugadas por lado y la muestra siempre a la vista; como mucho una clave por familia y sentido; color solo en top 5 y últimos 5; titular solo si la primera clave es top 5 contra las 5 peores. Cada fuente auxiliar que falte se avisa y se salta.

**Descartado por Luis:** primera serie del partido, primera parte contra segunda, 2º down largo, 4º down, penalizaciones, posición de campo, yardas tras la recepción y carrera por izquierda o derecha.

**Cautelas:** el receptor más buscado sale del PBP y no sabe de lesiones (mirar el parte antes de publicar); la tabla de personal de SumerSports puede traer ya el partido del jueves; Sharp no da número de jugadas. El titular es una plantilla seca ("Screens: X, 3º en ataque; Y, 29ª en defensa."), mejorable por tipo de clave.

## [2026-10-12] — Publicar en X desde el navegador, con una skill, y no por la API

**Decisión:** los posts los publica Claude con la skill `/publicar`, en el Chrome de Luis y con su sesión, leyendo la cola del día (`publicar_cola.py`). Luis elige [A] o [B] y da el visto bueno de cada tanda. Vale para cualquier día de la semana.

**Motivo:** Luis no quiere seguir copiando y pegando. El navegador no cuesta nada ni pide dar de alta nada, y se puede probar ya.

**Alternativas descartadas:** la API de X (de pago por uso, unos 0,015 $ por post según blogs de terceros; sin nivel gratuito para cuentas nuevas desde feb-2026; no confirmado que cubra la subida de imágenes). Queda como segundo paso si se quiere que salga solo a su hora. Publicar sin visto bueno: descartado, un error sale con su nombre.

**Regla que manda en los hilos (Luis: "es SUPER importante"):** en cada respuesta se abre "Respondiendo a" y se desmarca "Otros en esta conversación", para no arrastrar las menciones del tuit anterior. Si no se puede comprobar, esa respuesta no se publica.

**Fuera de la skill:** respuestas a podcasts y a otras cuentas. Las fotos de los MVPs se buscan como hace Luis (Google Imágenes, "jugador vs rival"), se le enseñan dos o tres y elige él.

## [2026-10-12] — Los PNG de partido se nombran `NN_1_resumen`, `NN_2_ficha`, `NN_3_resumen_claves`

**Decisión:** el nombre lleva un dígito de orden detrás del número de partido (Luis: "cada partido lo quiero así, resumen, ficha y resumen clave").

**Motivo:** la carpeta y la cola ordenan por nombre y salía primero la ficha.

**Alternativas descartadas:** ordenar solo en la cola (la carpeta seguiría al revés). Las semanas 1 a 4 conservan los nombres antiguos.

## [2026-10-13] — La cola no deja copiar ningún post sin la línea `VERIFICADO`

**Decisión:** en `cola_posts.py`, toda tarjeta sale sin botón de copiar (y `/publicar` no la publica) hasta que su borrador lleva en la cabecera, antes de la primera sección, `VERIFICADO: fecha — qué se comprobó`. Esa línea solo se escribe después de pasar cada cifra del texto por el PBP. Rige desde la semana 5.

**Motivo:** el Dato de la semana se publicó con "Seattle perdió cinco balones" (eran cuatro). El recuento se había arreglado el lunes en `resumen_partido.py`, pero los borradores ya escritos con la cifra vieja no se rehicieron, y el aviso de "sin verificar" era solo un banner que no impedía nada. Luis: "estas cosas no pueden pasar, no es serio".

**Alternativas descartadas:** bloquear solo los borradores con el banner ⛔ (fue la primera versión, del mismo día): ese banner lo pone el batch cuando `estado_datos` trae avisos de frescura, así que una semana sin avisos habría salido libre sin que nadie comprobara las cifras. Luis eligió la versión estricta sabiendo el coste: nada se copia sin una sesión de verificación, tampoco el hilo de previas del domingo.

## [2026-10-14] — Un segundo Claude verifica cada borrador antes de la cola

**Decisión:** después de cada `borradores(...)`, `semana_auto.verificar()` lanza otro `claude -p` con prompt de revisor (`verificar_prompt.md`) que rehace las cifras con el PBP y busca nombres en la web. Escribe `VERIFICADO` por sección (cola_posts lo acepta así además de en la cabecera), corrige con `CORREGIDO` o bloquea con `❌ SIN VERIFICAR: motivo`.

**Motivo:** Luis: "¿por qué no se verifican antes de que salgan en la cola?". La regla del 13-oct ponía el candado pero nadie lo abría. Y el redactor se revisa mal a sí mismo: la nota del tuit de Maye explicaba que el superlativo era de otra métrica y el tuit salía igual.

**Alternativas descartadas:** que verifique el mismo redactor (falla justo en eso); verificar a mano el día de publicar (lo que pasó el 14-oct y por lo que todo estaba en rojo); `VERIFICADO` solo en la cabecera (un post dudoso bloqueaba el fichero entero y uno verificado desbloqueaba los del jueves).

## [2026-10-14] — MVPs: fumbles forzados y sacks compartidos cuentan; la temporada es la suma de las semanas

**Decisión:** el EPA defensivo de los MVPs se acredita por jugada a quien tiene un dueño claro: INT y sack enteros, sack compartido a medias, fumble forzado perdido para quien lo fuerza (a medias si recupera otro defensor). Cada jugada, una vez por jugador. `MVPsSeason.py` usa el mismo reparto. Un bloque `OJO` lista las jugadas de -3 EPA o peor sin defensor acreditado, y el revisor no verifica los MVPs si alguna tiene dueño.

**Motivo:** el MVP rookie publicado de la semana 5 (Z.Thomas, +5,4) no lo era: G.Halton (+8,5) tenía un TD de fumble que no contaba. Luis: "esto no puede pasar". Además los dos scripts medían cosas distintas.

**Alternativas descartadas:** contar placajes y TFL (su EPA es de los once, no del que placa; inflaba a los linebackers); corregir los posts ya publicados (Luis: "vamos a dejarlo así").

## [2026-10-14] — Transcribir podcasts con faster-whisper

**Decisión:** `transcribir_podcast.py` (faster-whisper, modelo base, int8, audio decodificado con ffmpeg) sustituye al whisper CLI en trozos.

**Motivo:** con el CLI, 45 min de audio tardaban 30-40 min y Claude Code los mataba por memoria (Ecos 2X21 y 2X22). Con faster-whisper, 2 min y sin trocear.

**Alternativas descartadas:** trozos más pequeños con el CLI (sigue lento); subir la RAM (60-100 €, opcional). El decodificador PyAV de faster-whisper falla con la versión que instala pip: por eso ffmpeg.

## [2026-10-15] — La previa del TNF la escribe el batch al llegar la Preview

**Decisión:** cuando `semana_auto.py --dia boletin --tipo preview` lee la Preview de SumerSports, si aún no existe `borradores_jueves.md`, lanza `Previas.py` y redacta la previa con `borradores_prompt_jueves.md`; el revisor la verifica como al resto. Además, toda previa (TNF, domingo, MNF) se escribe con la Preview leída: no tiene por qué usarla, pero un ángulo importante no se escapa, contado con nuestros números o citado "según SumerSports".

**Motivo:** Luis: "¿por qué la del TNF va hecha a mano?". Y esperar al correo no servía de nada si las previas no lo leían (el prompt del domingo no lo mencionaba).

**Alternativas descartadas:** mover todo el batch de previas al jueves (el FTN de la semana anterior está a medias y el parte final de lesiones del domingo sale el viernes; Luis: "lo dejamos así"); obligar a sacar algo del boletín en cada previa (forzaría ángulos flojos).

## [2026-10-15] — Manning Bot: orden de kickoff y solo #NFL

**Decisión:** el PNG de picks lista los partidos por kickoff (de `previas_numeros` o, el jueves, del calendario) y el post va sin menciones ni `#Equipo`, solo `#NFL`.

**Motivo:** petición de Luis: el orden por seguridad era difícil de seguir, y si no se etiqueta a nadie, los hashtags de equipo sobran.

**Alternativas descartadas:** mantener el orden por confianza (el pick más claro ya lo dice el titular).

## [2026-10-19] — Los podcasts se escuchan solos

**Decisión:** `podcasts_auto.py` + tarea "NFL2025 podcasts" (cada hora, 9-23). Detecta los episodios nuevos en los feeds, los transcribe (subtítulos de YouTube o faster-whisper), redacta la respuesta [A]/[B] con `claude -p` (`podcasts_prompt.md`), la verifica con `semana_auto.verificar` y la deja en la cola como tarjeta manual. Lo descubierto con más de 4 días se marca "caducado". Skill `/podcasts` para consultar y forzar.

**Motivo:** Luis, 19-oct-2026: "no puede ser que tenga que estar pendiente de todo". Ese día había dos previas de la semana 6 sin escuchar desde el 16-oct y nadie lo había dicho hasta que preguntó.

**Alternativas descartadas:** programar la tarea a la hora de publicación de cada programa (100 Yardas sale casi a diario y a horas distintas; mirar un feed cada hora no cuesta nada y solo se trabaja si hay algo nuevo); un fichero de borrador por semana para todos los programas (el verificador rehacía cada vez los ya verificados).

**Sembrado:** al estrenarlo se marcaron como vistos los 1.058 episodios que había en los feeds, incluidas las dos previas de la semana 6 del 16-oct (100 Yardas y El Previologist 4x06), que ya llegaban tarde.

## [2026-10-20] — Candados para los trabajos automáticos

**Decisión:** `semana_auto.py` coge un candado atómico (fichero creado con `O_EXCL` en `salidas/.candados/`) para el batch de cada día, el boletín, el dato y cada borrador que se verifica. Una segunda copia del mismo trabajo sale sin hacer nada y sin escribir "===== BATCH", así que no cuenta como intento para la recuperación. Un candado de un proceso muerto (se pregunta a Windows por ctypes) o de más de 6 h se quita solo.

**Motivo:** el 20-oct, con el PC apagado a las 8:00, la tarea "recuperar batch" y la tarea atrasada "batch martes" (`StartWhenAvailable`) lanzaron el batch dos veces a la vez: dos redactores y dos verificadores sobre el mismo fichero, pisándose las marcas VERIFICADO. Luis: "solucionalo como veas pero que no vuelva a pasar".

**Alternativas descartadas:** quitar `StartWhenAvailable` o la recuperación (cada una cubre un caso distinto: equipo apagado o sesión sin abrir); un candado global para todos los días (un batch largo de un día haría saltarse el siguiente); `os.kill(pid, 0)` para ver si el proceso vive (en Windows lo mata).


## [2026-10-21] — Power ranking: tendencia de ataque y defensa, y solo un 5%

**Decisión:** pesos 42,5% EPA de ataque, 42,5% EPA de defensa, 10% equipos especiales y 5% tendencia. La tendencia (últimas 3 semanas frente a las anteriores) suma ahora ataque y defensa. El TXT del script lleva la tabla completa con el puesto de la semana anterior calculado con la misma fórmula, que es de donde salen las subidas y bajadas del post.

**Motivo:** con 35/35/10/20 y tendencia solo ofensiva, San Francisco (único 6-0, 1º en ataque, 6º en defensa) salía 9º en la semana 6, porque su ataque empezó altísimo (+0,46 y +0,49 de EPA por jugada en las semanas 2-3) y "bajó" más que nadie: 32º en tendencia, y eso le quitaba el 20% entero. Luis: "¿solo la tendencia ofensiva? ¿la defensiva no? […] un 20%, dale un 5 entre tendencia ofensiva y defensiva". Con la fórmula nueva: KC 1º, SF 2º, MIN 3º, JAX 4º.

**Alternativas descartadas:** meter el récord o el diferencial de puntos (no pedido; se puede valorar más adelante). El 15% que pierde la tendencia va a partes iguales a ataque y defensa.

## [2026-10-24] — Las piezas a mano reutilizan los scripts de la raíz

**Decisión:** el PNG de huecos de la OL del duelo KC @ SEA sale de `run_gap.py`, migrado al estilo nuevo con un modo cruce (`--cruce ATAQUE DEFENSA`), y no de una maqueta en `lab/`.

**Motivo:** Luis vio las tres maquetas (5 huecos, 7 huecos, PNG de Walker con huecos): "queda fatal […] ¿no tenemos un script que literalmente hace el PNG ya? ¿Por qué no usas ese?". Además, migrar el script deja la pieza reutilizable para cualquier otro duelo.

**Alternativas descartadas:** pulir las maquetas de `lab/kc_sea_huecos.py`; usar `run_gap.py` tal cual estaba (ocultaba los huecos con menos de 15 carreras, medía EPA y no éxito, título descriptivo y dos PNG separados para ataque y defensa).


## [2026-10-28] — MVPs: el fumble que nadie fuerza no tiene dueño

**Decisión:** un fumble sin jugador que lo fuerce (snap o intercambio abortado que recupera la defensa, como el de Goff recuperado por McDuffie en GB @ DET, sem. 7) no suma a ningún defensor en el MVP de defensa: queda "sin dueño". Muhammad sigue MVP de defensa de la w07.

**Motivo:** decisión de Luis al plantearle el caso ("Sin dueño"): nadie forzó el balón suelto.

**Alternativas descartadas:** dárselo al jugador que recupera el balón (McDuffie), o repartirlo entre los que estaban en el campo.


## [2026-11-02] — Premios de mitad de temporada: criterios

**Decisión:** el MVP es para un QB (EPA por jugada + CPOE/100, con mínimo de 5 partidos Y 200 jugadas; los que serían 1º sin llegar salen en una nota) y el Jugador Ofensivo, para alguien que no sea QB (EPA total de recepción, todos los targets, más carrera). Defensa y rookie de defensa, con el mismo reparto de jugadas decisivas que MVPsSemana. Si los dos primeros están a menos de 1 punto de EPA, el PNG lo presenta como empate técnico (los dos como 1º) y el tuit elige y explica: en la w08, Watt sobre Hooker (7,5 sacks en 5 partidos frente a 3 de sus 5 INT en un solo partido).

**Motivo:** el reparto 50/50 del MVP semanal hundía a los QB por debajo de los receptores en el acumulado (Smith-Njigba salía 1º). Con "5 partidos O 200 jugadas" se colaba Lamar Jackson con 118 jugadas. Luis quería premiar a Watt; escogerle a mano dejaba la imagen diciendo otra cosa que el texto.

**Alternativas descartadas:** sumar presiones de PFR para que ganara Watt (sería ajustar la métrica al ganador, y en presiones tampoco lidera); ordenar el MVP por EPA total (ganaba Josh Allen); poner a Watt 1º en el PNG sin más.


## [2026-11-02] — Boletín: qué se busca lo decide el día, no la hora

**Decisión:** sin `--tipo`, desde las 00:00 del lunes se busca la Review y desde las 00:00 del jueves la Preview. Las tareas programadas siguen a sus horas.

**Motivo:** las horas de `BOLETIN_HORAS` eran las de la tarea (14:15 y 15:00); cuando el correo llegaba antes y Luis lo lanzaba a mano, el script buscaba el boletín anterior, ya leído, y no hacía nada. Pasaba cada semana.

**Alternativas descartadas:** seguir con `--tipo review` a mano; adelantar las tareas programadas.



## [2026-11-03] — El Contenders se publica el martes

**Decisión:** el post del Contenders sale el MARTES, con el Monday Night, en la cola de la jornada (`## MARTES — Contenders`). Sigue la regla de no publicarlo si nada cambia.

**Motivo:** el martes solo tenía fijo el Monday Night (el Dato de la semana casi siempre se va al miércoles o jueves por FTN), y el PNG está listo desde el batch del martes. Luis ya lo había adelantado a mano el 20-oct y el 03-nov.

**Alternativas descartadas:** pasar el Power Ranking al martes; dejarlo el jueves con el bot y la previa del TNF.


## [2026-11-04] — Podcasts: una pasada al día

**Decisión:** la tarea "NFL2025 podcasts" pasa de cada hora (9:05-23:05) a una vez al día, a las 23:05.

**Motivo:** Luis: "basta con que lo haga una vez al día". Las respuestas se publican al día siguiente sin problema, y a las 23:05 ya han salido los episodios del día.

**Alternativas descartadas:** mantenerlo cada hora; una pasada por la mañana (se perdería hasta el día siguiente lo publicado por la tarde).


## [2026-11-04] — El partido en España es el partido de la semana

**Decisión:** cuando la jornada tiene partido en España (Madrid Game), ese es el DUELO del sábado y el gancho de la presentación del hilo del domingo, sea cual sea el cruce. En 2026, semana 9: CIN @ ATL en el Bernabéu, domingo 08-nov a las 15:30 de Madrid.

**Motivo:** Luis: "el partido de la semana evidentemente tiene que ser el de España". La cuenta es para público español: ese partido es el que más interesa, aunque haya otros cruces mejores sobre el papel.

**Alternativas descartadas:** elegir el duelo con `cruces.py` como cualquier otra semana.

## [2026-11-07] — Informe de equipo: dos fuentes, dos PNG y sin titular

**Decisión:** `informe_equipo.py` (de momento `lab/informe_equipo_dual.py`) funciona de dos maneras. Con datos de jugada (participación, que solo llega en febrero) usa el PBP como siempre. En temporada usa las tablas web: personal de SumerSports, coberturas y tendencias de Sharp, presión de PFR. Sale en dos PNG 4:5, ataque y defensa, sin titular ("En el informe no quiero títulos. Así caben mejor las cosas"). La cabecera lleva el apodo del equipo en grande ("49ERS") y no lleva récord. El tipo de cobertura con EPA y el personal defensivo con EPA solo están en SūmerPass (de pago): se dejan como "Pendiente" hasta que haya CSV en `datos_web/sumerpass_*`. Luis paga la semana de prueba (10 €) para sacar un informe por equipo.
**Motivo:** el script original no corría en temporada, porque `pbp_participation` no existe hasta febrero, y la pieza tiene que salir ahora.
**Alternativas descartadas:** un solo PNG con todo (no cabía); titular automático (Luis no lo quiere en esta pieza); la ciudad en la cabecera.


## [2026-11-09] — Coberturas y personal defensivo: SumerBrain, no PFF

**Decisión:** el tipo de cobertura (Cover 0-6) por equipo con EPA y el personal defensivo (base/nickel/dime) con EPA salen de SumerBrain (SumerLive, prueba de una semana), preguntando por chat y copiando la tabla a `datos_web/sumerpass_*`. Con eso, el informe de equipo queda completo y el radar de las previas suma las coberturas. La serie de mitad de temporada sale en 8 hilos por división, de martes a viernes, y la previa del MNF va siempre sola, sobre las 20:00.
**Motivo:** PFF (revisado entero con su prueba) no tiene Cover 0-9 por equipo, ni personal defensivo, ni EPA; solo hombre/zona por defensor. Las cifras de SumerBrain se contrastaron con su tabla de equipos y cuadran al decimal.
**Alternativas descartadas:** PFF+ para el informe (no lo trae); sacar sus CSV por su API sin Pro (la bloquean expresamente); un único hilo de 33 tuits para la serie (demasiado largo).


## [2026-11-10] — Serie de mitad de temporada: tuits de equipo escritos a mano

**Decisión:** en la serie de mitad de temporada, los tuits de cada equipo se escriben a mano, con las cifras de `lab/_mitad_tmp/informes.jsonl` (el mismo cálculo que el PNG). Cada equipo lleva un ángulo propio y un cierre propio, con dos opciones. La presentación del hilo es siempre la explicativa ([A]: "Mitad de temporada: cómo juega cada equipo de la …"); Luis: "el primer post debe ser explicativo".
**Motivo:** la plantilla automática cogía el mejor y el peor ranking de cada equipo aunque fueran del montón ("su punto flojo: el 15º contra la Cover 2") y repetía tres cierres para los 32 equipos.
**Alternativas descartadas:** publicar la plantilla tal cual; arreglar solo los umbrales de la plantilla, porque seguiría sin contar una historia por equipo.


## [2026-11-11] — Fotos de los MVPs, sin consulta; barrido de verificación

**Decisión:** (1) Las fotos del hilo de MVPs las elige Claude sin pasarle candidatas a Luis ("no hace falta que me pases las fotos"). El criterio sale de sus elecciones w05-w09: apaisada, el jugador como protagonista con el dorsal legible, en la jugada que le hace MVP, sin rótulos; entre dos válidas, la de más acción y resolución. (2) Ningún borrador se queda sin verificar porque falle su redactor: un barrido (`semana_auto.py --pendientes`) revisa cada día las secciones que nadie ha mirado.
**Motivo:** (1) Mandar candidatas le costaba tiempo a Luis cada miércoles y sus elecciones siguen un patrón claro. (2) El 10-nov el redactor murió por límite de uso, el borrador se escribió a mano y cinco posts se quedaron bloqueados sin que nada lo avisara.
**Alternativas descartadas:** (1) seguir mandando candidatas por foto. (2) Verificar solo desde `borradores()`; reintentar también lo que el revisor bloqueó con ❌ (eso lo decide Luis).


## [2026-11-13] — Next Gen Trends en los scripts: solo uso junto a lo nuestro

**Decisión:** lo que copiamos de NFL Next Gen Trends entra en el catálogo como piezas propias (`ngs_*.py`, todo con datos de NGS y la fuente en el pie) y como contexto en los TXT de previas y cruces, donde solo van % de uso y puesto, nunca su EPA. La carga va por `pbp_loader.cargar_ngs_trends()`. El copiador sigue a demanda, fuera del batch.
**Motivo:** su EPA es otro modelo (BUF w09: +0,107 frente a +0,140 nuestro) y no se puede mezclar en una frase o un gráfico con el de nflverse; el uso sí cuadra. Las condiciones de nfl.com piden permiso para sacar datos de forma sistemática. Lo nuevo de verdad son el esquema de bloqueo, las coberturas en temporada y el EPA con/sin cada recurso, que nflverse no trae.
**Alternativas descartadas:** rehacer sus gráficos de uso frente a eficacia (están a un clic); meter el copiador en el batch de los martes (pendiente de Luis); usar su API, que pide token de sesión.



## [2026-11-18] — EPA sin conversiones de dos puntos; pase = dropbacks

**Decisión:** (1) Todo EPA de "pase y carrera" excluye las conversiones de dos puntos (`two_point_attempt != 1`). (2) Cuando se separa pase de carrera, pase = dropbacks (pases, sacks y scrambles del QB) y carrera = carreras diseñadas. (3) El 3er down se cuenta con `third_down_converted`/`third_down_failed` de nflverse.
**Motivo:** nflverse da las conversiones de 2 como `pass`/`run` con EPA de ±1 (71 en 2026) y movían puestos: el Power Ranking cambiaba de orden y un tuit publicado del hilo de ataques quedó mal. Con los scrambles como carrera, San Francisco salía 1ª contra la carrera y con carreras diseñadas es 6ª. El 3er down por `first_down`/`touchdown` no cuadraba con ESPN; los campos oficiales sí.
**Alternativas descartadas:** filtrarlas en `pbp_loader.cargar_pbp` para todos (los resúmenes y la red zone las necesitan); seguir con la convención de nflverse de scrambles como carrera.

## 2026-11-22 — El QB de cada equipo sale del PBP, no de la memoria
**Decisión:** antes de nombrar a un QB o contar una baja de QB en un post, se consulta `qbs_titulares.py` (quién jugó cada semana, del PBP); una baja solo se cuenta si es nueva esa semana, y con `CAMBIO` los números del año no se atribuyen al QB actual. El batch lo lanza antes de las previas y el verificador lo exige.
**Motivo:** se publicó "Minnesota llega sin Kyler Murray" con Cousins titular ya en la semana 10; la lesión se había verificado en web, pero nadie miró quién jugó la semana anterior (Luis: "no puede ser que no sepas quién es el QB titular de un equipo").
**Alternativas descartadas:** solo una regla en la memoria o en los prompts (depende de que el redactor se acuerde de buscar); sacar el titular del parte de lesiones o de la línea "QB" del resumen (ya falló en sep-2026). La web sigue siendo la que confirma quién juega ESTA jornada.


## 2026-11-25 — Previa de un partido de miércoles, sin la Preview
**Decisión:** si se juega un partido el miércoles (Thanksgiving 2026: GB @ LA), su previa sale ese mismo día con nuestros números, sin la Preview de SumerSports, que llega el jueves. El borrador anota que salió sin el boletín. Va en `textos/borradores_previa_*.md` de la jornada, en la sección JUEVES, así que es lo primero de la cola. `cola_posts.py` deja ese fichero en su semana.
**Motivo:** el partido es antes de que llegue el boletín (Luis eligió la opción A: "la preparo ya"). Escribirla en `borradores_jueves.md` habría impedido que la automatización de la Preview escribiera las previas de Thanksgiving, porque no toca ese fichero si ya existe.
**Alternativas descartadas:** no hacer previa de ese partido; meterla en la cola de la w11 (los PNG viven en la w12).

## 2026-11-26 — Thanksgiving: el viernes analiza los tres partidos del jueves; el del miércoles, el mismo jueves
**Decisión:** el post del ganador del partido del miércoles (GB @ LA) sale el jueves por la mañana, en `textos/borradores_partido_*.md` (sección JUEVES; `cola_posts.py` lo deja en su semana, como las previas del miércoles). El batch del viernes ya no se para por tener más de 2 partidos en la semana: toma del calendario el último día jugado, exige que todos sus partidos estén en el PBP y pasa la lista al redactor (`{PARTIDOS}` en `borradores_prompt_viernes.md`), que escribe un post por partido.
**Motivo:** Luis: "hombre, evidentemente hay que hacer un post del partido de anoche". Con el control viejo (más de 2 partidos = el TNF no ha llegado), el viernes de Thanksgiving no habría generado nada.


## 2026-11-28 — Partidos fuera de jueves, domingo y lunes: tarjeta PENDIENTE sacada del calendario
**Decisión:** `cola_posts.py` (`partidos_raros()`) lee el calendario y, por cada partido de miércoles, viernes, sábado (o martes), pone en la cola una tarjeta PENDIENTE de su previa (el día del partido) y otra del post del ganador (viernes → sábado; sábado → lunes; miércoles → jueves) hasta que haya un borrador que las cubra. Las respuestas a podcasts no cuentan como pieza del día y el sábado solo está hecho si hay duelo.
**Motivo:** la previa del DEN @ PIT (Black Friday) no salió: el PNG existía, pero ningún batch cubre esos días y el aviso vivía solo en el CHANGELOG. Luis: "¿cómo cojones ayer no salió la previa?".
**Alternativas descartadas:** apuntarlo en el CHANGELOG o en la memoria (ya falló); un batch nuevo para cada día raro (son pocos partidos al año; basta con que la cola lo enseñe).

## 2026-11-29 — Una sola definición de cada dato básico, comprobada con ESPN
**Decisión:** red zone, 3er/4º down, pérdidas, series, intentos, carreras y yardas se calculan solo en `pbp_loader.py`. `auditoria_datos.py` las compara con ESPN en todos los partidos, sin márgenes, y `cruce_externo.py` la lanza con cada borrador. Una diferencia solo se da por revisada con una fuente oficial que nos dé la razón.
**Motivo:** cada script tenía su versión; se corregía una y las demás seguían mal (Luis: "no quiero errores de ningún tipo en los datos"). El margen de ±25 yardas tapaba que faltaban las arrodilladas, y auditar también 2025 sacó fallos que 2026 no enseñaba (doble fumble, intentional grounding).
**Alternativas descartadas:** arreglar script a script (es lo que falló el 18-nov); mantener márgenes o excepciones sin fuente; conservar el modelo antiguo del Manning Bot por acertar 0,6 puntos más (estaba entrenado con datos erróneos y su Brier es algo peor).

## 2026-12-03 — El boletín de SumerSports se busca cada 30 minutos hasta que llega
**Decisión:** la tarea "NFL2025 boletin SumerSports" repite cada 30 min durante 10 h: los lunes (Review) desde las 13:15 y los jueves (Preview) desde las 14:00. Cuando el `ideas_boletin_{tipo}.md` ya existe, `boletin()` sale sin lanzar `claude -p`.
**Motivo:** el 03-dic la Preview llegó después de las 16:00, el último intento del jueves, y la previa del TNF tuvo que lanzarse a mano. Luis ya había pedido antes que se comprobara si el correo había llegado, no que se probara a horas fijas.
**Alternativas descartadas:** añadir un disparo suelto a las 17:30-18:00 (vuelve a fallar si el correo llega más tarde); un cron dentro de la sesión de Claude (solo vive mientras la sesión está abierta).

## 2026-12-04 — Presión de PFR: el acumulado oficial si va por delante del semanal
**Decisión:** las piezas de presión de las 32 OL (`ol_presion_32.py`, `ol_carrera_vs_pase.py`) suman `times_pressured` de dos fuentes: el acumulado oficial (sin las filas 2TM/3TM/4TM) y el semanal. Se usa el que tenga más presiones. Los dropbacks del PBP se cortan en la última semana del semanal y se quitan las conversiones de dos.
**Motivo:** el semanal traía la semana 12 a medias (17,9% de presión frente al 21-24% de las demás). Con él, PHI daba 23,9% en vez de 27,8% y bajaba puestos.
**Alternativas descartadas:**
- Cortar en la semana 11: pierde una semana entera que el acumulado sí trae.
- Filtrar defensas-semana con 8 o más jugadores, como en `Previas.py`: sirve para un rival concreto, pero en un ranking de 32 deja muestras desiguales.

## 2026-12-07 — Primero los posts de partido, después la previa
**Decisión:** el día después de una jornada se publican siempre primero los posts de los partidos jugados (el hilo) y después la previa (MNF u otra), separados por unos 15 minutos o programada. Si el hilo se retrasa, la previa espera. Solo se invierte si Luis lo dice.
**Motivo:** el 07-dic se publicó la previa del MNF antes del hilo, porque estaba lista y el hilo esperaba al verificador. Luis la borró: "se publican siempre primero los post y luego las previas".
**Alternativas descartadas:** publicar lo que esté listo antes (rompe el orden de lectura del perfil); la previa a las 20:00 fijas pase lo que pase.

## 2026-12-09 — Jugadores agrupados por id, nunca por nombre
**Decisión:** los rankings de jugadores (QBs con 200+ dropbacks, etc.) se agrupan por `id` del PBP; el `name` solo sirve de etiqueta.
**Motivo:** en el hilo de Purdy, `groupby("name")` juntó a dos "J.Daniels" (WAS y TB, ids distintos). Con eso, Purdy pasaba del 11º al 10º con play action y Daniels salía mal en el gráfico del blitz. Lo cazó el verificador.
**Alternativas descartadas:** agrupar por `name` + `posteam` (falla con los traspasos a mitad de temporada); filtrar por `passer_player_name` (mismo problema de nombres repetidos).
