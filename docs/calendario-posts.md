# Calendario semanal de posts — temporada 2026

Decidido ago-2026, ampliado con el batch del lunes en sep-2026. La maquina
GENERA (semana_auto.py, TRES tareas programadas de Windows); Luis revisa y
publica. Desde el 14-oct-2026 la verificacion de cifras tambien la hace la
maquina (ver "Nivel 2b"); Luis elige opcion y publica.

## La semana tipo

| Dia | Post | Fuente | Generacion |
|---|---|---|---|
| Lunes | Un post por partido jugado (sin el MNF) + la PREVIA del Monday Night (fuera del hilo del domingo) | destacados + fichas + Review de SumerSports; la previa sale del batch del sabado | visuales: batch lunes 10:00; textos: tras leer la Review (14:15) |
| Martes | Monday Night (un post, desde el ganador; SIEMPRE el primero del martes, Luis 24-nov-2026) | resumen + ficha del MNF | batch martes 8:00 |
| Martes (cuando FTN tiene todo menos el MNF, hacia las 13:00) | Dato de la semana | DatoSemana (21 situaciones, contra la jornada y la historia) | tarea "NFL2025 dato semana", 10:30, 20:00 y 22:30 (FTN suele completar el miércoles hacia las 19:00) |
| Martes | Contenders (formula del campeon): que ha cambiado desde la semana anterior; si no cambia nada, no sale (martes desde el 03-nov-2026, Luis; antes jueves) | contenders_tracker | batch martes |
| Martes | Resumen del Monday Night (2 PNGs + ficha) | resumen_partido | batch martes: regenera TODA la jornada, que es cuando entra el MNF que el lunes faltaba |
| Miercoles | Power Rankings | power_rankings | batch martes |
| Miercoles | MVPs de la jornada: HILO de 5 (apertura + ataque, defensa, especiales, rookie) | MVPsSemana (TXT, sin PNG) | batch martes |
| Jueves | Bot: balance jornada anterior + picks (gancho: previa TNF) | Manning_bot --no-retrain | batch martes (2 TXT) |
| Viernes | Analisis del TNF jugado la noche anterior (resumen + ficha); en Thanksgiving, un post por cada partido del jueves (26-nov-2026) | resumen_partido + ficha_tactica + destacados | batch viernes 9:00 → `borradores_viernes.md` |
| Fuera de jueves/domingo/lunes (miercoles, viernes, sabado) | PREVIA el dia del partido y POST del ganador al dia siguiente (viernes → sabado; el de sabado lo escribe el batch del lunes). Ningun batch los redacta: `cola_posts.py` los saca como tarjeta PENDIENTE desde el calendario (28-nov-2026, tras quedarse sin previa el DEN @ PIT del Black Friday) | PNG de Previas.py, `resumen_partido.py` + `ficha_tactica.py` + `cruce_externo.py` | manual |
| Sabado | Pieza de DUELO: un partido del domingo a fondo (si la jornada tiene partido en ESPAÑA, el duelo es ese, sin discusion: Luis, 04-nov-2026), hilo con el cruce que decide el partido (profundidad del 10-oct-2026, SF @ SEA; el ángulo lo marca cada partido: ver `docs/decisiones.md`) | `textos/cruces_semana_*.txt` (batch del viernes) para elegirlo; `copiar_sharp_defensa.py` + `copiar_personal_web.py` para como defiende y el personal; PNG a mano en `lab/` con la plantilla `lab/sf_sea_png*.py` | manual (el TXT sale solo) |
| Domingo AM | HILO de la jornada: presentacion (con el gancho del partido gordo) + una previa por partido del DOMINGO, EN EL ORDEN DE LOS PNG (el del duelo del sabado tambien; el MNF no, va el lunes) | Previas modo jornada (+ `previas_numeros_*.txt`) | batch sabado 23:00 → PNG y `borradores_domingo.md` |
| Quincenal | Pieza tematica rotatoria (presion, PROE, rankings posicion...) | grupo B del catalogo | manual |

- Posts de partido: UNO por partido, desde el equipo que GANO (19-oct-2026), con resumen + ficha. Descartado el 15-sep-2026 hacer uno por equipo
  (32 a la semana, satura y la mitad serian flojos).
- Desde el 27-oct-2026 los de PRIMETIME (TNF, SNF, MNF) tambien llevan UNO,
  y siempre desde el equipo que GANO (Luis: "solo hablamos del ganador"). Se
  acabo la excepcion del 18-sep de dos posts, uno por equipo.
- Dentro de cada `w{N}` hay cuatro cajones (21-sep-2026), porque la carpeta
  plana mezclaba 16 previas, 45 PNG de partido, los gráficos de liga y los TXT:

  ```
  salidas/2026/w03/
    cola_posts.html    <- la página de copiar y pegar, arriba del todo
    previas/           16 PNG numerados por kickoff + previas_2026_w03.pdf
    partidos/          NN_1_resumen, NN_2_ficha y NN_3_resumen_claves de cada partido
    liga/              power rankings, dato de la semana, bajo centro, duelos
    textos/            borradores, destacados, guion_partidos, estado_datos, logs
  ```

  Lo reparte `pbp_loader.salida()` por el nombre del fichero, así que ningún
  script elige carpeta a mano. En la línea `IMAGEN:` de los borradores va solo
  el nombre del PNG: `cola_posts.py` lo busca en los cajones de las DOS semanas
  y escribe la ruta relativa. El PDF de previas ya no cae en la raíz del repo.
- Cada pieza vive en la carpeta de la JORNADA DE LA QUE HABLA (20-sep-2026):
  la semana de publicacion va de JUEVES a MIERCOLES (Luis, 01-oct-2026). La
  jornada N abre el jueves con la previa del TNF y los picks del bot de N, y
  cierra el miercoles con rankings y MVPs de N. El post del bot lo redacta el
  batch del martes en `w{N-1}/textos/borradores_posts.md`; `cola_posts.py` lo
  lleva a la cola de `w{N}` y lo quita de la de `w{N-1}`. El batch del martes
  crea ya la carpeta y la cola de `w{N}` para que el jueves exista. La previa
  del TNF la escribe SOLA la tarea del boletin al leer la Preview (desde el
  15-oct-2026: `Previas.py --week N` + `borradores_prompt_jueves.md` + verificador;
  si ya existe `borradores_jueves.md`, no lo toca) en `w{N}/textos/borradores_jueves.md` con la
  imagen de siempre: `01_preview_*` de `Previas.py --week N` (el jueves hay
  que lanzarlo a mano; el batch del sabado la rehace con el resto). El post del bot del jueves lo desbloquea la Review de
  `w{N-1}`; la Review del lunes rehace las dos colas. La PREVIA DEL TNF, en
  cambio, espera al correo de la Preview de ese mismo jueves (14:00-15:00,
  disparadores a las 15:00 y 17:00): no se lanza `Previas.py` ni se escribe
  `borradores_jueves.md` hasta que existe `w{N}/textos/ideas_boletin_preview.md`
  (Luis, 08-oct-2026). CADA `w{N}` tiene su propia `cola_posts.html` con
  SOLO lo de su carpeta (27-sep-2026, Luis): nace el sabado con las previas y
  la rehacen todos los batch, haya borradores o no. Entra cualquier
  `textos/borradores_*.md` (lunes, posts, domingo...).
  La pagina sigue el calendario de la jornada: JUEVES (previa del TNF + bot)
  → VIERNES (TNF, partido 01) → SABADO (duelo, PNG `duelo_*`) → DOMINGO
  (hilo) → LUNES → MARTES → MIERCOLES. Cada dia sale siempre: con su post o con una tarjeta
  PENDIENTE que dice que toca y trae sus PNG. Los textos manuales (viernes,
  sabado, domingo) van en `textos/borradores_{dia}.md` con el formato de
  siempre (`## DIA — titulo`, `IMAGEN:`, bloque ```post).
- El viernes se abrio el 18-sep-2026 (Luis): analisis del TNF de la noche
  anterior, con los PNG de resumen_partido y ficha_tactica del partido. El PBP
  del jueves esta publicado el viernes por la manana; FTN todavia no, asi que
  nada de play action ni blitz en esa pieza. El TNF deja de cubrirse dentro del
  post del bot del jueves: el jueves va la PREVIA, el viernes el analisis.
- El sabado se abrio el 17-sep-2026
  (Luis) para generar contenido tambien ese dia: una pieza de duelo de UN solo
  partido del domingo, mas profunda que la previa. Para no solaparse con el
  hilo del domingo, ese partido NO abre el hilo de previas.
- Hasta que el bot tenga muestra (semana 3), el jueves va la previa del TNF sola
  (hecho el 17-sep-2026 con DET @ BUF).
- El hilo va en domingo (no viernes) para aterrizar el dia de partidos.
- Bot PUBLICO con balance honesto ("fue 11-5"): decidido ago-2026. La
  transparencia es el contenido — v7 empata con el mercado (69,2 % vs 68,2 %).

## Tareas programadas (Windows Task Scheduler, con StartWhenAvailable)

- **"NFL2025 batch lunes"** — lunes **10:00**: `python semana_auto.py --dia lunes`
  → resumenes y fichas tacticas de TODOS los partidos del domingo, bajo centro,
  `destacados.txt` (rastreo de lo que merece post) y un borrador por partido (este, ya no a las 10:00: lo escribe la tarea del boletin al leer la Review, 04-oct-2026)
  con `borradores_prompt_lunes.md` en `borradores_lunes.md`, mas su cola HTML.
  El Monday Night NO esta: se juega esa noche y lo recoge el batch del martes.
  A las 10:00 y no a las 8:00 porque el Sunday Night acaba sobre las 5:30 hora
  espanola y nflverse puede tardar en publicarlo.
- **"NFL2025 batch martes"** — martes 8:00: `python semana_auto.py --dia martes`
  → estado_datos.txt, power rankings PNG, mvps_semana.txt,
  bot_balance.txt, bot_picks.txt en `salidas/{año}/w{NN}/`, y desde la
  semana 5 el contenders tracker (PNG + contenders.txt)
- **"NFL2025 batch viernes"** — viernes **9:00** (creada el 27-sep-2026):
  `python semana_auto.py --dia viernes` → resumen y ficha del TNF (el unico
  partido de la jornada en el PBP a esa hora), `destacados_tnf.txt`,
  `borradores_viernes.md` (prompt `borradores_prompt_viernes.md`: dos posts,
  uno por equipo, con dos alternativas) y la cola. Si el TNF aun no esta en el
  PBP, no genera nada y lo dice en el log
- **"NFL2025 previas sabado"** — sabado 23:00: `python semana_auto.py --dia domingo`
  → un PNG por partido de la PROXIMA jornada + PDF combinado +
  `previas_numeros_*.txt` (los numeros de los PNG, con rangos y conteos) +
  `borradores_domingo.md` (prompt `borradores_prompt_domingo.md`) + la cola

- **"NFL2025 podcasts"** — todos los dias a las 23:05 (una vez al dia desde el 04-nov-2026, Luis; del 19-oct al 03-nov, cada hora de 9:05 a 23:05):
  `python podcasts_auto.py`. Mira los feeds de Ecos de la NFL, 100 Yardas, El
  Capologist/Previologist y El Nickel; cada episodio nuevo (de menos de 4 dias)
  se transcribe, `claude -p` con `podcasts_prompt.md` deja la respuesta [A]/[B]
  en `textos/borradores_podcast_<programa>_<MMDD>.md` y su fila en
  `docs/podcasts_revisados.md`, pasa el verificador y entra en la cola de la
  semana como tarjeta manual. Estado: `python podcasts_auto.py --estado`; skill `/podcasts`

- **"NFL2025 boletin SumerSports"** — lunes 14:15, 15:30, 17:00 y 19:00 (los dos ultimos desde el 05-oct-2026: la Review de la semana 4 llego a las 15:38) (antes 15:00 y 17:00: la
  Review llega entre las 13:00 y las 14:00 y los posts del lunes salen a las 14:00),
  jueves 15:00 y 17:00. Deja `ideas_boletin_review.md` o `ideas_boletin_preview.md`
  (uno por tipo desde el 30-sep-2026: con un solo fichero la Review no se leia) y
  REHACE LA COLA, que queda BLOQUEADA hasta entonces (regla del 30-sep-2026): `python semana_auto.py --dia boletin` (24-sep-2026). Lee con `claude -p`
  el boletin de SumerSports (Gmail de cuartaydato, solo buscar y leer) y deja
  `textos/ideas_boletin.md`: resumen, que angulos se rehacen con nuestros datos
  y cuales no, top 3 y hechos verificados en web. La Review (lunes 14:02) va a
  `w{N}`; la Preview (jueves 14:00-15:00) a `w{N+1}`, para el duelo del sabado.
  El segundo disparador de cada dia es el reintento: si el fichero ya existe no
  hace nada, y si el correo aun no ha llegado no escribe y lo busca despues.
  La tarea de recuperar tambien lo lanza. Prompt: `ideas_boletin_prompt.md`.
- **"NFL2025 recuperar batch"** — al iniciar sesion (+3 min):
  `python semana_auto.py --recuperar` → si el ULTIMO batch programado no llego
  a arrancar, lo lanza; si arranco, no hace nada. Solo el ultimo: el martes
  regenera lo del lunes y relanzar uno viejo pisaria `borradores_posts.md`.

Por que existe (15-sep-2026): las tareas son de tipo *Interactive* y solo
corren con sesion iniciada. Windows Update reinicio a las 2:29, la sesion no se
abrio hasta las 10:47 y el batch del martes se salto sin dejar rastro;
`StartWhenAvailable` solo recupera si el equipo estaba APAGADO. Pasarlas a
"ejecutar aunque no haya sesion" (S4U) necesita admin. Ese dia tambien se quito
"no iniciar con bateria" de las tres tareas.

Candados (20-oct-2026): con el PC apagado a las 8:00, al encenderlo arrancaron
DOS batch del martes (la recuperacion a las 12:33 y la tarea atrasada de
Windows, por `StartWhenAvailable`, a las 12:35), con dos redactores y dos
verificadores sobre el mismo `borradores_posts.md`. Ahora cada trabajo coge un
candado en `salidas/.candados/` (`batch_{dia}`, `boletin`, `dato` y
`verificar_{fichero}`) y una segunda copia sale con "ya lo esta haciendo otro
proceso" en el log, sin contar como intento. Un candado de un proceso muerto o
de mas de 6 h se quita solo.

Log de cada ejecucion: `salidas/auto_log.txt`. Un paso caido no arrastra a los
demas. Si nflverse esta caido, estado_datos.txt lo grita: NO publicar sin leerlo.

## Arranque de temporada (sem 1-3)

- Rankings y comparadores sin muestra: no publicar hasta sem 4-6.
- contenders_tracker (formula del campeon): entra en el batch del martes desde
  la semana 5 (`CONTENDERS_DESDE` en `semana_auto.py`, decidido 24-sep-2026).
  Deja `liga/contenders_{año}_wNN.png` y `textos/contenders.txt`.
  Se publica el MARTES, con el Monday Night (Luis, 03-nov-2026; del 16-oct
  al 02-nov fue el jueves): el borrador es la seccion `## MARTES — Contenders`
  de `borradores_posts.md` y el PNG se queda en `wNN/liga/`.
- Bot: MIN_GAMES=2 — NO hay post del bot el jueves de la semana 2 porque no
  hay picks. (Hasta el 24-sep-2026 tampoco salian los de la semana 3: el bot
  no sabia predecir partidos sin jugar. Arreglado en la v7.) Sin muestra, el
  bot sale con codigo 3 y el log dice SIN MUESTRA, no FALLO.
- ESTRENO PUBLICO DEL BOT 2026: picks de la semana 4, jueves 1-oct (decidido
  por Luis el 24-sep-2026). Los de la semana 3 se generaron pero no se
  publicaron, asi que ese jueves va sin balance; el primer balance publico es
  el de la semana 4, el jueves 8-oct. Esta en `borradores_prompt.md`.
- matchup_intel y piezas de personal/cobertura: pendientes de que exista
  pbp_participation_2026 (comprobar en sem 2 con estado_datos).
- Semana del kickoff: publicar el hilo pendiente docs/hilo_deberes_2026.md.

## Nivel 2 — borradores automaticos (ago-2026, EN MARCHA)

El batch del martes termina lanzando Claude Code headless (`claude -p`) con
permisos limitados a `Read/Glob/Grep/Write/WebSearch`: lee lo generado, verifica
nombres y hechos en web y escribe `salidas/{año}/w{NN}/borradores_posts.md` con
dos alternativas por post y su nota de verificacion. No publica nada.

- El prompt vive en `borradores_prompt.md`, en la raiz: editarlo ahi cambia el
  comportamiento sin tocar codigo.
- Cada corrida consume uso del plan de Claude (una sesion corta a la semana).
- `borradores_stdout.log` guarda la salida completa por si la sesion se desvia.
- Desde el 15-sep-2026 tambien redacta el post del Monday Night (seccion
  `## MARTES — Monday Night`). Antes caia entre los dos prompts: el del lunes
  lo excluye porque aun no se ha jugado y el del martes no lo pedia.
- El prompt se pasa por STDIN. Como argumento, `claude.CMD` (cmd.exe) lo
  cortaba en el primer salto de linea: por eso fallaron el 08-sep y el 15-sep
  con un "tu mensaje se corto".
- Verificado con la semana 18 de 2025: escribio martes, miercoles y MVPs con
  fuentes web enlazadas, y se NEGO a redactar el post del jueves porque los
  TXT del bot no traian balance ni picks (2026 sin empezar) en vez de
  inventarlo. Ese es el comportamiento que se le pide.
- **Los borradores son borradores**: la verificacion triple del CLAUDE.md
  sigue siendo de Luis antes de publicar.

## Nivel 2b — verificacion automatica (14-oct-2026)

Despues de cada borrador, `semana_auto.verificar()` lanza un SEGUNDO
`claude -p` con prompt de revisor (`verificar_prompt.md`) y permisos
`Read/Glob/Grep/Edit/Write/WebSearch/Bash(python)`. Rehace cada cifra con el
PBP y el script que la genera, comprueba que la metrica mide lo que dice la
frase, busca nombres y resultados en web y, seccion a seccion, apunta
`VERIFICADO: fecha — que` (la cola la desbloquea), corrige con
`CORREGIDO: antes → ahora` o deja `❌ SIN VERIFICAR: motivo` (sigue
bloqueada). Log: `borradores_*_verificacion.log`. A mano:
`python semana_auto.py --verificar salidas/.../textos/borradores_X.md` y
despues `python cola_posts.py`.

- Por que un segundo Claude y no el redactor: el redactor se revisa mal a si
  mismo. El 14-oct el tuit de Maye decia "+13,5 EPA. El mejor partido de un
  QB este año" y su propia nota explicaba que el superlativo era de otra
  metrica (EPA total); con la del +13,5 era el 2º (Dart, +16,8).
- Si la verificacion falla o se agota (1 h), el batch sigue: el borrador
  queda bloqueado en la cola, que es lo seguro.

### Cierre de los posts: hashtags y menciones (decidido ago-2026)

Los ejemplos de `docs/post-ejemplos.md` son de epoca de draft
(`#NFLDraft #Equipo`) y no valen para posts semanales. La convencion de
temporada ya esta fijada y vive como regla 9 del `borradores_prompt.md`:

`#NFL | #Equipo | @cuenta1 @cuenta2`

- `#Equipo` en INGLES y sin espacios: `#Bengals`, `#49ers`, `#NYGiants`.
- Las menciones salen SOLO de `docs/cuentas-fans.md` — prohibido inventar o
  deducir un handle. Maximo 2-3 por post.
- Equipo marcado *(pendiente)* en la tabla: post sin menciones, anotado en la
  nota de verificacion.
- Se etiqueta a las aficiones de los equipos que NOMBRA el post. Maximo 3 por
  tuit. El POWER RANKING va sin hashtags ni menciones (ni `#NFL`): termina en
  la frase de cierre (Luis, 14-oct-2026; del 15-sep al 14-oct las llevaba). Los MVPs van en hilo para que cada
  jugador lleve las cuentas de su equipo; la apertura, sin menciones.
  Los posts del MANNING BOT van SIN menciones ni `#Equipo`: solo `#NFL` (Luis, 15-oct-2026).
- Los caracteres se cuentan CON hashtags y menciones incluidos.

Los borradores de la w18 de 2025 son anteriores a esta regla y usan el formato
viejo (`#NFL #Bucs`, sin menciones): no sirven de muestra del formato actual.

## Borradores del lunes y del martes: ficheros separados (15-sep-2026)

- El lunes escribe `borradores_lunes.md` (un post por partido) y el martes
  `borradores_posts.md` (MNF, power rankings, hilo de MVPs, bot). El dato va aparte:
  `semana_auto.py --dia dato` (tarea "NFL2025 dato semana", 10:30, 20:00 y 22:30 cada dia) lo
  saca en cuanto el charting de FTN de la jornada esta completo, con
  `borradores_prompt_dato.md`, en la carpeta de la cola del dia en que sale.
  Compartian fichero y el batch del martes borraba los del lunes.
- `cola_posts.py` junta los dos en una sola pagina AGRUPADA POR DIA de
  publicacion, con un rotulo por dia; dentro de cada dia, en el orden de la
  carpeta (por nombre de fichero, tambien las imagenes de cada post). Todo
  partido de la carpeta tiene tarjeta, aunque no tenga post.
- Timeout del redactor: 1 hora, porque ya son 15 posts con verificacion web.

## Nivel 2.5 — cola de copiar y pegar (ago-2026, EN MARCHA)

Decidido en vez de pagar la API de X: la maquina deja los posts listos y el
unico trabajo manual es copiar, pegar y arrastrar la imagen.

El batch del martes, tras escribir los borradores, lanza `cola_posts.py`, que
parsea `borradores_posts.md` y escribe `cola_posts.html` en la misma carpeta de
la semana. Se abre en el navegador (doble clic) y trae:

- una tarjeta por alternativa (A y B copiables por separado, la eleccion sigue
  siendo tuya),
- el PNG que acompana al post ya visible en la tarjeta, con su nombre de
  fichero para arrastrarlo desde la carpeta,
- boton **Copiar** que se lleva el texto del tuit al portapapeles,
- el conteo de caracteres RECALCULADO en Python (no el que declara el
  redactor): en verde si cabe, en rojo si se pasa de 280,
- los avisos arriba: el banner de datos sin verificar si `estado_datos.txt`
  no estaba limpio, y la lista de secciones que el redactor dejo sin escribir.

Para que esto se pueda parsear, el formato de `borradores_posts.md` es ahora un
contrato fijo (seccion `## `, linea `IMAGEN:` y cada alternativa dentro de un
bloque cercado ```post). Vive en `borradores_prompt.md`: si se toca ahi, hay
que tocar el parser de `cola_posts.py`. Si el redactor se sale del formato, la
pagina sale vacia y lo dice — no falla en silencio.

Los borradores de la w18 de 2025 son del formato viejo: no generan tarjetas.

## Nivel 3 pendiente (publicador de cola aprobada)

API de X pay-per-use ($0.015/post, sin tier gratis desde feb-2026). Solo
publicaria lo que Luis haya aprobado. No construido: decidir tras las
primeras jornadas.
