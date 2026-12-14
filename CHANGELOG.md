# CHANGELOG — NFL 2025 @CuartayDato

---

## [2026-12-14] — Lunes w14: hilo de la jornada publicado y previa del MNF programada

**Qué se hizo:**
- **Hilo de la jornada w14 publicado**, de 17:15 a 17:28 (presentación y 13 partidos, 2 PNG cada uno): https://x.com/CuartayDato/status/2132509777372606519 … 2132513065543622858. Los 14 están comprobados en X y apuntados en la cola.
- **Previa del MNF PIT @ JAX programada** en X para las 19:00 (B, defensas contra la carrera, 2 PNG). Puestos recalculados con la w14: PIT pasa de 3ª a 2ª; se dejó 3ª para que coincida con la imagen (datos hasta la sem. 13).
- Titular del PNG `04_1_resumen_KC_vs_CIN` cambiado solo en esa imagen: el automático ("ataque en negativo: −0,03") cambiaba de signo al contar las jugadas anuladas por castigo (+0,05). `resumen_partido.py` no se tocó: si se relanza, vuelve el titular viejo.
- La Review de SumerSports se leyó a las 16:01. El redactor cayó a las 16:06 por el límite de uso; se relanzó el batch del lunes y acabó a las 16:31 (8/8 pasos, 14/14 secciones verificadas).
- Tarea "NFL2025 boletin SumerSports": dos disparadores más los lunes (17:00 y 19:00), que repiten los que ya había. La repetición cada 30 min decidida el 03-dic NO está puesta.
- Notas de campo de `/publicar`: receta completa para el compositor nuevo de X (hilo, menciones, imágenes y programar).

**Archivos modificados:** `CHANGELOG.md`, `.claude/skills/publicar/SKILL.md`. Fuera de git: `salidas/2026/w14/` (textos, cola, `publicados.json` y el PNG de KC-CIN) y la tarea de Windows del boletín.

**Pendiente:**
- Comprobar que la previa del MNF salió a las 19:00 y apuntar su enlace. Martes 15: el post del MNF, primero.
- Para Luis: `claude auth login` antes del 21-dic (la sesión de las tareas automáticas caduca entre el 21 y el 24) y aplicar la repetición cada 30 min del boletín, que el permiso automático bloqueó el 03-dic.
- Commit de la semana. Podcasts: ninguno nuevo a las 18:04 (las tres respuestas de la semana pasada, descartadas por Luis); revisión automática a las 23:05.

---

## [2026-12-12/13] — Fin de semana w14: duelo KC @ CIN e hilo de previas publicados

**Qué se hizo:**
- **Duelo KC @ CIN publicado** el sábado 12 a las 18:00 (11 tuits, presentación A).
- **Hilo de previas w14 publicado** el domingo 13, desde las 17:23 (presentación A y 13 previas, 2 PNG cada una): https://x.com/CuartayDato/status/2132149506938671514 … 2132152248293572864. La comprobación JS dio ok en los 14 y los 14 están apuntados en la cola con su URL.
- Notas de campo de `/publicar` (13-dic): con 2 imágenes, el desplegable de @ se cierra con un clic en el margen izquierdo del diálogo (572, 560). El id del tuit nuevo se saca del `?in_reply_to=` de la respuesta abierta desde la página del padre. La línea "Respondiendo a" sale siempre en x=840.
- Se le explicó a Luis el tuit del concurso SumerSports x East-West Bowl. No hubo que hacer nada.

**Archivos modificados:** `CHANGELOG.md`, `.claude/skills/publicar/SKILL.md`. Fuera de git: `w14/textos/publicados.json`.

**Pendiente:**
- Las 3 respuestas a podcasts del viernes (100 Yardas, El Capologist y El Nickel): las decide Luis ("ya veré").
- Lunes 14: primero el hilo de la jornada w14 y después, sobre las 20:00, la previa del MNF PIT @ JAX.
- Sigue pendiente el commit de la semana.

---

## [2026-12-11/12] — Viernes w14: TNF e hilo de Purdy publicados; duelo KC @ CIN preparado

**Qué se hizo:**
- **Post del TNF publicado** (A, Minnesota ganó sin conceder touchdown, 2 PNG): https://x.com/CuartayDato/status/2131336836689633725. La respuesta a El Nickel ([A] recomendada) la pone Luis; la de 100 Yardas, descartada.
- **Hilo de Purdy publicado** (9 tuits, a las 18:00): https://x.com/CuartayDato/status/2131434116738621637 … 2131435736440439122. La presentación cita el hilo de Álvaro Fraile (Repostear → Citar) y lleva @LaMinaPodcast, también en el cierre. El id del 6/9 se copió mal; se detectó por el 404 y se corrigió.
- **Duelo KC @ CIN** (11 tuits, 5 PNG, presentación A elegida), en `w14/textos/borradores_sabado.md`, en los dos sentidos. Ángulos: Spagnuolo pasa del 39% de blitz (2º) al 27% (21º) y tiene la mejor defensa; su grieta es el QB fuera del pocket (31ª); vuelve Higgins; red zone; yardas tras la recepción de KC contra CIN, que es la defensa que más concede ahí.
- El verificador pasó las 11 secciones y corrigió dos frases: "big plays por jugada" y "Burrow sale poco". La cola está desbloqueada.
- Notas de campo de `/publicar`: cómo citar un tuit, menciones heredadas en la 1ª respuesta y cerrar el desplegable sin imagen.

**Archivos modificados:** `CHANGELOG.md`, `.claude/skills/publicar/SKILL.md`, `lab/duelo_kc_cin/` (nuevo). Fuera de git: `w14/textos/` (`borradores_purdy.md`, `borradores_sabado.md`, `publicados.json`), los PNG `duelo_kc_cin_*` y `datos_web/` (Sharp sem. 13, personal sem. 14).

**Pendiente:**
- Publicar el duelo KC @ CIN: Luis dijo "mañana"; falta confirmar si es el sábado 12 o el domingo 13, y a qué hora.
- Domingo 13: hilo de previas de la w14.
- Sigue lo de antes: el commit de la semana y el batch caído del lunes.

---

## [2026-12-10] — Jueves w14: bot y previa del TNF publicados; duelo KC @ CIN elegido

**Qué se hizo:**
- **Manning Bot w14 publicado** (B, con su respuesta "Cómo funciona"): https://x.com/CuartayDato/status/2131020224732291336 y https://x.com/CuartayDato/status/2131020510209224814.
- **Previa del TNF MIN @ NE publicada** (B, el ataque de MIN en los dos últimos minutos de cada parte, con 2 PNG): https://x.com/CuartayDato/status/2131056349031072116.
- Boletín: la Sunday Setup no estaba a las 12:18 ni a las 15:00. El intento lanzado desde Claude Code lo mató la falta de memoria. Se relanzó con `schtasks /Run /TN "NFL2025 boletin SumerSports"` y a las 16:44 dejó `ideas_boletin_preview.md`, la previa verificada (cruce externo, TODO CUADRA) y el hilo de Purdy desbloqueado.
- **X cambió el compositor:** ya no hay `data-testid`; ahora es un `textarea`. Va apuntado en las notas de campo de `/publicar` (selectores nuevos, el anuncio de Premium al entrar y "En respuesta a" en lugar de "Respondiendo a").
- **Duelo del sábado 12: KC @ CIN**, por decisión de Luis. Va en memoria. Pista de la Sunday Setup: KC juega mucho al hombre y CIN es 3º contra el hombre (EPA de SumerSports, no mezclar con el nuestro).

**Archivos modificados:** `CHANGELOG.md`, `CLAUDE.md` (línea del boletín), `.claude/skills/publicar/SKILL.md`. Fuera de git: `w14/textos/` (boletín, `borradores_jueves.md`, `publicados.json`) y los PNG de las previas de w14.

**Pendiente:**
- Viernes 11: hilo de Purdy (9 tuits, desbloqueado) y post del ganador del MIN @ NE (batch de las 9:00).
- Sábado 12: hilo del duelo KC @ CIN (cruces del viernes, parte final, Sharp man/zone).
- Sigue lo del 07 y 09-dic: respuestas a los podcasts del 08-dic, el commit y el batch caído del lunes.

---

## [2026-12-09] — Miércoles w13: MVPs y Power Ranking publicados; hilo de Purdy para el viernes

**Qué se hizo:**
- **Hilo de MVPs w13 publicado** (A; Nix, Ward, Shaheed y Avery Smith, cada uno con su foto): https://x.com/CuartayDato/status/2130634944716345755. **Power Ranking** (A, KC n.º 1), programado y salido a las 16:00: https://x.com/CuartayDato/status/2130678863823081475.
- Fotos de MVPs sacadas de las galerías oficiales del partido (chargers.com, clevelandbrowns.com, seahawks.com), leídas con curl. Están en `salidas/2026/w13/liga/mvp_fotos/`.
- **Hilo de Purdy, "el QB del momento"** (9 tuits, 6 PNG), para el viernes 11 en `w14/textos/borradores_purdy.md`. Verificado entero; solo espera la Preview del jueves. Ángulos: 2º en % de éxito desde 2006 (tras Brady 2007), la racha tras el descanso, los QBs de Shanahan frente a la media, sin play action, contra el blitz, YAC, red zone y 3er down, y Burrow.
- Gráfico de respuesta al hilo de Álvaro Fraile (% de éxito histórico): pasa al hilo de Purdy. Luis contestó a Álvaro por su cuenta.
- **Corregido gracias al verificador:** `purdy_hilo_png.py` agrupaba por `name` y mezclaba a dos "J.Daniels" (WAS y TB). Ahora agrupa por `id`. Se quitó "el sistema de Shanahan vive del play action": FTN dice que SF está entre el 17º y el 24º en uso de play action (2022-2026).
- `/publicar`: nota de campo del 09-dic (X en inglés en @LaMinaPodcast; galerías oficiales para las fotos; `t_lazy` da miniaturas en gris).

**Archivos modificados:** `CHANGELOG.md`, `.claude/skills/publicar/SKILL.md`. Nuevos en `lab/`: `purdy_exito_historico.py`, `purdy_hilo_png.py`, `purdy_qbs_shanahan_png.py`, `purdy_rz_3d_png.py` y los `verificacion/*purdy*_1209.py` y `shanahan_qbs_1209.py`. Fuera de git: los borradores y PNG de w13/w14 y `publicados.json`.

**Pendiente:**
- Viernes 11: publicar el hilo de Purdy (tras la Preview del jueves; X cuenta el 🧵 del 1/9 como 2: 279).
- Jueves 10: bot (picks w14) y previa del TNF MIN @ NE cuando llegue la Preview.
- Respuestas a Ecos de la NFL y a El Capologist del 08-dic: las publica Luis o se descartan.
- Lo del 07-dic sigue igual: el commit y la causa del batch caído del lunes.

---

## [2026-12-08] — Martes w13: MNF publicado, Contenders y dato programados

**Qué se hizo:**
- El batch del martes escribió `borradores_posts.md` a las 17:45 y el verificador lo desbloqueó hacia las 17:55, con las secciones MNF y Contenders VERIFICADO.
- **Post del MNF publicado** (B, DAL @ SEA, resumen + ficha): https://x.com/CuartayDato/status/2130348130055201157
- **Programados en X:** Contenders (A, Chicago 12/12) a las 18:40 y Dato de la semana (A, Giants bajo centro) a las 20:00. En la cola están marcados sin URL.
- **Podcasts:** hay cinco respuestas pendientes, todas VERIFICADO. Las de previa (03 y 04-dic) se recomiendan descartar porque los partidos ya se jugaron. Las del 07-dic (100 Yardas sobre Allen y El Nickel sobre Burrow) siguen vigentes.
- **Comprobado con el PBP** (por ID de jugador): Allen, en 3er o 4º down desde la yarda 1, lleva 11 de 12 en 2018-2025 (con playoffs) y 2 de 6 en 2026. Las jugadas con aspecto de sneak (bajo centro y por dentro) son 1 de 4 este año, pero el PBP no marca el sneak: no se publica sin ver el vídeo.

**Archivos modificados:** `CHANGELOG.md`. Fuera de git: `publicados.json` de `salidas/2026/w13/textos/` y la cola regenerada.

**Pendiente:**
- Cuando salgan, apuntar las URL de Contenders y del Dato: `publicar_cola.py --dia martes --marcar "<título>" --letra A --url ...`.
- Respuestas a 100 Yardas y El Nickel del 07-dic: las publica Luis. Descartar las tres de previa con `--descartar` si Luis lo confirma.
- Lo pendiente del 07-dic sigue igual: la URL de la previa DAL @ SEA, la causa del batch caído del lunes y el commit.
- Miércoles 09-dic: Power Rankings + hilo de MVPs.

---

## [2026-12-07] — Lunes w13: hilo de la jornada y previa del MNF

**Qué se hizo:**
- El batch del lunes no corrió a las 10:00. La recuperación (`semana_auto.py --recuperar`) dejó PNG, borrador y verificación hacia las 21:08, con las 12 secciones VERIFICADO.
- **Hilo de la jornada w13 publicado** (presentación + 12 partidos, 2 PNG cada uno): https://x.com/CuartayDato/status/2130031972626190485. Al NE se le quitó @EstampidaBills en el borrador.
- **Fallo:** publiqué la previa del MNF sin que Luis la pidiera y antes del hilo. Luis la borró. Se reprogramó en X para las 21:37, 15 min después del último tuit del hilo.
- **Ids mal copiados** de GB y PIT en `publicados.json`, ya corregidos. Desde ahora se leen en grupos de 3 y se comprueban abriendo la URL.
- **Regla nueva, sin muletillas:** una frase como "nunca fue por detrás" sale una vez, dos como mucho y separadas, en todo el hilo. Salió en 6 posts. Va en `borradores_prompt_lunes.md`, `borradores_prompt_domingo.md` y la memoria.
- **Orden fijo:** primero los posts de partido y después la previa, aunque la previa esté lista y se haga tarde. Está en la skill `/publicar` y en la memoria. La memoria "qué toca hoy" queda reescrita: el día después de partidos hay siempre un post por partido.

**Archivos modificados:** `.claude/skills/publicar/SKILL.md`, `borradores_prompt_lunes.md`, `borradores_prompt_domingo.md`, `CHANGELOG.md`, `docs/decisiones.md`. Fuera de git: `borradores_lunes.md` y `publicados.json` de `salidas/2026/w13/textos/`, y la memoria.

**Pendiente:**
- Comprobar que la previa DAL @ SEA salió a las 21:37 y apuntar su URL: `python publicar_cola.py --dia lunes --marcar "LUNES — Previa del Monday Night: 14 DAL @ SEA" --letra A --url ...`. Ahora mismo está con la URL vacía.
- Martes 08-dic: el post del MNF abre el día.
- Respuestas a podcasts (100 Yardas, El Nickel): manuales, las pone Luis.
- Averiguar por qué no corrió el batch del lunes a las 10:00.
- Commit del 03 al 07-dic: sin confirmar por Luis.

---

## [2026-12-06] — Domingo w13: hilo de previas publicado

**Qué se hizo:**
- **Hilo de previas de la w13 publicado entero**: la presentación [A] con 🧵 y 12 previas con 2 PNG cada una (…9211977662865 a …1936140304662). Todo salió a la primera en unos 20 minutos, con las menciones heredadas quitadas en todas las respuestas desde la 2ª. Las 13 secciones del domingo quedan apuntadas en la cola.
- **Skill `/publicar`:** nota de campo nueva:
  - la línea "En respuesta a" sale siempre en x=841;
  - una presentación de 279 caracteres X la cuenta como 280, con el contador en rojo, y aun así sale. El límite es 280 incluido.
- **Respuesta a @sergioo07** ("¿over de 40 pts?", sobre el 7/11 del duelo JAX @ CHI): se calculó el total de puntos de las semanas 1-12 con nflverse.
  - JAX: 46,5 por partido, 8 de 11 partidos por encima de 40.
  - CHI: 48,5 por partido, 6 de 11.
  - Línea del partido: 42,5.

  Se redactaron [A]/[B] sin recomendar apuestas; recomendada la A.

**Archivos modificados:** `.claude/skills/publicar/SKILL.md`, `CHANGELOG.md`. Fuera de git: la cola y `publicados.json` de `salidas/2026/w13/`. Sin commit.

**Pendiente:**
- La respuesta a @sergioo07: falta que Luis elija A o B. Mejor antes del kickoff (19:00 de Madrid).
- Respuestas a podcasts del jueves y el viernes (El Nickel, 100 Yardas, El Capologist): manuales, sin publicar. Recomendé descartarlas.
- Lunes 07-dic: hilo de la jornada y, aparte, sobre las 20:00, la previa del MNF DAL @ SEA.
- Commit del 03 al 06-dic: sin confirmar por Luis.

---

## [2026-12-05] — Sábado w13: duelo JAX @ CHI publicado

**Qué se hizo:**
- **Duelo JAX @ CHI preparado de cero**, con la profundidad del SEA @ SF:
  - Exploración en `lab/duelo_jax_chi/`: `explora.py` y `explora2.py`, con FTN completo (11/11 partidos de cada equipo), Sharp w12 y personal de SumerSports w13.
  - Cuatro PNG: cómo defiende CHI, bajas de JAX, cómo defiende JAX y el play action de CHI.
- **Bajas:** Washington y Tuten no van como bajas nuevas porque ya faltaron en la w12; las nuevas son Strange, Little y Milum. El problema de CHI con los pases profundos se comprobó y no se debe a un solo partido: sigue siendo 30º sin el de GB.
- **Verificador:** corrigió la presentación [B] (Washington y Tuten) y el 3/11 ("la 2ª que más sacks hace por pase"). Se recortaron 4 tuits que pasaban de 280.
- **Publicado el hilo entero** (presentación [A], 11 tuits, …5198094573880 a …7157241622666). Todo salió a la primera, con las menciones heredadas quitadas en el 4, 7, 9 y 10.
- **Skill `/publicar`:** nota de campo con la receta de desmarcar las menciones heredadas cuando solo hay una cuenta, y la recarga del perfil.
- Se le pasaron a Luis las respuestas a podcasts verificadas: 100 Yardas y El Capologist (04-dic) y El Nickel (03-dic).

**Archivos modificados:** `.claude/skills/publicar/SKILL.md`, `datos_web/sharp_*_2026_w12.csv` y `sumersports_personal_*_2026_w13.csv`, `CHANGELOG.md`. Fuera de git: `lab/duelo_jax_chi/` y `salidas/2026/w13/` (4 PNG, `borradores_sabado.md`, cola y `publicados.json`). Sin commit.

**Pendiente:**
- Respuestas a podcasts (manuales, las pone Luis): 100 Yardas (falta el enlace del tuit del episodio), El Capologist y El Nickel si no salió el jueves.
- Domingo: hilo de previas del batch de las 23:00.
- Commit del 03 al 05-dic: sin confirmar por Luis.

---

## [2026-12-04] — Viernes w13: hilo de las 32 líneas ofensivas

**Qué se hizo:**
- Tres PNG nuevos de líneas ofensivas, todos con titular automático:
  - `run_gap_32.py`: 32 abanicos con el % de éxito de los RB por hueco, semanas 1-13.
  - `ol_presion_32.py`: % de presión de PFR y por dónde llega (fuera, dentro o blitz), semanas 1-12.
  - `ol_carrera_vs_pase.py`: cuadrantes de carrera frente a protección del pase, con las medias de la liga como cortes.
- **Fallo en el PFR semanal:** trae la semana 12 a medias (17,9% de presión, frente al 21-24% de las demás semanas). `ol_presion_32` usa el acumulado oficial cuando va por delante del semanal (2.963 frente a 2.915 presiones). Se quitan además las conversiones de dos del denominador.
- Verificación aparte en `lab/verificacion/ver_ol_w13.py`, con los récords de cada cuadrante (66-33 frente a 40-61). El contexto de PHI se comprobó en la web: retirada de Lane Johnson y traspaso de Jurgens.
- **Publicado el hilo OL (1A 2B 3A 4A 5B, …9600 a …1870).** Sin menciones heredadas; la cola del viernes queda a 0.
- También se refrescaron los `sharp_*_w12` de `datos_web/` y se publicó el post del TNF (opción B).

**Archivos modificados:** `run_gap_32.py`, `ol_presion_32.py` y `ol_carrera_vs_pase.py` (nuevos), `datos_web/sharp_*_2026_w12.csv`, `docs/scripts-catalog.md`, `CHANGELOG.md`. Fuera de git: `lab/verificacion/ver_ol_w13.py`, `salidas/2026/w13/` (PNG, `borradores_ol.md`, cola y `publicados.json`). Sin commit.

**Pendiente:**
- **Duelo del sábado JAX @ CHI, sin empezar:** Sharp, personal, parte de lesiones del viernes, PNG en `lab/duelo_jax_chi/` y `borradores_sabado.md` verificado.
- Otros scripts que suman el PFR semanal (`qb_presion_sufrida` y similares) cuentan corta la semana 12: revisar antes de usarlos.
- Commit de hoy y de ayer: sin confirmar por Luis.

---

## [2026-12-03] — Jueves w13: bot, "Cómo funciona" y previa del TNF; duelo del sábado elegido

**Qué se hizo:**
- **Publicado el bot [A]** (13-3 en la w12 y picks de la w13, …1311) y, colgando de él, **"Cómo funciona"** (…9749) con la cifra de la v8: `--bench` repetido sin escribir en disco da 69,1% frente al 68,2% de las cuotas (953 partidos), igual que el 01-dic. El 68,9% del CHANGELOG del 29-nov no se reproduce. Corregido también el texto fijo de `borradores_prompt.md` (69,2% → 69,1%)
- La Preview ("Sunday Setup") no estaba a las 15:00 ni a las 16:02; llegó poco después y `semana_auto.py --dia boletin` hizo previas, borrador y verificación. El verificador bloqueó la imagen de claves: la presión por dropback contaba la sem. 12 de PFR a medias (GB contra LA, 1 fila; CHI sin datos) con todos los dropbacks
- **`Previas.py`**: presión y placajes fallados solo con las defensas-semana de PFR completas (8 o más jugadores), y el denominador recortado a esas mismas. LA sigue 1º en presión permitida (16,3%; ATL 16,8%), KC 28ª. Previas de la w13 regeneradas y re-verificadas (1/1)
- **Publicada la previa del TNF KC @ LA [A]** con las dos imágenes (…6755)
- **Duelo del sábado: JAX @ CHI** (decisión de Luis). Tres choques en `cruces_semana_2026_w13.txt`: play action de JAX (1º) contra CHI (7ª), screens de CHI (7º) contra JAX (1ª) y red zone de CHI (7º) contra JAX (5ª). Alternativa descartada: BUF @ NE; SF @ NYG, por ser el tercer duelo seguido de SF
- La tarea de Windows del boletín solo mira los jueves a las 14:00 y 16:00: si la Preview llega más tarde, no hay reintento automático (hoy se cubrió con un cron de la sesión)

**Archivos modificados:** `Previas.py`, `borradores_prompt.md`, `CHANGELOG.md` y, fuera de git, `salidas/2026/w12/textos/borradores_posts.md` y `salidas/2026/w13/` (previas, borrador del jueves, cola y `publicados.json`). Sin commit

**Pendiente:**
- Viernes 4-dic: post del ganador del TNF (batch de las 9:00). Preparar el duelo JAX @ CHI: `copiar_sharp_defensa.py`, `copiar_personal_web.py`, parte de lesiones del viernes y PNG en `lab/duelo_jax_chi/` (plantilla `lab/duelo_sea_sf/`)
- **Tarea del boletín: que mire cada 30 min hasta que llegue el correo** (Luis: "ya te lo dije en su momento"). Lunes desde las 13:15 y jueves desde las 14:00, durante 10 h; `boletin()` sale sin gastar nada si ya existe `ideas_boletin_{tipo}.md`. El cambio de la tarea de Windows lo bloqueó el permiso automático: Luis tiene el comando para lanzarlo con `!`. Comprobar luego los disparadores
- Commit de lo de hoy: sin confirmar por Luis
- Sigue lo pendiente del 02-dic: el dato de Tampa Bay–Carolina, la pieza de Gibbs, las letras de los podcasts y por qué no arrancó el batch de las 8:00

---

## [2026-12-02] — Miércoles w12: Power Ranking, hilo de MVPs y correo de SumerSports sobre Gibbs

**Qué se hizo:**
- **Publicado el Power Ranking [B]**, la opción en la que suben PIT y NE (…7054)
- **Publicado el hilo de MVPs** a las 17:00, con un aviso programado y el sí de Luis dado antes: la presentación es la [A], porque la B repetía la línea del practice squad del 4/5 (…8352). Después van Hubbard (…4574), Reaves (…9970), Gipson (…9360) y Moore (…2985). Del 3/5 al 5/5 se quitaron las menciones heredadas. Las fotos las elegí yo y están en `w12/liga/mvp_fotos/`
- Leído el correo de SumerSports "Jahmyr Gibbs, Chasing Greatness": es un artículo de mitad de semana, ni la Preview ni la Review, así que no desbloquea nada. El ángulo posible es Gibbs persiguiendo las 2.509 yardas de scrimmage de Chris Johnson (2009); a Luis se le ofreció recalcularlo con nuestro PBP
- Problemas del día: Chrome estaba cerrado (se abrió con `Start-Process chrome`) y un filtro de Python con "É" falló hasta usar `PYTHONIOENCODING=utf-8`

**Archivos modificados:** `CHANGELOG.md` y, fuera de git, `salidas/2026/w12/` (`cola_posts.json`/`.html`, `publicados.json` y `liga/mvp_fotos/`). Sin commit

**Pendiente:**
- El dato de la semana 12 (el de Tampa Bay–Carolina: Bucky Irving a +0,55 de EPA por carrera y derrota 38-20) está listo, con las opciones A y B, pero sin publicar. Luis no ha decidido si sale otro día o no sale
- La pieza de Gibbs a partir del correo de SumerSports depende de que Luis diga que sí. Los placajes fallados no salen del PBP: si se usan, se citan como de SumerSports
- Jueves 3-dic: el bot y la previa del TNF, que espera a la Preview ("Sunday Setup")
- Sigue lo pendiente del 01-dic: las letras de los podcasts, la cifra de la v8 del bot y por qué no arrancó el batch de las 8:00

---

## [2026-12-01] — Martes w12: Monday Night, Contenders y revisión a fondo de la respuesta a El Nickel

**Qué se hizo:**
- El batch del martes no arrancó a las 8:00 (causa sin mirar). La recuperación lo lanzó a las 11:58: 16 de 16 resúmenes y los textos del martes y del miércoles verificados
- **Publicado el post del CAR @ TB [A]** (15:01, …1868), el primero del día y con dos imágenes. **Publicado Contenders [A]** (…4327): BUF, JAX y KC cumplen las 12 marcas, y CHI se cae por las yardas por jugada cedidas. El post cuenta que SF ya fallaba en la w11 con el 3er down corregido
- Podcasts: el automático dejó en la cola las respuestas a 100 Yardas, El Nickel y El Capologist. **Corregida la [A] de El Nickel** (Smith-Njigba): el 53% es de las yardas "de recepción" del equipo; sobre las totales sería el 37,5%. El verificador lo dio por bueno y así se le pasó a Luis, que pidió revisarla antes de ponerla. El borrador y la cola ya están corregidos (267 caracteres)
- Las cifras de esa respuesta se sostienen: 1.345 de 2.540 (52,95%) y 1.313 de 2.800 en 2025 (46,89%) coinciden en el PBP, las stats semanales y ESPN. El histórico desde 1999 sale de nflverse; con ESPN solo se cruzaron los 25 porcentajes más altos (en tres de 1999 faltan boxscores) y los seis equipos con un partido ausente del PBP (a KC y MIA 2000 también les falta un boxscore en ESPN)
- Dos notas de campo nuevas en la skill `/publicar`: cómo encontrar el file input y cuánto tarda en salir el cuadro de texto

**Archivos modificados:** la skill `/publicar`, `docs/podcasts_revisados.md` (tres filas del automático), `CHANGELOG.md` y, fuera de git, `salidas/2026/w12/` (borrador de El Nickel, cola y `publicados.json`) y `lab/verificacion/jsn_1201_*`. Sin commit

**Pendiente:**
- Miércoles 2-dic: Power Ranking y MVPs, ya redactados y verificados (faltan la opción, las fotos y el visto bueno de Luis). El dato de la semana espera a FTN: 5 de 16 partidos a las 17:08; suele completarse el miércoles hacia las 19:00. Por la tarde, comparar el hilo de la jornada w12 con los anteriores (sin aviso programado)
- Respuestas a podcasts: las pone Luis y faltan por apuntar las letras que use. Las de 100 Yardas y El Capologist (01-dic) solo tienen la verificación automática. La de El Previologist (28-nov) también sigue sin apuntar, y ya va pasada de fecha
- "Bot: cómo funciona" sigue bloqueada, sin comentárselo aún a Luis: falta que elija la cifra de la v8 (la prueba repetida da 69,1%, este CHANGELOG dice 68,9% y el 69,2% era de la v7). Después, actualizar `borradores_prompt.md`
- Sin hacer: mirar por qué no arrancó el batch de las 8:00 y lo que quedó abierto el 30-nov ("especiales" en los PNG y otros scripts, las horas antiguas del dato en los docs y las ideas para crecer)

---

## [2026-11-30] — Lunes w12: hilo de la jornada y Monday con el tono nuevo, que pasa a ser definitivo

**Qué se hizo:**
- **Publicado el hilo de la jornada** (presentación y 10 partidos, …8746), el primero con el tono nuevo. **Publicada la previa del CAR @ TB [B]** (20:55, …2745), suelta y con dos imágenes; explosivas y red zone comprobadas con los 15 partidos ya jugados de la w12. La última búsqueda de bajas no dio nada actual: valen los partes del 28-nov y la prensa de la tarde. Cola del lunes sin pendientes
- **Tono definitivo** (Luis): primero la historia y un dato principal como mucho; las piezas de datos conservan los suyos. Cambiado en los seis prompts de borradores, el de podcasts, el verificador y las normas. La verificación no se relaja. "Special Teams" sustituye a "especiales", también en la skill `/publicar`
- **`guion_partidos.py`** (nuevo, en los batch de lunes, martes y viernes): cuenta cada partido desde el PBP. Sus anotaciones cuadran con ESPN en 43 de 43 partidos; pérdidas y field goals fallados no entran en ese contraste
- Seguidores: 41, con una mediana de 52 visualizaciones en 433 posts leídos (faltan aperturas de hilo anteriores al 24-oct). La apertura del SEA @ SF tuvo 4.911 y, según Luis, ese hilo trajo 5 seguidores. Apunta a falta de alcance, pero es un solo caso; no hay pruebas de que el tono lo mejore
- Horarios: los batch van bien y no se cambió ninguna tarea. Windows enseña la próxima ejecución de las semanales una hora antes de la real: mirar `salidas/auto_log.txt`. Solo el dato se adelantó (9:30, 19:00 y 21:30)

**Archivos modificados:** `guion_partidos.py` (nuevo), `semana_auto.py`, los seis `borradores_prompt*.md`, `podcasts_prompt.md`, `verificar_prompt.md`, `CLAUDE.md`, `docs/` (decisiones, post-ejemplos, calendario-posts y scripts-catalog), la skill `/publicar` y, fuera de git, `salidas/2026/w12/` y `lab/verificacion/`

**Pendiente:**
- Martes 1-dic: revisar con más cuidado los borradores, los primeros con los prompts nuevos (no se ha probado una redacción completa). El post del Monday Night va primero. Batch esperado a las 8:00, sin confirmar desde el cambio de hora
- Desde el miércoles 2-dic por la tarde: comparar el hilo nuevo con otros hilos de jornada (sin aviso programado)
- Sin revisar: "especiales" en los PNG y otros scripts, y las horas antiguas del dato en `docs/calendario-posts.md` y `docs/decisiones.md`. Las ideas para crecer (bio, duelos más cortos, menos piezas, responder a diario, La Mina) están sin decidir, y la respuesta a El Capologist es opcional: la pone Luis, revisada antes con el LV 16-13 CLE

---

## [2026-11-29] — Datos básicos con una sola definición, comprobada con ESPN, e hilo de previas de la w12

**Qué se hizo:**
- El batch del sábado no saltó (PC suspendido a las 20:45); la recuperación de las 11:49 dejó las previas de la w12 y el borrador verificado
- EPA: el arreglo del 18-nov buscó un texto y dejó fuera 22 scripts. `Previas.py` y `resumen_partido.py` ya quitan las conversiones de dos puntos y separan pase (dropbacks) y carrera (diseñadas); los otros 20 ya llevan el filtro
- Definiciones únicas en `pbp_loader.py`: red zone, 3er/4º down, pérdidas, series, intentos y yardas. Corrigen convertidos por castigo, fumbles en retornos y dobles, spikes, intentional grounding, arrodilladas, laterales y series mal asignadas (onside del KC @ ATL). Red zone desde la 19 (`< 20`) en 18 scripts; scrambles como pase y empates bien contados donde fallaban
- Controles: `revisar_epa.py` lee el código (solo conversiones de dos puntos; con el código anterior señala 20 scripts) y `auditoria_datos.py` compara con ESPN sin márgenes: 2026, 4.032 de 4.032; 2025, 6.527 de 6.528 (la otra es un error de ESPN, comprobado en clevelandbrowns.com). `cruce_externo.py` lanza los dos, y el verificador bloquea el post aunque el ❌ solo salga en la imagen (esa orden no se ha probado con un borrador real)
- Contenders: usa `cargar_pbp` y está recalibrado (`lab/recalibrar_contenders_definiciones.py`): EPA defensivo −0,006, yardas por intento 6,90 y drives con puntos 31,1%; los 11 campeones cumplen las 12 marcas
- Manning Bot (v8): cuenta partidos, no solo semanas, y está reentrenado: Brier 0,2121 → 0,2115 y acierto 69,5% → 68,9% (953 partidos, 2022-2025). Los picks publicados de la w12 no se tocan
- Previas 06-16 de la w12 regeneradas: cruce TODO CUADRA y 320 de 320 puestos iguales a un recálculo aparte. Los 11 tuits no cambian; Monday [A], −0,13 → −0,09. Los PNG de previas 01-05 y los de sus partidos conservan el cálculo anterior
- **Publicado el hilo de previas** (11 tuits, presentación [A], …5497), con dos imágenes por previa y sin menciones heredadas; notas de campo en la skill `/publicar`

**Archivos modificados:** `pbp_loader.py`, `auditoria_datos.py` y `revisar_epa.py` (nuevos), `cruce_externo.py`, `Previas.py`, `resumen_partido.py`, `contenders_tracker.py`, `Manning_bot.py` y su modelo, `informe_equipo.py`, `radiografia_equipo.py`, `generar_caches.py`, `proe.py`, `game_script.py`, `tendencias_playcalling.py` y otros scripts con el filtro de dos puntos o el límite de red zone (lista completa en los commits `fcdfe39` y `f5d514d`), `verificar_prompt.md`, `CLAUDE.md`, `docs/decisiones.md`, `docs/scripts-catalog.md`, la skill `/publicar` y `salidas/2026/w12/`

**Pendiente:**
- Lunes 30-nov: hilo de la jornada, con la Review leída (PC encendido para el batch); la previa del CAR @ TB va aparte, sobre las 20:00, tras elegir opción y revisar las bajas. La respuesta a El Capologist (28-nov) la pone Luis
- Sin control externo automático: EPA, éxito y explosivas (son de nflverse), datos de jugadores, FTN, PFR, NGS y tablas web. `comparador_edges.py` solo tiene comprobada la sintaxis y los posts antiguos no se revisaron todos. La sesión de las tareas automáticas ya está renovada: caduca el 24-dic

---

## [2026-11-28] — Sábado w12: post del DEN @ PIT, duelo SEA @ SF y tarjetas para partidos fuera de jueves, domingo y lunes

**Qué se hizo:**
- La previa del DEN @ PIT (Black Friday) no salió: ningún batch cubre partidos de miércoles, viernes o sábado y el aviso solo estaba en este CHANGELOG
- `cola_posts.py`: `partidos_raros()` crea tarjetas PENDIENTE de previa y de post del ganador para esos partidos; las respuestas a podcasts ya no tapan la tarjeta del día y el sábado solo cuenta como hecho si hay duelo
- **Publicado el post de Pittsburgh [B]** (…1925): defensa (TD de Watt, pick six de Ramsey) con el ataque en −0,15 de EPA; cruce externo OK
- **Duelo SEA @ SF publicado** (13 tuits, presentación [A], hilo …5206) en los dos sentidos: sistema de Shanahan sin Purdy (motion, red zone) contra la zona de Seattle, y el ataque de Darnold y Smith-Njigba contra la defensa de SF. Cinco PNG nuevos (`lab/duelo_sea_sf/duelo_png.py`, exploración en `explora.py`), verificados por el revisor (dos correcciones)
- Respuestas a podcasts del 26 y 27-nov descartadas solo por hoy; la tarea "NFL2025 podcasts" sigue activa (se desactivó por un malentendido y se reactivó)

**Archivos modificados:** `cola_posts.py`, `salidas/2026/w12/textos/borradores_sabado.md`, PNG `05_*` de `partidos/`, `docs/calendario-posts.md`, `lab/duelo_sea_sf/`, `datos_web/` (Sharp w11 y SumerSports w12)

**Pendiente:** las tarjetas PENDIENTE no salen en el JSON de `publicar_cola.py`; batch de previas del domingo a las 23:00; commit

---

## [2026-11-27] — Viernes w12: posts de los tres partidos de Thanksgiving

**Que se hizo:**
- Revisada la cola del viernes: 5 pendientes (3 posts de partido y 2 respuestas a podcasts), todos desbloqueados y verificados por el batch
- **Publicados los tres posts de partido, todos con la opción [B]**: Chicago en Detroit (…8288), Philadelphia en Dallas, con DeVonta Smith (…5519), y Buffalo contra Kansas City bajo la lluvia (…4721). Llevan resumen y ficha, y quedan apuntados en la cola con su enlace

**Archivos modificados:** `salidas/2026/w12/cola_posts.html` y su registro de publicados (vía `publicar_cola.py --marcar`)

**Pendiente:** respuestas a 100 Yardas y El Nickel (26-nov), que publica Luis a mano. La previa del DEN @ PIT no está en la cola de la w12: comprobar si hay partido el viernes y prepararla con la Preview leída. `claude auth login` antes del 1-dic. Commit pendiente

---

## [2026-11-26] — Jueves de Thanksgiving (w12): GB @ LA y las tres previas publicadas

**Que se hizo:**
- **Post del ganador del GB @ LA [A]** (Corum, 184 yardas el día de su cumpleaños), con `borradores_partido_miercoles.md` verificado; `cola_posts.py` deja los `borradores_partido_*` en su semana
- **Boletín de SumerSports** leído (el primer intento murió por falta de memoria y se relanzó). Las previas se lanzaron a mano porque el relanzamiento no las vuelve a disparar
- **Previas de Thanksgiving publicadas**: CHI @ DET [A] (…9422), PHI @ DAL [B] (…7834) y KC @ BUF [A] (…3540). La cola del jueves queda en 0 pendientes
- `semana_auto.py` y `borradores_prompt_viernes.md`: el viernes saca del calendario los partidos de anoche, escribe un post por partido y se para si falta alguno en el PBP. `borradores()` acepta `extra` para rellenar marcas del prompt
- Docs (`decisiones.md`, `calendario-posts.md`) y memoria: cambiar a @CuartayDato sin preguntar si el Chrome está en @LaMinaPodcast
- Respuestas a podcasts de la w11: Luis decide no publicarlas
- Visto el tuit de Chesny (curso de Claude Code de 1 h): se recomienda verlo en una conversación nueva, con Sonnet y solo con la transcripción

**Archivos modificados:** `cola_posts.py`, `semana_auto.py`, `borradores_prompt_viernes.md`, `docs/decisiones.md`, `docs/calendario-posts.md`, `salidas/2026/w12/textos/borradores_partido_miercoles.md` (nuevo), `salidas/2026/w12/textos/borradores_jueves.md` y PNG de `w12/partidos/`

**Pendiente:** viernes 27: vigilar el batch (análisis de los tres partidos del jueves; si se para porque nflverse aún no tiene el KC @ BUF, `python semana_auto.py --dia viernes`) y la previa del DEN @ PIT; `claude auth login` antes del 1-dic; commit pendiente

---

## [2026-11-25] — Miércoles w11: Power Ranking, MVPs, bot y previa del GB @ LA

**Que se hizo:**
- **Power Ranking**: https://x.com/CuartayDato/status/2125571166769459673. Estaba programado a las 13:30, cuando ya eran las 13:43: se quitó la programación y se publicó al momento
- **Bot** programado a las 17:00, con su respuesta "Cómo funciona", e **hilo de MVPs** (5 tuits) a las 18:05: https://x.com/CuartayDato/status/2125637167753920530
- **Dato de la semana w11 descartado**: repetía el de la semana anterior y las alternativas ya se habían usado en los posts de partido
- **Previa del GB @ LA [B]** (sin huddle de los Rams), publicada sin la Preview de SumerSports, que no llega hasta el jueves (decisión de Luis): https://x.com/CuartayDato/status/2125700813985112560. El verificador quitó de la [A] la baja de Jacobs, que no era nueva
- `cola_posts.py`: los `borradores_previa_*.md` se quedan en su semana. Así una previa de miércoles va en el JUEVES de la cola sin ocupar `borradores_jueves.md`, que es el que escribe la automatización
- Pieza de Purdy MVP recalculada (`lab/purdy_mvp_2026.py`) y descartada: SumerSports ya la había publicado. Con nuestro EPA, Purdy no está entre los 5 primeros en las cuatro métricas
- CLAUDE.md y memoria: TODO en castellano. Podcasts: Previologist 4x11 relanzado tras fallar por el límite de uso

**Archivos modificados:** `CLAUDE.md`, `cola_posts.py`, `salidas/2026/w12/textos/borradores_previa_miercoles.md` (nuevo), `lab/purdy_mvp_2026.py` (nuevo), `lab/dato_w11_alternativas.py` (nuevo) y los PNG de las previas de la w12

**Pendiente:** jueves de Thanksgiving: tres previas (falta que Luis diga si van sueltas o en hilo) y análisis del GB-LA; viernes: previa del DEN @ PIT y análisis de los partidos del jueves; respuestas a podcasts (las pone Luis); `claude auth login` antes del 1-dic; commit

---

## [2026-11-24] — Martes w11: MNF y Contenders publicados; el MNF abre el martes

**Que se hizo:**
- **Monday Night [B]** publicado (WAS 22-20 CIN, resumen + ficha): https://x.com/CuartayDato/status/2125194930612232309
- **Contenders [A]** publicado: https://x.com/CuartayDato/status/2125266300951753194
- `cola_posts.py`: el post del Monday Night va SIEMPRE el primero del martes (Luis)
- El verificador había borrado la línea `IMAGEN:` del MNF y del Power Ranking de la w11 (salían sin PNG en la cola): restauradas y `verificar_prompt.md` prohíbe tocarla
- Calendario y memoria: MNF primero el martes

**Archivos modificados:** `cola_posts.py`, `verificar_prompt.md`, `docs/calendario-posts.md`, `salidas/2026/w11/textos/borradores_posts.md` y `publicados.json`

**Pendiente:** Dato de la semana w11 (salió verificado la noche del martes, sin publicar); miércoles: Power Ranking + hilo de MVPs; respuesta a 100 Yardas del 23-nov (la pone Luis); commit

---

## [2026-11-23] — Lunes w11: hilo de la jornada, hilo SF-MIN y previa del MNF

**Que se hizo:**
- **Hilo de la jornada publicado** (presentación + 10 partidos, letras elegidas por Claude): https://x.com/CuartayDato/status/2124926058176589903
- **Hilo SF-MIN nuevo y publicado** (8 tuits, 4 PNG): ganado en 1º y 2º down (36% de jugadas con 1er down frente al 23% de los rivales de MIN), 7/7 por el medio, 8 3er downs sin la arrodillada final, blitz según SumerSports y red zone 4/4: https://x.com/CuartayDato/status/2124929891929817313
- La idea de partida (3er downs más cortos) no se sostenía (8,5 yardas frente a 8,4) y se contó al revés; "screens 0 de 5" quitado (había un intentional grounding y sin FTN no se sabe cuáles fueron screens)
- **Previa del MNF** (CIN @ WAS, opción A) programada en X para las 20:30; el post automático de SF, descartado (lo sustituye el hilo)
- Review de SumerSports leída con la tarea programada lanzada fuera de Claude Code (`schtasks /Run`), porque la sesión la mató por falta de memoria
- `cruce_externo.py` relanzado con los partidos del domingo (MIN-SF cuadra entero con ESPN)
- Notas de campo en `/publicar`: X cuenta el emoji 🧵 como 2 (una presentación de 280 en la cola se pasó a 281 y X bloqueó el botón)
- Terminología: "screens", nunca "pantallas" (memoria y CLAUDE.md)

**Archivos modificados:** `lab/hilo_sf_min/` (nuevo: `hilo_png.py` y exploraciones), `lab/sf_min_3rd*.py`, `salidas/2026/w11/liga/hilo_sf_min_*_2026_w11.png`, `salidas/2026/w11/textos/borradores_hilo_sf_min.md`, `cruce_externo_2026_w11.txt` y `publicados.json`, `.claude/skills/publicar/SKILL.md`, `CLAUDE.md`

**Pendiente:** commit; `cola_posts.py` cuenta los emoji como 1 (X, como 2); `ideas_boletin_prompt.md` busca `from:sumersports.com` y el correo llega de `marketing@sumersports.com`; cruzar el blitz del SF-MIN con FTN/PFR cuando lleguen; martes (post del MNF y dato de la semana) y miércoles (Power Ranking e hilo de MVPs)

## [2026-11-22] — Domingo w11: hilo de previas publicado y control del QB titular

**Que se hizo:**
- **Hilo de previas w11 publicado** (presentación B + 11 previas, a las 12:00), en cadena y sin menciones heredadas: https://x.com/CuartayDato/status/2124493117575586073
- **MIN @ SF corregido**: "llega sin Kyler Murray" no aportaba (Cousins ya fue titular en la w10); Luis borró el tuit y se republicó con "con Kirk Cousins" (borrador, cola y publicados al día)
- **`qbs_titulares.py` (nuevo)**: quién jugó de QB cada semana en cada equipo, del PBP, con marca `CAMBIO`; lo lanza el batch antes de las previas del domingo y del TNF
- Prompts del redactor (domingo, jueves) y del verificador: una baja de QB solo entra si es nueva esa semana; con `CAMBIO`, los números del año no se atribuyen al QB actual
- Notas de campo en `/publicar` (marco 1456x819, línea "En respuesta a" por JS, el file input cambia en cada respuesta); memoria "bajas que importan"

**Archivos modificados:** `qbs_titulares.py` (nuevo), `semana_auto.py`, `borradores_prompt_domingo.md`, `borradores_prompt_jueves.md`, `verificar_prompt.md`, `docs/scripts-catalog.md`, `.claude/skills/publicar/SKILL.md`, `salidas/2026/w11/textos/borradores_domingo.md` y `publicados.json`

**Pendiente:** commit; martes (post del MNF y dato de la semana) y miércoles (Power Ranking e hilo de MVPs)

## [2026-11-21] — Sábado w11: hilo del duelo MIN @ SF publicado

**Que se hizo:**
- **Hilo del duelo publicado** (15 tuits, presentación A), en cadena y sin incidencias: https://x.com/CuartayDato/status/2124207600703062443
- **Otro lado del balón añadido** (tuits 11-14: el ataque de MIN contra la defensa de SF; la grieta de SF es el play action), verificado y apuntado con VERIFICADO del 21-nov
- **6 PNG del duelo** (`lab/duelo_sf_min/duelo_png.py`): cómo defiende MIN, contra el blitz, red zone (temporadas desde 2000), caja, cómo defiende SF y play action
- Una sola mención por afición (MIN en el 3, SF en el 5); quitadas las de los tuits 4, 11 y 12
- Parte de lesiones del viernes revisado: Evans, Greenlaw y Mac Jones, dudosos; Addison y Kyler Murray, baja. El tuit 8 no cambia
- Las dos respuestas a podcasts del viernes, descartadas en la cola
- Nota de campo en `/publicar`: X solo hereda menciones de tuits que llevan una @

**Archivos modificados:** `lab/duelo_sf_min/duelo_png.py`, `otro_lado.py` y `otro_lado2.py` (nuevos), `salidas/2026/w11/liga/duelo_min_sf_*_2026_w11.png`, `salidas/2026/w11/textos/borradores_sabado.md`, publicados de la w11, `.claude/skills/publicar/SKILL.md`

**Pendiente:** hilo de previas del domingo 22; commit

## [2026-11-20] — Viernes w11: análisis del TNF e hilo de QBs publicados

**Que se hizo:**
- **TNF publicado a las 12:30** (opción A, "Houston ganó las once facetas", con sus dos PNG)
- **Hilo de QBs** (6 tuits, semanas 1-10, sin menciones) redactado con opciones [A]/[B], verificado aparte (`lab/verificacion/ver_qbs_w11.py`) y publicado a las 18:00 con las letras de Luis: 1A, 2B, 3B, 4A, 5A, 6B. Todo marcado en la cola con URL
- **Fallo arreglado:** los 4 scripts de QBs contaban las conversiones de dos puntos en el EPA; corregido y PNG regenerados (Purdy +0,30, no +0,31)
- `qb_overview.py` acepta `--week N` para cortar en la misma semana que las piezas de FTN
- Traspasos comprobados por web: Cousins LV→MIN (10-nov) y Brissett ARI→BAL (6-nov)
- Nota de campo en la skill `/publicar`: comprobar la línea "Respondiendo a @CuartayDato" con una regex en la misma llamada JS que publica

**Archivos modificados:** `qb_overview.py`, `qb_situaciones.py`, `qb_riesgo_int.py`, `qb_presion_sufrida.py`, `lab/verificacion/ver_qbs_w11.py` (nuevo), `salidas/2026/w11/textos/borradores_qbs.md` (nuevo), `salidas/2026/w11/liga/qb_*_2026_w11.png`, publicados de la w11, `.claude/skills/publicar/SKILL.md`

**Pendiente:** PNG del duelo SF-MIN del sábado (tuits 3, 5, 7 y 9); mirar el parte del viernes por Mike Evans (tuit 8); commit

## [2026-11-19] — Jueves w11: hilo del duelo SF-MIN redactado y verificado

**Que se hizo:**
- **Duelo del sábado (MIN @ SF, SNF en Ciudad de México):** 11 tuits redactados, centrados en el ataque de SF contra la defensa de MIN: red zone (AP, recalculada) y el blitz de Flores contra los cinco elegibles en ruta de Shanahan (Acosta, CBS). Verificado entero, sección a sección, y ya en la cola del sábado de la w11
- **Cómo defiende MIN (Sharp, w10):** blitz 72% (FTN, 1º), zona 87% (1ª), dos safeties profundos 66% (1ª), la que menos sale con 5+ DB. Es la 1ª defensa en EPA y SF el 1º ataque. SF contra el blitz: 1º en EPA y en éxito
- **Dato nuevo:** en sus dos victorias, Flores le hizo blitz a SF solo en el 34% de los dropbacks (52% contra toda la liga en 2023 y 44% en 2024)
- **Descartado del texto:** la carrera de MIN contra caja ligera (5,3 yardas), porque 30 de esas 97 carreras son de DET en un solo partido
- **El verificador corrigió 4 cosas:** el cruce Flores-Shanahan de 2020 con Miami (son tres, no dos), el 80% de SF "contando chips", el récord de red zone "desde 2000" y el personal 21 ("dos RB y un TE")
- Datos web refrescados: Sharp w10 (`copiar_sharp_defensa.py` pide la semana como argumento) y personal de SumerSports/Sharp w10

**Archivos modificados:** `lab/duelo_sf_min/duelo_explora.py` y `duelo_explora2.py` (nuevos), `salidas/2026/w11/textos/borradores_sabado.md` (nuevo, con su log de verificación), `salidas/2026/w11/cola_posts.html`, `salidas/2026/w10/cola_posts.html` (regenerada sin querer, sin cambios de contenido), `datos_web/sharp_*_2026_w10.csv`, `datos_web/sumersports_personal_*_2026_w10.csv`

**Pendiente:** parte del viernes (si Mike Evans es baja, retocar el tuit 8); PNG del duelo (tuits 3, 5, 7 y 9); hilo de QBs del viernes; commit

## [2026-11-18] — Miércoles w10: conversiones de dos puntos fuera del EPA, hilo de defensas y lo del día publicado

**Que se hizo:**
- **Martes revisado:** MNF, Contenders y la respuesta a 100 Yardas salieron pero no estaban marcados (marcados con URL); faltaron el Dato (redactor sin cuota a las 19:00) y el hilo de defensas. Descartadas 4 respuestas viejas a podcasts (11-13 nov)
- **Fallo de fondo: las conversiones de dos puntos** entran en nflverse como `pass`/`run` con EPA de ±1 (71 en 2026). Arreglado en `power_rankings.py`, `DatoSemana.py` y `MVPsSemana.py`; el Power Ranking cambió (BUF 4º, SF 5º, MIN 9º) y el Dato bajó a +0,44. Unos 25 scripts más lo arrastran (pendiente)
- **Hilo de ataques del 14-nov (publicado):** con el arreglo, el tuit 3/6 no aguanta (CHI +4, ARI +5, NYG −7, no ±5). Anotado en su borrador
- **Hilo de defensas** (11 tuits, 7 PNG, verificado) en la cola del jueves 19 por la mañana: series, EPA ajustado, pase/carrera (dropbacks frente a carreras diseñadas), 3er down (campos oficiales, cuadran con ESPN), turnovers y sacks, blitz, man/zona, personal y Cover 0-6 (SumerSports, sem. 1-9). El verificador cazó tres errores de cálculo antes de publicar
- **Publicado hoy:** Power Ranking (A) e hilo de MVPs (A, fotos elegidas por Claude); Dato (B) programado a las 21:00
- **Podcasts:** reprocesados los 3 que fallaron anoche por cuota (Nickel, Capologist, Ecos); en la cola w10. KC corregido a 5º/5º en el Capologist [B]
- **Duelo SF-MIN:** dato de red zone de AP recalculado (SF 24/29, MIN 5/20; lo de MIN es récord frente a temporadas completas, no a estas alturas)

**Archivos modificados:** `power_rankings.py`, `DatoSemana.py`, `MVPsSemana.py`, `lab/defensas_*.py` (nuevos), `lab/ataques_explora.py`, `lab/duelo_sf_min/rz_historico.py` (nuevo), `salidas/2026/w10/textos/` (borradores de defensas, posts, dato, podcasts, ataques; publicados.json), `salidas/2026/w11/textos/ideas_duelo_sf_min.md`, `datos_web/ngs_trends_*_w10.csv`

**Pendiente:** quitar las conversiones de dos puntos en el resto de scripts (Manning_bot, contenders_tracker, cruces, ficha_tactica, RankingEPAadjustado, informe_equipo…) antes del bot del jueves; decidir si se corrige en X el tuit 3/6 del hilo de ataques; hilo de QBs (viernes) y duelo SF-MIN (sábado); commit pendiente

## [2026-11-16] — Lunes w10: hilo de la jornada publicado, previa del MNF programada y plan de la w11

**Que se hizo:**
- **Review de SumerSports tardía:** llegó a las 17:48 (la más tarde hasta ahora). El boletín lanzado desde Claude Code murió por falta de memoria; se relanzó con `schtasks /Run /TN "NFL2025 boletin SumerSports"` (fuera de Claude Code): Review, `borradores_lunes.md` y verificador 13/13 en 11 min
- **Hilo de la jornada w10** publicado (presentación B + 12 partidos, letras elegidas por Claude), menciones heredadas desmarcadas en cada respuesta, todo a la primera
- **Previa del MNF LAC @ BAL** [B] programada en X para las 20:30
- **Plan de la w11** acordado: hilo de defensas el martes 17, hilo de QBs el viernes 20 (espera al FTN de la sem. 10), duelo SF-MIN el sábado 21

**Archivos modificados:** `salidas/2026/w10/textos/` (ideas_boletin_review, borradores_lunes, publicados.json, cola), `.claude/skills/publicar/SKILL.md` (nota de campo)

**Pendiente:** hilo de defensas (todo por hacer: PNG estilo `lab/ataques_png.py` + NGS sem. 10 + textos verificados) para el martes; regenerar las piezas de QBs; duelo SF-MIN; comprobar si la tarea del boletín tiene de verdad el disparador de las 19:00 del lunes (el 16-nov `schtasks` daba como próxima ejecución el jueves); commit pendiente

## [2026-11-15] — Domingo w10: hilo de previas publicado, cuentas quitadas y "field goals/punts"

**Que se hizo:**
- **Hilo de previas w10** (presentación A + 12 previas, 2 PNG cada una) publicado y marcado en la cola; menciones heredadas desmarcadas en cada respuesta, todo a la primera
- **Cuentas de fans quitadas** a petición de Luis: @Rubenibg (GB), @PepeBrasin (BUF), @AitorManzano_ (KC) y @Rubenfvargas (NYG), en `cuentas-fans.md`, el hilo de deberes pendiente (caracteres recontados) y un ejemplo de `post-ejemplos.md`
- **Norma nueva de terminología:** "field goal(s)"/"punt(s)", nunca "patada(s)", en CLAUDE.md, memoria y los prompts de los redactores. Ya publicada con "las patadas" la previa KC @ ATL (no se rehace)
- Nota de campo de `/publicar`: ids de estado partidos con guiones (el JS los bloquea como Base64) y comprobación de la línea "Respondiendo a" tras "Listo"

**Archivos modificados:** `docs/cuentas-fans.md`, `docs/hilo_deberes_2026.md`, `docs/post-ejemplos.md`, `CLAUDE.md`, `borradores_prompt{,_domingo,_lunes,_viernes}.md`, `ideas_boletin_prompt.md`, `verificar_prompt.md`, `MVPsSemana.py` (comentario), `.claude/skills/publicar/SKILL.md`, cola w10

**Pendiente:** previa del MNF LAC @ BAL el lunes sobre las 20:00; commit de lo de hoy y ayer; hilo de QBs de la w11

## [2026-11-14] — Sábado w10: hilo de los ataques y duelo PIT @ CIN publicados

**Que se hizo:**
- **Scripts sin estrenar probados:** 9 PNG (series_success, ranking ajustado, clutch, game_script, valor_turnovers, proe, season_arc, cuarto_down); `clutch_performance.py` arreglado (KeyError 'team')
- **Hilo "Los ataques a mitad de temporada"** (6 tuits, sin menciones por petición de Luis): dos PNG nuevos en `lab/ataques_png.py` (cómo acaba cada serie; EPA ajustado por rival, leave-one-out) más `ngs_dependencia` y `ngs_bloqueo`; verificado y publicado
- El cierre 6/6 hablaba de "arriba/abajo" sin gráfico: Luis lo borró y se republicó uno que se entiende solo. Memoria nueva `feedback_tuits_autonomos` y regla en CLAUDE.md
- **Duelo PIT @ CIN** (11 tuits, 1A y 11A) publicado a las 20:00 con tarea programada; menciones solo en el primero, ninguna heredada
- Notas de campo de `/publicar`: abrir la respuesta con `startsWith` + frase del tuit padre (con `includes` el 4/6 se colgó del 1/6); sin imagen, el desplegable de hashtags tapa la línea en blanco

**Archivos modificados:** `clutch_performance.py`, `lab/ataques_explora.py`, `lab/ataques_png.py`, `lab/ataques_*.csv`, `w10/textos/borradores_ataques.md`, `w10/textos/publicados.json`, `.claude/skills/publicar/SKILL.md`, `CLAUDE.md`

**Pendiente:** titular de `ngs_partidos_en_juego` (HOU-CLE y MIN-GB casi empatados); respuesta [B] al Capologist (la pone Luis); commit; hilo de QBs de la w11; `cuarto_down.py` usa reglas heurísticas (rehacer antes de usarlo)

## [2026-11-13] — Gráficas de QBs, hilos del Oeste, podcasts y Next Gen Trends a fondo

**Que se hizo:**
- **QBs para el hilo de la w11:** `qb_overview.py` migrado y cuatro nuevas (`qb_situaciones`, `qb_riesgo_int`, `qb_presion_sufrida`, `qb_agresividad`); textos [A]/[B] de borrador. La cifra de INT de Daniels se quedó vieja (FTN hasta la sem. 9) y Luis lo cazó
- **Hilos de mitad de temporada AFC y NFC Oeste** publicados a las 18:00 (todo [A]); serie de las 8 divisiones completa
- **Podcasts:** Previologist 4x10 y 100 Yardas del 13-nov con respuesta [A]/[B] verificada en la cola w10. Claude Code mató dos veces la corrida por falta de memoria; se lanzó con la tarea de Windows. `podcasts_auto.py` ya ignora un candado cuyo proceso no existe
- **Next Gen Trends revisado entero:** el copiador guarda además la evolución semanal (con 2025 como sem. 0), el cuadro de playoffs por conferencia y el resumen de cambios de la liga; etiqueta la semana de la mayoría (tras el TNF ponía w10)
- **Cinco scripts nuevos:** `ngs_bloqueo`, `ngs_dependencia`, `ngs_identidad`, `ngs_partidos_en_juego` (13 cruces comprobados con el calendario) y `ngs_cambio_liga`
- **Integración:** `cargar_ngs_trends()` en pbp_loader; bloque NGS (identidad y choques de uso) en los TXT de `Previas.py` y `cruces.py`; `informe_equipo.py` con bloqueo en zona, single-high, press y quién llama las jugadas; los redactores del dato y del martes leen los insights de NGS como ideas

**Archivos modificados:** `copiar_ngs_trends.py`, `ngs_*.py` (5 nuevos), `pbp_loader.py`, `Previas.py`, `cruces.py`, `informe_equipo.py`, `borradores_prompt.md`, `borradores_prompt_dato.md`, `podcasts_auto.py`, `docs/scripts-catalog.md`, `CLAUDE.md`, `datos_web/ngs_trends_*`, `.claude/skills/publicar/SKILL.md`, colas w10

**Pendiente:** commit y push de todo lo de hoy; hilo de QBs de la w11 (regenerar las 5 con FTN de la w10, reescribir textos, INT contra ESPN, traspasos de Cousins y Brissett); relanzar `copiar_ngs_trends.py` el martes con la jornada completa (decidir si entra en el batch); el bloque NGS de `informe_equipo.py` no se verá hasta febrero (necesita participación)

---

## [2026-11-11] — Miércoles w09 (tarde): bot y hilos del Norte publicados

**Que se hizo:**
- **Manning Bot w10** (picks A + respuesta "cómo funciona") publicado a las 18:01: el aviso de las 17:00 murió al cerrarse la sesión anterior
- **Hilos de mitad de temporada AFC Norte y NFC Norte** publicados a las 20:00 (10 tuits, opciones elegidas por Luis); récords de los 8 equipos comprobados antes contra el PBP. Cola del miércoles w09: 0 pendientes
- El Chrome estaba en @LaMinaPodcast a las 20:00 (a las 18:00, en @CuartayDato); se cambió con el sí de Luis. Nota de campo en la skill `/publicar`: comprobar la cuenta en CADA tanda

**Archivos modificados:** `.claude/skills/publicar/SKILL.md`, colas w09/w10 (`publicado` con URL)

**Pendiente:** reescribir a mano los tuits de equipo del Sur (jueves) y del Oeste (viernes) en `w10/textos/borradores_mitad_temporada.md`; commit

---

## [2026-11-11] — Miércoles w09: barrido de verificación, PR, MVPs y Norte reescrito

**Que se hizo:**
- **Barrido `semana_auto.py --pendientes`** (`--seco` solo lista): el verificador solo arrancaba tras un redactor que acababa bien, y el 10-nov el de los posts murió por límite de uso (PR y 4 MVPs bloqueados sin motivo a la vista). Ahora verifica los borradores de los últimos 8 días con secciones sin `VERIFICADO:` ni `❌` y rehace la cola; corre en la tarea del dato (3/día), en `--recuperar` y al cerrar cada batch
- **Verificador sobre `w09/borradores_posts.md`:** 10/10, con correcciones: PR ("en el top 7…", "en una semana"), Reese ("el más joven con tres sacks", no "desde 1982"), bot (Baltimore 78%, no 79%)
- **Publicado:** Power Ranking [A] y el hilo de MVPs (1/5 B + 4), con las menciones heredadas desmarcadas. Fotos elegidas por Claude; desde hoy siempre (memoria y skill `/publicar`)
- **Serie de mitad de temporada, Norte:** los 8 tuits de equipo seguían con la plantilla; reescritos a mano con `informes.jsonl` y marcados VERIFICADO. Luis eligió: Bengals A, Steelers A, Browns A, Ravens B, Bears B, Lions A, Vikings A, Packers A
- "Tendencia últimas 4" es el CAMBIO de EPA/jugada frente a las semanas anteriores, no el nivel (apuntado en la memoria de la serie)

**Archivos modificados:** `semana_auto.py`, `CLAUDE.md`, `.claude/skills/publicar/SKILL.md`, `salidas/2026/w09/textos/{borradores_posts,borradores_mitad_temporada}.md`, `salidas/2026/w09/liga/mvp_fotos/`, colas w09/w10, `docs/decisiones.md`

**Pendiente:** bot a las 17:00 y los hilos del Norte a las 20:00 (avisos de esta sesión); reescribir a mano Sur (jueves) y Oeste (viernes) en `w10/borradores_mitad_temporada.md`; commit

---

## [2026-11-10] — Martes w09: MNF, contenders, podcasts y serie de mitad de temporada (Este)

**Que se hizo:**
- **Publicado:** MNF BUF @ MIN [A]; contenders [B] (con "los Rams" en vez de "LA"); hilos de mitad de temporada AFC Este y NFC Este (presentación A + 4 equipos cada uno, menciones heredadas desmarcadas). Luis publicó a mano la respuesta a El Capologist [B]
- **SumerBrain:** las filas de BUF y MIN de `datos_web/sumerpass_*_w09.csv`, rehechas con el MNF dentro (cuadran con el PBP: unos 35 dropbacks más por equipo). Serie regenerada (64 PNG + textos) y verificada 20/20
- **Textos de la serie, reescritos a mano:** la plantilla vendía rankings medios como fortaleza o punto flojo ("su punto flojo: 15º") y repetía cierres. Corregido "la Nª línea en presión sufrida" → "el Nº ataque" en el script y en los borradores de w10
- **Batch del martes:** el redactor se quedó sin cuota (11:31). Verificados a mano el MNF, los contenders y el MVP de ataque, este con el dato de presión de la newsletter de PFF (37,1%, citado)
- **Logos nuevos de TEN y LA** (rebrand de 2026, sacados de ESPN vía nflverse); rehechos los 4 informes de TEN y LA de la serie. Los colores ya venían bien de nflverse
- **nflfastR 6.0** (18-sep-2026) revisado: nada que cambiar. Los 2 puntos cuentan como pase o carrera con EPA, pero ya era así en 2025 e impacto mínimo

**Archivos modificados:** `datos_web/sumerpass_coberturas_2026_w09.csv`, `datos_web/sumerpass_personal_defensivo_2026_w09.csv`, `lab/mitad_temporada.py`, `logos/TEN.png`, `logos/LA.png`, `logos/LAR.png`, `salidas/2026/w09/textos/{borradores_posts,borradores_mitad_temporada}.md`, `salidas/2026/w10/textos/borradores_mitad_temporada.md`, `salidas/2026/w09|w10/liga/mitad_temporada/`, colas w09/w10

**Pendiente:** reescribir a mano los tuits de equipo de miércoles (AFC/NFC Norte), jueves (Sur) y viernes (Oeste), y arreglar la plantilla de `lab/mitad_temporada.py`; verificar en `borradores_posts.md` el power ranking, los MVPs 1, 3, 4 y 5 y el bot; respuesta a 100 Yardas sin marcar (no aparece en @CuartayDato); dato de la semana esperando a FTN; decidir si el batch vigila la versión de nflfastR.

---

## [2026-11-09] — Post del SNF TB @ CHI

**Que se hizo:**
- Generados `14_1_resumen`, `14_2_ficha` y `14_3_resumen_claves` de TB @ CHI (el batch del lunes se los saltó)
- Borrador del SNF en `borradores_lunes.md` con [A]/[B] verificados contra el PBP (5 pérdidas de CHI = -20,7 EPA, FG de Santos a 0:03, 3er down 7/13 frente a 2/12)
- Publicado [A] al final del hilo de la jornada: https://x.com/CuartayDato/status/2119882508494143988. El hilo queda con los 13 partidos del domingo

**Archivos modificados:** `salidas/2026/w09/textos/borradores_lunes.md`, `salidas/2026/w09/partidos/14_*_TB_vs_CHI_2026_w09.png`, cola de la w09

**Pendiente:** lo de la entrada anterior (serie de mitad de temporada el martes con el MNF y API de PFF).

---

## [2026-11-08/09] — Previas w09, jornada w09, MNF y serie de mitad de temporada

**Que se hizo:**
- **Publicado:** domingo, hilo de previas w09 (presentación A y 13 previas); lunes, hilo de la jornada (presentación B y 12 partidos, https://x.com/CuartayDato/status/2119791234067603575); previa del MNF BUF @ MIN [A] (https://x.com/CuartayDato/status/2119878715173961982). X arrastró menciones en cada respuesta y se quitaron todas
- **Nueva regla:** la previa del MNF nunca va con los posts del domingo; sale sola sobre las 20:00 (skill `/publicar` y memoria)
- **Rueda de prensa CIN @ ATL (Madrid):** preguntas para Luis con big plays y profundos del play-by-play de ESPN
- **PFF (prueba, cancelada):** revisado entero. No trae Cover 0-9 por equipo, personal defensivo ni EPA. Sí trae BTT/TWP, YPRR, presiones cedidas por liniero con su lado (LT/RT), pass rush win rate y alineación del rusher. Su API bloquea el acceso automático; solo se bajó `pff_data/pff_offense_blocking_2026_w09.csv` (fuera de git)
- **SumerLive (prueba de una semana):** SumerBrain da Cover 0-6 por equipo con EPA (ataque y defensa) y base/nickel/dime con EPA → `datos_web/sumerpass_coberturas_2026_w09.csv` y `sumerpass_personal_defensivo_2026_w09.csv`. El % de personal cuadra al decimal con su tabla de equipos
- **Informe de equipo completo:** sin "Pendiente"; defensa con 3 filas por bloque y más aire; pie "SumerBrain"; huecos con menos de 10 carreras en gris ("solo 8 car.") en vez de guion; vuelca sus cifras a JSON (`INFORME_JSON`)
- **Previas:** el radar de claves suma "Pase contra Cover 0-6" (SumerBrain); entra en 5 de los 14 partidos de la semana 10
- **Serie "Mitad de temporada"** (`lab/mitad_temporada.py`): 8 hilos por división, martes 10 a viernes 13 de noviembre, con 64 PNG y borradores [A] (lo mejor) y [B] (punto flojo), solo con cifras de la imagen

**Archivos modificados:** `.claude/skills/publicar/SKILL.md`, `Previas.py`, `lab/informe_equipo_dual.py`, `lab/mitad_temporada.py` (nuevo), `lab/prueba_radar_coberturas.py` (nuevo), `docs/pff-wishlist.md`, `.gitignore` (`pff_data/`), `datos_web/sumerpass_*`, `salidas/2026/w09|w10/liga/mitad_temporada/`, `textos/borradores_mitad_temporada.md`

**Pendiente:** martes 10, con el MNF en el PBP: volver a preguntar a SumerBrain, `python lab/mitad_temporada.py`, verificador y `cola_posts.py --week 9/10`; luego publicar AFC Este y NFC Este. Después, API de PFF Pro (Luis inicia sesión en Restish).

---

## [2026-11-07] — Viernes/sábado w09: hilo Chargers, informe de equipo para SūmerPass y duelo CIN @ ATL de Madrid

**Que se hizo:**
- **Hilo Chargers publicado [B]**, presentación más 5 tuits: https://x.com/CuartayDato/status/2118725232961716499. `radiografia_equipo.py` se relanzó por la "EPA" en mayúsculas; el EPA por carrera ya solo cuenta carreras diseñadas
- **Informe de equipo en dos modos, de prueba** (`lab/informe_equipo_dual.py`, sin commit):
  - Con datos de jugada usa FTN/participación; si no hay, tira de las tablas web (SumerSports, Sharp, PFR).
  - Sale en dos PNG 4:5 (ataque y defensa), sin titular y con el apodo del equipo en grande y sin récord en la cabecera.
  - Tiene huecos para las tablas de SūmerPass (`datos_web/sumerpass_*`). Probado con LAC y SF.
- `estilo.cabecera()` acepta `size_grande`, opcional: si no se pasa, el tamaño es el de siempre
- **Duelo del sábado CIN @ ATL (Madrid)**, ángulo de Luis: el pase de Cincinnati contra la defensa de Ulbrich.
  - 4 PNG `duelo_cin_atl_*` (`lab/cin_atl_png.py`) y la exploración en `lab/cin_atl_duelo.py`.
  - Imagen de la presentación: el cartel oficial del Madrid Game de NFL.com.
  - Borrador `borradores_sabado.md`, 7 tuits, verificado (7/7, dos frases corregidas). Luis elige la [A]; **se publica el sábado**
- Sharp copiado hasta la semana 8 y personal de SumerSports del 06-nov en `datos_web/`

**Archivos modificados:** `estilo.py`, `radiografia_equipo.py`, `lab/informe_equipo_dual.py`, `lab/cin_atl_duelo.py`, `lab/cin_atl_png.py`, `lab/verificacion/duelo_cin_atl_w09_ver.py`, `datos_web/` (Sharp w08, SumerSports w09), `salidas/2026/w09/` (radiografía LAC, duelo, borradores, cola), memoria `feedback_png_sin_titulo.md`

**Pendiente:**
- Publicar el hilo del duelo [A] con `/publicar sabado`, mirando antes el parte oficial del viernes.
- Luis paga SūmerPass. Después: copiar las tablas de coberturas y personal defensivo a `datos_web/sumerpass_*`, revisar las condiciones de uso y sacar los 32 informes.
- Commit de `radiografia_equipo.py` y `estilo.py`. El informe dual sigue en el lab hasta que Luis lo dé por bueno

---

## [2026-11-05] — Jueves w09: bot y previa del TNF JAX @ BAL

**Que se hizo:**
- **Bot publicado [A]** (10-4 en la semana 8; picks de la 9): https://x.com/CuartayDato/status/2118355860019954149, con la respuesta «Cómo funciona»: https://x.com/CuartayDato/status/2118356082972135597
- **Boletín de SumerSports leído** («Brian Flores is QB kryptonite», 05-nov): ideas en `salidas/2026/w09/textos/ideas_boletin_preview.md`. Nada para JAX @ BAL; sus top 3 son para el domingo (Goff y el play action contra MIA, Bryce Young bajo presión) y el MNF (Flores sin blitz)
- El primer `--dia boletin` se quedó sin memoria y el sistema lo paró a mitad: escribió las ideas, pero no la previa. Al relanzarlo, vio el fichero de ideas y se saltó la previa. Se lanzaron a mano `Previas.py` (las 15 previas de la w09 + PDF), `borradores()` con el prompt del jueves, que pasó el verificador (1/1), y `cola_posts.py`
- **Previa del TNF publicada [A]** («Noche para lanzar»): https://x.com/CuartayDato/status/2118367633309667810. El verificador corrigió el texto: el puesto 29º de BAL es por EPA, no por yardas por target (en yardas es 27ª)

**Archivos modificados:** solo salidas de la w09 (`previas/`, `textos/borradores_jueves*.md`, `ideas_boletin_preview.md`, `cola_posts.json`, `publicados.json`); nada de código

**Pendiente:** `claude auth login` antes del 06-nov (la sesión de las tareas automáticas caduca entre el 6 y el 9). En `semana_auto.py`, si el fichero de ideas del boletín ya existe pero no hay `borradores_jueves.md`, la previa del TNF no se genera: arreglarlo. Descartar o publicar las dos tarjetas del viernes 30-oct que siguen pendientes en la cola. Viernes 06-nov: el TNF y los premios de mitad de temporada

---

## [2026-11-04] — Miércoles w08: Dato de la semana, hilo de MVPs, Power Ranking programado y partido en España

**Que se hizo:**
- **Dato de la semana 8 publicado [B]** (la defensa de Tampa Bay): https://x.com/CuartayDato/status/2117957160445648920. Los signos "−" (U+2212, X los cuenta como 2) se cambiaron por "-" en el borrador para que cupiera
- **Hilo de MVPs w08 [A], 5 tuits con foto, programado a las 16:00** con una tarea de sesión (X no programa respuestas de hilo): Allgeier, Lane III, Laube y Emmett Johnson. Abre en https://x.com/CuartayDato/status/2117995243056636316. Fotos en `salidas/2026/w08/liga/mvp_fotos/` (AP vía páginas de townnews; jacksonville.com da 402 y no se fuerza)
- **Power Ranking [B] programado en X para las 19:00** (en la cola, sin URL todavía)
- **Podcasts: una pasada al día, a las 23:05** (antes cada hora, de 9:05 a 23:05). Tarea de Windows, `podcasts_auto.py`, skill `/podcasts` y CLAUDE.md actualizados. El Nickel: el feed volvió (404 intermitente del 01 al 04-nov), sin episodio nuevo
- **Partido en España = partido de la semana** (Luis): si hay Madrid Game, es el duelo del sábado y el gancho del hilo del domingo. Esta semana, CIN @ ATL en el Bernabéu (domingo 08-nov, 15:30)

**Archivos modificados:** `podcasts_auto.py`, `.claude/skills/podcasts/SKILL.md`, `CLAUDE.md`, `borradores_prompt_domingo.md`, `docs/calendario-posts.md`, `docs/decisiones.md`, `salidas/2026/w08/textos/borradores_dato.md`, `salidas/2026/w08/liga/mvp_fotos/`

**Pendiente:** apuntar la URL del Power Ranking en la cola cuando salga (19:00). Viernes 06-nov: premios de mitad de temporada. Sábado: duelo CIN @ ATL (Madrid)

---

## [2026-11-03] — Martes w08: Monday Night, Contenders pasa al martes y respuestas a podcasts

**Que se hizo:**
- **Publicado el Monday Night [B]** (Chicago ganó corriendo en Seattle): https://x.com/CuartayDato/status/2117570813583110625
- **Contenders adelantado del jueves y publicado [A]** (entra Jacksonville junto a Kansas City): https://x.com/CuartayDato/status/2117637226569814127
- **Respuestas a podcasts:** El Capologist [A] (Denver solo gana los últimos cuartos, https://x.com/CuartayDato/status/2117579264706924904) y Ecos de la NFL [A] (Cincinnati, la que menos corre con el partido igualado, https://x.com/CuartayDato/status/2117579687098454490), publicadas por Luis. La de 100 Yardas se redactó como mezcla de [A] y [B] (opción [C], 274 chars) y se DESCARTÓ porque 100 Yardas no tuiteó el episodio especial del Madrid Game
- Recalculado con el MNF el EPA por carrera de Ecos [B]: Seattle sigue 29º
- **Contenders fijo los martes** (decisión de Luis): sección `## MARTES — Contenders` en el prompt de borradores, el batch ya no copia el PNG a `w{N+1}`, calendario actualizado
- Los tuits de los episodios de podcast no se guardan en el repo: se buscan en X (`@ElCapologist`, `@ThePipelineNFL` para Ecos desde la 2.0, `@100yardas_`)

**Archivos modificados:** `borradores_prompt.md`, `semana_auto.py`, `docs/calendario-posts.md`, `docs/decisiones.md`, `salidas/2026/w08/textos/borradores_posts.md` (Contenders → MARTES), `salidas/2026/w08/textos/borradores_podcast_100_yardas_1102.md` ([C])

**Pendiente:** Dato de la semana 8, a la espera de FTN (el 03-nov a las 12:45, 0 partidos charteados). Miércoles: Power Ranking e hilo de MVPs (fotos). Viernes 06-nov: premios de mitad de temporada (ver entrada del 02-nov)

---

## [2026-11-02] — Lunes w08: hilo de la jornada, previa del MNF programada y premios de mitad de temporada

**Que se hizo:**
- **Boletín:** la Review había llegado antes de las 14:15 y el lanzamiento a mano buscaba la Preview (ya leída), algo que pasaba cada semana. `semana_auto.py` busca ahora la Review desde las 00:00 del lunes y la Preview desde las 00:00 del jueves. Con la Review: 13 borradores del lunes, 13/13 verificados
- **Hilo de la jornada w08 publicado:** presentación y 12 partidos (abre en https://x.com/CuartayDato/status/2117245076946768137). Arizona con el cierre "5 de 5 en el AT&T Stadium" (schedules de nflverse y Fox 4)
- **Previa del MNF CHI @ SEA [B], programada en X para las 20:00**: estreno del programador de X; receta en las notas de campo de `/publicar`
- **Coberturas para el hilo de "cómo juega cada equipo":** revisado a fondo (Sharp, SumerSports, statz.ai, NFL Pro, SIS DataHub, StatRankings, PFF). Cover 0-9 de 2026 por equipo y personal defensivo con EPA, solo de pago: StatRankings (34,99 $ al mes) y SūmerPass (100 $). statz.ai lo tiene, pero de 2025; NFL Pro, bloqueado en España; Fantasy Points, sin comprobar (pide sesión)
- **`premios_temporada.py` (nuevo):** 5 PNG con el top 5: MVP (solo QB, EPA+CPOE, mín. 5 partidos y 200 jugadas) Purdy; Jugador ofensivo (sin QB) Smith-Njigba; Defensa, empate técnico Hooker-Watt (0,5 de EPA); Rookie de ataque Omar Cooper Jr.; Rookie de defensa Hezekiah Masses. Salen el viernes 06-nov
- Commits `a163bd2` (notas del 28-oct al 01-nov y CSV de la w07-w08) y `bd378d9` (boletín), subidos a GitHub

**Archivos modificados:** `semana_auto.py`, `premios_temporada.py` (nuevo), `.claude/skills/publicar/SKILL.md`, `docs/scripts-catalog.md`, `docs/backlog.md`, `docs/decisiones.md`, `docs/pff-wishlist.md`, `CLAUDE.md`, `salidas/2026/w08/textos/borradores_lunes.md` (Arizona)

**Pendiente:** el viernes 06-nov, regenerar los premios con el MNF incluido (Caleb Williams lleva 4 partidos y 158 jugadas: si juega unas 42 o más, entra en el MVP y con 0,351 se lo quita a Purdy), redactar el hilo (presentación y 5 premios; el de defensa, para Watt explicando el empate) y verificarlo. Las 3 INT de Hooker a Burrow (sem. 8) solo están contrastadas con el PBP; PFR aún no tiene la semana 8. Apuntar la URL de la previa del MNF en la cola cuando salga. Decidir si se paga StatRankings para el hilo de equipos

---

## [2026-11-01] — Sábado y domingo w08: duelo MIN @ DET e hilo de previas publicados

**Que se hizo:**
- **31-oct, duelo MIN @ DET:** hilo de 8 tuits con la presentación [A], todo publicado (abre en https://x.com/CuartayDato/status/2116569784095559717). Chrome tenía abierta @LaMinaPodcast; con permiso de Luis se cambió a @CuartayDato antes de escribir
- **01-nov, hilo de previas:** presentación [A] y las 12 previas, 13/13 publicados y apuntados en la cola (abre en https://x.com/CuartayDato/status/2116900807107109354)
- **IND @ JAX, que el verificador había bloqueado:** el turnover de Indianapolis incluía un punt bloqueado y devuelto para TD (2026_06_TEN_IND, drive 16). Recontado con el PBP: IND pierde el balón en 12 de 75 series (4º peor) y JAX fuerza 9 en 58 (4º o 5º según cómo se cuenten las series). Con la opción 1 de Luis: texto corregido (278 chars), solo el PNG de la previa, sin el de claves
- **X cambió el 01-nov:** las respuestas dentro de un hilo propio ya heredan las menciones del tuit anterior. Receta nueva en las notas de campo de `/publicar`: desmarcar ANTES de escribir; si se hace después, vuelve a abrirse el desplegable de @menciones
- Podcasts: nada nuevo desde el 30-oct. Siguen vivas las respuestas de 100 Yardas (Green Bay por dentro) y El Capologist (aDOT de Mahomes y Nix); las del jueves 29-oct ya han caducado

**Archivos modificados:** `salidas/2026/w08/textos/borradores_domingo.md` (IND @ JAX), `.claude/skills/publicar/SKILL.md` (dos notas de campo), `CLAUDE.md` (línea de `/publicar`), `salidas/2026/w08/` (cola y publicados)

**Pendiente:** arreglar `Previas.py`, que cuenta como turnover cualquier drive con "Opp touchdown", también un punt bloqueado devuelto (TB vs MIN de la sem. 3 tiene otro caso). Luis responde a mano a 100 Yardas o al Capologist del 30-oct (si elige la [B] de 100 Yardas, cambiar antes "ayer"). A.J. Brown salía OUT en el parte final; no se miraron los inactivos oficiales. Siguen sin commit los cambios de días anteriores

---

## [2026-10-30] — Viernes w08: post del TNF (Green Bay) publicado

**Que se hizo:**
- **Publicado:** CAR @ GB [A] "Green Bay ganó perdiendo más balones" (https://x.com/CuartayDato/status/2116103924835107043), con `01_1_resumen` y `01_2_ficha`. Todo a la primera
- A petición de Luis, sin la mención @Rubenibg (solo en este post; las menciones de GB en `docs/cuentas-fans.md` no se tocan). Quitada primero del borrador (267 → 257 chars) y regenerada la cola
- `/podcasts`: nada nuevo hoy. Pendientes de responder (a mano) los dos del 29-oct: El Nickel (Ben Johnson en 2º down) y 100 Yardas (Nelson a SEA, Buckner a SF)
- El Nickel [A] salió VERIFICADO pese a un OJO del propio verificador: su 55%/53% cuenta jugadas anuladas por penalti; con solo jugadas válidas CHI sale 52%/54% y ya no "pasa más en corto". Recomendada la [B]
- 100 Yardas llega por RSS sin enlace al tuit: el anuncio del episodio es https://x.com/100yardas_/status/2115505242242466076 (28-oct, "ESTA NOCHE TENEMOS 100YARDAS"). El estado marca "redactor exit 1" pero el borrador está completo y verificado

- **Duelo del sábado: MIN @ DET** (elegido por Luis; KC @ DEN descartado por repetir KC). Ángulo: ataque de Detroit contra la defensa de Flores. Hilo de 8 tuits en `borradores_sabado.md` y 4 PNG (`duelo_min_det_*`: cómo defiende, blitz, play action, antecedentes). Verificador: 8/8, con dos frases aclaradas (37 PA "a Minnesota"; "tiene éxito" en vez de "acierta")
- Claves: MIN blitzea en el 71% (2º WAS 46%) pero juega hombre solo el 5%; DET 1º en EPA contra el blitz (Goff 54/73, 7 TD, 0 INT); MIN 1ª en EPA sin play action y 18ª con él (37 jugadas); DET ganó 4 de 6 a Flores, perdió los dos de 2025
- Sharp copiado hasta la sem. 7 y personal de SumerSports/Sharp refrescado (`datos_web/`)
- Podcasts nuevos del 30-oct procesados por el automático: 100 Yardas ("Los líderes en peligro", GB por dentro / último cuarto; tuit https://x.com/100yardas_/status/2116135638064046517) y El Capologist (Previologist 4x08, aDOT de Mahomes y Nix)

**Archivos modificados:** `salidas/2026/w08/textos/borradores_viernes.md`, `borradores_sabado.md`, `salidas/2026/w08/liga/duelo_min_det_*.png`, `lab/min_det_duelo.py`, `lab/min_det_png.py`, `datos_web/` (Sharp w07, personal w08), `salidas/2026/w08/` (cola y publicados)

**Pendiente:** publicar el duelo el sábado (elegir [A]/[B] de la presentación; mirar antes el parte por si cambia algo en el ataque de DET). Responder a los cuatro podcasts: El Nickel 29-oct ([B]), 100 Yardas 29-oct, 100 Yardas 30-oct (la [B] dice "ayer": solo valía el viernes) y El Capologist 30-oct (falta el enlace de su tuit). Mirar por qué el verificador dio por buena la [A] de El Nickel con un OJO que la contradice, y el "redactor exit 1" de 100 Yardas. Siguen sin commit los cambios de días anteriores (`.claude/skills/publicar/SKILL.md`, `CHANGELOG.md`, `CLAUDE.md`, `docs/decisiones.md`, `docs/podcasts_revisados.md`)

---

## [2026-10-29] — Jueves w08: Contenders, bot y previa del TNF publicados

**Que se hizo:**
- **Publicados:** Contenders [A] (https://x.com/CuartayDato/status/2115772639578874045), Manning Bot [B] (https://x.com/CuartayDato/status/2115772862891983230) con su respuesta "Cómo funciona" (https://x.com/CuartayDato/status/2115773067154887081) y la previa del TNF CAR @ GB [A] (https://x.com/CuartayDato/status/2115807776240816539). Todo a la primera; el perfil tarda una recarga en mostrar cada post
- `/podcasts`: nada nuevo; Luis descarta las cuatro respuestas pendientes de la w07 (100 Yardas y El Nickel del 26-oct, Ecos y El Capologist del 27-oct)
- La Preview de SumerSports (14:03) no se encontraba: el correo del jueves ahora es "Sunday Setup" y su asunto no dice "Preview". `ideas_boletin_prompt.md` busca por remitente y día si falla el asunto (commit `382da07`). Con eso salieron solos la previa del TNF, los PNG de la w08 y su verificación
- La Preview de la w08 no trae nada de CAR @ GB (cruces DET-MIN, PIT-CLE, DEN-KC, ATL-TB, BAL-BUF y JSN)

**Archivos modificados:** `ideas_boletin_prompt.md`, `CLAUDE.md` (línea del boletín), `salidas/2026/w07/textos/publicados.json`, `salidas/2026/w08/` (previas, textos, cola y publicados)

**Pendiente:** nada del jueves. Siguen sin commit los cambios de días anteriores (`.claude/skills/publicar/SKILL.md`, `CHANGELOG.md`, `docs/decisiones.md`, `docs/podcasts_revisados.md`)

---

## [2026-10-28] — Miércoles: Power Ranking y hilo de MVPs w07 publicados

**Que se hizo:**
- MVP de defensa: el fumble abortado de Goff recuperado por McDuffie (GB @ DET) queda SIN DUEÑO (decisión de Luis); Muhammad sigue MVP de defensa. Desbloqueadas las secciones MVPs 1/5 y 3/5 con su `VERIFICADO` (fichaje de Muhammad por TB el 12-mar-2026 comprobado por web)
- **Publicados:** Power Ranking [A] (https://x.com/CuartayDato/status/2115398071244988484) e hilo de MVPs [A] (abre en https://x.com/CuartayDato/status/2115440913485099142: Williams, Muhammad, Fairbairn, Daniels, foto 1 para todos), sin menciones heredadas
- Fotos de MVPs en `salidas/2026/w07/liga/mvp_fotos/`; originales de AP desde `assets.apnews.com` (la URL de resize da 350x350)
- Notas de campo de `/publicar`: fotos candidatas SUELTAS, una por jugador (Luis no veía la hoja), y el dorsal se comprueba con el pie de AP
- `/podcasts`: nada nuevo hoy; Luis descarta las respuestas a Ecos 2X24 y El Capologist 7x33 ("nada interesante")

**Archivos modificados:** `.claude/skills/publicar/SKILL.md`, `salidas/2026/w07/textos/borradores_posts.md`, `salidas/2026/w07/` (cola, publicados y fotos)

**Pendiente:** nada del miércoles

---

## [2026-10-27] — Martes: MNF y dato publicados, fuera los dos posts de primetime

**Que se hizo:**
- `/podcasts`: tres respuestas listas y verificadas (El Nickel y 100 Yardas del 26-oct, El Capologist 7x33 del 27-oct, procesado solo a las 11:42)
- **Regla nueva (Luis):** TNF, SNF y MNF llevan UN post, del ganador, como cualquier partido; se acaba la excepción del 18-sep de uno por equipo. Cambiados los prompts del martes, lunes y viernes, el calendario, `cola_posts.py`, `docs/decisiones.md` y la memoria
- Descartado de la cola el MNF de Philadelphia (perdedor)
- **Publicados:** MNF Dallas [A] (https://x.com/CuartayDato/status/2115105670026731877) y Dato de la semana [A] (https://x.com/CuartayDato/status/2115106006308909166), sin incidencias
- Commits `dff77fe` (la regla, solo sus líneas) y `c0eb314` (todo lo pendiente de días anteriores: podcasts automáticos, power ranking nuevo, run_gap, prompts, notas), ambos subidos

**Archivos modificados:** `borradores_prompt.md`, `borradores_prompt_lunes.md`, `borradores_prompt_viernes.md`, `cola_posts.py`, `docs/calendario-posts.md`, `docs/decisiones.md`, `salidas/2026/w07/` (cola y publicados)

**Pendiente:**
- Respuestas a podcasts que publica Luis: El Capologist (27-oct), 100 Yardas y El Nickel (26-oct)
- El borrador de 100 Yardas del 26-oct no guardó el enlace del episodio

---

## [2026-10-26] — Lunes: hilo de la jornada w07 y previa del MNF publicados

**Que se hizo:**
- **Hilo de la jornada w07** publicado: presentación + 12 partidos, cada uno con resumen y ficha; abre en https://x.com/CuartayDato/status/2114725956162339258. KC visitante descartado (el post va del ganador)
- **Previa del MNF DAL @ PHI** publicada con [A]: https://x.com/CuartayDato/status/2114817914562031619
- Descartadas de la cola las respuestas a podcasts de la w07 que ya no tocaban (100 Yardas y El Capologist del 23-oct; El Nickel ya lo estaba)
- Notas de campo de `/publicar`: `find` "input type=file in the reply dialog", rutas de imágenes copiadas del JSON (nunca deducidas), posición de "Listo" y de la línea "Respondiendo a"

**Archivos modificados:** `.claude/skills/publicar/SKILL.md`, `salidas/2026/w07/` (publicados y descartes de la cola)

**Pendiente:**
- Respuesta a 100 Yardas del 26-oct ("Los Seahawks sacan las vergüenzas de los Chiefs"), ya verificada: la publica Luis con [A] o [B] y se marca con su enlace
- Commit de los cambios sin subir (solo si Luis lo pide)

---

## [2026-10-24] — Sábado: hilo del duelo KC @ SEA publicado

**Que se hizo:**
- **Duelo KC @ SEA (SNF)** publicado entero, 8 tuits con [A] (Walker vuelve a Seattle): https://x.com/CuartayDato/status/2114010369249386865. Los cuatro puntos de la Preview de SumerSports: Walker y la carrera, el blitz de Macdonald, play action y motion, y el antecedente
- `lab/kc_sea_png.py`: cuatro PNG del duelo (cómo defiende Seattle con Sharp, Walker por fuera, blitz, play action + motion); exploración en `lab/kc_sea_duelo.py` y `_duelo2.py`
- **`run_gap.py` migrado al estilo nuevo** con modo cruce (`--cruce KC SEA`, también `--equipo KC`): éxito por hueco con su puesto entre 32, huecos con poca muestra en gris, titular automático solo con huecos de 15+ carreras, defensa debajo alineada a cada hueco. Sustituye a las maquetas a mano (`lab/kc_sea_huecos.py`), que Luis descartó
- Borrador `salidas/2026/w07/textos/borradores_sabado.md` verificado (PBP, FTN con todos los partidos charteados, NGS, Sharp del 20-oct y web para lesiones y SB LX)
- Publicación: un "Algo salió mal" de X en el 2/8; se comprobó en otra pestaña que no había salido y se reintentó una vez (sin duplicado). Nota de campo en `/publicar`

**Archivos modificados:** `run_gap.py`, `docs/scripts-catalog.md`, `.claude/skills/publicar/SKILL.md`, `lab/kc_sea_*.py`, `salidas/2026/w07/` (liga, textos, publicados)

**Pendiente:**
- Respuestas a podcasts de la cola (El Nickel, 100 Yardas, El Capologist): las pone Luis
- `run_gap.py --heatmap` y `run_gap_defensa.py` siguen con el estilo viejo
- Commit de los cambios sin subir (solo si Luis lo pide)

---

## [2026-10-22] — Jueves noche: previa del TNF publicada

**Que se hizo:**
- **Previa TNF NE @ CHI [A]** (big plays de New England) publicada con sus dos PNG: https://x.com/CuartayDato/status/2113361284800327682. Marcada en la cola (`publicar_cola.py --marcar`)
- Leído el hilo de Brian Burke (ESPN) sobre el "51%" de Shanahan e incertidumbre en los modelos de 4º down: sin post de reacción (debate muy contado en inglés). Idea apuntada abajo
- Respuesta a un fan que proponía a "William III" (Kenneth Walker III, KC) como MVP de la sem. 6: dos opciones redactadas con PBP (128 yardas, máximo de la semana; 2 TD; 6,7 por carrera; 8 primeros downs; 4º RB en EPA de carrera, +2,8; Stroud +6,4). Luis no eligió todavía
- `/podcasts`: nada nuevo. Error mío: le enseñé otra vez la respuesta a El Nickel del 22-oct, que Luis ya había descartado a mediodía

**Archivos modificados:** `salidas/2026/w07/textos/publicados.json`, `salidas/2026/w07/cola_posts.html`

**Pendiente:**
- Responder al fan de Walker III ([A] o [B]) si Luis quiere
- Idea (backlog, sin empezar): 4º downs de Shanahan en 2026 contra un modelo de decisión (no tenemos modelo de 4º down hecho)

---

## [2026-10-22] — Jueves: bot publicado y previa del TNF lista

**Que se hizo:**
- **Bot w07 publicado**: picks [B] con `manning_picks_2026_w07.png` (https://x.com/CuartayDato/status/2113221387259134040) y "Cómo funciona" como respuesta (https://x.com/CuartayDato/status/2113221555899801863)
- **Bug en `cola_posts.py`**: quitaba las secciones `## JUEVES` de los `borradores_podcast_*.md` de la carpeta de la semana (las daba por de la semana siguiente) y la respuesta a El Nickel del 22-oct no salía en la cola. Ahora esos ficheros se tratan como `borradores_jueves.md`/`borradores_dato.md` (se quedan donde están)
- Preview de SumerSports leída a mano a las 13:04 (`semana_auto.py --dia boletin --tipo preview`): `ideas_boletin_preview.md`, previas w07 (14 partidos + PDF), `borradores_jueves.md` con la previa del TNF NE @ CHI, verificada 1/1
- Luis descarta las respuestas a podcasts de hoy (El Nickel 22-oct) y la de 100 Yardas 21-oct: "no me convencen"

**Archivos modificados:** `cola_posts.py`, `salidas/2026/w07/` (previas, textos, cola), `salidas/2026/w07/textos/publicados.json`

**Pendiente:**
- Publicar la previa del TNF NE @ CHI (Luis elige [A] big plays o [B] guards de baja + play action según SumerSports) más tarde, antes de las 2:15 (hora de Madrid)

---

## [2026-10-21] — Miércoles: hilo de MVPs, power ranking rehecho y podcasts

**Que se hizo:**
- **Hilo de MVPs w06** publicado entero (presentación + Stroud, Emerson, Slye y Cisse): https://x.com/CuartayDato/status/2112919239245889860. Fotos en `salidas/2026/w06/liga/mvp_fotos/`
- **Power Ranking w06 [B]** publicado con la fórmula vieja (SF 9º siendo 6-0 y 1º en EPA de ataque) y Luis pidió borrarlo (lo borra él: https://x.com/CuartayDato/status/2112919077983580376). Decisión de Luis: esta semana NO se republica
- **power_rankings.py**: pesos 42,5% ataque, 42,5% defensa, 10% especiales y 5% tendencia (antes 35/35/10/20, y la tendencia solo miraba el ataque). Ahora la tendencia suma ataque y defensa; función `calcular()`, puesto previo con la misma fórmula y pie construido desde `PESOS`. w06: KC 1º, SF 2º, MIN 3º, JAX 4º. PNG/TXT y borrador rehechos
- Raritos del Football recomendó seguir @cuartaydato en el directo del 20-oct (7tQG7MkHDtY, 1:40:57) y usó nuestro dato de red zone (1:34:13)
- Podcasts: 100 Yardas 21-oct procesado (SF se apaga en segundas partes). Luis lo descarta con razón: es efecto marcador (SF iba +11, +8 y +17 al descanso y la defensa juega en prevención); el verificador no lo detectó. No se publica ninguna respuesta a podcasts esta semana
- Repaso de `RankingEPAadjustado.py` (EPA ajustado por rival): ajuste de una pasada, estilo viejo, fuera del batch; ajusta por rival, no por marcador
- Notas de campo nuevas en la skill `/publicar` (esperar al compositor, Claude no borra posts, miniaturas de Google por coordenadas, townnews sin `?resize`)

**Archivos modificados:** `power_rankings.py`, `salidas/2026/w06/liga/power_rankings_2026_w06.png`, `salidas/2026/w06/textos/power_rankings.txt`, `salidas/2026/w06/textos/borradores_posts.md`, `salidas/2026/w06/textos/publicados.json`, `salidas/2026/w06/liga/mvp_fotos/` (nuevo), `docs/scripts-catalog.md`, `docs/decisiones.md`, `.claude/skills/publicar/SKILL.md`

**Pendiente:**
- Luis borra el PR viejo; el PR w06 sigue marcado como publicado en `publicados.json` (no se republica esta semana)
- Propuesta sin aprobar: regla en `podcasts_prompt.md`/`verificar_prompt.md` para que las comparaciones por mitades o de "se relaja cuando gana" controlen el marcador (p. ej. win probability 20-80%)
- Opcional: lanzar `RankingEPAadjustado.py` sem. 1-6 (SF, KC, MIN ajustados); migrarlo a `estilo.py` si se publica

---

## [2026-10-20] — Martes: candados en el batch, MNF, contenders y podcasts

**Que se hizo:**
- **Batch del martes duplicado**: con el PC apagado a las 8:00, lo lanzaron a la vez la recuperación (12:33) y la tarea atrasada de Windows (12:35): dos redactores y dos verificadores sobre el mismo `borradores_posts.md`. Quedó bien (11/11 verificadas) por suerte. Arreglo en `semana_auto.py`: candados atómicos en `salidas/.candados/` (batch de cada día, boletín, dato y cada fichero verificado). Commit `dc3876e`
- Publicados: **MNF 49ers [A]** (https://x.com/CuartayDato/status/2112501105372357010) y **Contenders [A]**, adelantado del jueves al martes por decisión de Luis (https://x.com/CuartayDato/status/2112599875158175916). El MNF de Washington no sale
- **El Nickel**: PNG para la respuesta [A] (`liga/podcast_nickel_rams_3erdown_2026_w06.png`, los 32 ataques 2025 vs 2026, sin título por petición de Luis: la explicación va en el post) y complemento [A]/[B]/[C] con los motivos (reparto hacia Kyren Williams, cae a cualquier distancia, ataque entero más corto; la protección no es). Los Rams tienen la mayor caída de la liga en pases de 3er down que llegan a la marca (71% → 54%)
- Ojo de método: el NGS "temporada" de 2025 incluye playoffs (no comparable con el PBP de REG), y el 46% de conversión en 3er down de los Rams incluye carreras (en pases, 40% los dos años)
- Podcasts automáticos de hoy: El Capologist 7x32 y Ecos de la NFL 2X23, los dos verificados en la cola
- Fantasy Points Data Suite 2.0 gratis del 19 al 24-oct (cuenta gratuita; tuit de Scott Barrett): rutas, separación, CB y man/zone por jugador. Apuntado en memoria
- Consultas: cuotas de SF (Super Bowl ~+540, NFC +205/+270, 1º de la NFC −105 en DK a 14-oct)

**Archivos modificados:** `semana_auto.py`, `docs/calendario-posts.md`, `docs/decisiones.md`, `lab/podcasts/nickel_1019_png.py`, `lab/podcasts/nickel_1019_motivos.py`, `lab/verificacion/nickel_1019_complemento_ver.py` (nuevos los tres), `salidas/2026/w06/textos/borradores_posts.md` (Contenders → MARTES), `salidas/2026/w06/textos/borradores_podcast_el_nickel_1019.md` (complemento), `salidas/2026/w06/liga/podcast_nickel_rams_3erdown_2026_w06.png`

**Pendiente:**
- Respuestas a podcasts que publica Luis: El Nickel (+ PNG + complemento [C]), El Capologist, 100 Yardas (sin enlace al tuit) y Ecos de la NFL (sin enlace al tuit); pasar los enlaces para marcarlas
- Fantasy Points Data: cuando Luis cree la cuenta (antes del sábado 24), bajar a `datos_web/` rutas/YPRR, separación, man/zone por jugador, CB y Run Gap
- Dato de la semana 6: espera al charting de FTN (1 de 14 partidos a las 12:33)

---

## [2026-10-19] — Lunes: hilo de la jornada, previa del MNF y podcasts automáticos

**Que se hizo:**
- **Hilo de la jornada w06** (13 tuits) publicado con la Review de SumerSports leída; sin el post de Dallas. Regla nueva de Luis: el post de partido del lunes va del equipo que GANÓ (prompt del lunes, memoria y skill)
- **Previa del MNF WAS @ SF** [A] publicada: https://x.com/CuartayDato/status/2112219678802362614. Antes se corrigió "19 TD en 22 visitas" → 21: `Previas.py` contaba como visita a la red zone un extra point sin serie (`drive` nulo). Arreglado y PNG rehecho (SF 90%, sigue 1º). Las previas ya publicadas del domingo llevan ese conteo viejo (rankings casi iguales)
- El 31º de WAS en la PNG de claves no era un error: es EPA por jugada dentro de la 20, otra métrica que el 32º en TD por visita
- **Podcasts automáticos**: `podcasts_auto.py` + `podcasts_prompt.md` + skill `/podcasts` + tarea "NFL2025 podcasts" (cada hora, 9-23). Transcribe, redacta [A]/[B], verifica y deja la tarjeta manual en la cola. Primer episodio procesado solo: 100 Yardas "Los Rams encienden las alarmas" (verificado)
- `verificar_prompt.md`: las respuestas a podcasts van sin hashtags, menciones ni nombre del programa, y se comprueba contra la transcripción lo que el post dice que dijo el programa

**Archivos modificados:** `Previas.py`, `podcasts_auto.py`, `podcasts_prompt.md`, `.claude/skills/podcasts/SKILL.md` (nuevos los tres últimos), `.claude/skills/publicar/SKILL.md`, `borradores_prompt_lunes.md`, `verificar_prompt.md`, `CLAUDE.md`, `docs/calendario-posts.md`, `docs/decisiones.md`, `salidas/2026/w06/previas/14_preview_WAS_vs_SF*.png`, `salidas/2026/w06/textos/borradores_domingo.md`, `lab/verificacion/rz_mnf_w06*.py`

**Pendiente:**
- Las respuestas automáticas a podcasts salen sin el enlace al tuit del episodio (en el RSS de 100 Yardas no viene ni el `link`): buscar el tuit o, al menos, poner el enlace al episodio
- Respuesta a 100 Yardas [A]/[B]: la publica Luis a mano
- Títulos de las fichas PNG del lunes: a veces se centran en el perdedor (propuesto hacerlos del ganador, sin respuesta)
- La tarea "batch lunes" muestra las 9:00 como próxima ejecución (¿cambio de hora?): revisar
- Commit de todo lo que sigue sin guardar, cuando Luis lo pida

## [2026-10-18] — Domingo: hilo de previas w06 publicado

**Que se hizo:**
- El duelo CHI @ ATL ya había salido el 17-oct (Luis creía que no); comprobado en `publicados.json` y con fxtwitter
- **Hilo de previas w06** publicado con `/publicar`: presentación [A] + 12 previas en cadena, cada una con sus dos PNG (`preview` y `claves`), menciones heredadas desmarcadas en todas y los 13 marcados en la cola. Abre en https://x.com/CuartayDato/status/2111753701249728825
- `/publicar`: notas de campo nuevas (la primera respuesta dice "Postear" y sí es respuesta, abrir la respuesta por JS, desmarcar menciones por JS, cerrar el desplegable de @menciones). Commit `e3999d6` con push (solo la skill)

**Archivos modificados:** `.claude/skills/publicar/SKILL.md`, `salidas/2026/w06/textos/publicados.json`, `salidas/2026/w06/cola_posts.*`

**Pendiente:**
- Lunes: previa del Monday Night WAS @ SF (suelta). Antes, confirmar quién es el QB titular de Washington
- Commit de los demás cambios sin guardar (CLAUDE.md, semana_auto.py, publicar_cola.py, CSV de Sharp…) cuando Luis lo pida

## [2026-10-17] — Viernes y sábado publicados: Denver, hilo de los Jaguars y duelo CHI @ ATL

**Que se hizo:**
- **Viernes (w06)**: publicado "Denver ganó sin ataque, con defensa" [B] y el hilo de los Jaguars (presentación [B] + 5, la presentación borrada y republicada a petición de Luis). El post de Seattle NO salió. Contenders: los jueves, desde el 22-oct (ya en `docs/calendario-posts.md`)
- **Duelo del sábado CHI @ ATL**, a mano y con la Preview leída: carrera contra caja ligera (CHI 1º en éxito, ATL 1º frenándola), sin Monangai, lo de Baltimore con siete en la caja, el play action como punto débil de ATL y Caleb en duda. 7 tuits con presentación [B] y 3 PNG, todos verificados por sección y publicados
- Descartado por no sostenerse: "a Atlanta se le corre con siete" (es un solo partido, BAL) y "ATL sufre los pases al centro" de SumerSports (27 pases, 8ª en EPA)
- Sharp de defensa copiado a `datos_web/*_2026_w05.csv` (`copiar_sharp_defensa.py 5`: sin el argumento de semana da IndexError)
- `/publicar`: nota de campo nueva. Hacer clic en el cuadro de respuesta por `find` dio una vez en "programar" y vació el compositor. Ahora se hace clic por coordenadas y se comprueba todo con JS (texto, "Respondiendo a", nº de imágenes, botón "Responder") antes de publicar

**Archivos modificados:** `lab/chi_atl_duelo.py`, `lab/chi_atl_duelo2.py`, `lab/chi_atl_duelo3.py`, `lab/chi_atl_pase.py`, `lab/chi_atl_png.py` (nuevos), `salidas/2026/w06/textos/borradores_sabado.md` (nuevo), `salidas/2026/w06/liga/duelo_chi_atl_*.png`, `salidas/2026/w06/cola_posts.*`, `salidas/2026/w06/textos/publicados.json`, `datos_web/sharp_*_2026_w05.csv`, `.claude/skills/publicar/SKILL.md`

**Pendiente:**
- Mirar en X > Borradores si quedó un borrador vacío del tropiezo del 6/7 y borrarlo (lo hace Luis)
- Domingo: hilo de previas del batch (`/publicar domingo`)
- Commit de los cambios del 14 al 17-oct cuando Luis lo pida

## [2026-10-15] — Jueves: TNF y bot publicados, previa del TNF automática y la Preview en toda previa

**Que se hizo:**
- **Publicado** con `/publicar`: bot picks [A] + respuesta "cómo funciona" y previa del TNF SEA @ DEN [A] (con dos PNG). Todo marcado en la cola de la w06
- **Manning Bot**: sin menciones ni `#Equipo`, solo `#NFL` (norma nueva de Luis); el PNG ordena por kickoff, sacado del calendario si aún no hay `previas_numeros` (antes iba por seguridad del pick)
- **Previa del TNF automática**: `semana_auto.py --dia boletin --tipo preview` lee la Preview y, si no hay `borradores_jueves.md`, lanza `Previas.py` y redacta con `borradores_prompt_jueves.md` (nuevo), pasando por el revisor. Probada hoy: 14 previas y la del TNF verificada
- **La Preview se lee en TODA previa** (`borradores_prompt_domingo.md`, `CLAUDE.md`): no tiene por qué salir nada, pero un ángulo importante no se escapa; contado con nuestros números o citado "según SumerSports". El [B] del TNF (Myers 10/10) salió del boletín
- `--tipo` en `boletin()`: a las 15:00 elegía la Review. `publicar_cola.py`: "respuesta al" ya no marca un post como manual
- El batch de previas sigue el sábado (FTN incompleto el jueves y parte final de lesiones el viernes)

**Archivos modificados:** `manning_picks.py`, `semana_auto.py`, `publicar_cola.py`, `borradores_prompt_jueves.md` (nuevo), `borradores_prompt_domingo.md`, `borradores_prompt.md`, `CLAUDE.md`, `.claude/skills/publicar/SKILL.md`, `docs/calendario-posts.md`, `docs/decisiones.md`, `salidas/2026/w05/textos/borradores_posts.md`, `salidas/2026/w06/`

**Pendiente:**
- Viernes: hilo de los Jaguars (`/publicar viernes`); mirar si juega Caleb Williams para decidir si el duelo del sábado es CHI @ ATL (propuesta del boletín)
- Commit de los cambios del 14 y 15-oct cuando Luis lo pida

## [2026-10-14] — Miércoles: verificación automática, estreno de `/publicar`, MVPs corregidos, faster-whisper y radiografía de Jacksonville

**Que se hizo:**
- **Verificación automática de borradores**: tras cada borrador, el batch lanza un segundo `claude -p` revisor (`verificar_prompt.md`, con Python y web) que apunta `VERIFICADO`, corrige o deja `❌ SIN VERIFICAR` sección a sección; `cola_posts.py` acepta `VERIFICADO` por sección. Probado con la w05: 10/10. Ya había pillado el "+13,5, el mejor partido de un QB del año" de Maye (era el 2º con esa métrica; corregido a "por EPA total")
- **Estreno de `/publicar`**: Power Ranking [B] (sin hashtags ni menciones: norma nueva solo para esa pieza) e hilo de MVPs con fotos elegidas desde el móvil. Skill reescrita con lo aprendido (Luis la sigue desde el móvil: todo por `SendUserFile`)
- **MVPs**: el MVP rookie de la semana 5 era G.Halton, no Z.Thomas (el TD de fumble no contaba). `MVPsSemana.py` cuenta fumbles forzados perdidos y sacks compartidos, con alarma de jugadas sin dueño; `MVPsSeason.py` igualado (antes contaba jugadas dos y tres veces). Lo publicado se deja como está
- **Bug de `cargar_pfr`**: nflverse publica el acumulado en temporada pero parado en la sem. 3; ahora se detecta y se reconstruye desde el semanal. Ninguna pieza publicada afectada
- **Podcasts**: `transcribir_podcast.py` (faster-whisper): 45 min en 2 min sin cortes. Revisados Ecos 2X22 (Luis respondió: Denver y el último cuarto) y 100 Yardas del 14-oct (descartado). VoiceStudio cerrado (2,2 GB)
- **Radiografía de Jacksonville**: `radiografia_equipo.py` (4 PNG) y hilo de presentación + 5 tuits en la cola del viernes (w06), con personal y formaciones de SumerSports/Sharp

**Archivos modificados:** `semana_auto.py`, `cola_posts.py`, `verificar_prompt.md` (nuevo), `MVPsSemana.py`, `MVPsSeason.py`, `pbp_loader.py`, `transcribir_podcast.py` (nuevo), `radiografia_equipo.py` (nuevo), `borradores_prompt.md`, `CLAUDE.md`, `.claude/skills/publicar/SKILL.md`, `docs/calendario-posts.md`, `docs/podcasts_revisados.md`, `datos_web/`, `salidas/2026/w05/` y `w06/`

**Pendiente:**
- Viernes: el hilo de los Jaguars se desbloquea al leer la Preview de SumerSports (jueves ~15:00); publicarlo con `/publicar viernes`. Jueves: previa del TNF y bot (verificados por el revisor)

## [2026-10-13] — Martes: la cola bloquea lo no verificado, la prórroga en el resumen de partido y El Capologist como fuente

**Que se hizo:**
- **Se publicó un dato falso**: el Dato de la semana [B] salió con "Seattle perdió cinco balones" (fueron 4, y San Francisco 3: el punt que soltó Cowing es de SF). Claude lo recomendó sin pasarlo por el PBP y lo encontró horas después. Corregido en el Dato, en el MVP de Jason Myers y en `ideas_boletin_review.md`
- **La cola bloquea lo no verificado** (`cola_posts.py`): ninguna tarjeta se puede copiar, lleve o no el banner ⛔, hasta que su borrador tiene en la cabecera `VERIFICADO: fecha — qué se comprobó`. Salen como `bloqueado: "sin verificar"`, que `/publicar` respeta. Rige desde la semana 5 (regenerada, todo bloqueado)
- **`resumen_partido.py`**: la prórroga ya no se confunde con el 4º cuarto (`game_seconds_remaining` se reinicia). El BUF 37-34 LA salía como remontada "desde el 22% en la segunda mitad" y con la prórroga pintada sobre el 4º cuarto. Eje por segundos jugados, tramo "PR" y titular propio. Regenerados BUF vs LA y NYG vs WAS
- **El Capologist, nueva fuente de podcasts** (a petición de Luis): se revisan el del lunes y El Previologist (reparto decidido por Claude). Revisados el 7x31 y el 100 Yardas del 13-oct, con [A]/[B] en la conversación; Ecos y El Nickel, sin episodio nuevo
- **FTN de la semana 5**: 15 partidos, pero 14 son filas de relleno a cero. Aviso en `CLAUDE.md` con la forma de contar los partidos con datos
- **Big Data Bowl 2027** (Kaggle): leídas descripción, datos y reglas. Sin decidir si se entra. Commit 78a6495 y push hechos (lo del bloqueo, posterior, sin commitear)

**Archivos modificados:** `resumen_partido.py`, `cola_posts.py`, `.claude/skills/publicar/SKILL.md`, `CLAUDE.md`, `docs/podcasts_revisados.md`, `docs/decisiones.md`, `salidas/2026/w05/`

**Pendiente:**
- **Miércoles: estrenar `/publicar`** con los MVPs (Luis publicó a mano los tres del martes). Antes, verificar sus seis tarjetas, que están bloqueadas
- Luis no ha dicho qué letra publicó de Rams, Bills y Dato (para `publicar_cola.py --marcar`), ni si borró o corrigió el post de los "cinco balones". El post del lunes del SF @ SEA [B] decía lo mismo; el resumen de NYG vs WAS del lunes lleva la gráfica de WP mal
- Con el bloqueo, el hilo de previas del domingo (batch del sábado a las 23:00) no se puede copiar sin una sesión de verificación antes
- `estado_datos.py` y `DatoSemana` dan por completo un FTN con filas de relleno (candidatos de "bajo centro" de la semana 5, no fiables; blitz de Minnesota sin comprobar). Siguen los pendientes del 12-oct

## [2026-10-12] — Lunes: skill `/publicar`, arreglos del resumen de partido y PNG de partido reordenados

**Que se hizo:**
- **Skill `/publicar`** (`.claude/skills/publicar/`): publica en X la cola de cualquier día desde el Chrome de Luis, con su visto bueno por tanda. En los hilos, cada respuesta desmarca "Otros en esta conversación" y lo comprueba antes de publicar. Lleva la tabla de qué imágenes va en cada pieza (vista en su perfil) y cómo buscar las fotos de los MVPs. **Sin probar todavía con un post real**
- **`publicar_cola.py`** (nuevo): lista lo que toca un día y apunta lo publicado en `textos/publicados.json`. `cola_posts.py` guarda además la cola en `textos/cola_posts.json`
- **`resumen_partido.py`**: salida en UTF-8 (el − del titular tumbaba el batch: MIN @ NO se quedó sin resumen); líneas QB y RB por volumen (Z. Flowers salía de QB y J. Jefferson de RB); pie sin solape con titulares de tres líneas; "prórroga" en vez de "5º cuarto"; y el fumble perdido se apunta a quien lo suelta (SF @ SEA salía 2-5 en pérdidas y fue 3-4)
- **PNG de partido renombrados**: `NN_1_resumen`, `NN_2_ficha`, `NN_3_resumen_claves`, para que carpeta y cola salgan en ese orden. Semana 5 renombrada; prompts y `cola_posts.py` actualizados
- **Hilo del lunes con presentación** ([A]/[B]) y regla en `borradores_prompt_lunes.md`; el prompt del domingo pide ya los dos PNG de cada previa
- **Terminología**: "big play", nunca "jugada grande" (CLAUDE.md, prompts y memoria)
- **Review de SumerSports** leída por el batch (14:15); cerrados contra el PBP los tres puntos abiertos de los borradores del lunes
- **Podcasts**: Lunes Nickelado de la semana 5, completo. Respuesta combinada (pase profundo de Green Bay por mitades y carrera de Seattle), con [A]/[B] en la conversación. Hilo de Alberto Prieto sobre el SF @ SEA: leído, dos tandas de opciones, Luis decidió no responder. Hilo de Liam Coen en Londres: descartado, los datos no dan conclusión

**Archivos modificados:** `resumen_partido.py`, `ficha_tactica.py`, `cola_posts.py`, `publicar_cola.py` (nuevo), `.claude/skills/publicar/SKILL.md` (nuevo), `borradores_prompt.md`, `borradores_prompt_lunes.md`, `borradores_prompt_viernes.md`, `borradores_prompt_domingo.md`, `CLAUDE.md`, `docs/calendario-posts.md`, `docs/podcasts_revisados.md`, `docs/decisiones.md`, `docs/scripts-catalog.md`, `salidas/2026/w05/`

**Pendiente:**
- **Martes: estrenar `/publicar`** con el hilo del día. Por confirmar: que Chrome deja subir los PNG de `salidas/`, los saltos de párrafo al escribir y el desplegable de menciones. Miércoles: las fotos de los MVPs
- El resumen de SF @ SEA publicado el lunes lleva "Pérdidas 2 – 5" (lo correcto, 3 – 4). Sin repasar las pérdidas de los resúmenes de las semanas 1 a 4
- `generar_caches.py` cuenta los fumbles perdidos con el mismo fallo (punts incluidos): arreglarlo obliga a regenerar las cachés históricas. `informe_equipo.py` y `contenders_tracker.py`, sin comprobar
- Sin push desde 489b164
- Siguen de antes: titular de claves de las previas (plantilla seca), 8 de 15 previas sin titular, logo de NYG, resto de scripts a `cabecera()`, PepeDiario sin enlace

## [2026-10-10/11] — Duelo del sábado con formato fijo, previas en dos PNG (cruce y claves) y `cabecera()`

**Que se hizo:**
- **Duelo del sábado SF @ SEA**: hilo de 9 tuits y formato fijo para los sábados; el ángulo lo marca el partido, no siempre un ataque contra una defensa (commits d13b987 y a932900)
- **Previas rediseñadas** (idea de SumerSports, con logos en vez de fotos): `draw_png` de `Previas.py` es ahora una tarjeta de cruce, con los dos logos en la cabecera y ataque contra defensa en espejo, la métrica en el centro. Mismos datos que antes (el txt de números sale idéntico). Las 15 de la semana 5 y el PDF, regenerados (521bf89)
- **`cabecera()` en `estilo.py`**: banda con el color del equipo y su logo, para piezas de uno o dos equipos; `Previas.py` ya la usa. Prueba de un solo equipo en `lab/sf_sea_png3_logo.py` (2fad6f8)
- **Segundo PNG por previa, las claves del partido**: un radar dentro de `Previas.py` repasa unas 45 situaciones (screens, play action, blitz, personal, presión, placajes fallados, receptores por posición, el receptor más buscado) y saca los 5 cruces más desiguales, con coberturas de contexto. Nace de un tuit con los screens de SF contra SEA que se nos escapó teniéndolo en FTN. También va al PDF y a `previas_numeros`. Semana 5 regenerada (30 PNG)
- **Podcasts**: nuevo solo el 100 Yardas del 09-oct, transcrito y escuchado entero. Una pieza: los 4 three-and-outs de Jacksonville (11% de sus series) frente a los 15 de Philadelphia (36%, 2º que más), con [A]/[B] en la conversación. No cuadran con el PBP: Seattle "28º corriendo en 1er down" (es 12º) y Denver en 3er down largo (28º en distancia)

**Archivos modificados:** `Previas.py`, `estilo.py`, `lab/previa_cruce_ejemplo.py`, `lab/sf_sea_png3_logo.py` y `lab/radar_previas.py` (nuevos), `docs/decisiones.md`, `docs/estilo-visual.md`, `docs/scripts-catalog.md`, `docs/podcasts_revisados.md`, `CLAUDE.md`, `salidas/2026/w05/previas/`

**Pendiente:**
- Publicar la respuesta de los three-and-outs antes del PHI @ JAX (15:30 de Madrid): después caduca
- Sin push desde 489b164
- Claves: mirar el parte de lesiones antes de publicar (el receptor más buscado sale del PBP); el titular es una plantilla seca, mejorable por tipo de clave; del slot y de man/zona solo hay el lado de la defensa
- 8 de las 15 previas salen sin titular en el primer PNG (ningún cruce extremo)
- El logo de NYG (azul oscuro) se ve poco sobre la banda de la cabecera
- Resto de scripts de equipo: pasan a `cabecera()` según se vayan tocando; el PNG publicado de Seattle no se rehízo
- PepeDiario: no se puede revisar sin el enlace
- Siguen: `cola_posts.py` y el disparador del boletín con la regla de la Preview; titular del 22% de `resumen_partido.py`

## [2026-10-09] — Viernes: análisis del TNF (TB 24-16 DAL) repasado contra el PBP

**Que se hizo:**
- **Borradores del viernes** (batch de las 10:17) comprobados contra el PBP; propuestos dos posts retocados, uno por equipo (en la conversación, no en fichero)
- **Pérdidas de Dallas**: son 3. `destacados.py` cuenta 2 (las intercepciones, dentro de las 56 jugadas de ataque, −9,2 EPA) y el resumen 3 porque suma el fumble de Turpin en un kickoff (−5,1). El post dice "intercepciones" y "jugadas de ataque"
- **El 22% del titular del resumen**: correcto, pero es el primer snap de la segunda mitad (10-7 abajo), justo la carrera de 72 yardas de Irving; el mínimo del partido fue un 12% en el primer cuarto
- Cuadran con el PBP: 8 de 11 facetas, 3er down (7/13 y 4/10), Irving 21-165, Pickens 9/13-130, bajo centro 51%. Las 243 yardas de carrera del resumen son 241 con los dos kneels

**Archivos modificados:** `CHANGELOG.md`

**Pendiente:**
- Los dos posts retocados no están en `w05/textos/`: la cola sigue con los del batch, y el fichero quedó apartado como `borradores_viernes_previo.md` con el aviso de datos sin verificar
- El resultado no se confirmó con un recap en web desde la sesión (solo previas); los enlaces de ESPN que dejó el batch no se abrieron
- Sábado: duelo SF @ SEA, mirando antes el parte del viernes (Mike Evans, Juszczyk, Trent Williams)
- Valorar: titular "en la segunda mitad llegó a tener solo un X%" de `resumen_partido.py` cuando el mínimo es el primer snap tras el descanso
- Siguen: `cola_posts.py` y el disparador del boletín con la regla de la Preview; hilo de los Jaguars (domingo 11-oct)

## [2026-10-08] — Jornada 5: la previa del TNF espera a la Preview, duelo SF @ SEA y podcasts

**Que se hizo:**
- **Regla nueva**: la previa del TNF no se prepara hasta que llega la Preview de SumerSports del jueves (llegó a las 13:02; el disparador de `semana_auto.py` es a las 15:00 y hubo que forzarlo a mano)
- **Previa del TNF TB @ DAL** con [A]/[B] (la Preview no traía nada del partido) y las 15 previas de la semana 5
- **Duelo del sábado SF @ SEA**: hilo de 3 tuits y dos PNG (`lab/sf_sea_png.py`), pase corto de San Francisco contra la defensa de Seattle. El 28º de Seattle en pase corto (SumerSports) es en EPA; en yardas es 7ª, y el texto lo matiza
- **Podcasts**: 100 Yardas y El Nickel (Preview Week 5) transcritos; respuestas [A]/[B] en `w05/textos/borradores_jueves.md` (Hurts bajo centro, Falcons con Penix, Seattle en 3er down corto, Smith-Njigba, Seattle llega con cuatro)
- **StatMuse MCP** revisado (20 $/mes, sin EPA ni charting documentados): no se contrata por ahora

**Archivos modificados:** `docs/calendario-posts.md`, `docs/podcasts_revisados.md`, `docs/decisiones.md`, `CLAUDE.md`, `marca/cabecera_x.py` y sus dos PNG (nuevos), `lab/sf_sea_png.py` (nuevo, sin seguimiento en git)

**Pendiente:**
- Elegir y publicar hoy: previa del TNF (A/B), post del bot (10-6 de los picks publicados o 9-7) y una respuesta por podcast
- Sábado: antes de publicar el duelo, mirar el parte del viernes (Mike Evans, Juszczyk, Trent Williams); si cae Williams, revisar el "0 sacks"
- `cola_posts.py` aún desbloquea la previa del TNF con la Review, y el disparador del boletín sigue a las 15:00: adaptar los dos a la regla nueva
- Sigue de la semana pasada: hilo de los Jaguars antes de Londres (domingo 11-oct)

## [2026-10-05/07] — Personal gratis, dato de la semana nuevo y podcasts con respuesta [A]/[B]

**Que se hizo:**
- **Personal y éxito, gratis**: `copiar_personal_web.py` (SumerSports ataque y defensa; Sharp jugada a jugada con % de éxito, desde 2021). Scripts de personal rehechos con el estilo nuevo y `personal_jornada.py`, todo A DEMANDA, sin batch
- **Dato de la semana**: `DatoSemana.py` rehecho con 21 situaciones (formación, charting, personal, especiales) contra la jornada y la historia desde 2016. Sale el MARTES en cuanto FTN tiene todo salvo el MNF (tarea "NFL2025 dato semana"); prompt propio `borradores_prompt_dato.md`. Semana 4: Carolina con 11 personal
- **Lunes**: los posts se escriben con la Review de SumerSports ya leída (reintentos de la tarea del boletín hasta las 19:00)
- **Previas**: añadida la conversión en 3er down
- **Cola** organizada por día (barra con pestañas, abre en el día de hoy)
- **Arreglos**: caché de FTN que no se refrescaba (`pbp_loader`), titular "paliza" que solo repetía el marcador y titular de personal que contradecía al PNG
- **Podcasts**: 100 Yardas, Álvaro Fraile, El Nickel y Ecos 2X21 revisados; las respuestas van al tuit del episodio, sin nombrar al programa y siempre con [A]/[B]. En Ecos 2X21, Whisper se cortó por falta de memoria del sistema y se relanzó por trozos

**Archivos modificados:** `DatoSemana.py`, `semana_auto.py`, `cola_posts.py`, `Previas.py`, `resumen_partido.py`, `pbp_loader.py`, `copiar_personal_web.py` (nuevo), `personal_jornada.py` (nuevo), `ataque_por_personal_ofensivo.py`, `defensa_vs_personal_ofensivo.py`, `borradores_prompt*.md`, `borradores_prompt_dato.md` (nuevo), `CLAUDE.md`, `docs/` (calendario-posts, decisiones, podcasts_revisados, pff-wishlist, scripts-catalog, estilo-visual)

**Pendiente:**
- Elegir y publicar la respuesta a Ecos 2X21 ([A] blitz de MIN / [B] explosivas de DET)
- Hilo de los Jaguars antes de Londres (domingo 11-oct): confirmar estructura, 8 tuits y ficha PNG
- Hoy miércoles: power ranking e hilo de MVPs (en `w04/textos/borradores_posts.md`)
- Cada semana: win rates de ESPN, migrar scripts al estilo nuevo, podcasts contra el registro; Atlanta sigue sin cuenta de afición

## [2026-10-01] — Semana de jueves a miércoles, previa del TNF y estreno de Manning Bot

**Que se hizo:**
- **Cola de jueves a miércoles**: la jornada N abre el jueves con la previa del TNF y los picks del bot de N. El post del bot que redacta el martes en `w{N-1}` pasa solo a la cola de `w{N}`; el batch del martes ya crea la carpeta y la cola de `w{N}`. El jueves lo desbloquea la Review de `w{N-1}`
- **Previa del TNF PIT @ CLE** con la ficha de siempre (`Previas.py --week 4`, que deja ya las 16 previas). El ángulo del boletín (7 de Cleveland con 3+ presiones) no lo confirmó PFR (solo 1; CLE es 28º en presión): se contó el 9º/64º/68º de 71 de Pittsburgh desde 2022 y los 4 sacks de Graham (`lab/pit_cle_tnf.py`)
- **Manning Bot**: mascota (Manning robot con OMAHA!, `marca/manning_bot/`), PNG de los picks `manning_picks.py` (en el batch del martes), respuesta fija semanal "cómo funciona / no sirve para apostar" (69,2% vs 68,2% del mercado) e hilo de 7 tuits para anclar
- **Cola**: los hilos numerados "N/M" salen juntos y en orden aunque solo un tuit lleve imagen

**Archivos modificados:** `cola_posts.py`, `semana_auto.py`, `borradores_prompt.md`, `manning_picks.py` (nuevo), `marca/manning_bot/` (nuevo), `docs/calendario-posts.md`, `docs/scripts-catalog.md`, `docs/decisiones.md`, `CLAUDE.md`

**Pendiente:**
- Publicar hoy: previa del TNF (elegir A/B), hilo del bot (elegir presentación A/B) y anclarlo, picks (A/B) en respuesta al 7/7
- Viernes 2-oct 9:00: primer batch del viernes real; revisar `salidas/auto_log.txt`
- Jueves 8-oct: primer balance público del bot; comprobar que el batch del martes deja `manning_picks_2026_w05.png` y la respuesta fija en la cola de la w05

## [2026-09-28/30] — Semana 3 publicada, boletín como candado y MVPs bien acreditados

**Que se hizo:**
- **Publicado**: posts de partido (lunes), dato + MNF con la defensa de Chicago (martes), Power Rankings + hilo de MVPs (miércoles). Verificados contra script: facetas CIN/LA 8 de 11 con `ficha_tactica.py`, números del MNF y del ranking contra sus PNG
- **Regla nueva — boletín de SumerSports ("Stats & Scheme")**: la cola marca BLOQUEADO, sin botón de copiar, viernes-domingo y la previa del MNF hasta leer la Preview, y lunes-jueves hasta leer la Review. Preview y Review en ficheros separados (la Review del 28-sep no se había leído por compartir nombre). La Review se busca a las 14:15 y 15:30 (tarea reprogramada)
- **Dato de la semana**: `DatoSemana.py --excluir`; el batch del martes excluye solo el equipo del dato anterior (SF salía dos semanas seguidas). El de la semana 3 pasó a la defensa de WAS contra la carrera
- **MVPs**: un TD de retorno con penalty posterior ya cuenta (M.Price, punt return de 86 yds) y el punter no se lleva el muff del rival (Gillikin). Prompt: línea "MVP X: Nombre" y aviso si el líder repite
- **Prompts**: el lunes ya no redacta el TNF; regla de claridad (sin anglicismos ni metáforas vacías) en los cuatro
- **Podcasts**: El Nickel y 100 Yardas transcritos (Whisper `base`); la pieza de Maye con/sin AJ Brown se descartó ("no hay chicha"); 100 Yardas no dio nada que pasara el listón

**Archivos modificados:** `cola_posts.py`, `semana_auto.py`, `DatoSemana.py`, `MVPsSemana.py`, `borradores_prompt.md`, `borradores_prompt_lunes.md`, `borradores_prompt_viernes.md`, `borradores_prompt_domingo.md`, `ideas_boletin_prompt.md`, `CLAUDE.md`, `docs/calendario-posts.md`, `docs/decisiones.md`

**Pendiente:**
- Viernes 2-oct 9:00: primer batch del viernes real; revisar `salidas/auto_log.txt`
- Los PNG del dato y del power ranking siguen con título y subtítulo (la regla dice sin título): decidir si se quitan

## [2026-09-27] — Una cola por jornada, viernes y domingo automaticos y estilo real de la cuenta

**Que se hizo:**
- **Cola por jornada** (`cola_posts.py`): cada `wNN/cola_posts.html` lleva solo lo de su carpeta, en orden de calendario (viernes TNF → jueves bot), con tarjeta PENDIENTE para los dias sin post, el `NN` del PNG delante de cada tarjeta y los hilos en el orden de sus PNG. Los batch la rehacen siempre
- **Batch del viernes 9:00** (tarea nueva): resumen, ficha y destacados del TNF + `borradores_viernes.md`. Se para si el TNF aun no esta en el PBP
- **Batch del sabado** redacta el hilo: `Previas.py` deja `previas_numeros_*.txt` (numeros de los PNG, rangos, conteos y dia de cada partido) y `claude -p` escribe `borradores_domingo.md`. Probado sobre copia de w03 (3,5 min, bien)
- **Estilo real** leido en x.com/CuartayDato (`docs/post-ejemplos.md`): parrafos con linea en blanco, todo hilo abre con presentacion (siempre DOS opciones), "Dato de la semana📕", horas de publicacion. Los prompts de lunes, martes, viernes y domingo lo aplican
- **Hilo de previas**: todos los partidos del domingo (tambien el del duelo del sabado) en orden de PNG; el MNF sale del hilo y es un post del lunes
- **Previas.py**: el record va detras del borde real del logo (SEA, NYJ y NE lo pisaban)
- **Publicado**: hilo de previas de la semana 3 (presentacion + 14 partidos), verificado contra `Previas.py` y en web

**Archivos modificados:** `cola_posts.py`, `semana_auto.py`, `Previas.py`, `borradores_prompt.md`, `borradores_prompt_lunes.md`, `borradores_prompt_viernes.md` (nuevo), `borradores_prompt_domingo.md` (nuevo), `CLAUDE.md`, `docs/calendario-posts.md`, `docs/post-ejemplos.md`, `docs/decisiones.md`

**Pendiente:**
- Lunes 28: confirmar el QB de Chicago (Bagent o Keenum) antes de publicar la previa del MNF
- Viernes 2-oct 9:00: primer batch del viernes real; revisar `salidas/auto_log.txt`

## [2026-09-25/26] — Viernes y sábado de la semana 3: TNF, podcasts y duelo en Río

**Qué se hizo:**
- **Rutina del boletín de SumerSports** (tarde del 24): `semana_auto.py --dia boletin`
  + tarea "NFL2025 boletin SumerSports" (lun 15:00/17:00, jue 16:00/18:00, horas
  sacadas de los envíos reales). Probado con la Preview de la sem. 3: bueno
- **Publicado viernes**: análisis del TNF ATL 35-14 GB por los dos lados, respuesta
  a Rubén Ibeas (GB 40% → 36% → 21% bajo centro, y la shotgun no protege más a Love:
  23% frente a 25% de golpes o sacks) y reacción a PepeDiario: desde la lesión de
  Parsons GB va 1-6 (9-3-1 con él), 19 → 29 puntos encajados. Luis: "buen trabajo"
- **Podcasts de la semana** (El Nickel por YouTube, 100 Yardas por RSS, PepeDiario con
  la sesión de Luis en Chrome; Whisper `base`). Una pieza por programa. Ecos de la
  NFL sin episodio nuevo. Descartado: "los Bengals no conceden carreras explosivas"
  (cierto a 15+ yardas, pero hay otros cuatro equipos igual)
- **Publicado sábado**: hilo del duelo BAL @ DAL en Río (3 tuits, 2 PNG) con la
  mención a El Nickel y el 17 de 25 en 3er down de Dallas, el peor de la NFL
- **PNG sin título ni subtítulo**: Luis lo pidió por segunda vez. Regla en CLAUDE.md
  y en memoria. Al regenerar se coló el TNF en la media de la liga: los datos del
  duelo quedan congelados en sem. 1-2 para que texto e imagen coincidan
- Pendiente de usar: Seattle, 31 partidos seguidos sin un corredor de 100 yardas
  (dicho en 100 Yardas, exacto en el PBP), para la previa de SEA @ WAS

**Archivos modificados:** `CLAUDE.md`, `docs/decisiones.md`; sin git: `lab/bal_dal_*.py`,
`lab/gb_ol_*.py`, `salidas/2026/w03/` (partidos del TNF, PNG del duelo, `ideas_boletin.md`)

**Pendiente:**
- Martes 29: primer batch con el bot v7 (picks de la sem. 4, SIN balance de la 3) y
  el contenders tracker saltándose hasta la sem. 5
- Comprobar el lunes a las 15:00 que la rutina del boletín escribe la Review sola
- Pieza temática: el play action funciona aunque no corras (corr. 0,02)

---

## [2026-09-24] — Manning bot v7, contenders al batch y el jueves de ATL @ GB

**Qué se hizo:**
- **Publicado**: previa del TNF (alternativa A: récord de estrenos en Lambeau +
  Atlanta con una sola visita a la Red Zone) y cita al hilo de Rubén Ibeas sobre
  el play action de Green Bay (Love, +0,30 EPA con PA 2023-25, 8º de 58 QBs)
- **FTN de la semana 2 llegó HOY** (1 de 16 partidos esta mañana, 16 de 16
  tras refrescar): el aviso del CLAUDE.md se cumplió al pie de la letra
- **Manning bot v7**: no podía predecir NINGUNA jornada sin jugar (las tablas de
  features solo tenían partidos jugados → SIN MUESTRA eterno; y si se colaba,
  Elo/SOS/QB a 0,5 o 0 en silencio). Nuevo `tablas_soporte()` con fila para el
  próximo partido de cada equipo. El QB venía de `player_stats.csv.gz`,
  congelado en 2024 sin error: pasa a `stats_player_week` con cpoe en vez de
  dakota. Reentrenado: 69,2 % vs 68,2 % del mercado (v6: 68,9 %). Prueba de
  equivalencia en `lab/manning_test_futuro.py` (29/30 partidos idénticos)
- **El bot se estrena en público en la semana 4** (jueves 1-oct, sin balance de
  la 3); fijado en `borradores_prompt.md` y el calendario
- **`contenders_tracker.py` al batch del martes desde la semana 5**
  (`CONTENDERS_DESDE`) y guardando por `salida()` en `liga/`
- **@Packers_Espana** añadida a los Packers en `docs/cuentas-fans.md`
- **Descartados por muestra**: la respuesta a Rubén sobre la OL bajo centro
  (2 partidos, 15 pases bajo centro) y el reparto de presión por posición: sin
  PFF no se puede atribuir a un liniero, y las etiquetas de posición del rival
  (DE en un 3-4, "LB" en PFR) no dicen por dónde entra la presión

**Archivos modificados:** `Manning_bot.py`, `contenders_tracker.py`,
`semana_auto.py`, `borradores_prompt.md`, `docs/calendario-posts.md`,
`docs/scripts-catalog.md`, `docs/cuentas-fans.md`, `lab/gb_*.py`,
`lab/manning_test_futuro.py`, `lab/verif_previa_atl_gb.py`

**Pendiente:**
- Viernes: análisis del ATL @ GB por los dos lados (sin FTN)
- Martes 29: comprobar en el log que el bot saca picks de la semana 4 con el
  modelo v7 y que el redactor NO escribe balance de la semana 3
- Pieza temática: el play action funciona aunque no corras (correlación 0,02 en
  128 equipos-temporada, `lab/gb_play_action_2.py`)
- PFF+ sigue sin contratar: bloquea las presiones por liniero

---

## [2026-09-23] — El arreglo de especiales entra en produccion

**Qué se hizo:**
- **`MVPsSemana.calc_st` porta el arreglo** de `lab/mvps_st_fix.py`: el EPA de
  equipos especiales ya no acredita al retornador la jugada entera. Se añaden
  `descartes_retorno()` y `_serie()`, y `calc_st` acepta un `traza` opcional
  para ver qué jugadas se descartan. Comprobado: la semana 2 de 2026 pasa de
  R.Shaheed (+6,731) a S.Moore (+5,402) y la semana 1 no cambia de líder
- **`salidas/2026/w02/textos/borradores_posts.md` reescrito a mano**: el 4/5 del
  hilo de MVPs pasa de Shaheed a Moore (dos alternativas), la apertura 1/5 deja
  de nombrarlo, y el Power Ranking [B] corrige "de las peores de la NFL" por
  "la 26ª": son SIETE los equipos que conceden más que Buffalo, no seis (al
  borrador se le escapó WAS, +0.151). Regenerada `cola_posts.html`
- **`lab/mvps_st_fix.py`** guarda ahora la versión vieja como `calc_st_legacy`
  y compara contra la de producción, para que el cotejo siga sirviendo
- **Publicados los posts del miércoles**: Power Rankings y el hilo de MVPs de
  5 tuits, ya con Moore en el 4/5. Verificado antes de publicar el desglose de
  cada líder (regla 11): Lloyd +16,540 son un sack y dos INT suyas; Purdy es
  además el máximo corredor de SF con 30 yardas
- **Verificado "su primer pase en la NFL"** (Jack Strand, 3/5 del hilo) a
  petición de Luis: cierto. Atlanta jugó con dos QB —Cooper Rush hasta el
  tercer cuarto y Strand desde el 3:08—, así que la primera INT de Lloyd es a
  Rush y la segunda, el pick six, al primer pase de Strand. Lo titula así el
  propio vídeo de NFL.com. Strand es el 4º QB desde 1991 que se estrena con un
  pick six, tras Favre, Winston y Darnold: dato no usado, lo cubrieron FOX y
  Yahoo el mismo domingo y no pasa el listón de "¿lo tiene alguien más?"

**Archivos modificados:** `MVPsSemana.py`, `CHANGELOG.md`; fuera de git:
`lab/mvps_st_fix.py` y `salidas/2026/w02/`

**Aprendido:** portar el arreglo no rehace lo ya escrito. Los borradores y la
cola de una semana se generaron con el cálculo viejo y hubo que reescribirlos
y regenerar la cola a mano.

**Pendiente:**
- Que `estado_datos` cuente partidos del FTN, como hace con PFR
- Decidir si el descarte por penalty se limita a las del equipo que patea
- Publicar (o no) la pieza de los Raiders (Dean + Walker)
- Arreglar cómo elige al quarterback la línea "QB" de `resumen_partido.py`

---

## [2026-09-22] — Martes de la semana 2, arreglo de especiales y reacción a Ecos de la NFL

**Qué se hizo:**
- **Publicados los tres posts del martes** (dato de la semana + los dos del
  Monday Night). Correcciones sobre el borrador automático: los Giants ganaron
  a Dallas EN CASA (28-20), no "en Dallas"; fuera el `z=+2.52`; confirmado que
  Aaron Donald vuelve por primera vez desde 2023; el parte de Dart ya existía
  (esguince de LCM). En los posts de NYG no se cita ningún número de QB: el PBP
  dice Dart 5 pases y Winston 29
- **`lab/mvps_st_fix.py`** (nuevo): `calc_st_v2` arregla el crédito de equipos
  especiales, que acreditaba al retornador la jugada entera. R.Shaheed pasa de
  +6,731 a +0,924 y el líder de la semana 2 pasa a S.Moore (GB). La semana 1 no
  cambia de líder. El hilo de MVPs del miércoles se rehace con Moore en el 4/5
  y la apertura 1/5 corregida
- **`borradores_prompt.md`**: reglas 10 (nada de `z` ni diagnósticos internos en
  el texto) y 11 (desglosar el EPA de un líder antes de convertirlo en elogio)
- **Reacción a Ecos de la NFL 2x19** (Substack, RSS público): de las afirmaciones
  del episodio sale UNA pieza, la de los linebackers de Las Vegas. Nakobe Dean y
  Quay Walker están en 19 de los 46 acarreos con placador identificado (41 %) y
  el mayor golpe defensivo del curso es un fumble forzado por Dean
- **Detectado**: `estado_datos.txt` daba `ftn_charting OK` con 1 partido
  charteado de 16 en la semana 2

**Archivos modificados:** `borradores_prompt.md`, `docs/decisiones.md`,
`CHANGELOG.md`, `CLAUDE.md` (aviso de cobertura del FTN), `.gitignore`
(`lab/`, `node_modules/`); en local, sin git: `lab/mvps_st_fix.py` (nuevo) y
`salidas/2026/w02/`. `lab/` pasa al `.gitignore`: sigue la decision del
21-sep de no commitear los experimentos

**Descartado por la verificación (regla 4):** "la mejor defensa de la liga" como
titular de la pieza de los Raiders — quitando la única jugada del fumble de
Dean, LV cae de 1ª a 5ª; y "0 de 5 corriendo en 3er down", porque de esas cinco
jugadas una es un scramble en 3&15 y otra un snap abortado de los Chargers.

**Pendiente:**
- Portar `calc_st_v2` a `MVPsSemana.py` antes del batch del martes que viene
- Que `estado_datos` cuente partidos del FTN, como hace con PFR
- Decidir si el descarte por penalty se limita a las del equipo que patea
- Publicar (o no) la pieza de los Raiders

---

## [2026-09-21] — Piezas de Johnson y Waddle, y reacción a podcasts

**Qué se hizo:**
- **Boletín Week 2 Review de SumerSports** (buzón `cuartaydato@gmail.com`, leído por
  Chrome): de ahí sale el ángulo de Johnson vs Flores, con las cifras recalculadas
  con nuestro PBP. Su 77,5 % de blitz no se usa: FTN solo tiene 179 jugadas de la sem. 2
- **`lab/johnson_peor_partido.py`**: los 70 partidos de Ben Johnson cantando jugadas;
  el 31,9 % del domingo es el peor, y ya iba en 31,7 % antes de la lesión de Williams
- **`lab/waddle_reparto.py`**: dos PNG, el reparto de objetivos y su efecto. El envío
  medio a Waddle pasa de 4,3 a 15,3 yardas y el pase de Denver de -0,45 a +0,27 EPA
  por intento. La cuota se calcula igual que en `destacados.py`, para que coincida
- Las dos piezas pasan a LUNES en la cola, porque responden a podcasts y caducan;
  de Waddle se elige la [B]. Los PNG se quedan sin título, a petición de Luis
- **Reacción a podcasts**, formato nuevo: probado con El Nickel (YouTube), PepeDiario
  (de pago, con la sesión de Luis) y 100 Yardas (Apple). Lista de lo comprobable y
  una sola pieza por programa. De 100 Yardas no salió ninguna
- Transcripción: subtítulos de YouTube con `yt-dlp`; iVoox y Apple, con Whisper
  `base` en trozos de 19 min (el `small` de 74 min lo cortó la falta de memoria).
  En Windows, Whisper se salta trozos enteros por `UnicodeEncodeError`
- **Detectado**: la línea "QB" del PNG de `resumen_partido.py` no siempre es el
  titular (HOU salía con K.Kroeger jugando Stroud; WAS, con Mariota)

**Archivos modificados:** `lab/johnson_peor_partido.py` y `lab/waddle_reparto.py`
(nuevos, sin commitear), `CLAUDE.md`, `docs/decisiones.md`; en local, sin git:
`salidas/2026/w02/` (borradores, cola y PNG de `liga/`)

**Pendiente:**
- Arreglar cómo elige al quarterback la línea "QB" de `resumen_partido.py`
- Confirmar en X que `@PepeBrasin` es Pepe de PepeDiario y `@Rubenibg`, Rubén Ibeas
  de El Nickel (las dos ya están en `cuentas-fans.md`, pero como aficiones)
- Los scripts de `lab/` quedan sin commitear, por decisión de Luis

---

## [2026-09-21] — Posts del lunes de la semana 2 y carpetas por cajones

**Qué se hizo:**
- **Posts del lunes (semana 2)**: 15 secciones con dos alternativas cada una —
  14 partidos del domingo y el Sunday Night con post por equipo (IND y KC).
  El TNF no lleva post: se cubrió el viernes, como manda el calendario
- El batch del lunes NO arrancó a las 10:00 (sesión sin abrir); lo recuperó la
  tarea de inicio de sesión a las 12:36 y generó todo sin fallos
- **Dos trampas del punto (4) de la verificación, esquivadas**: la línea "QB"
  del PNG de resumen no siempre es el titular (HOU salía con K.Kroeger cuando
  jugó Stroud; WAS con Mariota siendo Daniels el titular) y las 108 yardas por
  tierra de Baltimore son del EQUIPO, no de Henry (16-68 en `destacados.txt`)
- **Carpetas de la semana por cajones**: `previas/`, `partidos/`, `liga/` y
  `textos/` dentro de cada `w{NN}`, con `cola_posts.html` arriba del todo.
  Lo reparte `pbp_loader.salida()` por el nombre del fichero; migradas las
  carpetas ya existentes de 2025 y 2026
- **`cola_posts.py` encuentra por fin las imágenes de la jornada siguiente**:
  antes resolvía los `IMAGEN:` contra la carpeta de la semana en curso, así que
  las piezas de viernes, sábado y domingo (que viven en `w{N+1}`) salían con
  "No se encuentra la imagen". Ahora indexa las dos semanas y todos los cajones
  y enlaza con ruta relativa
- **`Previas.py`**: el PDF combinado deja de caer en la raíz del repo y va a
  `w{NN}/previas/previas_{season}_w{NN}.pdf`, con sus PNG

- **El batch cierra el log siempre**: los pasos salen a `pasos_del_dia()` y el
  `===== FIN BATCH {DIA}` se escribe desde un `finally`. Ese día el batch murió
  dentro del paso de borradores sin dejar ni `FALLO` ni `FIN`, y como la
  recuperación miraba la línea de INICIO, lo daba por hecho. Ahora mira la de
  FIN: un batch que empezó y no terminó también está pendiente, con tope de un
  relanzamiento (`INTENTOS_MAX`) para no entrar en bucle ni gastar dos veces
- Como consecuencia, el paso de borradores ya no BORRA el borrador anterior:
  lo aparta a `_previo.md`, que ahora un relanzamiento podría llevarse por
  delante trabajo verificado a mano
- Limpiados: `previas_semana_3_2026.pdf` de la raíz, los dos PNG de `_preview/`
  y `w01/posts_lunes.md` (ya copiado dentro de `borradores_lunes.md`)

**Archivos modificados:** `pbp_loader.py`, `cola_posts.py`, `semana_auto.py`,
`Previas.py`, `borradores_prompt.md`, `borradores_prompt_lunes.md`,
`CLAUDE.md`, `docs/calendario-posts.md`

**Pendiente:**
- Nada del batch del lunes: la corrida muerta se cerró a mano en `auto_log.txt`
  con su explicación, así que la recuperación no la relanza

---
## [2026-09-17 a 09-20] — Semana de publicación diaria, PFR arreglado y previas ordenadas

**Qué se hizo:**
- **PFR en temporada**: el acumulado (`advstats_season_*`) no trae la temporada en
  curso, así que `cargar_pfr` devolvía vacío y 8 scripts fallaban (cuatro de ellos
  dibujando presiones a 0 sin avisar). Ahora se reconstruye desde el semanal:
  `g` de snap counts, placajes de las stats de nflverse, `pos` del roster, ratios y
  passer rating recalculados. Validado contra 2025 (presiones 98,4% a ±1)
- **Participation confirmado**: no existe en temporada ni con otro nombre. FTN la
  cede solo al acabar el año (nflverse-data#88 y #51). Revisadas las 25 releases
- **`estado_datos.py`** separa acumulado y semanal de PFR (def y pass)
- **`Previas.py`**: PNG numerados por orden de kickoff (01 = TNF) y sello de frescura
  en el pie; el batch del sábado sacaba las previas de W+1 y con el TNF jugado se
  iba una jornada de más → nuevo `pbp_loader.proxima_semana()`
- **Calendario**: viernes (análisis del TNF), sábado (pieza de duelo) y primetime con
  dos posts, uno por equipo, con dos alternativas cada uno
- **Cada pieza en la carpeta de la jornada de la que habla**: viernes, sábado y
  domingo pasan a `w{N+1}`; `cola_posts.py` lee las dos carpetas y monta una página
- **Publicado**: previa del TNF (jueves), análisis BUF 41-31 DET por los dos lados
  (viernes), hilo Johnson vs Flores con dos PNG (sábado) e hilo de previas de 16
  tuits (domingo)
- **Hilo Johnson vs Flores**: los datos de SumerSports NO se reproducen con los
  nuestros (blitz +0,21 frente a su +0,30); el hilo se reescribió con nuestro ángulo
- **La verificación pilló 4 errores antes de publicar**: tres sedes o resultados mal
  (PIT, LV, TB) y un 0,00 de EPA que resultó ser real (los dos partidos se anulan)

**Archivos modificados:** `pbp_loader.py`, `estado_datos.py`, `Previas.py`,
`semana_auto.py`, `cola_posts.py`, `borradores_prompt.md`,
`borradores_prompt_lunes.md`, `CLAUDE.md`, `docs/calendario-posts.md`,
`docs/decisiones.md`, `lab/johnson_vs_flores*.py`

**Pendiente:**
- Actualizar la página del móvil (artifact del 16-sep): no tiene viernes, sábado ni domingo
- Commitear `lab/johnson_vs_flores.py` y `lab/johnson_vs_flores_png.py` si se reutilizan
- El primer balance y los picks del bot llegan con el batch del martes 22-sep (semana 3)
- Pocket time de PFR no está disponible hasta febrero

---
## [2026-09-16] — Equipos especiales en el power ranking y cola para el móvil

**Qué se hizo:**
- `power_rankings.py`: entra un 10% de equipos especiales (EPA neto por partido
  en kickoff, punt, FG y PAT); pesos 35/35/10/20 y `ET` en la etiqueta de cada barra
- CHI Bears: la cuenta buena es `@DaBearsSpain` (`@LaOseraFan` era incorrecta),
  corregida en `cuentas-fans.md`, `hilo_deberes_2026.md` y borradores de la w01
- PNG del power ranking de la w01 regenerado; posts [A] y [B] reescritos con los
  puestos nuevos (KC #2, DEN #31, NYG 11º). Publicado el [A] el 16-sep
- Cola de la w01 publicada como artifact privado para copiar texto e imágenes
  desde el móvil (https://claude.ai/artifact/NDdXRVEUivbK2wFuZs4jP9)

**Archivos modificados:** `power_rankings.py`, `docs/cuentas-fans.md`,
`docs/hilo_deberes_2026.md`, `docs/scripts-catalog.md`, `docs/decisiones.md`
(y en local, sin git: `salidas/2026/w01/` borradores, cola y PNG)

**Pendiente:** hilo de MVPs de la w01 (Luis, tarde-noche del 16-sep); posible
post de los Jets por equipos especiales (+8,6), sin redactar hasta verificar en web
qué jugadas lo explican

---

## [2026-09-15] — Tres fallos del batch del martes y la cola completa de la jornada

**Qué se hizo:**
- **Batch del martes arreglado**: la tarea no corrió (reinicio de Windows Update
  sin sesión iniciada) → tarea nueva "NFL2025 recuperar batch" al iniciar sesión
  con `semana_auto.py --recuperar`; el redactor headless recibía el prompt
  cortado (`claude.CMD` lo corta en el primer salto de línea) → ahora va por
  stdin; el bot sin muestra sale con código 3 y el log dice SIN MUESTRA
- **Power ranking sin récord del MNF**: `cargar_calendario` refresca si al cache
  le faltan partidos jugados, y `power_rankings.py` lo usa en vez de leer el parquet
- **Borradores del lunes en su propio fichero** (`borradores_lunes.md`): el
  martes borraba los del lunes. `cola_posts.py` junta los dos, agrupa por día,
  sigue el orden de la carpeta, admite varias imágenes y saca tarjeta de todo
  partido aunque no tenga post
- **Prompts**: un post por partido (antes 3), siempre con ficha + resumen;
  Monday Night en el martes (no lo pedía ningún prompt); menciones también en
  power rankings; MVPs como hilo de 5
- `MVPsSemana.py`: categoría ROOKIE, cruzando por `gsis_id` (hay dos J.Trotter)
- Publicados: los 16 posts de partido, MNF, dato de la semana (Chicago, con la
  aclaración de los scrambles: sin ellos lideraba Kansas City) y una cita al
  post de Walker con RYOE de NGS y el paquete con Tonga (4/4 en downs cortos)

**Archivos modificados:** `semana_auto.py`, `Manning_bot.py`, `pbp_loader.py`,
`power_rankings.py`, `MVPsSemana.py`, `cola_posts.py`, `borradores_prompt.md`,
`borradores_prompt_lunes.md`, `docs/calendario-posts.md`. Tarea de Windows nueva
(fuera del repo).

**Pendiente:**
- Miércoles 16: publicar power ranking e hilo de MVPs (en la cola)
- Lunes 21: primera corrida del redactor con un post por partido y timeout de
  1 h — revisar que termine y que respete ficha + resumen
- Martes 22: primeros picks del bot (semana 3); comprobar que la tarea de
  recuperación actúa si vuelve a saltarse un batch

---

## [2026-09-14] — El cache servía jornadas a medias

**Qué se hizo:**
- **Bug encontrado el lunes de la semana 1**: el cache del PBP tenía 2 partidos
  (miercoles y jueves) y `estado_datos.py` decía "al dia". La liga llevaba 15.
  La causa: solo se re-descargaba si el calendario mostraba una semana
  POSTERIOR a la del cache, y el jueves y el domingo son la misma semana
- `_info_schedules()` devuelve ahora un tercer valor, los partidos REG jugados,
  y `cargar_pbp` se refresca si le faltan partidos aunque la semana coincida.
  Nuevo helper `partidos_jugados(season)`
- Mismo arreglo en `_cargar_auxiliar` (tenía el punto ciego equivalente: solo
  refrescaba con el cache a 3+ días). `stats_team` tenia 2 partidos con 15
  publicados. El chequeo por partidos exige 6 h de antigüedad para no
  re-descargar en bucle una fuente retrasada de origen
- `estado_datos.py` cuenta partidos además de semanas en las fuentes con
  `game_id`, y normaliza `season_type` ("REG" en el PBP, "Regular" en el QBR de
  ESPN — la comparación estricta daba un falso "faltan 15 partidos")
- Verificado: cache falseado a 2 partidos → se re-descarga solo y quedan 15;
  temporadas pasadas no disparan descargas; segunda llamada en 0,1 s
- Generados los resúmenes de CHI 59-37 CAR (récord: 96 puntos, los más de una
  semana 1) y DET 31-30 NO (prórroga), con 4 borradores de posts
- Generados los 15 partidos de la jornada: 30 PNGs en `salidas/2026/w01/`
- **Los resúmenes se nombran por orden de kickoff**: `NN_resumen_VIS_vs_LOC`,
  con NN del calendario (01 el inaugural del miércoles, 15 el Sunday Night).
  Helper nuevo `orden_partido(season, week, *equipos)` en `pbp_loader`, que
  ademas devuelve visitante/local, asi que el nombre ya no depende del orden en
  que se teclean las siglas (convivian `resumen_LA_vs_SF` y `resumen_SF_vs_LA`
  del mismo partido). Los 30 ficheros de la w01 renombrados
- **Los resumenes entran en el batch del martes**, y de TODOS los partidos:
  paso nuevo `resumenes()` en `semana_auto.py`, entre el dato de la semana y
  los power rankings. Generarlos no es editorial; elegir cual se publica si.
  Un partido caido no tumba a los demas. Probado sobre la w01: 15/15 en ~3 min

- Redactados los 26 posts de la semana 1: uno por equipo de los 15 partidos
  (ganador y perdedor), con los numeros validados contra el calculo que imprime
  los PNGs y los 15 partidos verificados en web
- **Derogada la regla "angulo negativo, sin mencion"**: se etiqueta siempre,
  gane o pierda el equipo (decision de Luis). Tocados `CLAUDE.md`,
  `borradores_prompt.md`, `docs/cuentas-fans.md` y `docs/post-ejemplos.md`;
  la entrada de ago-2026 en decisiones queda marcada como derogada, no borrada

- **`under_center.py` nuevo**: serie de liga de las ultimas 5 temporadas en la
  misma semana + cambio de cada equipo respecto a su temporada anterior. Sale
  de un boletin de SumerSports y esta contrastado contra sus cifras: coincide
  en los 10 equipos comprobados, 4 al decimal. Semana 1 de 2026: la liga pasa
  del 29,4% al 42,1% bajo centro y el EPA de esas jugadas de -0,005 a +0,017
- **`ficha_tactica.py` nuevo**: 11 metricas de calidad + 3 de identidad (bajo
  centro, scrambles), que van sin ganador porque no son mejores ni peores.
  Reproduce 17 de las 28 casillas de las fichas de SumerSports con datos
  propios. Nacio con percentiles contra 2025 y Luis los mando quitar el mismo
  dia: ahora es cara a cara, la barra mide el valor y el color el signo (rojo =
  EPA negativo aunque gane la fila). De paso el script baja de ~40 s a 2 s
- **Batch del lunes**: `semana_auto.py --dia lunes` genera resumenes y fichas
  tacticas de todos los partidos del domingo, bajo centro, `destacados.txt` y
  tres borradores de posts de partido con `borradores_prompt_lunes.md` (nuevo),
  mas su cola HTML. El Monday Night lo recoge el batch del martes. Tarea de
  Windows "NFL2025 batch lunes" ya creada, clonada del XML de la del martes
  (mismo Python, mismo directorio, StartWhenAvailable). A las **10:00**, no a
  las 8:00: el Sunday Night acaba sobre las 5:30 hora espanola y nflverse puede
  no haberlo publicado todavia
- **`destacados.py` nuevo**: rastrea la jornada y ordena lo que merece post en
  cuatro familias — extremos, contradicciones, cambios de identidad y jugadores
  desatados. Es la fuente del redactor del lunes, que tiene PROHIBIDO leer
  cifras de un PNG
- **Corregido un dato falso antes de publicarlo**: el borrador del post de los
  Packers decia "8 de las 11 facetas" y eran **6 de 11**. Se conto a ojo sobre
  el PNG en vez de contra el script. Lo destapo `destacados.py`. Anotado en
  `docs/decisiones.md` como aviso de metodo
- **Posts de la jornada** en `salidas/2026/w01/posts_lunes.md` (fichero aparte a
  proposito: el batch borra `borradores_posts.md` antes de escribir). Hoy se
  publica un hilo de dos sobre el bajo centro — el post de liga abre y el de los
  Ravens remata con el boxscore de BAL-IND; Packers, Saints y Bills quedan
  pendientes. Los de contradicciones caducan, los historicos no
- **Hallazgo propio**: Baltimore jugo el 55,0% bajo centro ante Indianapolis
  con Lamar de QB, su SEGUNDO registro desde 2018 (el maximo es 60,4% ante
  Denver en la semana 9 de 2024, sobre 107 partidos). La afirmacion del boletin
  de SumerSports de que fue el mayor de su carrera NO se sostiene con datos
  publicos. Un primer borrador dijo "33,3%, record en 113 partidos": ese 33%
  contaba solo sus pases y carreras, dejando fuera los acarreos de Henry, y
  contradecia el 55% del grafico. Lo vio Luis antes de publicarlo.
  Y el +0,229 EPA/jugada de Buffalo en
  Houston es el 3er mejor de los 58 partidos contra los Texans desde 2023 — la
  afirmacion ordinal del boletin aguanta con nuestro modelo aunque el decimal
  no coincida
- **Contraste con el boletin de pago** (ver `docs/decisiones.md`): usan su
  propio modelo de EPA (el nuestro sale siempre mas alto, entre 0,009 y 0,080)
  y no documentan exportacion de datos. No se paga SumerPass; sigue el plan de
  PFF+ anual, que ahora cuesta 99,99 $ y no los 79,99 $ de la wishlist
- **Calendario coherente**: la cabecera decia "dos tareas programadas" (son
  tres), la tabla ponia el batch del lunes a las 8:00 (quedo a las 10:00) y la
  fila del resumen seguia asignada al martes. Ademas el batch del martes
  regenera ahora tambien las FICHAS: sin eso el Monday Night se quedaba sin la
  suya y la tabla prometia algo que no pasaba. La semana pasa de 6 a 7 posts
- **Cuarto punto de verificacion en `CLAUDE.md`**: comprobar que la metrica MIDE
  lo que la frase dice (mismo conjunto de jugadas, mismo sujeto) y que el numero
  del texto coincide con el de la imagen. Sale de los dos fallos del dia, los
  dos con el numero bien calculado y la frase mal

**Archivos modificados:** `pbp_loader.py`, `estado_datos.py`,
`resumen_partido.py`, `semana_auto.py`, `cola_posts.py`, `under_center.py`
(nuevo), `ficha_tactica.py` (nuevo), `destacados.py` (nuevo),
`borradores_prompt.md`, `borradores_prompt_lunes.md` (nuevo), `CLAUDE.md`,
`docs/scripts-catalog.md`, `docs/calendario-posts.md`, `docs/cuentas-fans.md`,
`docs/post-ejemplos.md`, `docs/decisiones.md`, `CHANGELOG.md`.
Fuera del repo (`salidas/` esta en .gitignore): 46 PNGs de la w01,
`destacados.txt` y `posts_lunes.md`. Y una tarea nueva en el Programador de
tareas de Windows.

**Pendiente:**
- PFR semanal, snap counts y QBR van genuinamente retrasados en nflverse (2 de
  15 partidos tras forzar la descarga): repetir el jueves
- Sigue sin decidir lo del QB destacado de la ficha (ahora los Saints muestran
  a T.Shough -1.0 pese a sus 410 yardas)
- **Verificar el guion de Atlanta en Red Zone**: su ficha no muestra ninguna
  jugada dentro de la 20 en todo el partido. Es verosimil (marcaron desde
  fuera), pero no usar ese dato en un post hasta comprobarlo
- Sin publicar: Packers, Saints y Bills de `posts_lunes.md`, mas los 26 posts
  de partido escritos antes. El material de la semana 1 caduca
- El batch del lunes se estrena el 21-sep: hasta entonces no se ha visto correr
  entero con `claude -p`. Conviene mirar el log de esa primera vez
- PFF+ anual sigue sin contratar (99,99 $, decidido en agosto)

---

## [2026-09-11] — Semana 1 de 2026: resúmenes de los dos primeros partidos

**Qué se hizo:**
- Generados los 4 PNGs de `resumen_partido.py` de la semana 1: SEA 13-10 NE
  (Kickoff Game) y SF 27-7 LA (MCG de Melbourne, primer partido oficial en
  Australia)
- **`resumen_partido.py` acepta siglas alternativas**: `LAR`→`LA` (los Rams son
  "LA" en nflverse), más `JAC`, `WSH`, `LVR`, `GNB`, `KAN`… Antes `LAR` moría con
  "No se encontro el partido" desde la galería web. El error ahora lista los
  partidos disponibles de esa semana
- **Norma de las "Claves del partido" con respaldo**: con menos de 3 partidos en
  la temporada en curso usa la regular anterior entera, rotulado en subtítulo y
  pie. En semana 1 los dos PNGs salían vacíos ("Sin desviaciones con muestra
  suficiente")
- Borradores de 4 posts (uno positivo y otro negativo por partido), todos con
  los números impresos en los PNGs. Descartada una primera ronda que era resumen
  de lo ocurrido: sin dato propio no aporta nada frente a cualquier web
- **Presiones de los 49ers: no hay dato público todavía.** Del PBP salen 8 golpes
  al QB y 0 sacks en 28 dropbacks (4 de Odighizuwa); las presiones con *hurries*
  necesitan charting (FTN sin publicar, PFR publicado pero vacío). Ni PFF ni
  49ers Webzone ni SI dan el total

**Archivos modificados:** `resumen_partido.py`, `CHANGELOG.md`,
`docs/decisiones.md`, `docs/scripts-catalog.md`

**Pendiente:**
- La ficha del partido elige como QB destacado al de mejor EPA: en los Rams sale
  "S.Bennett +0.2", que solo jugó el último drive, con Stafford (15/25, 155 yds)
  en negativo. Propuesto cambiarlo al QB con más jugadas de pase; sin decidir
- Repetir los resúmenes cuando FTN y PFR publiquen 2026: añaden la faceta de
  presión, que ahora se cae de las claves
- Sin publicar ninguno de los 4 posts

---

## [2026-08-26] — Primer contacto con un narrador de la NFL en España

**Qué se hizo:**
- Redactado y **enviado** el mail de presentación a Pepe (narrador de NFL en
  español, aficionado de Buffalo). Objetivo: solo presentarse, sin pedir nada;
  la oferta latente es un documento de previa/post-partido por encuentro
- Como muestra van tres PNGs ya generados de `salidas/2025/w18/`:
  `informe_ataque_BUF`, `informe_defensa_BUF` y `ataque_por_personal_ofensivo`
- **Dato verificado** contra `ataque_por_personal_ofensivo_2025_w18.png`:
  Buffalo fue el mejor de los 32 equipos con personal 13 (+0.394 EPA), por
  delante de los Rams (+0.234). Corregido en el mail, que decía solo "más que
  los Rams". Salvedad conocida: BUF lo usó 50 snaps y LAR 331
- Otro hallazgo del informe de BUF, no usado en el mail pero sí anotado: nº1 de
  la NFL en EPA/carrera y a la vez peor hueco de la liga por el lado del tackle
  izquierdo (-0.40 EPA, #32)
- Correcciones de estilo al borrador del usuario: "personal 13" en vez de
  "posiciones de 3 TEs", comas, tildes y signos de apertura

**Archivos modificados:** ninguno (el mail se escribió y envió fuera del repo)

**Pendiente:**
- Esperar respuesta. Si contesta, preparar una previa real de un partido
- Los informes adjuntos son de la temporada 2025; sin comprobar si Buffalo movió
  la línea ofensiva este offseason, cosa que cambiaría la lectura del hueco del LT

---

## [2026-08-24] — Cola de copiar y pegar, estilo alineado y cierres del hilo

**Qué se hizo:**
- **`cola_posts.py` nuevo (nivel 2.5)**: convierte `borradores_posts.md` en
  `cola_posts.html` — tarjeta por alternativa, PNG visible, botón Copiar y
  caracteres recontados en Python (cruce contra lo que declara el redactor).
  Lo lanza el batch del martes tras los borradores. Descartada la API de X
- **Formato de borradores como contrato**: `borradores_prompt.md` fija sección,
  línea `IMAGEN:` y cada alternativa en un bloque cercado, para que el parser
  no dependa de markdown libre. Si el redactor se sale, la página lo dice
- Verificado con clics reales: copiar→pegar devuelve el texto exacto, y también
  por el camino de `execCommand` que es el que corre al abrir con doble clic
- **`docs/post-ejemplos.md` reescrito** como referencia de temporada, con tres
  ejemplos buenos y uno flojo comentado; los de draft quedan aparte y marcados.
  De paso, de cp1252 a UTF-8
- **`CLAUDE.md`**: estructura de temporada separada de la de draft, que se
  contradecían; línea de menciones; y restaurados 39 caracteres perdidos (U+FFFD)
- **Regla nueva**: si el ángulo del post es negativo para el equipo, no se
  etiqueta a su afición. Propagada a CLAUDE.md, el prompt, cuentas-fans y ejemplos
- **Hilo "Deberes 2026" cerrado**: los 31 tuits con `#NFL | #Equipo | @cuentas`,
  ninguno pasa de 280 (221-276), conteos recalculados. Sin tocar ningún dato
- Limpieza de la tabla de cuentas: fuera @9MICHEL9, @TomasTDN y @PabloFR_

**Archivos modificados:** cola_posts.py (nuevo), semana_auto.py, borradores_prompt.md, CLAUDE.md, docs/post-ejemplos.md, docs/calendario-posts.md, docs/cuentas-fans.md, docs/scripts-catalog.md, docs/hilo_deberes_2026.md

**Pendiente:**
- La primera corrida real del martes dirá si el redactor respeta el contrato de
  formato — hasta la semana 1 de 2026 no hay con qué probarlo
- ATL e IND siguen sin cuenta de aficionados: sus tuits del hilo van sin mención
- El batch del sábado seguirá fallando cada semana hasta que haya datos de 2026

---

## [2026-08-21] — Calendario de posts y nivel 1 de automatizacion

**Qué se hizo:**
- **Calendario semanal decidido** (docs/calendario-posts.md): martes dato +
  resumen, miercoles power rankings + MVPs, jueves bot con balance publico y
  gancho del TNF, domingo por la mañana el HILO de la jornada con una previa
  por partido, tematica quincenal. Viernes y sabado sin publicar
- **`semana_auto.py` nuevo**: batch de generacion (la maquina genera, Luis
  revisa y publica — la verificacion triple no se automatiza). Dos tareas de
  Windows registradas: martes 8:00 y sabado 23:00, con StartWhenAvailable.
  Log en salidas/auto_log.txt; un paso caido no arrastra al resto
- **Previas.py: deteccion de partidos desde el calendario** (cargar_calendario)
  en modo jornada — desde el PBP era una trampa: el sabado la semana N solo
  tiene el TNF y el hilo salia con un solo partido. Verificado: 16 partidos,
  16 PNGs + PDF
- Verificado el batch completo con la semana 18 de 2025; los pasos del bot
  avisan correctamente de que 2026 no ha empezado
- Decision de marca: pronosticos del bot PUBLICOS con balance honesto

**Archivos modificados:** semana_auto.py (nuevo), Previas.py, docs/calendario-posts.md (nuevo), .gitignore, docs/scripts-catalog.md

---

## [2026-08-21] — Tres mejoras de tarjetas: origen cruzado, WP con línea y pies honestos

**Qué se hizo:**
- **matchup_intel: sección nueva ORIGEN DE LA PRESIÓN** — el cruce del backlog:
  por dónde genera presión la defensa (PFR real) contra por dónde la cede el
  ataque (atribución sacks+hits), por 100 dropbacks con media de liga y rank
  por origen. Badge RIESGO/EXPLOIT con umbral de desvío conjunto ±2,5. Fuera
  del Top-3 (unidades distintas al EPA). Los números cuadran con los informes
  de equipo y con los dos scripts de origen
- **resumen_partido: la curva de WP usa `vegas_home_wp`** (y `vegas_wpa` para
  el Top-3), con fallback a la neutral. El favorito arranca en su probabilidad
  pregame, no en 50 %; el título dice qué versión dibuja
- **informe_equipo: pie del bloque PRESIÓN honesto por cara** — en defensa las
  flechas suman el KPI (misma fuente PFR, "n=158 presiones"); en ataque son
  atribución sacks+hits que NO suma el KPI de arriba y ahora lo dice
  ("n=98 sacks+hits"). Cierra el pendiente del n= ambiguo
- **informe_equipo: media de liga en las claves de hueco** (commit anterior
  d667087) — un +0.06 interior con liga en -0.04 ya se explica solo

**Archivos modificados:** matchup_intel.py, resumen_partido.py, informe_equipo.py, docs/backlog.md

---

## [2026-08-21] — Manning Bot v6: alcanza al mercado (68,9 % vs 68,2 %)

La bateria de experimentos de la mañana encontro dos palancas que suman, y
juntas cierran el hueco con la linea de apuestas que la v5 nunca cerro.

**Qué se hizo:**
- **Regresion del margen de puntos** (XGBRegressor+Ridge → probabilidad via
  normal) promediada con el clasificador de siempre. El 27-24 enseña mas que
  el gano/perdio: +1,7 pts ella sola
- **7 features de estabilidad**: success rate (of/def), EPA en situacion
  neutral (wp 5-95 %, fuera garbage time), EPA de pase en downs 1-2 (of/def)
  y EPA de equipos especiales — fase que el bot ignoraba. +1,7 pts solas
- **Resultado walk-forward 2022-2025**: 68,9 % vs 68,2 % del mercado (v5:
  65,7 %), ganandole en 3 de 4 temporadas; en discrepancias pasa de acertar
  el 37,5 % al 54,5 % (n=77, no venderlo como ventaja sistematica). Robusto a
  la semilla (68,2-69,0 %). El Brier global sigue una pizca peor (0,2112 vs
  0,2083); en 2024 tambien lo gana
- Descartado con numeros: calibracion isotonica, mezcla bot+mercado, poda de
  features y el parte de lesiones de QB (el bot ya sabe quien titula:
  schedules trae home_qb_id/away_qb_id). Detalle en docs/backlog.md
- **Bug pre-temporada arreglado**: la reconstruccion de game logs intentaba
  descargar el PBP de la temporada a predecir, que antes del kickoff no
  existe (404). Ahora se omite si no hay partidos jugados
- Caches pbp_{season}.parquet migrados desde los pbp_full locales (las 4
  columnas nuevas sin re-descargar nada)
- Modelo reentrenado y guardado (`ModeloManningV6`, 39 features). Ojo: los
  .pkl de v5 no cargan con el codigo v6 — reentrenar en vez de cargar

**Archivos modificados:** Manning_bot.py, docs/backlog.md, docs/scripts-catalog.md, manning_bot_model.pkl, lab/manning_exp_bateria.py (nuevo)

---

## [2026-08-21] — Manning Bot reentrenado y medido contra el mercado

**Qué se hizo:**
- **Modelo reentrenado con 2015-2025** (antes iba hasta 2024). Walk-forward
  medio 0,655 de acierto; `home_impl_prob` sigue siendo la feature dominante
  (0,118, casi el triple que la siguiente). `manning_bot_model.meta` ya no
  avisa de caducidad
- **`--bench` nuevo: el bot contra la línea de apuestas.** Walk-forward
  2022-2025, 953 partidos. **El bot pierde**: 65,7 % vs 68,2 % de aciertos y
  peor Brier en las cuatro temporadas. Discrepa del mercado en el 10,1 % de
  los partidos y ahí acierta solo el **37,5 %** — la discrepancia es ruido, no
  ventaja. No se publica como "bot vs Vegas" ganador; queda como línea base
  interna que cualquier mejora del modelo tiene que superar
- No hizo falta `vegas_wp` para esto: el moneyline de schedules cubre el 100 %
  de los partidos desde 2015 y es la misma información
- **Flags para correr sin teclado**: `--retrain` / `--no-retrain` / `--week N`
  / `--bench`. Antes el script paraba en dos `input()` y no se podía programar
- **Bug latente arreglado en `load_pbp`**: el caché `pbp_{season}.parquet` se
  daba por bueno solo por existir. En disco había ficheros de una versión
  anterior con 5 columnas en vez de 19, así que la primera reconstrucción de
  game logs habría reventado con un `KeyError`. Ahora se valida el esquema y
  se vuelve a descargar si faltan columnas

- **Experimentos de mejora, medidos contra la línea base** (scripts en `lab/`,
  probs walk-forward reutilizables en `lab/manning_probs_wf.parquet`):
  - Diagnóstico: el hueco con el mercado está TODO en semanas 5-17 (65,7 % vs
    68,8 %); en semanas 1-4 y 18 empata. Es información de alineación, no matemática
  - Calibración isotónica: empeora el Brier. Descartada
  - Mezcla bot+mercado: el mejor peso da +0,5 pts (ruido) con peor Brier. Descartada
  - `d_qb_out` (titular Out/Doubtful del parte de lesiones): señal real (el
    equipo sin titular gana el 31,3 %) pero cubre solo el 1,3 % de team-weeks
    (los IR no salen en el parte semanal) y el modelo empeora. No entra en producción
  - Pista abierta: en las 7 discrepancias fuertes (>60 % confianza) el bot
    acertó el 57 % — muestra mínima, vigilar en 2026

**Archivos modificados:** Manning_bot.py, docs/backlog.md, manning_bot_model.pkl, manning_bot_model.meta, lab/manning_experimentos.py (nuevo), lab/manning_exp_qb_out.py (nuevo)

**Pendiente:**
- Sigue vivo: comprobar `pbp_participation_2026` en la semana 2 con `python estado_datos.py`
- Sigue vivo: confirmar en vivo que `injuries` se actualiza
- Sigue vivo: lanzar `python generar_caches.py 2026` tras la semana 4
- Sigue vivo: el `n=` del bloque de presión del informe significa cosas distintas en cada cara con la misma etiqueta

---

## [2026-08-16] — Espejo defensivo de la presión y rediseño del informe de equipo

**Qué se hizo:**
- **`dline_presion_origen.py` nuevo**: desde dónde genera presión cada defensa, con heatmap de los 32 y diagrama de campo con flechas convergiendo sobre el QB. Se destrabó porque `pfr_advstats` da presiones reales (con hurries), que era lo que faltaba en julio
- **Clasificación edge/interior corregida**: ni PFR ni nflverse valen (Parsons es "DL" y "LB" respectivamente). Se usa `depth_chart_position` + regla de peso (DE ≥280 lb = interior). Sin ella, GB salía como defensa de interior cuando es lo contrario
- **Cambio de medida en los tres scripts de presión**: de reparto porcentual a **tasa por 100 dropbacks**. El reparto engañaba — SF salía "60% exterior vs 49% de liga" cuando su tasa exterior está por debajo de la media
- **`informe_equipo.py` rediseñado**: cabecera comprimida, 3 KPIs, DOMINA y SUFRE simétricos en banda, franja de carrera por hueco al pie y bloque PRESIÓN unificado con mini-campo
- **DOMINA/SUFRE con 19 candidatos ocultos** (zona roja, downs, explosivas, turnovers, play-action, clutch, tendencia últimas 4, success rate, sacks, penalizaciones, two-minute, blitz, presión y huecos): solo salen si el equipo es extremo, para que el resumen aporte algo que no está dibujado
- **Cuatro radares con la métrica más redundante sustituida**, elegida midiendo correlación: QBs (pocket limpio r=0.905 con EPA global → % EPA de aire), WRs (tasa recepción r=-0.747 con aDOT → separación NGS), edges y DTs (disrupción/PJ r=0.933 con sacks → presiones/PJ reales)
- **`clasificacion.py` construido y borrado el mismo día** por decisión editorial: el dato está en cualquier web
- Verificado: 32 equipos generan sin fallos y sin problemas de contenido

**Archivos modificados:** dline_presion_origen.py (nuevo), oline_presion_origen.py, informe_equipo.py, comparador_qbs/wrs/edges/dts/cbs/safeties.py, pbp_loader.py, estado_datos.py (nuevo), docs/backlog.md (nuevo), docs/pff-wishlist.md, docs/decisiones.md, docs/scripts-catalog.md

**Pendiente:**
- **Reentrenar Manning Bot** antes de la jornada 1 (el `.pkl` es de 2015-2024; el script ya avisa)
- **Comprobar `pbp_participation_2026` en la semana 2** con `python estado_datos.py` — no tiene cron y de él dependen 13 scripts
- Confirmar en vivo que `injuries` se actualiza (el workflow localizado no corre desde ago-2025)
- Lanzar `python generar_caches.py 2026` tras la semana 4
- El `n=` del bloque de presión del informe significa cosas distintas en cada cara con la misma etiqueta

---

## [2026-08-15] — Auditoría de datos: 7 fuentes nuevas y un aviso serio

La auditoría del día anterior fue centrada en el código y no revisó qué datos
hay disponibles. Luis lo señaló. Al hacerlo bien aparecieron dos cosas grandes.

**`pfr_advstats` cubre media wishlist de PFF, gratis.** 190 assets de Pro
Football Reference, actualizados cada 6 h en temporada, sin usar en el
proyecto. Cubre los items 3 y 6 de `docs/pff-wishlist.md` exactamente como
estaban especificados: placajes fallados y cobertura por defensor (`tgt`,
`cmp_percent`, `yds_tgt`, `rat`, `dadot`). También presiones por jugador
(`prss`/`hrry`/`qbkd`), que la wishlist daba por imposible sin pagar. Siguen
siendo de PFF los items 1 y 8 (presión por liniero, bloqueo por hueco).

**`pbp_participation` no tiene cron.** Es `workflow_dispatch` manual: 8
ejecuciones en el historial, UNA durante la temporada 2025 (10-feb-2026, ya
acabada, rellenando 22 semanas de golpe). De ahí salen cobertura, personal,
presión y rutas → 13 scripts. `ftn_charting` sí corre cada 6 h pero no tiene
esas columnas, así que no sustituye.

**Cadencia verificada** leyendo los `cron` de nflverse-pfr, ngs-data,
nflverse-rosters y nflverse-ftn, y contando ejecuciones de la temporada 2025:
pfr_advstats 38 · snap_counts 40 · nextgen_stats 72 · participation 1.

**Nuevo:**
- 7 cargadores en `pbp_loader`: `cargar_pfr` (def/pass/rec/rush, acumulado o
  semanal), `cargar_ngs` (passing/receiving/rushing), `cargar_snaps`,
  `cargar_lesiones`, `cargar_qbr` (Total QBR de ESPN, 2006-2025),
  `cargar_stats_equipo` y `cargar_contratos` (OverTheCap, 51.952 filas).
  Nuevo helper `_cargar_global` para ficheros sin `{season}`.
- `estado_datos.py`: semáforo de fuentes — qué hay publicado, hasta qué semana
  llega y cuánto retraso lleva. Deriva la semana de participation desde el
  `nflverse_game_id`, que no tiene columna `week`. Lanzar cada martes.

**Otros huecos detectados, no atacados todavía:** el PBP tiene 372 columnas y
el proyecto usa 122. Sin tocar: `vegas_wp`/`vegas_wpa` (win probability con la
línea), `xyac_epa`/`xyac_mean_yardage` (YAC sobre esperado), `cp`,
`air_epa`/`yac_epa` (cuánto de un QB es su brazo y cuánto sus receptores),
`fixed_drive_result` y el bloque `drive_*` completo, y todo lo de equipos
especiales (`punt_attempt`, `kickoff_*`, `field_goal_attempt`, fair catches).

**Archivos:** pbp_loader.py, estado_datos.py (nuevo), CLAUDE.md,
docs/decisiones.md, docs/scripts-catalog.md, CHANGELOG.md

---

## [2026-08-15] — Auditoría de temporada: 8 fallos arreglados antes del arranque 2026

Auditoría de los 59 scripts ejecutándolos uno a uno contra los datos de 2025.
Ninguno fallaba con datos del año pasado; todos los fallos eran trampas que solo
se abrían al empezar la temporada nueva, más dos que llevaban meses mintiendo.

**Lo que engañaba (datos correctos, conclusión falsa):**
- **DatoSemana — la defensa no podía ganar nunca.** `off_epa` y `def_epa_allowed`
  son los MISMOS 32 valores repermutados (en una semana cada equipo juega un
  partido, y toda jugada tiene posteam y defteam): misma mediana, misma MAD,
  mismo max|z|. Verificado en la semana 9 (1.771 vs 1.771). Como el ataque se
  evaluaba primero y el desempate era `>` estricto, las 3 claves defensivas eran
  código muerto — 0 de 18 semanas en 2025. Ahora solo se evalúan las ofensivas y
  el titular se **reencuadra a defensa cuando el outlier es un desastre**:
  8 de 18 semanas dan ahora titular defensivo.
- **DatoSemana — equipos especiales ganaba 6 de 18 semanas** con `min_plays=6`:
  un punt bloqueado sobre 6 jugadas parecía más extremo que un ataque brillante
  sobre 65. Mínimo a 10 + `penalizacion_muestra()` que encoge el z por tamaño de
  muestra. Baja a 5/18, todas con n=11-15 y EPA de -0.7 a -0.95 (historias reales).
- **pbp_loader — caches congelados en silencio.** Si fallaba la consulta a
  `nfldata/games.csv`, `_info_schedules()` devolvía None y aguas abajo
  `necesita` se quedaba en False: se servía el cache viejo **sin imprimir nada**.
  Un único punto de fallo mudo podía hacer publicar datos de hace semanas con el
  PNG saliendo perfecto. Ahora grita (`_aviso_sin_verificar`) y `sello()` estampa
  "datos hasta sem. N" en la imagen.

**Lo que se rompía en la jornada 1:**
- **Manning_bot estaba clavado en 2025** (`SEASON_PRED = 2025`, entrenamiento
  2015-2024). Era el único script con la temporada a fuego. Ahora
  `resolver_temporadas()` la deriva de schedules (2026, entrenando 2015-2025),
  los folds walk-forward se derivan igual, y `manning_bot_model.meta` detecta un
  modelo entrenado con datos viejos y propone reentrenar. Por defecto pronostica
  la **próxima** jornada, no la última jugada (era un backtest disfrazado).
- **Seis scripts morían con traceback de urllib** mientras FTN/participación 2026
  no estuviera publicado (verificado: 404 en las 4 fuentes). Nueva excepción
  `DatosNoDisponibles` + `sys.excepthook` en pbp_loader (cubre los 50 scripts de
  una vez) + `try` específico en los seis con el motivo del visual.
- **Guardia de muestra**: `aviso_muestra()` dentro de `cargar_pbp` avisa si la
  mediana de jugadas por equipo baja de 150. Antes, el jueves de la jornada 1 se
  dibujaba un ranking de 32 equipos a partir de dos, sin decir nada.

**Lo estructural:**
- **`--season` / `--week` / `--raiz`** en todos los scripts vía `cli()` de
  pbp_loader (antes solo los tenía contenders_tracker). Sin argumentos todo
  funciona igual que antes.
- **Fin de las sobrescrituras**: `salida()` archiva en
  `salidas/{año}/w{semana}/{nombre}_w{NN}.png`. Antes solo 4 de ~50 salidas
  llevaban la semana, así que la de la jornada 4 borraba la de la 3 — y las
  previas, sin semana, hacían que la 2ª de un duelo de división pisara la 1ª.
  `server.py` busca ahora también en `salidas/` (rglob).
- **Recorte de logos por tinta en los 40 scripts** (antes solo 4). NYJ pasa de
  renderizar ~23x7 px de tinta a ~45x14 con zoom 0.05; todos los logos quedan
  igualados por área de tinta real.
- Limpieza: `HARD_PENALTY` (código muerto) fuera de 36 scripts,
  `sys.stdout.reconfigure` en Previas/comparador_tes/generar_dia, docstring de
  `generar_caches.py` corregido (documentaba `lab/generar_caches.py`, que no existe).

**Verificación:** 44 scripts ejecutados end-to-end, 0 tracebacks, 45 PNGs.
`--season 2024` y `--week 10` probados sin teclado.

**Archivos:** pbp_loader.py, Manning_bot.py, DatoSemana.py, server.py, .gitignore
y 45 scripts más (codemods de salidas y logos).

**Pendiente (no son fallos, son huecos de catálogo):**
- `clasificacion.py` — no hay clasificación ni cuadro de playoffs. Es el mayor
  motor de contenido de la semana 10 en adelante. Objetivo: semana 6-8
- Fuentes de nflverse sin explotar: `injuries`, `snap_counts`, `nextgen_stats`
- MVPsSemana y MVPsSeason no generan PNG, solo texto por consola
- Manning_bot sigue sin usar `pbp_loader` (cache duplicado `pbp_{año}.parquet`)

---

## [2026-08-14] — Hilo de SEA publicado, terminología de jugadas y hilo nuevo "Deberes 2026"

**Qué se hizo:**
- **Hilo de SEA publicado** (4 tuits). Cinco rondas de reescritura: se descartaron los arranques por dato en bruto (diferencial, sacks, marcador) porque incumplían la regla de no empezar con números; el arranque definitivo entra por la espera de la franquicia, elegido por Luis entre cuatro opciones
- **Luis cazó un error de bulto**: la versión que decía "cumplían 8 de 12, arreglaron 2" daba 10, no 12. Causa: victorias y diferencial se ponen en verde como consecuencia, no como arreglo. El tuit 1 se rehízo sin aritmética de casillas
- **Terminología de jugadas fijada**: "proteger al QB" / "mejorar la protección de pase" / "pass pro" (nunca "proteger al pasador") y "forzar turnovers" (nunca "robar balones"). Corregidos los tres sitios donde aparecía en el mega-hilo (DEN, SF, CIN)
- **Hilo nuevo `docs/hilo_deberes_2026.md`**: 31 tuits con ángulo prescriptivo (qué tiene que hacer cada equipo en 2026) en vez del retrospectivo de julio. Los dos hilos conviven como alternativas
- Los cuatro equipos de 12/12 se funden en un solo tuit (34 → 31), lo que destapó un dato que por separado no se veía: JAX, BUF y LA se fueron de enero por 3, 3 y 4 puntos
- **Verificación previa a escribir**: fallos por equipo con `ct.compute`, más web para KC (6-11, primera ausencia desde 2014, Mahomes lesionado), draft 2026 (LV #1 Mendoza, NYJ #2 David Bailey, ARI #3, TEN #4), Harbaugh a los Giants y traspaso de Garrett. Descartado un resultado de búsqueda con récords de 16 partidos (6-10, 8-8), imposibles en formato de 17
- Se descartó el calendario de publicación diaria (2 tuits/día del 15 al 31-ago): Luis quiere hilo único, no serie repartida

**Archivos modificados:** docs/hilo_deberes_2026.md (nuevo), docs/hilo_formula_campeon.md, docs/decisiones.md, CLAUDE.md, CHANGELOG.md, memoria (terminología)

**Pendiente:**
- Publicar el hilo "Deberes 2026" (31 tuits, listo y verificado) — decidir si con `contenders_s2025_w18.png` en el tuit 1 o en el cierre
- Post de los 32 equipos, y el tracker semanal desde el 9-sep (arranque: Seahawks–Patriots)
- Sigue pendiente el commit de la sesión del 19-07 (~70 archivos) más todo lo de estos tres días

---

## [2026-08-13] — Hilo de SEA arrancado, dato falso publicado y auditoría de todos los posts pendientes

**Qué se hizo:**
- **Tuit 1 de SEA publicado** (versión B, 274 chars). El cierre anterior ("¿Cuánto dura la era? 🔥") se descartó por robótico; el gancho pasa a ser la defensa que vuelve doce años después de la Legion of Boom
- **⚠️ ERROR PUBLICADO en ese tuit 1**: afirma que las cuatro casillas que SEA arregló eran defensivas. Falso — son dos globales (victorias, diferencial), una defensiva (EPA) y una de **ataque** (sacks permitidos = línea ofensiva). Venía heredado del doc y se propagó sin comprobar. Se arregla con el tuit 2, ya redactado
- **Hilo de SEA estructurado**: tuits 2 (matiz de la línea ofensiva, 54→27 sacks), 3 (números de la defensa) y 4 (playoffs sin turnovers) escritos y pendientes de publicar
- **`evolucion_SEA_2024_2025.png` regenerado**: la versión del 19-jul era anterior al cambio de terminología y decía "3a bajada cedida" → ahora "3er down cedido". Números idénticos
- **Auditoría completa de los 34 tuits del mega-hilo + post de los 32 equipos** contra `contenders_tracker.py` y búsqueda web. Tres errores corregidos: DEN (decía "la defensa ya es de anillo" con una casilla roja defensiva), NYG (Harbaugh, 17 → **18** temporadas en Baltimore), IND (atribuía a Daniel Jones un ataque que terminó sin él, Aquiles en la semana 14). El resto pasa la verificación
- **Dos criterios nuevos** en CLAUDE.md: (a) verificación obligatoria en tres frentes antes de proponer un post; (b) el cierre ilusionante no tiene por qué ser pregunta — prohibidas las retóricas de relleno
- Cierres reescritos por el criterio (b): post de los 32 equipos y tuit 34 del mega-hilo
- Memoria: dos feedbacks nuevos, `verificar-posts` y `cierres-posts`

**Archivos modificados:** CLAUDE.md, docs/hilo_formula_campeon.md, docs/decisiones.md, CHANGELOG.md, evolucion_SEA_2024_2025.png

**Actualización 2026-08-14:** Luis **borró** el tuit publicado con el dato falso. El hilo de SEA se rehízo entero (4 tuits, sin tuit de corrección) con un ángulo nuevo y más fiel: de las 4 casillas rojas de 2024, dos eran resultados (victorias, diferencial) y dos causas (EPA defensivo, sacks permitidos) — arreglaron las causas y los resultados cayeron solos. Todos los números reverificados con `ct.compute` y el contexto por web.

**Hilo de SEA PUBLICADO el 2026-08-14** (4 tuits). Cinco rondas de reescritura hasta dar con el tono; lecciones anotadas en el doc: no abrir con números en bruto (el arranque va por la espera de la franquicia), nada de andamiaje ("Empiezo por…", "El remate…"), nada de aritmética de casillas (la versión "cumplían 8, arreglaron 2" daba 10, no 12) y tono hablado con frases cortas.

**Pendiente:**
- Siguen pendientes, espaciados: post de los 32 equipos y mega-hilo de 34 (mejor cerca del 9-sep, arranque de temporada)
- Sigue pendiente el commit de toda la sesión del 19-07 (~70 archivos) más lo de hoy

---

## [2026-07-27] — Hilo de la fórmula publicado + terminología unificada

**Qué se hizo:**
- **Mega-hilo de 34 tuits terminado**: los 27 pendientes reescritos y, tras feedback de Luis, los 34 rehechos en tono profundo (una idea de fondo por tuit en vez de lista de fallos). Contexto narrativo verificado por búsqueda web: playoffs 2025-26, récords finales y draft 2026 (LV #1 Fernando Mendoza, NYJ #2, ARI #3, TEN #4)
- **Terminología unificada**: "3ª/4ª bajada" → **"3er/4º down"** en todo el proyecto (`contenders_tracker.py` incluida la etiqueta del visual, catálogo, decisiones, CHANGELOG, hilo). `contenders_s2025_w18.png` regenerado con la etiqueta nueva
- Nombres de equipos y ciudades **siempre en inglés** (era "Nueva Inglaterra" en el tuit de NE)
- **Hilo original publicado** (9 tuits, 2026-07-27). Durante la publicación se reescribieron 5 tuits:
  - Tuit 1: hook nuevo ("ningún campeón ha sido una sorpresa")
  - Tuits 6-7 refundidos: las 11 temporadas ya no van partidas (parecía que faltaban años); el 7 pasa a ser el dato de magnitud (46/352, 13,1%)
  - Tuit 8: reflexión reescrita, la anterior sonaba artificial
  - Tuit 9: decía "grupo de 3 a 6" (el dato real es 1-5/año) y hablaba del draft en futuro cuando ya se celebró en abril
- Memoria: nueva feedback `terminologia-downs` (downs en inglés + equipos en inglés, corregir sin preguntar)

**Archivos modificados:** docs/hilo_formula_campeon.md, contenders_tracker.py, docs/scripts-catalog.md, docs/decisiones.md, CHANGELOG.md, contenders_s2025_w18.png

**Pendiente:**
- Publicar (espaciados, no seguidos): post de SEA con `evolucion_SEA_2024_2025.png`, post de los 32 equipos con `contenders_s2025_w18.png`, y el mega-hilo de 34
- Decidir imágenes para el resto de posts del mega-hilo
- Sigue pendiente el commit de toda la sesión del 19-07 (~70 archivos sin commitear)

---

## [2026-07-19] — Dashboard blindado, arreglos visuales, script de origen de presión, informe_equipo rediseñado

**Qué se hizo:**
- `server.py`: bug crítico — un proceso zombi ignoraba el modo "Ver análisis" y llenaba la raíz de PNGs; reiniciado y blindado (`png` ahora es `false` por defecto, no `true`). 69 PNGs sueltos movidos a `salidas/` (gitignored)
- `resumen_partido.py`: rediseño completo — boxscore de 8 filas + curva de Win Probability con Top-3 por \|WPA\|, y segundo PNG "Claves del partido" (top-4 desviaciones de cada equipo vs su norma de temporada, con contexto del rival)
- `ranking_rbs.py` (+ mismo fix portado a wrs/tes): logos recortados por tinta real (no por lienzo) y etiquetas con halo + línea guía — arregla logos enanos/invisibles y nombres perdidos
- Nuevo `oline_presion_origen.py`: heatmap 32 equipos y diagrama de campo con el origen de la presión cedida (interior/exterior/blitz LB/blitz DB), vía atribución de sacks+QB hits y posiciones del roster
- `ataque_vs_personal_ofensivo.py` renombrado a `ataque_por_personal_ofensivo.py` (el "vs" era engañoso)
- `informe_equipo.py` rediseñado como "team card": KPIs con ranking, facetas como puntos en pista de ranking 1→32, fortalezas/debilidades autogeneradas, identidad (uso vs media NFL); fix de denominador en "Ve zona"/"Juega zona" (ahora sobre jugadas con cobertura charteada, no todas las jugadas)
- `informe_equipo.py`: sección "Identidad" (ataque) sustituye "Ve zona"/"Sufre presión" (describían al rival, no al equipo) por Shotgun%/Bajo centro%/No-huddle%/Play-action% — decisiones propias de play-calling (shotgun y no_huddle del PBP; is_play_action de FTN charting, 2022+)
- `informe_equipo.py`: cards "Donde domina"/"Donde sufre" pasan de altura fija a dinámica según nº de items; el espacio libre se lo lleva "Identidad", que ya no capa personal a 3 paquetes
- `docs/pff-wishlist.md` (nuevo): 8 datos + 1 script (`dline_presion_origen.py`) pendientes para cuando se suscriba a PFF+ (decisión: anual, finales de agosto 2026)
- Memoria: nueva feedback `atajos_datos` — no presentar proxies como el dato real cuando algo no existe en abierto
- `discriminacion_total.py` eliminado (su fórmula ya vive en `contenders_tracker.py`); limpiadas sus referencias en catálogo, `generar_caches.py` y wishlist
- Verificado empíricamente que los 12 requisitos del tracker SÍ discriminan en conjunto (no solo por construcción): 46/352 equipo-temporada 2015-2025 los cumplen todos (13.1% de la liga), con los 11 campeones siempre dentro
- Nuevo `evolucion_contender.py`: compara un equipo entre 2 temporadas contra los 12 requisitos (reutilizable para cualquier equipo/año)
- `docs/hilo_formula_campeon.md`: hilo original recalibrado con umbrales/conteos actuales + 3 posts de seguimiento añadidos (evolución SEA 2024→2025, resumen 32 equipos, mega-hilo de 34 tuits equipo a equipo) — el mega-hilo quedó pendiente de reescribir en tono menos robótico (feedback del usuario, con muestra de 7 tuits ya aprobada como dirección)

**Archivos modificados:** server.py, resumen_partido.py, ranking_rbs.py, ranking_wrs.py, ranking_tes.py, oline_presion_origen.py (nuevo), ataque_por_personal_ofensivo.py (renombrado), informe_equipo.py, evolucion_contender.py (nuevo), galeria.html, docs/scripts-catalog.md, docs/pff-wishlist.md (nuevo), docs/hilo_formula_campeon.md, docs/decisiones.md, .gitignore, discriminacion_total.py (eliminado)

**Pendiente:**
- `dline_presion_origen.py` (espejo defensivo del origen de presión) — esperando suscripción PFF de agosto 2026
- Reescribir los 34 tuits del "post de seguimiento 3" en tono humano (la muestra de 7 ya está aprobada en el hilo de conversación, falta aplicarla a los 27 restantes)
- Decidir imágenes para acompañar cada post del hilo

---

## [2026-06-12] — Auditoría completa: pbp_loader.py + 43 scripts migrados

**Qué se hizo:**
- `pbp_loader.py` (nuevo, única excepción a "scripts independientes"): carga compartida con cache local (`pbp_full_{yr}.parquet`, parquet oficial de nflverse), filtro REG, auto-detección de temporada y re-descarga solo cuando hay jornadas nuevas. También `cargar_stats()` y `cargar_participation()`
- **43 scripts migrados al loader**. Tres bugs/problemas sistémicos resueltos de golpe:
  1. ~45 scripts mezclaban playoffs en stats "de temporada" (no filtraban season_type) — ahora REG por defecto
  2. ~45 scripts re-descargaban 90MB de PBP en cada ejecución — ahora cache local compartido
  3. `SEASON=2025` hardcodeado en 43 scripts — ahora `SEASON=None` auto-detecta (lista para 2026 sin tocar nada)
- Scripts de partido/semana concreta (resumen_partido, Previas, DatoSemana, MVPsSemana, power_rankings) usan `solo_reg=False`: mantienen acceso a playoffs vía su propio filtro de semana
- `contenders_tracker.py`: blindado el manejo de booleanos numpy (`is True` → `pd.isna`/`bool()`)
- `server.py`: solo ejecuta `.py` que vivan en la carpeta del proyecto (validación de ruta)
- `galeria.html`: añadida entrada para contenders_tracker
- CLAUDE.md: nota de participación corregida (FTN 2016-2025 con rutas/presión/coberturas) y convención de carga documentada
- Verificado: 58 scripts compilan; smoke tests OK (qb_overview, coberturas, comparador_wrs end-to-end con cache)

**Pendiente (huecos detectados en la auditoría):** special_teams.py, air_yards.py, arbol_rutas.py, presion_blitz.py, man_vs_zone.py, penalizaciones.py, simulador_playoffs.py

---

## [2026-06-11] — contenders_tracker.py autosuficiente + recalibración de umbrales

**Qué se hizo:**
- `contenders.py` borrado: superado por `contenders_tracker.py --season X` (mismos criterios, pero recalibrados y con datos frescos; el viejo daba resultados inconsistentes)
- `contenders_tracker.py` ya no depende de caches congelados: descarga schedules frescos en cada ejecución (y actualiza `schedules.parquet`) y el PBP de la temporada solo cuando detecta jornadas nuevas (cache `pbp_contenders_{season}.parquet`). Listo para uso semanal en 2026: `python contenders_tracker.py` y sale el PNG al día
- Métricas calculadas directamente del PBP replicando las definiciones de calibración (game logs de Manning_bot); YPA y sacks ahora estilo oficial (intentos sin sacks, yardas de pases completados)
- **Bug de datos corregido**: las filas QB 2025 de `player_stats` tenían `sacks=0.0` (aproximación), así que el criterio "sacks permitidos" lo pasaba todo el mundo gratis en 2025, y el YPA estaba deflactado por incluir yardas de sack
- Umbrales recalibrados al peor campeón con las nuevas definiciones (solo se relajaron los 5 que fallaban por centésimas): def_epa ≤-0.015, pts cedidos pace ≤378, 3er down ≤0.415, sacks pace ≤45.5, yds/jugada ≤5.85 (los dos últimos ya estaban anotados como pendientes en el CHANGELOG del 29-05 pero nunca llegaron al tracker)
- Re-verificado el patrón 11/11: el campeón siempre entre los contenders (2015-2025), embudos de 1-5 equipos/año

**⚠️ Cambia un resultado publicable:** los contenders finales 2025 ahora son **BUF, JAX, LA, SEA** (antes LA, NE, SEA — NE falla sacks permitidos con datos reales, BUF/JAX entran al corregirse su YPA). Revisar los conteos del embudo en `docs/hilo_formula_campeon.md` antes de publicar el hilo.

---

## [2026-06-11] — Limpieza pipeline fórmula del campeón: lab/ graduado a raíz

**Qué se hizo:**
- `lab/` eliminada: `discriminacion_total.py`, `contenders.py` y `contenders_tracker.py` promovidos a la raíz (son la versión definitiva de la fórmula)
- `generar_caches.py` (nuevo): consolida en un solo script parametrizado por año la generación de los 6 caches (fullmetrics, epa_type, situational, explosive, rz_def, newmetrics) + QBs en player_stats. Uso: `python generar_caches.py 2026 [--force]`
- Validado contra los caches existentes: 6/6 idénticos en 2025; en 2015 todo idéntico salvo `trailing_success_rate` de situational (ver nota)
- Borrados 5 scripts v1 superados: `formula_campeon.py`, `formula_tracker.py`, `sintesis_formula.py`, `nuevas_metricas.py`, `generar_caches_2025.py`
- `docs/scripts-catalog.md` actualizado; convención lab/ documentada en CLAUDE.md

**Notas:**
- ⚠️ El hilo `docs/hilo_formula_campeon.md` referenciaba los frames de `formula_campeon.py` como imágenes candidatas — al borrarlo, el hilo necesita imágenes nuevas
- ⚠️ Inconsistencia histórica detectada (preexistente): `situational_2015-2024` se generaron con una definición de "trailing" distinta a la de 2025 (`trailing_success_rate` difiere hasta 0.045). Si se usa esa métrica entre años, conviene regenerar 2015-2024 con `generar_caches.py --force`

---

## [2026-05-29] — Hilo X fórmula del campeón finalizado con embudo real

**Qué se hizo:**
- `docs/hilo_formula_campeon.md`: hilo reescrito con embudo real verificado con datos
- 12 criterios validados contra los 11 campeones (2015-2025) — 11/11 OK
- Umbrales ajustados por precisión flotante: yds/play ≤5.85 (NE 2018=5.7809), def_3rd ≤0.415 (LA 2021=0.4104)
- Embudo calculado con datos reales: 32 → ~7 → ~6 → ~5 → ~4 equipos/año
- Año a año (C4) confirmado: campeón siempre en el grupo en las 11 temporadas
- Posts con conteos correctos por año: 2016 solo 1 equipo (NE), 2022 hasta 6 (KC)
- Estado: listo para publicar, pendiente decidir imágenes a adjuntar

**Archivos modificados:**
- `docs/hilo_formula_campeon.md` — reescrito completo, tabla de criterios añadida

---

## [2026-05-29] — Contenders tracker depurado + borrador hilo X

**Qué se hizo:**
- `lab/contenders_tracker.py`: corregidos 2 bugs críticos
  - `drive_score_rate` umbral 0.35 → 0.3461 (valor exacto del peor campeón, PHI 2024)
  - Filtro por semana en player_stats vaciaba el dataset cuando la columna `week` es todo NaN (datos de temporada); corregido con `notna().any()`
- Verificado que PHI 2024 y SEA 2025 aparecen como 12/12 CONTENDER al final de sus respectivas temporadas
- Confirmado patrón histórico 11/11: el campeón siempre entre los contenders (2015-2025)
- Generado `contenders_s2025_w18.png` en raíz — 3 contenders finales 2025: LA, NE, SEA
- Borrador hilo X "La fórmula del campeón" — 9 tweets — guardado en `docs/hilo_formula_campeon.md`

**Archivos modificados/creados:**
- `lab/contenders_tracker.py` — 2 bugs corregidos
- `docs/hilo_formula_campeon.md` — nuevo, borrador hilo completo
- `contenders_s2025_w18.png` — nuevo PNG en raíz

**Pendiente:**
- Diseñar imágenes para el hilo (¿frames de formula_campeon.py o nuevos?)
- Revisar conteos de caracteres definitivos antes de publicar

---

## [2026-05-20] — Hilo "La fórmula del campeón" + tracker semanal

**Qué se hizo:**
- Análisis completo de 11 campeones (2015-2025) incluyendo SEA 2025 — fórmula encontrada
- Exploradas 20+ métricas (EPA, scoring, yardas, penalidades, QB hits, YAC, success rate DEF, etc.)
- `formula_campeon.py`: ampliado a 11 campeones, umbrales corregidos (ypd 6.1→5.3, pts 174→400), def_sacks eliminado (0/11), añadidas 3 métricas al heatmap (success_rate_def, qb_hits_pg, yac_avg)
- `formula_post.py` (nuevo): genera `hilo_09_formula.png` — post visual con las 2 reglas universales
- `formula_tracker.py` (nuevo): tracker semanal PNG de equipos que cumplen la fórmula, auto-detecta última semana
- `nuevas_metricas.py` + `sintesis_formula.py` (nuevos): scripts de análisis auxiliares
- `generar_caches_2025.py` (nuevo): genera los 5 caches de temporada 2025 desde PBP completo
- Portada corregida: grid dinámico para N campeones (antes hardcodeado a 10, SEA quedaba fuera)
- 7 PNGs obsoletos borrados de la raíz

**Archivos modificados/creados:**
- `formula_campeon.py` — ampliado y corregido
- `formula_post.py`, `formula_tracker.py`, `nuevas_metricas.py`, `sintesis_formula.py`, `generar_caches_2025.py` — nuevos
- `pbp_cache/newmetrics_{2015-2025}.parquet` — nuevos caches de métricas adicionales

**Pendiente:** redactar tweets del hilo (hilo_01→hilo_09), publicar

---

## [2026-05-18] — Hilo Shanahan: revisión visual completa + tweets

**Qué se hizo:**
- Revisión gráfica a gráfica de las 12 visualizaciones del hilo Shanahan
- `hilo_mcvay_shanahan_v5.py`: reemplazado hilo_12 de barras por scatter de TEs en R1 con nombres y pick en eje Y
- Descartado hilo_12 de total TEs (pre/post 2017 idéntico: 14.3 vs 14.4) — R1 cuenta la historia (3 vs 11)
- Redactados 12 tweets + intro + cierre para el hilo completo
- Ajustes visuales menores: posición "Shanahan llega" en hilo_12, eje Y invertido en scatter

**Archivos modificados:**
- `hilo_mcvay_shanahan_v5.py` — hilo_12 reescrito como scatter
- `hilo_12_draft_te_r1.png` — regenerado

**Pendiente:** ninguno — hilo listo para publicar

---

## [2026-05-16] — Nuevos scripts y mejoras visuales

**Qué se hizo:**
- `matchup_intel.py`: añadido segundo PNG de resumen con top 3 armas del atacante y top 3 fortalezas del defensor
- `qb_overview.py`: nuevo script — scatter EPA/play vs CPOE para todos los QBs, color = EPA bajo presión, tamaño = volumen de intentos
- `game_script.py`: nuevo script — cómo rinde un equipo según el contexto del marcador (EPA, pass rate vs liga, 3er down, 4th down); modo equipo 2×2 + scatter 32 equipos
- Corrección de colores en `qb_overview.py`: normalización por rango real en lugar de centrado en 0
- Múltiples fixes de solapamiento visual en `game_script.py` (etiquetas, leyenda 4th down, márgenes ylim)

**Archivos modificados:**
- `matchup_intel.py` — bloque resumen top 3 al final
- `qb_overview.py` — nuevo
- `game_script.py` — nuevo
- `galeria.html` — entradas añadidas para los 3 scripts anteriores; corregido PNG de QBsTotalEPA

**Pendiente:**
- `air_yards.py` — distribución air yards vs YAC por receptor
- `special_teams.py` — FG%, EPA kicker/punter/retornos

---
