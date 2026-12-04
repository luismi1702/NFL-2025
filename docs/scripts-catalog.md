# NFL 2025 — Catálogo de scripts

## Machine Learning
| Script | Descripción |
|--------|-------------|
| Manning_bot.py | Predictor resultados v7: clasificador (XGB+LR+RF) + regresion de margen promediados, 39 features (QB: EPA y CPOE de stats_player_week). Walk-forward 69,2% vs 68,2% del mercado (`--bench`). Flags: --retrain / --no-retrain / --week / --bench. Modelo en manning_bot_model.pkl |

## Utilidades / Cache
| Script | Descripción |
|--------|-------------|
| estado_datos.py | Semaforo de fuentes: que hay publicado, hasta que semana llega y cuanto retraso lleva. Uso: `python estado_datos.py [--season N]`. Lanzar cada martes antes de producir |
| generar_caches.py | Regenera los caches por año (fullmetrics, epa_type, situational, explosive, rz_def, newmetrics + QBs en player_stats). Uso: `python generar_caches.py 2026 [--force]` |
| cola_posts.py | Pagina de copiar y pegar de la semana: lee `borradores_posts.md` y escribe `cola_posts.html` al lado (una tarjeta por alternativa, PNG visible, boton Copiar, caracteres recontados). Uso: `python cola_posts.py [--season N --week N]`. Lo lanza solo el batch del martes |
| publicar_cola.py | Lo que necesita la skill `/publicar`: lista en JSON los posts de un día (`--dia`, por defecto hoy) con sus dos opciones y las rutas de los PNG, y apunta lo publicado (`--marcar`) en `textos/publicados.json`. No publica nada |
| server.py | Backend mínimo para ejecutar scripts desde el navegador (http://localhost:8765) |
| semana_auto.py | Batch del calendario de posts (docs/calendario-posts.md). Uso: `python semana_auto.py --dia martes|domingo`. Programado en Task Scheduler (martes 8:00, sabado 23:00); log en salidas/auto_log.txt |

## QBs
| Script | Descripción |
|--------|-------------|
| comparador_qbs.py | Radar dos QBs: EPA global/RZ/3er down, EPA bajo presión, **% EPA de aire** (cuánto genera el brazo y cuánto los receptores) y CPOE, + índice EPA+CPOE |
| QBsTotalEPA.py | Scatter EPA/play Red Zone vs 3er down |
| qb_presion.py | EPA bajo presión vs pocket limpio |
| qb_overview.py | Scatter de todos los QBs: EPA por jugada de pase frente a CPOE, logos, titular automático. Estilo nuevo (13-nov-2026; ya sin el color de presión, que era un proxy) |
| qb_situaciones.py | Tabla de 31 QBs "cuando aprieta": EPA en global, 3er down, red zone (<20) y contra blitz (FTN), con su puesto. Corta en la última semana con FTN completo (13-nov-2026) |
| qb_riesgo_int.py | Suerte y riesgo: pases que merecían intercepción (FTN) frente a INT reales por 100 intentos; línea = ratio de la liga (13-nov-2026) |
| qb_presion_sufrida.py | ¿Culpa suya o de la línea?: % de dropbacks con presión (PFR semanal) frente a EPA. Sustituye en temporada a qb_presion.py (13-nov-2026) |
| qb_agresividad.py | Quién arriesga: agresividad NGS (% a ventana cerrada) frente al tiempo hasta lanzar; equipo de nuestro PBP, no el actual de NGS (13-nov-2026) |
| mapa_pases_por_zona.py | Mapa de pases por zona del campo |

## Ataque
| Script | Descripción |
|--------|-------------|
| comparador_wrs.py | Radar WRs: EPA/objetivo, **separación (NGS)**, YAC/recepción, aDOT, EPA en RZ y 3er down |
| comparador_rbs.py | Radar comparativo RBs |
| comparador_tes.py | Radar comparativo TEs |
| ranking_wrs.py | Scatter EPA/objetivo Red Zone vs 3er down — WRs |
| ranking_rbs.py | Scatter EPA/objetivo Red Zone vs 3er down — RBs |
| ranking_tes.py | Scatter EPA/objetivo Red Zone vs 3er down — TEs |
| target_share.py | Target share, air yards share, WOPR, RACR por receptor |
| play_action.py | EPA/pase con play-action vs sin play-action por equipo (is_play_action de FTN charting, solo 2022+) |
| series_success.py | Heatmap 32 equipos: % de series por resultado (serie = cadena de downs; TD/FG/1st/Punt/Fallo) |
| tendencias_playcalling.py | Pass% y EPA por down × distancia, comparado vs media NFL |
| under_center.py | Uso de formacion bajo centro (`shotgun`=0): serie de liga de las ultimas 5 temporadas en la misma semana + cambio de cada equipo respecto a su temporada anterior completa. Metrica de CONTEO, sin charting de pago. Uso: `python under_center.py [--season N --week N]` |

## Carrera
| Script | Descripción |
|--------|-------------|
| run_gap.py | Heatmap EPA/acarreo por dirección de hueco. Solo acarreos diseñados. `--cruce KC SEA --week 6`: fan chart con estilo nuevo, % de éxito y puesto por hueco del ataque y, debajo, lo que concede la defensa en el mismo hueco (duelo del sábado, 24-oct-2026); `--equipo KC`, solo el ataque |
| run_gap_defensa.py | Igual desde perspectiva defensiva. Verde = buena defensa |

## Defensa
| Script | Descripción |
|--------|-------------|
| comparador_edges.py | Radar Edge Rushers: sacks, QB hits, TFL, fumbles, EPA en sacks y **presiones/PJ reales (PFR)** |
| comparador_cbs.py | Radar de COBERTURA de dos CBs: rating permitido, % completados, yardas/objetivo, YAC/recepcion, % placajes fallados, INT/PJ. Fuente pfr_advstats; 5 de 6 metricas invertidas (menos es mejor) |
| comparador_lbs.py | Radar comparativo LBs |
| comparador_dts.py | Radar DTs: mismas 6 dimensiones que edges, con **presiones/PJ reales (PFR)** |
| comparador_safeties.py | Radar de Safeties: 4 metricas de cobertura (invertidas) + placajes/PJ y jugadas de balon/PJ. Fuente pfr_advstats |
| oline_presion.py | Tasa de presión permitida por línea ofensiva |
| oline_presion_origen.py | Por dónde cede presión cada OL. Enter = heatmap 32 (presión FTN + origen: interior DT/NT, exterior DE/OLB, blitz LB/DB, vía atribución de sacks+QB hits). Sigla = diagrama de campo con flechas de origen y los titulares de cada puesto. Nota: la presión cedida POR liniero concreto (LT vs RT) no existe en datos públicos — es charting de pago (PFF Premium Stats / SIS / FTN StatsHub) |
| run_gap_32.py | 32 abanicos (4x8): % de éxito de las carreras de RB por hueco, ordenados por éxito total, con la media de la liga como leyenda. Titular automático. Pieza de liga (04-dic-2026) |
| ol_presion_32.py | 32 bolsillos: % de presión de PFR (el acumulado oficial si va por delante del semanal) y origen fuera/dentro/blitz por cada 100 dropbacks. Titular automático (04-dic-2026) |
| ol_carrera_vs_pase.py | Cuadrantes de las 32 OL: éxito de los RB (X) frente a presión cedida (Y invertida), cortados en la media de la NFL (04-dic-2026) |
| dline_presion_origen.py | Espejo defensivo: desde donde GENERA presion cada defensa. Enter = heatmap 32 (presiones por 100 dropbacks, total y por origen: las cuatro columnas suman la primera). Sigla = diagrama de campo con flechas convergiendo sobre el QB (grosor = % del reparto) y el mayor generador de cada origen en su puesto. Presiones reales de pfr_advstats (con hurries); clasificacion por depth_chart_position afinada con el peso (DE >=280 lb = interior) |
| manning_picks.py | PNG de los picks de Manning Bot de una jornada (post del jueves): lee `w{N-1}/textos/bot_picks.txt`, ordena por kickoff con `previas_numeros` si existe; mascota de portada abajo. Va en el batch del martes. `--week N` = jornada de los picks |
| cuarto_down.py | Conversiones en 4º down |
| power_rankings.py | Composite: 42,5% EPA ofensivo + 42,5% defensivo + 10% equipos especiales (EPA neto/partido) + 5% tendencia (últimas 3 semanas vs anteriores, ataque + defensa; sin ajuste por rival). Desde el 21-oct-2026; antes 35/35/10/20 con tendencia solo ofensiva. El TXT trae la tabla con el puesto de la semana anterior calculado con la misma fórmula |
| clutch_performance.py | Rendimiento en situaciones cerradas (4Q + OT, ≤7 pts). Un equipo o scatter 32 |

## Cobertura y personal
| Script | Descripción |
|--------|-------------|
| coberturas.py | Distribución coberturas defensivas (Cover 0-6). Datos FTN 2024 |
| ataque_por_personal_ofensivo.py | Los 32 ataques por personal (11/12/13/21/22): EPA por jugada y % de uso; `--exito` = % de éxito. En temporada lee datos_web/ (SumerSports; Sharp con --exito), con temporadas cerradas la participación de nflverse. Estilo nuevo, titular automático (05-oct-2026) |
| ataque_vs_personal_defensivo.py | Eficiencia ofensiva según el personal defensivo del rival |
| defensa_vs_personal_ofensivo.py | Las 32 defensas contra cada personal ofensivo del rival: EPA concedido y % de jugadas. En temporada, SumerSports desde datos_web/. Estilo nuevo (05-oct-2026) |
| personal_jornada.py | A demanda, solo texto: ataques que destrozaron (o se hundieron) con un personal en la jornada, por % de éxito frente a lo normal, y lo que concede ese rival el resto de la temporada. Fichero jugada a jugada de Sharp, disponible el martes (hora variable) |
| copiar_personal_web.py | Copia a datos_web/ las tablas de personal de SumerSports (ataque y defensa, EPA, cada noche) y Sharp (ataque, % de éxito, los martes). Avisa de hasta qué semana llegan |
| copiar_ngs_trends.py | Copia a datos_web/ todo lo que NFL Next Gen Trends da en abierto: 28 tendencias por equipo (uso, puesto, EPA de NGS, éxito, big plays), partido a partido, playoffs, entrenadores y quién llama las jugadas, medias de la liga desde 2018 e insights de NGS (acumulados). A demanda (12-nov-2026) |
| ngs_bloqueo.py | Cómo corre cada equipo: % de carreras con outside zone, inside zone, gap y man (NGS Trends) y su mejor esquema por EPA de NGS. Dato que nflverse no trae en temporada (13-nov-2026) |
| ngs_dependencia.py | De qué vive cada ataque: EPA de NGS con y sin play action, motion, quick passing y pase pedido, con su puesto (el ranking de 32 es nuestro) (13-nov-2026) |
| ngs_identidad.py | Mosaico por divisiones con los 3 rasgos de ataque y 3 de defensa que NGS marca como identidad, con su puesto; titular, la identidad más extrema (13-nov-2026) |
| ngs_partidos_en_juego.py | Jueves/viernes: lo que se juega cada equipo en la jornada (playoffs si gana / si pierde, NGS), partidos ordenados por la suma; carrera por el nº 1 del draft al pie (13-nov-2026) |
| ngs_cambio_liga.py | Cómo ha cambiado la NFL desde 2018: las 8 tendencias de NGS que más se han movido, en pequeños gráficos (13-nov-2026) |
| tendencias_historicas.py | Las tendencias de Next Gen Trends por equipo y temporada 2018-2025 con participación + FTN y EPA de nflverse; contrasta cada métrica con la media de la web (`comparable_ngs`). Sin bloqueos ni press (13-nov-2026) |
| cruce_externo.py | Cruza lo que pintan resumen_partido.py (red zone, 3er down, pérdidas, INT, sacks, completos, yardas) y Previas.py (red zone de temporada) con el boxscore de ESPN; deja `textos/cruce_externo_*.txt` y sale con código 1 si algo no cuadra. Lo lanza el verificador antes de cada borrador (13-nov-2026) |
| auditoria_datos.py | Control: compara con ESPN, partido a partido y sin márgenes, las definiciones únicas de pbp_loader.py (red zone, 3er/4º down, pérdidas, sacks, pases, carreras, yardas, marcador y FG) en toda la temporada; lo lanza cruce_externo.py |
| revisar_epa.py | Control: lee el código de todos los scripts y avisa si alguno calcula EPA sin quitar las conversiones de dos puntos; lo lanza cruce_externo.py, que además recalcula aparte los puestos de las previas |
| qbs_titulares.py | Quién jugó de QB en cada equipo, semana a semana (más dropbacks, del PBP) y su reparto del año; marca `CAMBIO` si el de la última semana no es el que más ha jugado. Deja `textos/qbs_titulares_*.txt`; lo lanza el batch antes de las previas del domingo y del TNF, y el verificador cuando un post nombra a un QB o una baja (22-nov-2026, tras «Minnesota llega sin Kyler Murray» con Cousins ya titular) |
| copiar_sharp_defensa.py | Copia a datos_web/ las tablas de Sharp sobre CÓMO defiende cada equipo: % zona/hombre y medio abierto/cerrado, sub package (5+ DB), caja ligera/pesada, blitz, presión (y sin blitz), yardas por target según la posición del receptor; más línea ofensiva y tendencias de ataque. `python copiar_sharp_defensa.py N` (N = semana hasta la que llegan). Para el duelo del sábado (10-oct-2026) |
| red_zone_personal.py | EPA en red zone según personal ofensivo. Un equipo o heatmap 32 |

## Análisis de equipo / matchup
| Script | Descripción |
|--------|-------------|
| informe_equipo.py | Team card de un equipo: 2 PNGs (ataque y defensa). Banda superior con 3 KPIs y DONDE DOMINA en fila; columna izquierda con cada faceta en pista de ranking 1→32; franja de carrera por hueco al pie (en ataque LE->RE; en defensa el defensor que cubre cada hueco, con el orden invertido); derecha con debilidades, identidad y bloque PRESION (KPI + origen en mini-campo de 4 flechas). Defensa usa presiones reales de PFR; ataque, atribucion de sacks+QB hits |
| matchup_intel.py | Intel táctica A vs B — mismatches automáticos (EXPLOIT / NEUTRO / RIESGO). Necesita pbp_participation: en temporada, usar cruces.py |
| cruces.py | Sustituto en temporada de matchup_intel (03-oct-2026), solo con PBP + charting FTN gratis: para cada partido, los 3 cruces más fuertes (VENTAJA top10 vs bottom10, CHOQUE top8 vs top8) en 9 situaciones (blitz, sin blitz, play action, pantallas, caja cargada/ligera, motion, 3er down, red zone), filtrados por uso real. Métrica: % de éxito. TXT `textos/cruces_semana_*.txt` (batch del viernes) y, con --partido, el PNG del duelo con titular automático. Los números del TXT NO salen en la previa del domingo: no van en ese hilo |
| game_script.py | Análisis del game script: cómo juega un equipo según el marcador |
| RankingEPAadjustado.py | Rankings ajustados por EPA y calendario |

## Semanales / temporada
| Script | Descripción |
|--------|-------------|
| guion_partidos.py | La historia de cada partido de la jornada desde el PBP: marcador por cuartos, mayor desventaja del ganador, anotaciones, perdidas y field goals fallados o bloqueados. Solo consola/TXT (`textos/guion_partidos.txt`), sin PNG. Lo lanzan los batch de lunes, martes y viernes antes de redactar (tono del 30-nov-2026) |
| destacados.py | Rastrea la jornada y ORDENA lo que merece post, en cuatro familias: extremos (mejor y peor de cada faceta), contradicciones (gano casi todo y perdio, gano jugando mal, coste de las perdidas), cambios de identidad (bajo centro, pase profundo vs su ano anterior) y jugadores desatados (EPA y cuota de objetivos). Solo consola/TXT, sin PNG. Es la fuente del redactor del lunes |
| DatoSemana.py | Dato de la semana (rehecho 06-oct-2026): lo más raro de la jornada en 21 situaciones (equipo, 3er down, red zone, shotgun/bajo centro, charting de FTN, personal de Sharp, especiales), contra la jornada y contra todos los partidos desde 2016 (FTN 2022, Sharp 2021). TXT con 8 candidatos; `--elegir N`, `--excluir`, `--sin-ftn` |
| MVPsSemana.py | Candidatos MVP de la semana |
| MVPsSeason.py | Seguimiento MVP de la temporada |
| premios_temporada.py | Premios a mitad (o final) de temporada, 5 PNG con top 5 y titular automático: MVP (solo QB, EPA+CPOE, mín. 5 partidos y 200 jugadas), Jugador ofensivo (sin QB, EPA de recepción + carrera), Defensa (EPA de sacks, INT y fumbles con pérdida), Rookie ataque y Rookie defensa. Va por GSIS id. Nov-2026 |
| resumen_partido.py | Resumen de partido: 2 PNGs — boxscore + curva Win Probability con Top-3 |WPA|, y "Claves del partido" (top-4 desviaciones de cada equipo vs su norma de temporada, con contexto del rival). Con menos de 3 partidos jugados (semanas 1-3) la norma es la temporada regular anterior, rotulado en el PNG. Acepta siglas alternativas (`LAR` = `LA`). Los PNGs salen como `NN_resumen_VIS_vs_LOC_{año}_wNN.png`, con NN = orden de kickoff de la jornada (01 = partido inaugural), via `orden_partido()` |
| ficha_tactica.py | Ficha de partido cara a cara: 11 metricas de calidad (global, pase, carrera, situacional) + 3 de identidad (bajo centro, scrambles) que van sin ganador, porque no son mejores ni peores. Verde = gana esa faceta; rojo = EPA negativo, aunque gane. La barra mide el valor: los % sobre 0-100 y el EPA sobre +-0.8. Complementa a resumen_partido, que cuenta desviaciones |
| season_arc.py | Trayectoria de rendimiento de un equipo a lo largo de la temporada |
| Previas.py | Previas de la jornada como tarjeta de cruce (11-oct-2026): logos en la cabecera, ataque a la izquierda, defensa a la derecha y la métrica en el centro; 7 cruces + FG, titular automático con el mayor desajuste. Segundo PNG por partido (`..._claves_...`): las 5 claves que encuentra el radar entre unas 45 situaciones (screens, play action, blitz, personal, presión, receptores por posición, el receptor más buscado), con coberturas de contexto; también al PDF y a `previas_numeros` |
| proe.py | Pass Rate Over Expectation (PROE) por equipo — pass rate real menos esperado (xpass) |
| valor_turnovers.py | Valor de turnovers en EPA |

## Fórmula del campeón
| Script | Descripción |
|--------|-------------|
| contenders_tracker.py | Tracker semanal autosuficiente: descarga datos frescos y muestra qué equipos cumplen los 12 criterios de campeón hasta la semana indicada. Uso: `python contenders_tracker.py [--season N] [--week N]`. Genera `salidas/{año}/wNN/liga/contenders_{año}_wNN.png` via `salida()`. En el batch del martes desde la semana 5 |

## Draft
Éxito = 2º contrato (≥2 años) con el mismo equipo que lo drafteó, firmado 3+ años después (proxy de retención; clases 2021-2022 con ventana incompleta).

| Script | Descripción |
|--------|-------------|
| draft_success.py | Heatmap éxito por posición × ronda |
| draft_success_r1.py | Solo R1 por tramos de pick |
| draft_grid.py | Grid picks por posición × ronda |
| draft_r1_radar.py | Radar polar picks por posición 2011-2025 |
| draft_ranking_equipos.py | Ranking 32 equipos por tasa de éxito en el draft |
| draft_eval_2026.py | Evaluación Draft 2026: éxitos esperados por equipo |
| draft_value_cliff.py | Caída de éxito por ronda: small multiples 2×4 (una mini-gráfica por posición) o detalle de una posición |
| generar_dia.py | Batch: 3 PNGs por equipo → draft_calendar/ |
| generar_generales.py | 3 PNGs días generales sin inputs interactivos |
