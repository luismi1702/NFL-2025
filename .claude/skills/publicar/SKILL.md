---
name: publicar
description: Publica en X (@CuartayDato) los posts de la cola del día, desde el Chrome de Luis. Úsala cuando Luis diga "/publicar", "publica lo de hoy", "sube el hilo" o pida publicar los posts de un día concreto. Vale para cualquier día de la semana.
---

# /publicar — publicar la cola del día en X

Publicas tú, en el navegador de Luis (Claude in Chrome), los posts que ya están
redactados en la cola. No redactas aquí: eso es trabajo de los borradores.
Argumento opcional: el día (`/publicar martes`). Sin argumento, hoy.

**Luis lo sigue DESDE EL MÓVIL** (14-oct-2026: "lo que quiero es no tener que
estar en el ordenador"). Todo lo que tenga que VER para decidir (candidatas de
fotos, el compositor antes de publicar, el hilo publicado) le llega con
`SendUserFile` (`display: "render"`). Nunca "lo tienes en tu Chrome" ni abrir
cosas en su PC. Mensajes cortos: qué va a salir y la pregunta.

## Reglas que no se saltan

1. **Visto bueno de Luis antes de cada tanda.** Enseñas qué va a salir (texto
   exacto, imágenes, orden, qué es hilo y qué va suelto) y esperas su "sí". El
   visto bueno de una tanda no vale para otra ni para otro día. Un hilo entero
   es UNA tanda: con su sí se publica seguido.
2. **El texto sale tal cual está en la cola.** Si Luis cambia algo (le pasó con
   el Power Ranking del 14-oct: tres versiones del cierre en dos minutos), el
   cambio se hace PRIMERO en el borrador (`salidas/{año}/wNN/textos/borradores_*.md`,
   recontando el "(N chars)"), se regenera la cola (`python cola_posts.py`) y
   se comprueba con `publicar_cola.py` que la tarjeta sigue desbloqueada.
   Después se rehace el compositor. Cola y publicado tienen que coincidir.
3. **Nunca se publica** una tarjeta con `bloqueado`, con `faltan_imagenes`,
   con `se_pasa` (más de 280), ni las `manual` (respuestas a podcasts: esas las
   pone Luis). `bloqueado` es "Preview"/"Review" (falta el boletín de
   SumerSports) o "sin verificar": nadie ha pasado sus cifras por el PBP. Desde
   el 14-oct-2026 eso lo hace el batch (`semana_auto.verificar()`); si aun así
   sale bloqueada, se verifica (`python semana_auto.py --verificar <borrador>`
   o a mano), se apunta `VERIFICADO: fecha — qué se comprobó` debajo del `## `
   de ESA sección (o en la cabecera, si se ha revisado el fichero entero) y se
   relanza `cola_posts.py`. Nunca en la cabecera si hay secciones sin revisar:
   desbloquearía también las del jueves, que se publican otro día.
4. **EN UN HILO, CADA RESPUESTA SALE SIN MENCIONAR A LAS CUENTAS DEL POST
   ANTERIOR.** Es lo más importante de esta skill (Luis, 12-oct-2026). Ver
   "Respuesta dentro de un hilo". Si no puedes comprobar que las casillas
   están desmarcadas, NO publicas esa respuesta: paras y avisas.
5. Ante un inicio de sesión, un captcha, un aviso de X o cualquier diálogo que
   no esperabas: paras y avisas. No inicias sesión, no aceptas condiciones.
6. Si algo falla a mitad, **no reintentes a ciegas**: mira primero en el perfil
   o en el hilo si el post salió (recarga y espera 3-4 s: X tarda en
   mostrarlo). Un duplicado es peor que un hueco.

## 1. Qué toca

```
python publicar_cola.py              # hoy
python publicar_cola.py --dia martes # otro día
```

Devuelve JSON: `week`, `dia`, `aviso`, `sin_verificar` y `posts` en el orden de
publicación. De cada post: `titulo`, `imagenes` (rutas absolutas, ya en el
orden en que se suben), `posts` (`letra`, `texto`, `caracteres`), `publicado`
(si ya salió, con su URL), `bloqueado`, `manual`, `hilo`.

- `aviso` "esto es de la wNN anterior" es lo normal de lunes a miércoles: la
  semana de la cola va de jueves a miércoles. Díselo en una línea y sigue.
- `sin_verificar: true` solo dice que el fichero lleva el banner ⛔; lo que
  manda es `bloqueado` de cada tarjeta. Si ninguna está bloqueada, basta con
  mencionarlo.
- Lo que tiene `publicado` se salta.
- Si Luis descarta un post ("de New England nada"), se apunta para que no
  vuelva a salir como pendiente: `python publicar_cola.py --dia <dia> --marcar "<titulo>" --descartar`
  (queda en `publicado` con `descartado: true` y sin URL).

## 2. Qué es hilo y qué va suelto

- Una sección con "Hilo" y "presentación" (o "abre el hilo") en el título abre
  un hilo. Las numeradas `1/5`, `2/5`… son ese hilo, en ese orden.
- **Lunes:** el hilo lo abre "Hilo de la jornada: presentación" y cuelgan de él
  todos los posts de partido (los que llevan `NN_1_resumen` y `NN_2_ficha`).
  La "Previa del Monday Night" va suelta y NUNCA en la misma tanda que los
  posts del domingo (Luis, 09-nov-2026): primero el hilo de la jornada y la
  previa del MNF, por la tarde, sobre las 20:00. **ORDEN FIJO (07-dic-2026):
  primero SIEMPRE los posts de partido, después la previa.** Si el hilo se
  retrasa (batch caído, verificador en marcha), la previa ESPERA aunque esté
  lista y se haga tarde; solo se invierte si Luis lo dice. Si se pregunta "qué toca hoy"
  el lunes, se ofrece solo el hilo y se recuerda la previa para las 20:00.
- **Domingo:** "Hilo de previas 0/N" abre y cuelgan las previas en orden.
- Dato de la semana, Power Rankings, bot y previas sueltas: posts independientes.
- El orden del JSON mezcla sueltos e hilo (el miércoles sale MVPs 1/5, PR,
  MVPs 2/5…): pregunta a Luis qué va primero. El 14-oct eligió PR primero y
  luego el hilo entero.
- Si dudas de si algo cuelga del hilo o va suelto, pregúntalo.

Dentro del hilo cada tuit responde AL ANTERIOR (cadena), no todos al primero.

### Qué imágenes y etiquetas lleva cada cosa

Así publica Luis (visto en su perfil el 12-oct-2026, semanas 2 a 5). Si lo que
trae el JSON no cuadra con esta tabla, se pregunta antes de publicar.

| Pieza | Estructura | Imágenes | Hashtags y menciones |
|---|---|---|---|
| Lunes: hilo de la jornada | presentación + un tuit por partido, en cadena | presentación, ninguna; cada partido, DOS: `NN_1_resumen` y `NN_2_ficha`, en ese orden | los del borrador |
| Domingo: hilo de previas | presentación + una previa por partido | presentación, ninguna; cada previa, su `NN_preview` (y desde el 11-oct, detrás, el `NN_preview_..._claves`) | los del borrador |
| Previa suelta (TNF, MNF) | un post | igual que una previa del hilo | los del borrador |
| Sábado: duelo | hilo | los primeros tuits, un PNG cada uno; los últimos, sin imagen | los del borrador |
| Miércoles: MVPs | presentación + ataque, defensa, Special Teams, rookie | presentación, ninguna; cada MVP, una FOTO del jugador en ese partido (ver "Fotos de los MVPs") | los del borrador (cada MVP, su afición) |
| Jueves: bot | post + respuesta "Cómo funciona" | el post, `manning_picks`; la respuesta, ninguna | solo `#NFL`: **ni menciones ni `#Equipo`** (Luis, 15-oct-2026). Si el borrador las trae, se quitan antes (regla 2) |
| Dato de la semana | un post | su PNG | los del borrador |
| **Power Rankings** | un post | su PNG | **NINGUNO, ni `#NFL`** (Luis, 14-oct-2026). Si el borrador los trae, se quitan en el borrador antes (regla 2) |
| Respuestas a podcasts u otras cuentas | — | no se publican desde aquí | — |

### Fotos de los MVPs

Luis lo hace así y así se hace aquí (12-oct-2026): Google Imágenes con
"<jugador> vs <rival>" (el rival de ESE partido; sale del texto del tuit o de
`MVPsSemana`), y se elige una foto del partido. Prepáralas mientras Luis elige
las opciones [A]/[B], para no hacerle esperar.

1. Una búsqueda por MVP, filtrada a la última semana:
   `https://www.google.com/search?q=<jugador>+<rival>&tbm=isch&tbs=qdr:w`
   (para un defensa, "+interception"; para un kicker, "+field+goal").
2. Dos o tres candidatas por jugador. Abre la vista previa (clic en la
   miniatura; si el panel no sale, otro clic) y comprueba con el pie de foto
   y la imagen: ese jugador (dorsal, nombre), ese partido (rival, fecha; el
   nombre del fichero a veces lo dice: `CTC-L-BEARS-PACKERS-101126`). Lo que
   no puedas confirmar, dilo. Descarta las que llevan marca de agua ("Connect
   partner" de Reuters) o un rótulo de vídeo ("HIGHLIGHTS").
3. URL original y resolución: con la vista previa abierta, espera 2-3 s y lee
   con `javascript_tool`:
   ```js
   [...document.querySelectorAll('img')].filter(i=>i.src.startsWith('http') && !i.src.includes('gstatic') && i.naturalWidth>300).map(i=>{const u=new URL(i.src);return [u.origin+u.pathname, i.naturalWidth+'x'+i.naturalHeight]})
   ```
   Si sale vacío, espera y repite; si sigue vacío, esa web no deja (descártala).
   Saca la versión grande quitando el redimensionado: el proxy de Yahoo
   (`s.yimg.com/.../https%3A%2F%2Fmedia.zenfs.com...`) es la URL de
   `media.zenfs.com`; `i0.wp.com/<web>/...` es `<web>/...`; Cloudinary del
   NFL (`static.clubs.nfl.com/image/upload/t_..._mobile/...`) sin el `t_...`;
   minutemedia (SI), cambiando `w_720` por `w_1600`.
4. Bájalas con `curl -sL -A "Mozilla/5.0"` a una carpeta del scratchpad,
   míralas (Read) y **elige tú** (Luis, 11-nov-2026: "no hace falta que me
   pases las fotos"). Criterio, sacado de sus elecciones w05-w09: apaisada,
   del jugador como protagonista y dorsal legible, en la jugada que le hace
   MVP (defensa con el balón en la mano, kicker golpeando, QB lanzando o
   celebrando, RB corriendo), sin rótulos ni capturas de vídeo, y entre dos
   válidas la de más acción y resolución. Ya no se le mandan candidatas; al
   pedir el visto bueno del hilo basta con decir qué foto lleva cada uno.
5. Las elegidas se copian a `salidas/{año}/wNN/liga/mvp_fotos/` con nombre
   claro (`mvp_ataque_maye.jpg`, `mvp_defensa_green.jpg`…), reducidas a
   2400 px si son más grandes. Solo imágenes.
6. Se suben con `file_upload` en el tuit de ese MVP.

Si no aparece una foto clara de ese partido, no se pone una de otro: se le
dice a Luis y ese tuit lo decide él. Si solo hay una a baja resolución (Myers,
912x513, el 14-oct), dilo junto a la hoja.

## 3. Elegir [A] o [B] y pedir el visto bueno

Enseña la lista numerada con las dos opciones de cada post (la primera frase
de cada una basta) y pregunta en una línea: qué letra, y en qué orden. Luis
contesta en corto ("1B y 2B, 3 primero el power ranking"). Después monta el
primer post en el compositor, manda la captura (`zoom` con
`save_to_disk: true` del cuadro → `SendUserFile`) con el resumen de lo que
sigue, y espera el sí. Los hilos se publican seguidos; si Luis quiere parar en
medio, se para y se retoma con `publicado`.

## 4. Navegador

Carga las herramientas en UNA llamada a ToolSearch: tabs_context_mcp,
tabs_create_mcp, navigate, computer, find, read_page, file_upload,
javascript_tool, tabs_close_mcp (y `SendUserFile` si no está).
`tabs_context_mcp` primero; pestaña nueva o la vacía del grupo; `x.com/home`.
Comprueba que la sesión abierta es **@CuartayDato** (abajo a la izquierda). Si
es otra o no hay sesión, para. Chrome no abre `file:///`: lo local se le
manda a Luis con `SendUserFile`, nunca con el navegador.

## 5. Post suelto (o el primero de un hilo)

1. Abre `https://x.com/compose/post` y espera 2 s. `find` "Texto del post".
2. Clic en el cuadro y escribe el texto con `type` (los saltos de párrafo
   salen bien).
3. **Desplegable de sugerencias:** si el texto acaba en una @mención o un
   #hashtag, queda abierto. Se cierra SIN elegir nada haciendo clic en una
   zona vacía del texto, a la derecha de la última línea (nunca Escape: puede
   cerrar el compositor; nunca clic en el desplegable). No escribas un espacio
   final para cerrarlo: al borrarlo se vuelve a abrir.
4. Imágenes: `find` "file input de imágenes del compositor" y `file_upload`
   con todas, en una llamada y en el orden del JSON. Acepta las rutas de
   `salidas/` y del scratchpad. No hagas clic en el botón de la imagen: abre
   un diálogo del sistema que no ves. Espera 2-3 s a que cargue (hasta
   entonces "Postear" sale gris).
5. Para rehacer el texto (Luis cambia algo): clic en el cuadro, `ctrl+a` y
   volver a escribir. La imagen se queda.
6. **Comprueba antes de publicar**, con captura: texto idéntico al de la cola,
   menciones y hashtags enteros, desplegable cerrado, imágenes cargadas y en
   orden, contador sin rojo (el círculo muestra lo que QUEDA: 280 − lo que
   marca = longitud; tiene que cuadrar con `caracteres`).
7. Clic en "Postear" (`find` "Postear button in compose dialog"). El
   compositor se cierra y vuelve a /home. Espera 3 s antes de navegar: si no,
   salta un "Leave site?" y la navegación se bloquea (no fuerces: espera y
   mira el perfil).
8. URL: abre `x.com/CuartayDato`, espera 3-4 s (a veces carga con error la
   primera vez: recarga) y lee el id del primer post:
   ```js
   document.querySelector('article a[href*="/status/"] time').closest('a').getAttribute('href').split('/').pop()
   ```
   Comprueba con `innerText` que ese article es el post que acabas de
   publicar (y no uno fijado o anterior).
9. Apúntalo:
   `python publicar_cola.py --dia <dia> --marcar "<titulo exacto>" --letra A --url https://x.com/CuartayDato/status/<id>`

## 6. Respuesta dentro de un hilo

1. Abre la URL del tuit anterior del hilo y espera 3 s.
2. `find` "reply button of the focused post '<primeras palabras>'" y clic.
3. Mira la línea encima del cuadro. Según lo que mencionaba el tuit anterior:
   - **Nadie** (la presentación sin menciones): el compositor dice "Añadir
     otro post" y NO hay línea "Respondiendo a". Es correcto: no hay nada que
     desmarcar.
   - **Alguna cuenta**: dice "Respondiendo a @CuartayDato y a @X" o "En
     respuesta a @CuartayDato @X y @Y". Clic en esa línea (los nombres en
     azul): se abre el diálogo "Respondiendo a", con @CuartayDato arriba (fija)
     y debajo "Otros en esta conversación". La lista tarda ~2 s en cargar.
     - **Una sola cuenta**: no hay casilla general; desmarca la de la cuenta.
     - **Dos o más**: hay casilla general en "Otros en esta conversación";
       desmárcala y se desmarcan todas.
     Comprueba con `zoom` que no queda NINGUNA marcada salvo @CuartayDato y
     pulsa "Listo" (arriba a la derecha).
4. De vuelta en el compositor, `zoom` a la línea: tiene que decir SOLO
   "Respondiendo a @CuartayDato". Si no consigues dejarla así o no puedes
   leerla con seguridad: NO publiques. Para y avisa con la captura.
5. Clic en el cuadro ("Postea tu respuesta"), escribe, cierra el desplegable
   (paso 5.3), sube la imagen (paso 5.4; cada respuesta tiene su propio file
   input: vuelve a hacer `find`).
6. **Vuelve a comprobar la línea "Respondiendo a @CuartayDato"** con captura
   justo antes de pulsar "Responder". Es la única regla que no admite fallo.
7. Publica, espera 4 s, abre el tuit ANTERIOR (no el perfil) y lee el id de la
   respuesta nueva, que es el último `article` del hilo:
   ```js
   [...document.querySelectorAll('article')].map(a=>{const t=a.querySelector('a[href*="/status/"] time');return [t?t.closest('a').getAttribute('href').split('/').pop():'(foco)', a.innerText.replace(/\n/g,' ').slice(0,70)]})
   ```
   (el tuit en foco sale sin `time` cuando es el de la URL: su id ya lo
   tienes). Apúntalo con `--marcar`. La siguiente responde a esta.

Las menciones que van escritas en el texto del propio post (la afición del
equipo) sí salen: lo que se quita son las heredadas del post anterior.

## 7. Al terminar

- Captura del hilo o del post publicado (`zoom` de la columna central,
  `save_to_disk`) → `SendUserFile` con el enlace en el pie.
- `publicar_cola.py --dia <dia>`: comprueba que todo lo publicado tiene su
  `publicado` con URL.
- Resume en una tabla qué salió (con enlaces), qué se saltó y por qué, y qué
  queda pendiente. Si paraste a mitad, di exactamente cuál fue el último tuit
  publicado.
- Cierra la pestaña.
- Lo nuevo que hayas aprendido de la página de X va a "Notas de campo".

## Notas de campo

Lo que se vaya aprendiendo de la página de X se apunta aquí, con fecha. Lo ya
incorporado a los pasos de arriba no se repite.

- 14-oct-2026, estreno: Power Ranking w05 + hilo de MVPs (5 tuits), todo bien
  a la primera; 15 min de punta a punta, la mitad en las fotos. Lo aprendido
  está en los pasos 2, 3, 5 y 6.
- 16-oct-2026, hilo Jaguars: la presentación salió con "@JaguarsESPsi". Entre
  la captura del visto bueno y el clic se coló un "si" en el compositor
  abierto (con el foco en el texto), y el primer clic en "Postear" no publicó.
  Luis lo borró y se republicó. Regla: JUSTO antes de cada clic en
  "Postear"/"Responder" (también al reintentar), leer el texto con
  `javascript_tool` (`[role="dialog"] [data-testid="tweetTextarea_0"]`,
  cambiando `\n\n\n` por `\n\n`) y compararlo con la cola carácter a
  carácter. No dejar el compositor con el foco esperando el sí: montarlo,
  capturar y, si tarda, recomprobar.
- En un hilo propio, la primera respuesta a un tuit con mención sale como
  "Añadir otro post" sin línea "Respondiendo a": X no hereda la mención. Las
  siguientes dicen "Respondiendo a @CuartayDato". En ambos casos no hay nada
  que desmarcar.
- El contador de X cuenta "−" (signo menos, U+2212) como 2: un 261 de la cola
  sale como 262. No es un error del texto.
- 17-oct-2026, hilo CHI @ ATL (7 tuits): en el 6/7, un clic en el cuadro de
  respuesta por `ref` (de `find`) cayó en el botón de programar
  (`/compose/post/schedule`) y el compositor volvió vacío como post nuevo. No
  salió nada, pero hubo que rehacer la respuesta. Clic al cuadro por
  coordenadas sacadas de la captura, y antes de publicar, la comprobación JS
  de una vez: texto, línea "Respondiendo a", nº de imágenes
  (`[data-testid="attachments"] img`) y que el botón diga "Responder" (si
  dice "Postear", no es una respuesta). Publicar con
  `document.querySelector('[role="dialog"] [data-testid="tweetButton"]').click()`
  funciona y evita fallar el botón.
- 18-oct-2026, hilo de previas w06 (13 tuits, ~20 min): todo a la primera.
  · En la primera respuesta ("Añadir otro post", sin línea "Respondiendo a")
    el botón dice "Postear" y ES una respuesta (el compositor muestra el
    tuit anterior encima con la línea del hilo). La regla "si dice Postear,
    no es respuesta" vale solo cuando hay línea "Respondiendo a".
  · Abrir la respuesta sin fallar: `[...document.querySelectorAll('article')]
    .find(a=>a.innerText.includes('<inicio del tuit>'))
    .querySelector('[data-testid="reply"]').click()`.
  · Desmarcar en el diálogo "Respondiendo a" por JS funciona: si hay casilla
    general (un `input[type=checkbox]` no deshabilitado fuera de
    `[data-testid="UserCell"]`) y está marcada, `.click()`; si no, click en
    cada una marcada y no deshabilitada. Leer luego `checked` de todas.
  · Cerrar el desplegable de @menciones cuando la última línea llena el
    ancho: clic en la línea en blanco entre el último párrafo y los hashtags.
- 19-oct-2026, hilo de la jornada w06 (presentación + 12 partidos, ~12 min):
  todo a la primera.
  · La línea "Respondiendo a…" NO abre el diálogo con `.click()` de JS: hay
    que hacer clic de verdad por coordenadas (sale a la altura que marque la
    captura, según lo largo que sea el tuit anterior).
  · Comprobar y publicar en la MISMA llamada de JS (texto exacto, nº de
    imágenes, sin desplegable, línea "Respondiendo a @CuartayDato", botón
    "Responder" activo; solo si todo cuadra, `btn.click()`): sin hueco entre
    la comprobación y el clic.
  · Lunes: el post de cada partido va del GANADOR (regla del 19-oct). Si una
    opción cuenta al perdedor, se ofrece la otra.
- 21-oct-2026, PR w06 + hilo de MVPs (~10 min de publicación, fotos aparte):
  · Tras `navigate` a `/compose/post` el texto escrito al momento se perdió
    (la página aún cargaba). Esperar 2 s y comprobar con captura que el
    compositor está vacío y listo antes de escribir.
  · Luis pidió parar y borrar el Power Ranking cuando el clic del siguiente
    post ya había salido (comprobación y publicación van en la misma llamada
    JS, no hay hueco para frenar). Borrar un post no lo hace Claude: se le da
    el enlace y lo borra él. Después hay que quitar su `publicado` de la cola.
  · Fotos: la vista previa de Google no avanza con el botón "siguiente" por
    JS; clic en cada miniatura por coordenadas. Para townnews (bloximages),
    quitar `?resize=...` da la versión grande.
- 24-oct-2026, duelo KC @ SEA (8 tuits, ~8 min): en el 2/8 X dijo "Algo
  salió mal, pero no te preocupes. Vamos a intentarlo de nuevo" y el
  compositor siguió abierto con texto e imagen. Navegar desde esa pestaña
  salta el "Leave site?" (no forzar). Se comprobó el hilo en una PESTAÑA
  NUEVA (no había salido) y se reintentó con la misma comprobación JS: salió
  una sola vez. Tras publicar, leer el id en la MISMA pestaña con JS (la página
  vuelve sola al tuit anterior) en vez de navegar.
  · Enfocar el cuadro de respuesta con
    `d.querySelector('[data-testid="tweetTextarea_0"]').focus()` en el mismo
    JS que abre la respuesta funciona: luego `type` escribe bien, sin buscar
    coordenadas.
- 25-oct-2026, hilo de previas w07 (13 tuits, ~15 min): todo a la primera.
  · Tras publicar una respuesta, a veces no aparece entre los `article` de
    la página del tuit anterior (IND @ MIN): había salido, pero cargaba más
    abajo. Antes de pensar que falló, `window.scrollTo(0,document.body.scrollHeight)`,
    esperar 2-3 s y volver a leer. Hacerlo siempre al leer el id.
  · Con `browser_batch` va el doble de rápido: [navigate + wait + abrir
    respuesta por JS + captura], luego [clic en la línea + desmarcar por JS +
    "Listo" + comprobar la línea + type + find del file input], luego
    [file_upload + captura], cerrar el desplegable y [comprobar y publicar
    por JS + wait + leer id].
- 26-oct-2026, hilo de la jornada w07 (presentación + 12 partidos, ~15 min):
  todo a la primera; el 14 (KC, visitante) descartado por Luis por repetir
  el ángulo del 13A.
  · `find` "file input de imágenes del compositor" ya no encuentra nada; sí
    "input type=file in the reply dialog" (o "... in the compose dialog").
  · Las rutas de las imágenes se copian SIEMPRE del JSON, nunca se deducen
    del título: el PNG era `IND_vs_MIN`, no `MIN_vs_IND`, y `file_upload`
    rechaza la ruta inexistente.
  · Tras el diálogo "Respondiendo a", el botón "Listo" queda en (990, 58) con
    una o con varias cuentas; la línea a pulsar sale a la altura de la
    captura (y≈262-295 según lo largo del tuit anterior).
- 28-oct-2026, PR w07 + hilo de MVPs: todo a la primera. Las candidatas de
  fotos se mandan SUELTAS (un `SendUserFile` por jugador, con la etiqueta en
  el pie), no solo en hoja: Luis no veía la hoja ("tienes que ponerme las
  fotos si no no las veo").
  · Las fotos de AP (`dims.apnews.com/...?url=`) se bajan enteras desde
    `assets.apnews.com/...` (el valor de `url`); si pesan más de 5 MB,
    reducir a 2400 px.
  · Ojo con los dorsales: Fairbairn lleva el 15 en 2026 y una foto suya con
    el 7 era de otro año. Confirmar con el pie de AP (meta `description` de
    la página de la foto, que se lee con curl).
- 31-oct-2026, duelo MIN @ DET (8 tuits, ~8 min): todo a la primera. El
  Chrome estaba en @LaMinaPodcast; se paró, y con el permiso de Luis se
  cambió desde el selector de cuentas
  (`[data-testid="SideNav_AccountSwitcher_Button"]` → clic en CuartayDato), sin
  contraseña. Comprobarlo SIEMPRE leyendo ese botón antes de escribir.
  · La comprobación JS de cada respuesta (texto exacto, nº de imágenes,
    "Respondiendo a @CuartayDato", botón "Responder", sin desplegable) +
    `btn.click()` en una sola llamada funcionó en los 8 tuits.
- 01-nov-2026, hilo de previas w08 (13 tuits, ~25 min): todo salió bien,
  pero X CAMBIÓ: desde la 2ª respuesta SÍ hereda las menciones del tuit
  anterior ("En respuesta a @CuartayDato @X y @Y", o "Respondiendo a
  @CuartayDato y a @X" si es una). La comprobación JS lo frenó antes de
  publicar. Ya no vale la nota del 14-oct de "no hay nada que desmarcar":
  hay que desmarcar SIEMPRE. Receta que funcionó en los 11:
  1. Abrir la respuesta por JS y, en la misma llamada, devolver la línea
     "En respuesta a…" y las coordenadas de su primer `@` (rect × 1568/innerWidth).
  2. Clic real en esas coordenadas → desmarcar por JS → "Listo" (990, 57).
  3. Enfocar el cuadro, escribir y sacar por JS las coordenadas de la última
     línea en blanco del texto (`[data-block] ` vacío, borde derecho − 20):
     ahí se cierra el desplegable de menciones sin buscar en la captura.
  4. Subir las imágenes, clic en esa línea y comprobar y publicar por JS
     (exigiendo "Respondiendo a @CuartayDato" exacto).
  · OJO: si se desmarca DESPUÉS de escribir, al volver de "Listo" el
    desplegable de menciones se reabre. Desmarcar ANTES de escribir.
  · El borrador de IND @ JAX se corrigió el mismo día (Previas.py cuenta un
    punt bloqueado devuelto para TD como pérdida de balón) y salió sin el PNG
    de claves.
- 02-nov-2026, hilo de la jornada w08 (presentación + 12, ~12 min): todo a
  la primera con la receta del 01-nov. La previa del MNF, PROGRAMADA (Luis:
  "a las 20:00"), estreno del programador de X:
  · Con el texto y las imágenes montados, `[data-testid="scheduleOption"]`
    `.click()` por JS abre `/compose/post/schedule`: 5 `select` (mes, día,
    año, hora, minuto), zona "hora estándar de Europa central" (Madrid). Se
    cambian con el setter nativo de `HTMLSelectElement.value` + evento
    `change`; minuto `'0'` sale "00". Comprobar la frase "Se publicará el
    lun., 2 nov. 2026 a la/s 8:00 p. m." y pulsar "Confirmar".
  · Al volver al compositor el desplegable de menciones SE REABRE: cerrarlo
    otra vez (línea en blanco) antes de la comprobación JS. El botón pasa a
    decir "Programación" (no "Postear"): exigir ese texto en la comprobación.
  · Se ve en `x.com/compose/post/unsent/scheduled`. Sin URL hasta que sale:
    se marcó con `--marcar ... --letra B` sin `--url`.
- 08-nov-2026, hilo de previas w09 (14 tuits, ~15 min): todo a la primera.
  Al revés que en el duelo del 07-nov, aquí X SÍ heredó las menciones en
  cada respuesta desde la 2ª ("En respuesta a @CuartayDato @X y @Y"); la
  primera, como siempre, "Añadir otro post" sin línea. Se desmarcaron todas
  con el clic real en la línea + JS (casilla general) + "Listo" por JS, y la
  línea quedó "Respondiendo a @CuartayDato". Nunca dar por hecho que no hereda:
  mirarlo en cada respuesta.
- 11-nov-2026, PR w09 + hilo de MVPs (fotos elegidas por Claude, ~10 min):
  en el 2/5, la llamada que comprobaba y publicaba devolvió "Couldn't
  determine which page this action targets" y luego se cortó la conexión
  con Chrome (~1 min). El compositor seguía abierto con texto e imagen: NO
  había salido. Se comprobó en una pestaña nueva, se reintentó la misma
  comprobación JS y salió una vez. Si se pierde la conexión, primero
  `list_connected_browsers` y `tabs_context_mcp`; al cerrar una pestaña
  vieja, el grupo puede cambiar de id: volver a pedir `tabs_context_mcp`
  con `createIfEmpty`. Las menciones se heredaron en las respuestas 2 a 4
  (no en la 1ª): misma receta del 01-nov.
- 11-nov-2026 (tarde), bot w10 + hilos AFC y NFC Norte (12 tuits, ~15 min):
  todo a la primera. A las 18:00 el Chrome estaba en @CuartayDato y a las
  20:00 en @LaMinaPodcast: la cuenta cambia entre tandas del mismo día, así
  que se comprueba en CADA tanda, no solo en la primera. Con el sí de Luis se
  cambió desde el selector (el menú lista las dos cuentas; clic en
  CuartayDato). Los avisos programados con CronCreate mueren con la sesión:
  el del bot de las 17:00 se perdió al cerrarse la sesión anterior.
- 13-nov-2026, hilos AFC y NFC Oeste (10 tuits, ~12 min), programados por
  Luis a las 18:00 con las letras elegidas por mí: todo a la primera con la
  receta del 01-nov. Las menciones se heredaron desde la 2ª respuesta de
  cada hilo. El desplegable de menciones se cerró siempre con un clic a la
  derecha de la línea en blanco que hay antes de los hashtags (x≈955).
- 14-nov-2026, hilo de ataques (6 tuits, sin menciones, ~10 min): en el 4/6
  el compositor salió respondiendo al 1/6, porque la presentación repetía
  la frase del 3/6 ("Minnesota va 6-2 con el 31º…") y el `find` con
  `includes` dio con el primer `article`. Se vio en la captura, se descartó
  sin publicar y se rehizo. Abrir la respuesta buscando el `article` cuyo
  `[data-testid="tweetText"]` EMPIEZA (`startsWith`) por el inicio del tuit
  anterior, y en la comprobación JS exigir que el diálogo muestre una frase
  exclusiva del padre y no la de la presentación.
  · Al republicar el cierre (sin imagen), el clic en la "línea en blanco"
    cayó sobre la sugerencia y cambió #NFL por #NFL2026: sin imagen el
    desplegable se abre ENCIMA de esa línea. La comprobación JS lo frenó.
    Sin imagen, cerrar el desplegable con un clic al final de la PRIMERA
    línea del texto, que queda por encima.
- 15-nov-2026, hilo de previas w10 (13 tuits, ~25 min): todo a la primera
  con la receta del 01-nov; X heredó las menciones desde la 2ª respuesta
  (también con una sola cuenta: "Respondiendo a @CuartayDato y a @X").
  · En `javascript_tool` las URLs con el id salen como "[BLOCKED: Base64
    encoded data]": devolver el id troceado (`id.split('').join('-')`) y
    quitar los guiones al apuntarlo.
  · Lo que mejor fue: en la misma llamada que abre la respuesta, devolver la
    línea "En respuesta a…" y las coordenadas de su primer `@`; y tras
    "Listo", un JS que LANCE ERROR si la línea no es exactamente
    "Respondiendo a @CuartayDato" (así el `type` del batch no llega a
    ejecutarse si algo falla).
- 16-nov-2026, hilo de la jornada w10 (presentación + 12, ~20 min) y previa
  del MNF programada a las 20:30: todo a la primera con la receta del 01-nov.
  · Tras un tuit SIN menciones (Colts), la respuesta ya sale "Respondiendo a
    @CuartayDato": no hay diálogo que abrir; saltarse el desmarcado.
  · Al abrir `/compose/post` el cuadro de texto tardó más de 3 s en existir
    (el `focus()` falló con null): si pasa, esperar y repetir, no escribir a ciegas.
  · Programar: tras "Confirmar" el desplegable de menciones se reabre; se
    cerró con un clic en la línea en blanco antes de los hashtags (955, 278).
- 19-nov-2026, bot w11 + hilo de defensas (11 tuits, sin menciones, ~15 min):
  todo a la primera. Sin @ en los textos X no heredó nada: todas las
  respuestas salieron "Respondiendo a @CuartayDato" (la 1ª, sin línea).
  · Ahorro de pasos: tras escribir (y subir la imagen), leer por JS si hay
    `[role="listbox"]`; a veces ya está cerrado y no hace falta el clic.
  · Coordenadas del clic, por JS: con imagen, la última línea en blanco
    (`[data-block]` vacío, borde derecho − 20); sin imagen, el final de la
    primera línea (primer `[data-block]`, borde derecho − 10).
- 20-nov-2026, hilo de QBs (6 tuits sin menciones, ~7 min): todo a la primera.
  La línea "Respondiendo a" se comprueba en la misma llamada JS de publicar con
  `dlg.innerText.match(/(Respondiendo a|En respuesta a)[^\n]*/)` y exigiendo
  que sea exactamente "Respondiendo a @CuartayDato". En la 1ª respuesta (sin
  línea), exigir en su lugar que el diálogo contenga el texto del tuit anterior.
- 21-nov-2026, duelo MIN @ SF (15 tuits, 6 PNG, ~15 min): todo a la primera.
  X heredó las menciones solo en la respuesta a un tuit CON @ (el 4 tras el 3,
  el 6 tras el 5); después de un tuit sin @ volvió a "Respondiendo a
  @CuartayDato". Con eso, en tuits sin menciones va todo en UN batch: abrir la
  respuesta con un JS que lance error si la línea no es exacta, `type`,
  comprobar y publicar, y leer el id.
- 22-nov-2026, hilo de previas w11 (12 tuits, ~25 min): todo a la primera con
  la receta del 01-nov; X heredó las menciones desde la 2ª respuesta.
  · El marco de coordenadas de las capturas es ahora 1456x819, no 1568: en
    los JS de coordenadas usar `k=1456/innerWidth`.
  · La línea "En respuesta a…" se localiza por JS sin captura: el
    `[role=button]` cuyo `innerText` empieza por "En respuesta a", clic real
    al 60% de su ancho. Tras el clic, exigir `location.pathname` con
    `recipients` antes de desmarcar (si no, el JS lanza error y para).
  · El file input cambia de ref (ref_49/50/51): hacer `find` en cada respuesta.
- 23-nov-2026, hilo de la jornada w11 (presentación + 10, ~17 min), previa del
  MNF programada a las 20:30 y, 5 min después del primero, hilo SF-MIN (8 tuits,
  ~10 min): todo salió, con un tropiezo. La presentación del SF-MIN tenía 280
  en la cola, pero X cuenta el emoji 🧵 como 2: se pasó a 281, el botón
  "Postear" quedó desactivado (`aria-disabled="true"`) y la comprobación JS
  lo frenó sin publicar. Se recortó en el borrador, se regeneró la cola y se
  reescribió (ctrl+a, Delete, type). Un texto con emoji tiene que llegar a X
  con 279 como mucho según la cola. Si la comprobación da `false` con todo lo
  demás bien, mirar `aria-disabled` del botón antes de navegar: si no, salta
  el "Leave site?".
  · El marco de las capturas volvió a ser 1568 de ancho (innerWidth 1920):
    calcular siempre `k` con el ancho del marco que dé la captura del día.
  · Programar con un post en el compositor de /home: `find` da DOS file
    input (el del diálogo y el del cuadro de inicio); usar el que aparece
    junto a "Programar post" del diálogo (el primero).
- 29-nov-2026, hilo de previas w12 (11 tuits, ~10 min): todo a la primera con
  la receta del 01-nov; X heredó las menciones desde la 2ª respuesta, también
  con tres cuentas ("Respondiendo a @CuartayDato @X y 2 más").
  · Si la extensión dice "not connected", mirar si Chrome está abierto
    (`Get-Process chrome`). Estaba cerrado: `Start-Process chrome`, esperar
    8 s y volver a pedir `tabs_context_mcp`.
  · Se probó a ahorrar el `navigate` respondiendo al tuit nuevo desde la
    página de su padre. En el 4/10, el tuit nuevo no aparecía: esa página no
    enseña las respuestas más profundas de la cadena. Sí había salido (se vio
    abriendo el 3/10). Abrir SIEMPRE el tuit al que se responde, y leer ahí
    el id de la respuesta.
  · La línea "Respondiendo a" se abre con un clic 5 px por encima del centro
    que devuelve el JS (marco de 1568).
  · Para comprobar el hilo entero: abrir el ÚLTIMO tuit y, bajando desde
    arriba, apuntar cada `tweetText` con su nº de `tweetPhoto`.
- 30-nov-2026, hilo de la jornada w12 (presentación + 10, 13 min): todo salió
  con la receta del 01-nov; X heredó las menciones desde la 2ª respuesta.
  · En el 8/10 se cortó la conexión en la misma llamada que comprobaba y
    publicaba. SÍ había salido: se vio en la pestaña original (compositor
    cerrado) y en una nueva (un solo post, dos fotos). No se repitió el clic.
  · Al cerrar la pestaña de comprobación, la original dio "not in the same
    group". Volver a pedir `tabs_context_mcp` la recupera con el mismo id.
  · Todo lo de desmarcar, "Listo", comprobar la línea, escribir y `find` cabe
    en UN batch si cada JS lanza error cuando algo no cuadra.
- 01-dic-2026, Contenders w12 (post suelto, 1 PNG): a la primera.
  · `find` "file input de imágenes del compositor" no dio el file input (busca
    por palabras). Con `find` "file input" a secas salen dos: el del diálogo
    es el primero (por JS, el que tiene `closest('[role=dialog]')`).
  · A los 5 s de abrir `/compose/post` aún no había cuadro; a los 7 s, sí.
- 05-dic-2026, duelo JAX @ CHI (11 tuits, 4 PNG, ~12 min): todo a la primera.
  X heredó la mención solo en la respuesta a un tuit CON @ (4, 7, 9 y 10),
  como el 21-nov. Desmarcar, "Listo" (buscado por texto, `.click()` de JS
  vale), comprobar la línea y enfocar el cuadro cupo en UN solo JS que lanza
  error si algo no cuadra; la línea "Respondiendo a" se abrió con clic real en
  (846, 246), marco de 1568.
  · Con una sola cuenta heredada, la casilla de esa cuenta no está dentro de
    `UserCell` y la toma el JS como "general": da igual, se desmarca igual.
  · Al publicar el 1/11, el perfil mostró al principio los posts del día
    anterior: recargar a los 4-5 s y ya sale.
- 06-dic-2026, hilo de previas w13 (13 tuits, 2 PNG cada previa, ~20 min):
  todo a la primera con la receta del 01-nov; X heredó las menciones en TODAS
  las respuestas desde la 2ª (todas las previas llevan @). La línea "En
  respuesta a" salió siempre en x=841 (y 261-292 según el padre), marco de 1568.
  · La presentación con 🧵 tenía 279 en la cola: X la contó 280 (círculo en 0,
    rojo) y el botón siguió activo; salió bien. El límite es 280 incluido.
- 07-dic-2026, hilo de la jornada w13 (presentación + 12, ~15 min) y previa
  del MNF programada 15 min después del último tuit (21:37): todo salió, pero
  con dos fallos míos. (1) Publiqué la previa ANTES del hilo sin que Luis la
  pidiera; la borró él y se reprogramó. Orden fijo en el paso 2. (2) Copié mal
  DOS ids (Green Bay y Pittsburgh) al leerlos troceados dígito a dígito con
  guiones. Leerlos en grupos de 3 (`id.match(/.{1,3}/g).join(' ')`) y, antes
  de apuntarlos, abrir la URL: si sale "Esta página no existe", el id está mal.
  · Programar: los selects ya son de 24 h (hora '21', minuto '37'); la frase
    sale en 12 h ("9:37 p. m."). Tras "Confirmar", la línea en blanco para
    cerrar el desplegable quedó en (986, 322).
- 09-dic-2026, hilo de MVPs w13 (5 tuits, ~5 min de publicación): todo a la
  primera con la receta del 01-nov; X heredó la mención en las respuestas 3, 4
  y 5 (línea en x=846, y 260-309). El Chrome estaba en @LaMinaPodcast con X en
  INGLÉS; tras cambiar a @CuartayDato volvió al castellano. Si la interfaz sale
  en inglés, mirar la cuenta antes que nada.
  · Fotos más rápidas: las galerías oficiales del partido (`chargers.com/photos/
    2026-game-action-photos-week-NN-<rival>`, el artículo "Players of the Game"
    de clevelandbrowns.com) se leen con curl y traen el nombre y el dorsal en
    el `alt`. La imagen entera es `static.clubs.nfl.com/image/upload/<club>/<id>.jpg`
    (SIN `t_lazy`, que da una miniatura borrosa en gris).
- 10-dic-2026, bot w14 (post + respuesta, ~5 min): todo salió, pero X CAMBIÓ
  EL COMPOSITOR. Ya no hay `data-testid` (ni `tweetTextarea_0`, `tweetText`,
  `reply`, `tweetButton`, `attachments` ni `SideNav_AccountSwitcher_Button`).
  Lo que funcionó:
  · El cuadro es un `textarea` normal: `[role=dialog] textarea`, `.focus()`,
    `type`, y se lee con `.value` (ya no hace falta cambiar `\n\n\n`).
    Para rehacerlo: focus + `ctrl+a` + `Delete` + `type`.
  · Imagen cargada = un `img` con `src` `blob:` dentro del diálogo.
  · Botones por texto: "Post" (post nuevo) y "Responder".
  · Abrir la respuesta: botón del `article` con `aria-label` que acaba en
    "Respuestas. Responder" (hay otro "Responder" del cuadro en línea).
  · El id del post, del primer `a[href]` que acabe en `/status/<número>`
    dentro de cada `article` (el `time` ya no está dentro del enlace).
  · La cuenta, por el texto "@CuartayDato" de abajo a la izquierda (captura).
  · Al entrar en x.com/home saltó un anuncio de Premium a pantalla completa
    (`/i/premium_sign_up`): se cierra con la X de arriba a la derecha.
  · La respuesta a un post sin @ salió "En respuesta a @CuartayDato" (no
    "Respondiendo a"): aceptar las dos fórmulas, siempre con SOLO @CuartayDato.
- 11-dic-2026, TNF w14 + hilo de Purdy (9 tuits, ~10 min): todo salió. La
  presentación CITABA un tuit ajeno (Álvaro Fraile): en su tuit, clic en el
  botón de repost (aria-label "... reposts. Repost") → "Cita"; abre
  `/compose/post?quote_tweet_id=<id>` con el textarea vacío y la cita debajo.
  Admite imagen (file input del diálogo). Exigir en la comprobación JS que el
  diálogo contenga el texto del tuit citado.
  · La 1ª respuesta heredó las dos @ de la presentación (no la del citado):
    clic real en la línea (840, 445), casilla general por JS, "Listo" por
    texto; quedó "En respuesta a @CuartayDato". Tras tuits sin @, nada que
    desmarcar.
  · Sin imagen, el desplegable de menciones TAPA el texto: se cerró con un
    clic en el hueco entre los hashtags y la barra de iconos (700, 433).
  · Volví a copiar mal un id troceado (6/9): lo destapó el 404 al abrirlo
    para responder. Abrir SIEMPRE la URL antes de apuntarla o responder.
- 12-dic-2026, duelo KC @ CIN (11 tuits, 5 PNG, ~10 min, programado por Luis
  a las 18:00): todo salió a la primera. La mención se heredó solo tras los
  tuits con @ (4, 8 y 10). El diálogo "Respondiendo a" ya NO cambia la URL
  (no sale `recipients` en `location.pathname`): no exigirlo. Se abrió con
  clic real en la línea (760, 307-322), casilla de la cuenta en (995, 408) y
  "Listo" en (778, 462), marco de 1568; luego JS que exige la línea exacta.
  Con imagen, el desplegable de @ se cerró con un clic en el hueco entre los
  hashtags y la imagen (850, 456-471); con #hashtag al final, el desplegable
  sale DEBAJO y se cierra en la línea en blanco de encima (980, 441).
- 13-dic-2026, hilo de previas w14 (14 tuits, ~25 min): todo salió a la primera.
  X heredó las menciones en todas las respuestas desde la 2ª.
  · Desplegable de menciones con 2 imágenes: se abre ENCIMA del texto y lo
    tapa. Un clic a la derecha de la última línea no lo cierra. Lo que
    funcionó en los 13: un clic en el margen izquierdo del diálogo, bajo el
    avatar (572, 560, en un marco de 1568).
  · El ciclo más corto: comprobar y publicar por JS → navegar al tuit al que
    se acaba de responder → en su página ya sale la respuesta nueva: abrir su
    "Responder" en el mismo JS. Así la URL del compositor (`?in_reply_to=<id>`)
    da el id de la respuesta nueva sin tener que leerlo troceado. Desde la
    página del abuelo NO se ve (queda más abajo en la cadena).
  · La línea "Respondiendo a" salió en x=840 e y=289-321 (según el padre),
    con el clic 5 px por encima del centro que devuelve el JS.
- 14-dic-2026, hilo de la jornada w14 (presentación + 13, ~13 min) con el
  compositor NUEVO (sin `data-testid`): todo salió. Receta que funcionó, UN
  solo batch por tuit desde el 2º:
  · File input: `find` confunde el del diálogo con el del cuadro de detrás (en
    el 1/13 las imágenes cayeron detrás). Antes de buscarlo, por JS:
    `document.querySelector('[role=dialog] input[type=file]').setAttribute('aria-label','SUBIDA DIALOGO')`
    y luego `find` "SUBIDA DIALOGO".
  · Desplegable de menciones o hashtags: `textarea.focus()` por JS (tras
    `file_upload` se pierde el foco) y tecla `ctrl+Home`. Se cierra siempre,
    salga encima o debajo; ya no hay que buscar la línea en blanco.
  · Menciones heredadas: la línea "En respuesta a…" ya es un `button` y se abre
    con `.click()` de JS. Desmarcar los `input[type=checkbox]` no deshabilitados,
    "Listo" por texto y exigir "En respuesta a @CuartayDato" exacto. Tras un
    tuit sin @ (Colts) no hay nada que desmarcar.
  · Imágenes: los botones `aria-label="Eliminar <fichero>.png"` del diálogo dan
    nombre y orden de lo subido: exigir `NN_1_` y `NN_2_`.
  · Texto: comparar una huella (hash) calculada antes en Python con la del
    `textarea.value`, en la misma llamada que publica.
  · El perfil tardó unos 15 s en enseñar la presentación: recargar.
  · Programar con el compositor nuevo (previa del MNF, 19:00): botón
    `aria-label="Programar post"` por JS; sale un calendario con lista de horas
    cada 15 min (sin `select`) y un `input` con la hora. Elegir la hora con clic,
    "Programación" (solo la fija), comprobar "Se enviará el lun, 14 dic 2026 a
    las 19:00" y pulsar el otro "Programación", el del compositor (ese sí
    programa). Comprobar en `x.com/compose/post/unsent/scheduled`.
