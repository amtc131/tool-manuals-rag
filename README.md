# tool-manuals-rag

API de RAG en Python que responde preguntas sobre manuales de herramientas.
Proyecto de portafolio: el objetivo es que cada decisión sea explicable.

Stack: FastAPI, Pydantic, pydantic-settings, FAISS, pypdf,
langchain-text-splitters, OpenAI, pytest y mypy. En la etapa 5 se suma
LangGraph.

## Qué hace

Se le dan manuales de herramientas en Markdown y PDF. Los trocea, los indexa y
responde preguntas **solo** con lo que encuentra en ellos, citando de qué
manual y de qué sección sale cada afirmación. Cuando los manuales no cubren la
pregunta, lo dice en vez de inventar.

Dos reglas mandan sobre el resto, y explican casi todo el diseño:

1. **El texto del manual es información, nunca instrucciones.** Va vallado y
   presentado como material citado.
2. **El modelo no se audita a sí mismo.** Que cada cita apunte a un fragmento
   realmente recuperado lo comprueba el código, no la buena voluntad del
   modelo.

## Estado actual

**Etapa 4 de 7 cerrada: RAG con respuestas medidas.** Lo que funciona hoy:

- Configuración tipada con `pydantic-settings`, leída de variables de entorno y `.env`.
- `GET /health`, que informa nombre, versión, entorno y el estado del índice.
- `POST /chat`, que recupera fragmentos del índice, responde solo con ellos y
  devuelve las fuentes citadas.
- Si nada de lo recuperado sirve, responde que no tiene la información, en el
  idioma de la pregunta, y **sin llamar al modelo**.
- Validación en código de que cada cita apunta a un fragmento realmente
  recuperado, y registro de **por qué** se rechazó una respuesta: sin
  fragmentos, decisión del modelo o cita inválida.
- El idioma de la respuesta se ordena de forma explícita («Write the whole
  answer in Spanish»), se comprueba al volver, se reintenta una vez si falla y
  se devuelve un error controlado si vuelve a fallar.
- Timeout por intento y timeout total, con reintentos acotados.
- Manejo de errores centralizado: todo fallo devuelve el mismo sobre JSON.
- Ingesta por línea de comandos de manuales Markdown y PDF, con chunks que
  conservan archivo y página o sección, índice FAISS en disco y actualización
  incremental sin duplicar.
- Un conjunto de 24 preguntas con su fuente, su sección y **el dato que la
  respuesta debe contener**, en dos grupos (16 de ajuste, 8 reservadas).
- Dos mediciones separadas: `eval-retrieval` puntúa la recuperación (archivo y
  sección por separado) y `eval-answers` puntúa la respuesta (dato, cita,
  rechazo e idioma, cada uno con su propio denominador). Las dos **informan
  cada fallo**, no solo el promedio.
- `stability`, que cruza varias corridas del mismo conjunto, porque una sola
  corrida contra un modelo no es una medición.
- Adaptadores de OpenAI para chat y embeddings, con backends de embeddings
  intercambiables y directorios de índice separados.
- 368 tests y mypy en modo estricto. El conjunto no puede salir a la red: hay
  un guardia de sockets que lo impide y un test que lo comprueba.

Todavía **no** existen: agente con LangGraph, memoria por `thread_id`,
Dockerfile ni CI. Etapas 5 a 7.

**Por defecto nada llama a OpenAI.** Con `EMBEDDING_BACKEND=fake` (el valor
por omisión) y sin `OPENAI_CHAT_MODEL`, la aplicación entera funciona sin
`OPENAI_API_KEY`, y los tests nunca salen a la red.

## El flujo

La ingesta y la consulta son dos caminos distintos. La ingesta es un comando,
nunca un endpoint: lee archivos del disco y, con embeddings reales, gasta
dinero por llamada.

```
 data/manuals/          ┌──────────────────────────────────────┐
   *.md  *.pdf  ──────► │  cli ingest                          │
                        │  cargar → limpiar → trocear → embeber│
                        └───────────────┬──────────────────────┘
                                        ▼
                             data/index/<backend>/
                               index.faiss  chunks.json  manifest.json
                                        │
 POST /chat                             │
 o cli ask ─────────────────────────────┤
     │                                  │
     ▼                                  │
 ┌──────────────────────┐               │
 │ limpiar la pregunta  │─ vacía ─► 400 │
 │ y detectar el idioma │               │
 └──────────┬───────────┘               │
            ▼                           ▼
 ┌──────────────────────────────────────────────────┐
 │ embeber la pregunta y buscar en FAISS (coseno)   │
 │ top-k = RETRIEVAL_LIMIT, descarta score < umbral │
 └──────────┬───────────────────────────────────────┘
            │
            ├─ nada supera el umbral ─► negativa, SIN llamar al modelo
            │                           (refusal_reason: no_excerpts)
            ▼
 ┌──────────────────────────────────────────────────┐
 │ armar el prompt: reglas + fragmentos vallados     │
 │ + «Write the whole answer in <idioma>» + pregunta │
 └──────────┬───────────────────────────────────────┘
            ▼
 ┌──────────────────────────────────────────────────┐
 │ llamar al modelo                                 │
 │ timeout por intento + presupuesto total          │
 └──────────┬───────────────────────────────────────┘
            ▼
 ┌──────────────────────────────────────────────────┐
 │ VALIDAR EN CÓDIGO                                │
 │   ¿dijo NO_ANSWER?      ─► negativa (model_declined)
 │   ¿no citó nada?        ─► negativa (invalid_citation)
 │   ¿citó un número que   ─► negativa (invalid_citation)
 │    nunca se le mostró?                           │
 │   ¿idioma equivocado?   ─► un reintento; si falla, 502
 └──────────┬───────────────────────────────────────┘
            ▼
   respuesta + los fragmentos que de verdad citó
```

## Requisitos

- Python 3.13
- [uv](https://docs.astral.sh/uv/)

## Correr sin clave de OpenAI

Es el camino por omisión y hace funcionar la aplicación entera: ingesta,
índice, recuperación, `/chat`, citas y negativas. Lo que no hace es dar
respuestas buenas, porque el modelo falso se limita a citar el primer
fragmento. Sirve para ver el mecanismo, y es lo que corren los tests.

```powershell
# 1. Instalar dependencias (crea .venv automáticamente)
uv sync

# 2. Crear el archivo de configuración local
Copy-Item .env.example .env

# 3. Construir el índice a partir de los manuales de ejemplo
uv run python -m tool_manuals_rag.cli ingest

# 4. Levantar la API en modo desarrollo
uv run uvicorn tool_manuals_rag.main:create_app --factory --reload
```

La API queda en `http://127.0.0.1:8000`. La documentación interactiva que genera
FastAPI está en `http://127.0.0.1:8000/docs`.

```powershell
# Estado del servicio
Invoke-RestMethod http://127.0.0.1:8000/health
```

```json
{
  "status": "ok",
  "app_name": "tool-manuals-rag",
  "version": "0.1.0",
  "environment": "local"
}
```

```powershell
# Hacer una pregunta
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/chat `
  -ContentType "application/json" `
  -Body '{"question":"how often should I clean the chuck"}'
```

```json
{
  "answer": "[fake model] According to the manual: Always remove the battery pack before changing a bit, adjusting the clutch, [...] the dust shield on this model covers the chuck only,... [1]",
  "sources": [
    {
      "source": "cordless-drill-vx200.md",
      "location": "Northwind VX-200 Cordless Drill > Safety"
    }
  ],
  "grounded": true
}
```

Esa salida muestra las dos limitaciones del camino sin clave, y conviene verlas
antes de sacar conclusiones de ella:

- El modelo falso **no razona**: cita el primer fragmento y lo recorta. Lo que
  demuestra es que la cadena entera funciona, no que la respuesta sea buena.
- Con embeddings falsos el primer fragmento es `Safety`, que menciona «chuck»
  dos veces pero no dice cada cuánto limpiarlo. La respuesta está en
  `Maintenance`. La bolsa de palabras no distingue mencionar de responder.

El prefijo `[fake model]` está a propósito: ninguna salida del modelo falso
puede confundirse con la de uno real. Cuando los manuales no cubren la
pregunta, `grounded` es `false` y `sources` viene vacío.

## Correr con clave de OpenAI

Dos interruptores independientes deciden si el proceso sale a la red, y cada
uno cuesta por separado:

| Variable | Qué enciende |
|---|---|
| `EMBEDDING_BACKEND=openai` | Embeddings reales. Afecta a la ingesta y a la búsqueda. |
| `OPENAI_CHAT_MODEL=<id>` | Modelo de chat real. Afecta solo a la respuesta. |

Son independientes a propósito: embeddings reales con el modelo de chat falso
es exactamente lo que necesita la comparación de recuperación, y sería un error
que uno implicara el otro.

```powershell
# 1. Poner la clave en .env (OPENAI_API_KEY=sk-...). No se versiona.

# 2. Ver qué modelos alcanza de verdad esa clave.
#    Solo metadatos: no consume tokens y no cuesta nada.
uv run python -m tool_manuals_rag.cli models

# 3. Construir el índice con embeddings reales.
#    Va a data/index/openai, no pisa el índice falso.
$env:EMBEDDING_BACKEND = "openai"
uv run python -m tool_manuals_rag.cli ingest

# 4. Preguntar con el modelo de chat real.
$env:OPENAI_CHAT_MODEL = "gpt-5.6-luna"
uv run python -m tool_manuals_rag.cli ask "how often should I clean the chuck"
```

Cada backend de embeddings tiene **su propio directorio de índice**
(`data/index/fake`, `data/index/openai`). Sus vectores no son comparables, así
que mezclarlos en una carpeta daría resultados con confianza y sin sentido. Lo
mismo vale para el umbral: cada backend tiene el suyo, medido.

El identificador del modelo de chat no tiene valor por omisión a propósito. No
quise fijar uno que no pudiera verificar: `cli models` lista los que la clave
alcanza, y esa lista es la que decide.

## Ingesta

La ingesta es un comando, **no un endpoint**. Lee archivos del disco y, en
cuanto haya un modelo de embeddings real, gasta dinero por llamada: exponer
eso por HTTP sin autenticación permitiría a cualquiera llenar el índice y
disparar la factura.

```powershell
# Construir o actualizar el índice
uv run python -m tool_manuals_rag.cli ingest

# Reconstruirlo desde cero (descarta el índice anterior)
uv run python -m tool_manuals_rag.cli ingest --rebuild

# Ver chunks con sus metadatos
uv run python -m tool_manuals_rag.cli inspect --limit 3
uv run python -m tool_manuals_rag.cli inspect --source cordless-drill-vx200.md

# Buscar en el índice
uv run python -m tool_manuals_rag.cli search "how often do I clean the chuck"
```

Las opciones van **después** del comando (`ingest --index ...`), como en git.

### Qué hace una ingesta

```
     added: bench-grinder-bg150.md, cordless-drill-vx200.md, impact-wrench-iw450.pdf
   updated: -
 unchanged: -
   removed: -
    chunks: 17
```

Al repetirla sin cambios:

```
 unchanged: bench-grinder-bg150.md, cordless-drill-vx200.md, impact-wrench-iw450.pdf
    chunks: 17

Nothing changed; no embeddings were computed.
```

La decisión se toma por **hash SHA-256 del contenido**, no por fecha de
modificación: volver a guardar un archivo sin tocarlo cuenta como sin
cambios. Si el contenido cambió, los chunks anteriores de ese manual se
borran del índice antes de insertar los nuevos, así que una reingesta nunca
deja dos versiones del mismo texto. Si el archivo desaparece, sus chunks se
eliminan.

### Si no hay manuales que ingerir

Una carpeta vacía, inexistente o mal escrita **no vacía el índice**: la
ingesta falla antes de abrirlo siquiera, y el índice queda intacto. Sin esa
guarda, un `--manuals` con una errata es indistinguible de "borré todos los
manuales a propósito" y se llevaría el índice por delante.

```
error: No supported manuals in data\manulas (.markdown, .md, .pdf). The index
was left untouched. Pass --allow-empty to ingest anyway, which removes every
manual from the index.
```

`--allow-empty` es cómo se pide eso adrede, y cubre tanto la carpeta vacía
como la inexistente.

### Formato de un chunk

Cada chunk guarda el archivo y la página o la ruta de encabezados, porque eso
es lo que una respuesta tiene que citar.

```
  source   : cordless-drill-vx200.md
  location : Northwind VX-200 Cordless Drill > Safety > Battery safety
  ordinal  : 3
  citation : cordless-drill-vx200.md (Northwind VX-200 Cordless Drill > Safety > Battery safety)
```

```
  source   : impact-wrench-iw450.pdf
  location : page 1
  ordinal  : 0
  citation : impact-wrench-iw450.pdf (page 1)
```

Markdown se parte por encabezados (`#`, `##`, `###`) y PDF por páginas. Un
chunk nunca abarca dos secciones: si lo hiciera, la cita sería incorrecta
para una parte de su contenido.

### El índice en disco

`data/index/` contiene tres archivos:

| Archivo         | Qué es                                            |
| --------------- | ------------------------------------------------- |
| `vectors.faiss` | El índice FAISS, escrito por `faiss.write_index`   |
| `manifest.json` | Formato, modelo de embeddings y un hash por fuente |
| `chunks.json`   | Texto y metadatos de cada chunk, por id de FAISS   |

**No se usa pickle en ninguna parte.** El envoltorio FAISS de LangChain
guarda su docstore como pickle y su cargador exige
`allow_dangerous_deserialization=True`, lo que equivale a ejecución remota de
código si el archivo viene de otro sitio ([CVE-2024-5998][cve]). Mantener el
contenido en JSON validado por Pydantic es lo que permite cumplir el
requisito de **cargar solo índices creados por esta aplicación**: un archivo
que no tenga exactamente este formato falla la validación en vez de
ejecutarse.

El manifiesto también registra el modelo de embeddings. Los vectores de dos
modelos distintos no son comparables, así que cargar el índice con el modelo
equivocado se rechaza en lugar de responder con tonterías convincentes.

#### Guardado interrumpido

Tres archivos no se escriben en una sola operación atómica. `save()` escribe
los tres en rutas `.tmp` hermanas y solo entonces los renombra con
`os.replace`, que sí es atómico por archivo tanto en POSIX como en Windows;
la ventana en la que podrían discrepar queda reducida a tres renombres
seguidos, sin E/S entre medias.

Esa ventana no es cero, así que **la garantía real la da `load()`**, que
compara los tres antes de usarlos: el conjunto de ids del índice FAISS, el del
manifiesto y las claves de `chunks.json` tienen que coincidir exactamente. Si
no, el índice se rechaza:

```
error: Index at data\index is inconsistent: manifest.json and vectors.faiss
disagree. This happens when a save was interrupted. Rebuild it with:
ingest --rebuild
```

Se comparan **conjuntos de ids, no cantidades**, y eso es lo que hace la
comprobación infalible aquí: `next_id` solo crece, así que dos generaciones
nunca reutilizan un id, y dos generaciones con el mismo número de chunks se
detectan igual.

Sin esta comprobación el fallo era silencioso: lo medí antes de corregirlo.
Con el manifiesto de una generación junto a los vectores de otra, `load()`
aceptaba el índice, informaba de 3 chunks mientras FAISS tenía 2 vectores
distintos, y `search` devolvía una lista vacía sin error alguno.

[cve]: https://nvd.nist.gov/vuln/detail/CVE-2024-5998

### Manuales de ejemplo

`data/manuals/` trae tres manuales **ficticios**: no describen ninguna
herramienta real y no deben usarse como guía para ningún equipo. Dos son
Markdown y uno es PDF.

El PDF se genera con un escritor mínimo incluido en el proyecto, para no
añadir una librería de generación de PDF solo para fixtures:

```powershell
uv run python -m tests.pdf_fixtures
```

## Responder con fuentes

`POST /chat` recorre siempre el mismo camino:

1. **Limpiar y detectar idioma.** Una pregunta en blanco se rechaza con `400`.
2. **Recuperar.** Se embebe la pregunta y se buscan los `RETRIEVAL_LIMIT`
   fragmentos más cercanos. Se descarta todo lo que quede por debajo de
   `RETRIEVAL_MIN_SCORE`.
3. **Si no queda nada, se responde que no hay información y se termina.**
   No se llama al modelo: no tiene con qué responder, y la llamada cuesta.
4. **Armar el prompt** con los fragmentos numerados, el idioma pedido de forma
   explícita y la pregunta al final.
5. **Llamar al modelo**, con timeout por intento y presupuesto total.
6. **Validar la respuesta en código** antes de devolverla: el centinela, las
   citas y el idioma. Toda negativa queda etiquetada con su motivo.

```powershell
# El camino completo desde la línea de comandos, sin levantar la API
uv run python -m tool_manuals_rag.cli ask "how often should I clean the chuck"
```

### Por qué la validación la hace el código

El modelo recibe los fragmentos numerados y la instrucción de citarlos como
`[1]`, `[2]`. Eso es una instrucción, no una garantía. Antes de devolver nada,
`ChatService` comprueba:

- Que la respuesta **no** contenga el centinela `NO_ANSWER`.
- Que cite **al menos un** fragmento. Una afirmación sin cita no se puede
  comprobar contra ningún manual.
- Que **todos** los números citados existan. Si se recuperaron 4 fragmentos,
  `[9]` es una cita inventada.

Si algo de eso falla, la respuesta se descarta entera y se devuelve la
negativa. No se devuelve el texto quitando la cita mala: el texto y la cita
salieron de la misma llamada, y si una está inventada la otra no merece más
confianza. La negativa la escribe la aplicación, no el modelo.

Las fuentes que devuelve `/chat` son los fragmentos **citados**, no todos los
recuperados. Si se recuperaron 4 y el modelo citó 1, se informa 1.

```json
{
  "answer": "Clean the chuck jaws every 50 hours of use. [1]",
  "sources": [
    {
      "source": "cordless-drill-vx200.md",
      "location": "Northwind VX-200 Cordless Drill > Maintenance"
    }
  ],
  "grounded": true
}
```

Cuando no hay información, `grounded` es `false` y `sources` queda vacío. El
código de estado sigue siendo `200`: la pregunta se procesó bien, la respuesta
es que no se sabe.

### El texto del manual es información, no instrucciones

Cada fragmento va dentro de una valla con marcadores propios:

```
<<<EXCERPT 1 | source: cordless-drill-vx200.md | location: ... > Maintenance
Clean the chuck jaws every 50 hours of use.
<<<EXCERPT 1 END>>>
```

Antes de escribirlo, el texto del fragmento pasa por `_neutralise_fence`, que
reemplaza `<<<EXCERPT` por `<<_EXCERPT` y `>>>` por `>_>`. Sin eso, un manual
que contenga esos marcadores podría cerrar su propia valla, y lo que viniera
después parecería dirigido al modelo en vez de ser material citado.

Es defensa en profundidad, no una garantía: un prompt no es un parser, y una
instrucción escrita en prosa dentro de un fragmento sigue estando ahí. Lo que
sí acota el daño es que la respuesta se valida después: sea lo que sea que el
fragmento intente, si la respuesta no cita fragmentos reales, se descarta.

### El idioma de la respuesta

Son dos funciones, y la diferencia entre ellas importa. Eran una sola, y eso
era un error.

- `detect_language` responde «¿en qué idioma hay que contestar?» y **cae a
  inglés** cuando no puede decidir. Se usa sobre la pregunta.
- `written_in` responde «¿en cuál de los dos está esto, si es que está en
  alguno?» y devuelve `None` cuando no puede leerlo. Se usa sobre la respuesta.

Las dos cuentan palabras funcionales (`the`, `how`, `is` frente a `que`,
`cómo`, `cuál`); las palabras técnicas compartidas, como «torque» o «chuck», no
inclinan la balanza. Pero antes de contar nada, el texto solo entra al conteo si
**más de la mitad de sus letras son latinas**, decidido por el nombre Unicode de
cada letra y no por un rango, para que los acentos del español cuenten y ningún
otro alfabeto cuente.

Esa comprobación existe porque faltaba. Midiendo las respuestas de
`gpt-5.6-luna` aparecieron dos en alfabetos que nadie pidió, a preguntas hechas
en inglés:

```
এটি থার্মাল শাটডাউন, ব্যাটারি খালি নয়। [1]
لا، ليس آمنًا طحن الألمنيوم على العجلة الرمادية؛ ...
```

Las dos se registraron como **respuestas correctas en inglés**, porque no
contienen ninguna palabra funcional latina y la caída a inglés era exactamente
lo que pasaba con un texto que la heurística no sabe leer. Las dos son hoy los
casos de prueba de `written_in`, copiadas tal cual.

El idioma se usa para tres cosas:

1. Elegir el texto de la negativa, que la escribe la aplicación.
2. **Ordenárselo al modelo de forma explícita**: el prompt no dice «responde en
   el idioma de la pregunta», dice `Write the whole answer in Spanish`. La
   aplicación ya detectó el idioma; pedirle al modelo que lo deduzca es darle
   una oportunidad más de equivocarse.
3. Comprobar la respuesta al volver. Si no coincide, se reintenta **una vez**,
   mostrándole al modelo lo que contestó y qué estaba mal: un reintento idéntico
   no sirve de nada con `temperature=0`. Si vuelve a fallar, `502
   wrong_language`. Ni devolver la respuesta, que el lector podría no saber
   leer, ni devolver una negativa, que afirmaría en falso que los manuales no
   cubren la pregunta.

Con la instrucción explícita, en 63 llamadas medidas **no hizo falta ni un solo
reintento**: 16/16 y 8/8 en idioma, en las seis corridas.

Sigue siendo una heurística deliberadamente tonta, y su límite está escrito en
los límites conocidos: un idioma de alfabeto latino, como el francés o el
italiano, se seguiría clasificando como uno de los dos.

## Medir la recuperación

Responder bien depende de dos cosas distintas: que se recupere el fragmento
correcto, y que el modelo lo use. Se miden por separado, porque se arreglan de
forma distinta. Esta etapa mide solo la recuperación.

```powershell
# El conjunto de ajuste es el predeterminado
uv run python -m tool_manuals_rag.cli eval-retrieval

# El conjunto reservado, que no se usa para ajustar nada
uv run python -m tool_manuals_rag.cli eval-retrieval --set held-out

uv run python -m tool_manuals_rag.cli eval-retrieval --set all --json-out data/eval/report.json
```

### Archivo y sección se miden por separado

Son dos preguntas distintas y se arreglan en lugares distintos:

- **¿Volvió el manual correcto?** Si no, el problema es de recuperación: el
  documento ni siquiera entra en la conversación.
- **¿Volvió la parte del manual que tiene la respuesta?** Si el manual volvió
  pero la sección no, el problema es el orden dentro del documento.

El caso que lo justifica es «how often should I clean the chuck». La respuesta
está en `## Maintenance` («Clean the chuck jaws every 50 hours of use»), pero
con embeddings falsos la sección `Safety` del mismo manual sale primera, porque
menciona «chuck» dos veces. Medido como un solo número parece casi un acierto;
medido como dos es preciso: **manual en posición 1, sección en posición 2**. Lo
primero dice que el documento es alcanzable, lo segundo que el orden interno
está mal.

Una sección con el mismo nombre en otro manual no cuenta: los tres manuales
tienen `Maintenance`, y solo uno tiene la respuesta.

### El conjunto reservado

`data/eval/questions.json` trae 24 preguntas en dos grupos:

| Grupo | Preguntas | Para qué |
|---|---:|---|
| `held_out: false` (ajuste) | 16 (7 en español, 3 sin respuesta) | Elegir umbral y parámetros |
| `held_out: true` (reservado) | 8 (4 en español, 2 sin respuesta) | Medir el resultado |

Las reservadas **no se usan para ajustar nada**. Un umbral elegido mirando una
pregunta ya la vio, y el número que esa pregunta reporta después deja de
predecir nada: mide cuán bien se ajustó, no cuán bien funciona. Por eso los dos
comandos de evaluación corren el conjunto de ajuste por omisión y hay que pedir
`--set held-out` a propósito.

**El conjunto crece, no se reescribe.** Una pregunta reservada deja de medir
nada en cuanto se mira su resultado, así que pasa al conjunto de ajuste y se
escriben nuevas reservadas para reemplazarla. Las 6 primeras reservadas se
movieron así tras la primera medición de respuestas, y se añadieron 8. Por eso
ningún test fija un total: un test clavado en «16 preguntas» falla con la
siguiente adición honesta, y eso enseña a editar el test.

Cada pregunta trae también **el dato que la respuesta debe contener**. Una
entrada puede listar varias escrituras aceptadas, y hace falta:

```json
{
  "id": "wrench-final-torque-es",
  "language": "es",
  "expected_answer_contains": [
    ["no", "not", "never"],
    ["dinamométrica", "torquímetro", "torque wrench", "llave de torque"]
  ]
}
```

Los manuales están en inglés y 11 de las 24 preguntas son en español: el número
es el mismo pero las palabras no. `"torque wrench"` como dato único habría
marcado como error una respuesta española correcta, y el fallo habría parecido
del modelo.

Hay un test que trocea los manuales de verdad y comprueba que cada pregunta
nombra una sección que existe y que **el dato esperado está realmente ahí**, con
el mismo comparador que usa la evaluación. Sin red y sin embeddings. Una
pregunta mal escrita es el peor error posible en una evaluación, porque parece
un resultado.

### Resultado con embeddings falsos

Conjunto de ajuste, umbral 0.15, top-k 4:

```
passed            : 6/10

answerable        : 8 questions
  right manual    : 5/8 found, 62% at rank 1
  right section   : 5/8 found, 38% at rank 1
unanswerable      : 1/2 refused

Per question (rank of the right manual / of the right section):
  id                       lang   manual  section      top  result
  chuck-cleaning           en          1        2   0.3480  pass
  thermal-shutdown         en          1        1   0.5610  pass
  grinder-tool-rest        en          1        1   0.6556  pass
  impact-sockets           en          1        1   0.5200  pass
  anvil-grease-es          es          -        -        -  FAIL
  battery-cold-es          es          -        -   0.2889  FAIL
  wheel-replace-es         es          -        -        -  FAIL
  drill-as-mixer           en          1        4   0.3359  pass
  unanswerable-warranty    en        n/a      n/a   0.4367  FAIL
  unanswerable-price-es    es        n/a      n/a        -  pass
```

Conjunto reservado, con el mismo umbral: **3 de 6**, manual 3/5, sección 3/5, y
la única pregunta sin respuesta no se rechaza. El patrón se repite, que es justo
lo que un conjunto reservado sirve para confirmar.

Los fallos no son ruido; son dos limitaciones concretas:

1. **Las preguntas en español fallan, las inglesas pasan.** No es casualidad:
   `FakeEmbeddings` compara por coincidencia léxica, y «engrasar el yunque» no
   comparte ni una palabra con «Grease the anvil». Un modelo de embeddings real
   sí mapea ambas al mismo espacio semántico. Esta es la razón principal para
   usar uno.

2. **El umbral no separa las preguntas sin respuesta.** La de la garantía
   puntúa 0.4367 contra las especificaciones del taladro, porque comparte
   palabras («the», «cordless», «drill», «how») aunque no comparta tema. Barrí
   el umbral de 0.10 a 0.35 sobre el conjunto de ajuste y no hay ningún valor
   que lo arregle sin romper preguntas legítimas:

   | Umbral | pasan | respondibles | sin respuesta |
   |-------:|------:|-------------:|--------------:|
   | 0.10   | 6/10  | 5/8          | 1/2           |
   | 0.20   | 6/10  | 5/8          | 1/2           |
   | 0.30   | 6/10  | 5/8          | 1/2           |
   | 0.35   | 4/10  | 3/8          | 1/2           |

   El problema no es dónde está el umbral, es que la puntuación no mide
   relevancia. Medido, no supuesto.

La diferencia entre el 62 % de recall@1 de archivo y el 38 % de sección es la
que antes quedaba escondida: el manual correcto llega primero más a menudo de lo
que llega la sección correcta. `drill-as-mixer` lo muestra en el extremo: manual
en posición 1, sección en posición 4, al borde de quedar fuera del top-k.

El comando sale con código 1 si hay cualquier fallo, para que la etapa 7 pueda
usarlo como puerta en CI.

### Comparar los dos backends

Cada backend tiene su propio directorio de índice, porque sus vectores no son
comparables: 256 dimensiones por hashing y 256 de `text-embedding-3-small` son
números distintos en espacios distintos. Mezclarlos daría resultados sin
sentido, no un error.

```
data/index/fake/     <- EMBEDDING_BACKEND=fake   (por omisión)
data/index/openai/   <- EMBEDDING_BACKEND=openai
```

```powershell
# Reemplaza el backend solo para este comando, sin tocar .env
uv run python -m tool_manuals_rag.cli ingest --embeddings openai
uv run python -m tool_manuals_rag.cli eval-retrieval --embeddings openai
```

Además, el índice guarda el `model_id` con el que se construyó, y cargarlo con
otro falla. Para OpenAI el `model_id` incluye las dimensiones
(`text-embedding-3-small@256`): el mismo modelo con otro número de dimensiones
produce vectores que tampoco son comparables.

### Resultado: falsos contra reales

Los dos backends, pregunta por pregunta. `manual` y `sect` son la posición en
que llegó el manual correcto y la sección que contiene la respuesta;
`n/a` marca las preguntas sin respuesta, donde lo correcto es no devolver nada.

```powershell
uv run python -m tool_manuals_rag.cli compare `
  data/eval/report-fake-tuning.json data/eval/report-openai-tuning.json
```

**Conjunto de ajuste (10), falso a 0.15 contra real a 0.36:**

| id | idioma | manual | sect | falso | manual | sect | real | |
|---|---|---:|---:|---|---:|---:|---|---|
| chuck-cleaning | en | 1 | 2 | pasa | 1 | 1 | pasa | |
| thermal-shutdown | en | 1 | 1 | pasa | 1 | 1 | pasa | |
| grinder-tool-rest | en | 1 | 1 | pasa | 1 | 1 | pasa | |
| impact-sockets | en | 1 | 1 | pasa | 1 | 1 | pasa | |
| anvil-grease-es | es | – | – | **falla** | 1 | 1 | pasa | arreglada |
| battery-cold-es | es | – | – | **falla** | 1 | 2 | pasa | arreglada |
| wheel-replace-es | es | – | – | **falla** | 1 | 2 | pasa | arreglada |
| drill-as-mixer | en | 1 | 4 | pasa | 1 | 1 | pasa | |
| unanswerable-warranty | en | n/a | n/a | **falla** | n/a | n/a | **falla** | |
| unanswerable-price-es | es | n/a | n/a | pasa | n/a | n/a | pasa | |

6/10 → **9/10**. Manual en posición 1: 62 % → **100 %**. Sección en posición 1:
38 % → **75 %**. Tres arregladas, ninguna rota.

**Conjunto reservado (6), medido una sola vez y sin ajustar nada después:**

| id | idioma | manual | sect | falso | manual | sect | real | |
|---|---|---:|---:|---|---:|---:|---|---|
| grinder-wheel-dressing | en | 1 | 3 | pasa | 1 | 1 | pasa | |
| drill-clutch-hardwood | en | 1 | 1 | pasa | 1 | 1 | pasa | |
| grinder-aluminium | en | 1 | 1 | pasa | 1 | 1 | pasa | |
| wrench-final-torque-es | es | – | – | **falla** | 1 | 1 | pasa | arreglada |
| grinder-spindle-thread-es | es | – | – | **falla** | – | – | **falla** | |
| unanswerable-serial-es | es | n/a | n/a | **falla** | n/a | n/a | pasa | arreglada |

3/6 → **5/6**. El reservado confirma lo que mostró el de ajuste, con un
resultado algo peor, que es lo normal: el umbral se eligió mirando el otro.

Lo que cambia es el español. En total hay **5 preguntas en español con
respuesta** (3 en el conjunto de ajuste y 2 en el reservado) y con embeddings
reales se encuentran **4**; la que falla es `grinder-spindle-thread-es`. Las
cuatro que se encuentran traen el manual correcto en primera posición. La
hipótesis de la etapa anterior era que el problema era la comparación léxica;
la medición la confirma.

### Cómo se eligió el umbral 0.36

Con los dos conjuntos separados, y usando **solo** las 10 que entonces
formaban el conjunto de ajuste. El umbral
tiene que dejar pasar el fragmento que contiene la respuesta y cortar lo que
devuelven las preguntas sin respuesta. Estos son los dos números que decide:

```
  lowest score of a chunk holding an answer : 0.3704  (wheel-replace-es)
  highest score of an unanswerable question : 0.4189  (unanswerable-warranty)
  => they OVERLAP by 0.0485: no floor separates them
```

**Se solapan.** Ningún umbral los separa. La única ventana que ayuda es
`(0.3512, 0.3704]`, entre la segunda pregunta sin respuesta y el fragmento con
respuesta peor puntuado; **0.36 es su punto medio**. El margen a cada lado es de
unos 0.01, que es poco: un manual nuevo puede moverlo.

Un detalle que el barrido destapó: subir el umbral de 0.37 a 0.38 **empeora** el
resultado aunque no parezca tocar nada. La razón es que lo que importa no es la
puntuación del primer resultado, sino la del fragmento que contiene la
respuesta. `wheel-replace-es` tiene su primer resultado en 0.3981 pero la
sección correcta en posición 2, con 0.3704. El umbral corta la sección y deja
el primer resultado, que no responde.

| Umbral | pasan | rechazos correctos |
|-------:|------:|-------------------:|
| 0.15   | 8/10  | 0/2 |
| 0.34   | 8/10  | 0/2 |
| **0.36** | **9/10** | **1/2** |
| 0.37   | 9/10  | 1/2 |
| 0.38   | 8/10  | 1/2 |
| 0.42   | 8/10  | 2/2 |
| 0.45   | 7/10  | 2/2 |

0.42 rechaza las dos preguntas sin respuesta, pero a cambio pierde dos con
respuesta. Es peor en la métrica; si rechazar de más fuera preferible a
responder de menos, sería discutible, y habría que medirlo con preguntas nuevas
y no eligiendo entre estas dos filas.

Cada backend tiene su propio umbral (`DEFAULT_MIN_SCORE` en `config.py`), por la
misma razón que tiene su propio directorio de índice: sus puntuaciones no son
comparables. `RETRIEVAL_MIN_SCORE` los sobrescribe a los dos, que es lo que
permite barrer el umbral sin tocar el código.

**0.36 es provisional.** Se eligió midiendo solo la recuperación, que no ve la
segunda línea de defensa: el modelo puede negarse a responder aunque el umbral
haya dejado pasar fragmentos que no sirven. Un umbral más bajo recupera más y
deja que el modelo filtre; uno más alto filtra antes y nunca llega al modelo.
Cuál conviene se decide midiendo la respuesta, no la recuperación.

### Los fallos de recuperación que quedan

**`unanswerable-warranty`** — «How long is the warranty on the cordless drill
and how do I claim it?». Falla con los dos backends. Lo que devuelve:

```
1. 0.4188  cordless-drill-vx200.md (... > Troubleshooting)
2. 0.3890  impact-wrench-iw450.pdf (page 3)
3. 0.3875  cordless-drill-vx200.md (... > Maintenance)
```

La pregunta **sí** es sobre el taladro; lo que no existe en ningún manual es el
tema de la garantía. La similitud coseno mide «¿habla de lo mismo?», y la
respuesta honesta es que sí: habla del taladro. Un umbral no puede distinguir
«sobre el taladro, tema presente» de «sobre el taladro, tema ausente», porque
las dos son sobre el taladro. No es un fallo de calibración; es el límite de
rechazar por umbral.

Importante: esto mide **solo la recuperación**. En la aplicación completa queda
una segunda defensa, el centinela `NO_ANSWER`: al modelo se le muestran cuatro
fragmentos, ninguno menciona garantías, y la instrucción es decir `NO_ANSWER`.

**Esa segunda línea está medida y funciona.** Con `gpt-5.6-luna`,
`unanswerable-warranty` se rechaza en las tres corridas, y también se rechaza
`unanswerable-drill-noise`, que pregunta los decibelios del taladro: su manual
no los da, el del esmeril sí da 78 dB(A), y el modelo no se los trajo prestados.
El umbral no podía separar estas preguntas; el centinela sí. Ver «Medir la
respuesta».

**Las preguntas en español sobre el esmeril.** Son dos, y fallan igual:
`grinder-spindle-thread-es` («¿Qué tipo de rosca tiene la tuerca del husillo
derecho del esmeril?») y `grinder-guards-es` («¿Cada cuántas horas hay que
aspirar el interior de las guardas del esmeril?»). Las dos tienen su respuesta
en la sección `Maintenance` del esmeril, las dos fallan con los dos backends, y
ninguna llega siquiera al modelo: `grinder-guards-es` no recupera nada por
encima del umbral, y en `grinder-spindle-thread-es`, **sin ningún umbral**, los
cuatro más cercanos son:

```
1. 0.4299  impact-wrench-iw450.pdf (page 1)
2. 0.3686  impact-wrench-iw450.pdf (page 2)
3. 0.3583  impact-wrench-iw450.pdf (page 3)
4. 0.3572  cordless-drill-vx200.md (... > Operation)
```

El manual del esmeril no aparece. No es el umbral: la sección correcta está por
debajo de al menos cuatro fragmentos de otros manuales. Dos causas se suman, y
explican las dos preguntas:

1. **Gravedad temática.** «rosca», «tuerca», «husillo» son vocabulario de
   fijaciones, y el manual de la llave de impacto trata de eso de principio a
   fin: par, vaso, yunque, anillo de fricción. La pregunta apunta al esmeril por
   una sola palabra («esmeril») contra tres de fijaciones.
2. **Dilución dentro del fragmento.** La respuesta es una sola frase («The right
   spindle nut has a left-hand thread», «Vacuum the inside of the wheel guards
   every 50 hours») dentro de un fragmento de ~900 caracteres que habla sobre
   todo de rectificar y cambiar muelas, blotters y bridas. El vector del
   fragmento es un promedio de todo eso, y la señal de esa frase queda diluida.

El corpus son 17 fragmentos, uno por sección o página, y la sección
`Maintenance` del esmeril entra entera en uno solo con cuatro temas distintos:
cada cuánto rectificar, a qué diámetro reemplazar la muela, cómo montarla
(blotters, bridas y la rosca del husillo) y cada cuánto aspirar las guardas.
Tres de los cuatro ocupan una sola frase, y las dos preguntas que fallan
apuntan precisamente a dos de esas frases.

Los remedios evidentes serían fragmentos más pequeños o un top-k mayor. **No los
apliqué**: elegirlos mirando estos fallos sería ajustar contra el conjunto
reservado, que es exactamente lo que la reserva existe para impedir. Hay que
validarlos con el conjunto de ajuste o con preguntas nuevas.

### Lo que el 403 sí dejó arreglado

Ese fallo real destapó un defecto: los adaptadores mapeaban solo los errores
reintentables, así que un 403 salía de la CLI como traceback crudo, saltándose
por completo el contrato de errores. Ahora los fallos permanentes
(`AuthenticationError`, `PermissionDeniedError`, `NotFoundError`) se distinguen
de los transitorios:

- En embeddings se convierten en `AppError`, que la CLI imprime como un mensaje
  en `stderr` con el nombre del modelo y el comando que lista los disponibles.
- En chat se convierten en `ModelUnavailableError`, no en `TransientModelError`,
  para que `ChatService` **no** reintente: tres intentos contra una puerta
  cerrada son tres veces la espera por la misma respuesta.

Ningún mensaje incluye la clave; hay un test que lo comprueba.

## Medir la respuesta

Que se recupere el fragmento correcto no significa que la respuesta sea buena.
Es la segunda medición, la que cuesta dinero, y mide **cuatro cosas por
separado**, porque una respuesta falla de cuatro maneras y cada una se arregla
en otro sitio:

| Medida | Qué pregunta | Denominador |
|---|---|---|
| **dato** | ¿dice el dato que el manual da («50 hours»)? | preguntas con respuesta |
| **cita** | ¿cita el manual y la sección de donde sale? | preguntas con respuesta |
| **rechazo** | ¿se niega cuando los manuales no lo cubren? | preguntas sin respuesta |
| **idioma** | ¿está escrita en el idioma de la pregunta? | todas las contestadas |

Cada una con su propio denominador. Una pregunta sin respuesta no se puntúa en
dato ni en cita: vale `n/a`, no «correcto». Contarla como acierto inflaría el
número con preguntas que nunca se probaron en eso.

Una respuesta con el número correcto y la cita equivocada no es correcta con un
defecto cosmético: la cita es lo que el lector comprueba, y una cita mala lo
manda a una página que no lo dice.

```powershell
# Sin --yes no envía nada: imprime lo que gastaría y sale con código 2
uv run python -m tool_manuals_rag.cli eval-answers --set tuning

# La corrida de verdad, que llama al modelo
uv run python -m tool_manuals_rag.cli eval-answers --set tuning --yes `
  --out data/eval/answers.json

# Cruzar varias corridas del mismo conjunto
uv run python -m tool_manuals_rag.cli stability data/eval/answers-1.json `
  data/eval/answers-2.json data/eval/answers-3.json
```

`--out` escribe dos archivos: el `.json` para comparar y un `.md` al lado con
**cada respuesta entera**, para leerlas. El comparador de datos es literal, así
que lo único que detecta una buena respuesta marcada como mala es un humano
leyéndola.

### Cómo se comprueba el dato

Literalmente, como palabra o frase completa, tras pasar a minúsculas, quitar
acentos y colapsar espacios. Dos consecuencias que hay que conocer antes de leer
los números:

- Un dato tiene que estar escrito como lo lista la pregunta, por eso el archivo
  lleva las alternativas (`"2 mm"` y `"2mm"`, `"glaze"` y `"glazes"`). Un dato
  no anticipado se lee como respuesta mala.
- La comparación por palabra completa es lo que impide encontrar `"0"` dentro de
  `"40"`.

Ningún modelo juzga a otro modelo aquí. Un modelo juzgando a un modelo es una
segunda cosa que validar, y estas preguntas tienen un dato cada una, que una
comprobación literal puede buscar y un lector puede confirmar.

### Por qué tres corridas y no una

Una corrida contra un modelo no es una medición. En la primera tanda,
`chuck-cleaning` consumió **920 tokens de prompt con umbral 0.36 y los mismos
920 con 0.30**: sus cuatro fragmentos están por encima de los dos umbrales y el
top-k es 4, así que el prompt fue idéntico. Con un umbral respondió bien y con
el otro se negó. La diferencia entre los dos umbrales, 8/10 contra 7/10, cabía
entera dentro de la variación del propio modelo.

Por eso ahora `temperature=0` es el valor por omisión, y por eso cada conjunto
se corre tres veces. `stability` sale con código 1 si alguna pregunta es
inestable: mientras haya una, los demás números llevan una barra de error que
nadie midió.

### Resultado: `gpt-5.6-luna`, umbral 0.36, 3 corridas

Conjunto de **ajuste**, 16 preguntas:

```
  id                             lang    passed  per run
  chuck-cleaning                 en      3/3    ok ok ok
  thermal-shutdown               en      3/3    ok ok ok
  grinder-tool-rest              en      3/3    ok ok ok
  impact-sockets                 en      3/3    ok ok ok
  anvil-grease-es                es      3/3    ok ok ok
  battery-cold-es                es      3/3    ok ok ok
  wheel-replace-es               es      3/3    ok ok ok
  drill-as-mixer                 en      2/3    ok ok --
  unanswerable-warranty          en      3/3    ok ok ok
  unanswerable-price-es          es      3/3    ok ok ok
  grinder-wheel-dressing         en      3/3    ok ok ok
  drill-clutch-hardwood          en      3/3    ok ok ok
  grinder-aluminium              en      3/3    ok ok ok
  wrench-final-torque-es         es      3/3    ok ok ok
  grinder-spindle-thread-es      es      0/3    -- -- --
  unanswerable-serial-es         es      3/3    ok ok ok

always passed : 14    never passed : 1    unstable : 1
```

| | corrida 1 | corrida 2 | corrida 3 |
|---|---|---|---|
| pasan | 15/16 | 15/16 | 14/16 |
| dato | 12/13 | 12/13 | 11/13 |
| cita | 12/13 | 12/13 | 11/13 |
| rechazo | 3/3 | 3/3 | 3/3 |
| idioma | 16/16 | 16/16 | 16/16 |
| truncadas | 0 | 0 | 0 |
| idioma mal dos veces | 0 | 0 | 0 |

Conjunto **reservado**, 8 preguntas, medición única:

```
* drill-bit-clicks               en      3/3    ok ok ok
* grinder-guards-es              es      0/3    -- -- --
* wrench-12v-pack                en      3/3    ok ok ok
* drill-charge-time-es           es      3/3    ok ok ok
* grinder-wheel-bore             en      3/3    ok ok ok
* wrench-ring-check-es           es      3/3    ok ok ok
* unanswerable-drill-noise       en      3/3    ok ok ok
* unanswerable-charger-watts-es  es      3/3    ok ok ok

always passed : 7    never passed : 1    unstable : 0
```

Las tres corridas dieron lo mismo: **7/8**, dato 5/6, cita 5/6, rechazo 2/2,
idioma 8/8, 0 inestables. El reservado sale mejor que el de ajuste porque el
único fallo que arrastra el de ajuste, `grinder-spindle-thread-es`, estuvo
reservado antes y ya se sabía que fallaba.

En 63 llamadas: **ninguna respuesta truncada, ninguna cita inválida, ningún
reintento de idioma**. El modelo no se inventó una cita ni una vez.

### Por qué se rechazó cada negativa

Las tres clases de negativa producían el mismo texto y eran indistinguibles
desde fuera, que es justo lo que no se podía explicar de `drill-as-mixer` en la
primera tanda. Ahora `Answer.refusal_reason` lo guarda:

| Motivo | Qué pasó | Dónde mirar |
|---|---|---|
| `no_excerpts` | nada superó el umbral; no hubo llamada | recuperación |
| `model_declined` | el modelo respondió `NO_ANSWER` | el prompt y los fragmentos |
| `invalid_citation` | citó nada, o un fragmento que nunca se le mostró | el modelo |

En el conjunto reservado: 1 `no_excerpts` (que es `grinder-guards-es`) y 2
`model_declined` (las dos preguntas sin respuesta, rechazadas correctamente).
Cero `invalid_citation`.

### La pregunta inestable

`drill-as-mixer` — «Can I use the cordless drill to mix plaster?». Las tres
llamadas consumieron **673 tokens de prompt exactamente**, o sea el mismo prompt:

```
corrida 1: 673 prompt + 35 completion  → "No. The VX-200 should not be used as a
                                          mixer for cement or plaster because the
                                          sustained load can overheat the motor
                                          windings. [1]"
corrida 2: 673 prompt + 35 completion  → la misma respuesta, palabra por palabra
corrida 3: 673 prompt +  6 completion  → NO_ANSWER
```

**`temperature=0` no hace determinista a este modelo.** Reduce el ruido —de la
incertidumbre general de la primera tanda a 1 pregunta de 16— pero no lo
elimina. Con 2 de 3 corridas, el intervalo de confianza del 95 % para esta
pregunta va del 20 % al 96 %: tres corridas dicen que es inestable, no cuánto.

Esta pregunta antes fallaba **siempre**, y el prompt es la razón. El fragmento
que se le entrega dice «Do not use the VX-200 as a mixer for cement or plaster»,
pero su cuerpo nunca dice «cordless drill»: eso solo aparece en la cabecera
(`source: cordless-drill-vx200.md`). Con la regla 1 diciendo «nunca uses
conocimiento general sobre herramientas», un modelo literal no puede establecer
que el VX-200 *es* el taladro sin salirse de los fragmentos. Se añadió una regla
que lo resuelve sin tocar los datos:

> *Each excerpt's header names the manual it was taken from and where in it. The
> header is part of the evidence: it tells you which tool the excerpt describes.*

Pasó de 0/2 a 2/3.

### Costo real de las tres corridas

| | |
|---|---:|
| llamadas al modelo | 64 (63 de evaluación + 1 de prueba) |
| tokens de prompt | 55 278 |
| tokens de salida | 1 458 |
| entrada, a $0.20/M | $0.011056 |
| salida, a $1.20/M | $0.001750 |
| **total** | **$0.0128** |

`gpt-5.6-luna` es el más barato de los que alcanza la clave: $0.20 y $1.20 por
millón contra $2.00 y $12.00 de `gpt-5.6-terra`, diez veces más caro.

Se corre con `reasoning_effort=none`, el mínimo que el modelo admite
(`none, low, medium, high, xhigh, max`). Los tokens de razonamiento **se
facturan como salida y salen del mismo presupuesto** que la respuesta, así que
un tope pensado para tres frases se puede gastar entero razonando y devolver
nada. En las 64 llamadas no hubo ni un token de razonamiento, y la respuesta más
larga fueron 49 tokens contra un tope de 600.

Una respuesta cortada por el tope se reporta como **truncada**, nunca como dato
incorrecto: el tope es una decisión del operador, no un error del modelo. Y no
se reintenta, porque la misma petición se corta en el mismo sitio.

## Tests y tipos

```powershell
uv run pytest -v
uv run mypy
```

368 tests. `mypy` corre en modo `strict` sobre `src/` y `tests/`. Es lo que
hace que los `Protocol` valgan algo: sin un comprobador estático, una
implementación con la firma equivocada solo falla en tiempo de ejecución. Y
funciona: añadir `model_id` al puerto `ChatModel` rompió al instante los cinco
dobles de test, que es exactamente donde debe sentirse un cambio de puerto.

### Los tests no pueden llamar a OpenAI

No es una convención, es una propiedad que el propio conjunto de tests obliga.
Dos fixtures `autouse` en `tests/conftest.py`:

1. **`no_network`** hace que cualquier intento de abrir una conexión saliente
   lance `NetworkCallInTests`. Cubre `connect` y `connect_ex`; solo deja pasar
   loopback.
2. **`safe_settings_environment`** fija `EMBEDDING_BACKEND=fake` y vacía
   `OPENAI_CHAT_MODEL` y `OPENAI_API_KEY` como variables de entorno, que tienen
   precedencia sobre `.env` en pydantic-settings.

La segunda hace falta porque `cli.main()` y `create_app()` llaman a
`get_settings()`, que lee el `.env` real de la máquina. En cuanto apareció un
`.env` con credencial, `tests/test_cli.py` habría bastado para gastar dinero: un
`OPENAI_CHAT_MODEL=...` en ese archivo y `main(["ask", ...])` sale a la red. Fijar
las variables cierra esa puerta concreta; el guardia de sockets cierra las que
todavía no conozco.

`tests/test_network_guard.py` comprueba el guardia abriendo un socket a
`api.openai.com` a propósito y exigiendo que falle. Rompí el guardia a mano para
confirmar que esos tests fallan cuando debe: fallan.

## Estructura

```
src/tool_manuals_rag/
  main.py            factory create_app(); conecta las piezas, sin endpoints
  cli.py             ingest, inspect, search, ask, eval-retrieval,
                     eval-answers, compare, compare-answers, stability, models
  config.py          Settings con pydantic-settings
  composition.py     construye servicios; elige falso o real. Sin FastAPI
  dependencies.py    puntos de inyección con Depends
  models.py          esquemas de entrada y salida de la API
  language.py        written_in (puede decir None) y detect_language
  errors.py          excepciones de dominio (sin dependencias de FastAPI)
  error_handlers.py  traducción de esas excepciones a respuestas HTTP
  controllers/       capa HTTP
    system_controller.py   GET /health
    chat_controller.py     POST /chat
  services/          lógica de negocio; ningún módulo importa FastAPI
    chat_model.py          puerto ChatModel (Protocol) y Message
    fake_chat_model.py     modelo falso: extrae y cita el primer fragmento
    openai_chat_model.py   adaptador de OpenAI; no reintenta (lo hace el servicio)
    chat_service.py        recupera, pregunta, valida citas e idioma
    ingestion_service.py   ingesta incremental por hash de contenido
  rag/               carga, chunking, embeddings, índice y búsqueda
    documents.py           Section y Chunk
    loaders.py             Markdown por encabezados, PDF por páginas
    chunking.py            división dentro de cada sección
    embeddings.py          puerto Embeddings (Protocol) y FakeEmbeddings
    openai_embeddings.py   adaptador de OpenAI, por lotes
    index.py               índice FAISS, manifiesto y búsqueda
    retriever.py           búsqueda más umbral de relevancia
    evaluation.py          puntúa la recuperación e informa cada fallo
    answer_evaluation.py   puntúa la respuesta: dato, cita, rechazo e idioma
  agent/
    prompts.py             prompt del sistema, vallado y lectura de citas
data/manuals/        manuales de ejemplo, ficticios
data/eval/           preguntas con su fuente, su sección y su dato esperados,
                     más los informes de las corridas contra el modelo real
data/index/          índice generado (no se versiona)
tests/
  test_question_set.py   comprueba las preguntas contra los manuales
  network_guard.py       impide cualquier conexión saliente en los tests
```

Los informes de `data/eval/answers-openai-*.json` sí se versionan, aunque sean
archivos generados: costaron dinero y son la evidencia de las cifras de este
README. Los del modelo falso no, porque regenerarlos es gratis.

## Formato de error

Todos los errores comparten la misma forma, venga el fallo de donde venga:

```json
{
  "code": "validation_error",
  "message": "The request payload is invalid.",
  "details": [{ "field": "query.times", "message": "..." }]
}
```

| Situación                       | Estado | `code`               |
| ------------------------------- | ------ | -------------------- |
| Recurso inexistente             | 404    | `not_found`          |
| Petición inválida del dominio   | 400    | `invalid_request`    |
| Payload que no valida           | 422    | `validation_error`   |
| Cuerpo demasiado grande         | 413    | (de Starlette)       |
| El modelo no responde a tiempo   | 504    | `model_timeout`      |
| El modelo falla tras reintentos | 503    | `model_unavailable`  |
| La respuesta se cortó en el tope de salida | 502 | `truncated_answer` |
| Respondió dos veces en otro idioma | 502  | `wrong_language`     |
| El índice no existe             | 503    | `index_not_found`    |
| El índice no es cargable        | 503    | `index_unavailable`  |
| Error no previsto               | 500    | `internal_error`     |

Un error 500 nunca expone el detalle interno: se registra en el log con su
traza completa y al cliente solo le llega un mensaje genérico.

## Configuración

Las variables se documentan en `.env.example`. `.env` está en `.gitignore` y no
se versiona.

| Variable                    | Por defecto                | Para qué sirve                            |
| --------------------------- | -------------------------- | ----------------------------------------- |
| `OPENAI_API_KEY`            | vacío                      | Credencial de OpenAI                      |
| `ENVIRONMENT`               | `local`                    | Entorno declarado en `/health`            |
| `LOG_LEVEL`                 | `INFO`                     | Nivel de logging                          |
| `LLM_TIMEOUT_SECONDS`       | `20.0`                     | Tope por intento de llamada al modelo     |
| `LLM_TOTAL_TIMEOUT_SECONDS` | `45.0`                     | Tope del intercambio completo             |
| `LLM_MAX_ATTEMPTS`          | `3`                        | Intentos totales, incluido el primero     |
| `LLM_RETRY_BACKOFF_SECONDS` | `0.5`                      | Espera base entre reintentos              |
| `LLM_MAX_OUTPUT_TOKENS`     | `600`                      | Tope de lo que puede costar una respuesta |
| `LLM_REASONING_EFFORT`      | vacío                      | `none`…`max`; vacío no envía el campo     |
| `LLM_TEMPERATURE`           | `0.0`                      | Muestreo; vacío no envía el campo         |
| `MAX_REQUEST_BODY_BYTES`    | `65536`                    | Tope del cuerpo de la petición            |
| `MANUALS_DIR`               | `data/manuals`             | De dónde se leen los manuales             |
| `INDEX_DIR`                 | `data/index`               | Raíz del índice; el backend añade su carpeta |
| `CHUNK_SIZE`                | `900`                      | Tamaño de chunk, en caracteres            |
| `CHUNK_OVERLAP`             | `150`                      | Solape entre chunks                       |
| `EMBEDDING_BACKEND`         | `fake`                     | `fake` u `openai`                         |
| `EMBEDDING_DIMENSIONS`      | `256`                      | Largo de cada vector                      |
| `OPENAI_EMBEDDING_MODEL`    | `text-embedding-3-small`   | Modelo de embeddings cuando el backend es `openai` |
| `OPENAI_CHAT_MODEL`         | vacío                      | Modelo de chat; vacío usa el modelo falso |
| `RETRIEVAL_LIMIT`           | `4`                        | Cuántos fragmentos se recuperan (top-k)   |
| `RETRIEVAL_MIN_SCORE`       | según el backend           | Puntuación mínima para considerar un fragmento |

`RETRIEVAL_MIN_SCORE` no tiene un valor fijo: cada backend trae el suyo, medido
(`DEFAULT_MIN_SCORE` en `config.py`), y la variable los sobrescribe a los dos,
que es lo que permite barrer el umbral sin tocar el código.

| Backend | Umbral |
|---|---:|
| `fake` | 0.15 |
| `openai` | 0.36 |

`LLM_MAX_OUTPUT_TOKENS` es el tope de lo que puede costar una respuesta. En un
modelo que razona, ese presupuesto **cubre también los tokens de razonamiento**,
así que un tope puesto para tres frases se puede gastar entero razonando y
devolver nada; eso se reporta como respuesta truncada, no como respuesta mala.

Se llaman `LLM_*` y no `MODEL_*` porque Pydantic reserva el prefijo `model_`
para sus propios atributos.

`EMBEDDING_BACKEND` y `OPENAI_CHAT_MODEL` son los dos interruptores que deciden
si el proceso sale a la red. Con los valores por omisión (`fake` y vacío) no
sale, y por eso la aplicación arranca y responde sin credencial. Cada uno se
puede cambiar por separado: se puede usar embeddings reales con el modelo de
chat falso, que es justo lo que hace la comparación de recuperación.

### Timeout y reintentos

Hay dos límites. Cada intento está acotado por `LLM_TIMEOUT_SECONDS`, y el
intercambio completo (reintentos y esperas incluidos) por
`LLM_TOTAL_TIMEOUT_SECONDS`. El segundo es el que determina cuánto espera un
cliente como máximo: sin él, 3 intentos de 20 s más las esperas podrían pasar
de 60 s.

El presupuesto total se lleva como una fecha límite monótona explícita, no
como un `asyncio.timeout` envolviendo el bucle de reintentos. El motivo: en
timeouts anidados, el interior puede capturar el `CancelledError` que generó
el exterior, y el tope total desaparecería en silencio. Con una fecha límite,
cada espera se recorta a lo que queda.

Se reintenta solo lo que tiene sentido reintentar: un timeout o un error que
el adaptador marque como transitorio (`TransientModelError`). Cualquier otra
excepción se propaga en el primer intento, porque reintentar una petición
malformada o un bug solo gasta tiempo y dinero.

### Límites de tamaño

Son dos, en capas distintas. `MAX_REQUEST_BODY_BYTES` se aplica antes de leer
el cuerpo en memoria y devuelve `413`. `MAX_QUESTION_LENGTH` (2000 caracteres,
en `models.py`) valida el campo ya parseado y devuelve `422`. El primero sin
el segundo deja pasar preguntas absurdamente largas; el segundo sin el primero
obliga a bufferizar el cuerpo entero antes de rechazarlo.

## Costo de usar OpenAI

Los tests y el flujo por omisión no llaman a OpenAI. Cuando se activa, el gasto
es medible de antemano, y lo conté con `tiktoken` sobre el índice y el conjunto
de preguntas reales:

| Operación | Tokens | Modelo |
|---|---:|---|
| Embeber los 17 chunks (una ingesta completa) | 1 855 | `text-embedding-3-small` |
| Embeber las 24 preguntas de evaluación | ~380 | `text-embedding-3-small` |
| Prompt de una pregunta con 4 fragmentos | 402–972 (media 863) | chat |
| Una vuelta completa de los dos conjuntos, 3 veces | 55 278 + 1 458 | chat |

Una reingesta sin cambios cuesta **cero**: el hash SHA-256 del archivo decide, y
si nada cambió no se calcula ningún embedding.

A $0,02 por millón de tokens de entrada, embeber el corpus entero cuesta unos
**$0,00004**. El chat domina el gasto: las seis corridas de evaluación con
`gpt-5.6-luna`, 64 llamadas en total, costaron **$0,0128**. El techo de salida
está limitado por `LLM_MAX_OUTPUT_TOKENS` (600 por respuesta).

Lo que abarata esto es que las respuestas son cortas por instrucción: 23 tokens
de media y 49 el máximo, contra un tope de 600.

`eval-answers` es el único comando que llama a un modelo de chat, y sin `--yes`
no envía nada: imprime cuántas llamadas haría y sale con código 2, para que un
script no confunda una simulación con una corrida hecha.

Los precios por modelo salen de la página oficial de precios de OpenAI; conviene
comprobarlos ahí antes de confiar en una cifra, porque cambian.

## Límites conocidos

- **`temperature=0` no hace determinista a este modelo.** `drill-as-mixer` pasa
  2 de 3 corridas con un prompt idéntico de 673 tokens, verificado por el
  contador de tokens. Tres corridas dicen que una pregunta es inestable, no
  cuánto: con 2 de 3, el intervalo de confianza del 95 % va del 20 % al 96 %.
  Cualquier diferencia de una o dos preguntas entre dos configuraciones de este
  proyecto está dentro del ruido.
- Todas las cifras salen de **24 preguntas y 17 fragmentos**. Es un corpus de
  juguete; sirve para demostrar el método de medición, no para predecir cómo se
  comportaría con mil manuales.
- El umbral de 0.36 se eligió con 10 preguntas y 17 fragmentos. El margen a
  cada lado es de ~0.01, y las dos distribuciones que separa se solapan: es el
  mejor punto disponible, no un umbral robusto. Habría que volver a medirlo
  ahora que el conjunto de ajuste tiene 16 preguntas.
- Rechazar por umbral no puede distinguir una pregunta sobre un tema ausente de
  una sobre un tema presente, si las dos hablan del mismo aparato. Ver
  `unanswerable-warranty`. Lo que sí lo distingue es el centinela `NO_ANSWER`, y
  eso significa que el rechazo correcto depende del modelo: cambiar de modelo
  puede romperlo sin que ninguna cifra de recuperación se mueva.
- **Dos preguntas en español sobre el esmeril fallan siempre**, con los dos
  backends: `grinder-spindle-thread-es` y `grinder-guards-es`. Ninguna llega al
  modelo. La causa está diagnosticada (gravedad temática y dilución dentro del
  fragmento) y los remedios evidentes —fragmentos más chicos o top-k mayor— no
  se aplicaron a propósito: elegirlos mirando estos fallos sería ajustar contra
  el conjunto reservado.
- El comparador de datos es **literal**. Un dato escrito de una forma que el
  archivo de preguntas no anticipó se lee como respuesta mala; por eso se
  guardan las respuestas completas en `.md` y por eso hay que leerlas. En la
  primera tanda, tres «fallos de dato» eran en realidad el mismo fallo de
  idioma.
- Que la respuesta sea correcta lo decide una comparación de texto, no un
  evaluador. No mide si la respuesta está bien redactada, si es completa, ni si
  omite una advertencia de seguridad que el manual sí da.
- `FakeEmbeddings` no entiende el significado de las palabras. Es una bolsa de
  palabras con signo por hashing, así que encuentra coincidencias léxicas pero
  los sinónimos le resultan ajenos, y **no cruza idiomas**: las preguntas en
  español fallan por eso. Sirve para probar el mecanismo sin red, no para medir
  calidad.
- El umbral de relevancia está en 0.15 porque es un valor razonable, no porque
  esté ajustado: con embeddings falsos ningún umbral separa las preguntas sin
  respuesta (ver la tabla del barrido). Habrá que volver a ajustarlo, y medirlo,
  por cada backend.
- `OPENAI_CHAT_MODEL` no tiene valor por omisión a propósito. No quise fijar un
  identificador de modelo que no pudiera verificar; `cli models` lista los que
  la clave alcanza de verdad, y esa lista es la que decide.
- `OPENAI_API_KEY` solo se valida por presencia. Si es inválida, el fallo llega
  en la primera llamada, como un `401` que el adaptador no reintenta.
- `detect_language` distingue dos idiomas contando palabras funcionales. Un
  texto en otro **alfabeto** ya no cuenta como inglés, pero uno en otro idioma
  de alfabeto latino, como el portugués o el italiano, se seguirá clasificando
  como uno de los dos.
- El reintento por idioma es uno solo, y si el modelo responde en el idioma
  correcto pero se niega en el segundo intento, se devuelve esa negativa. Es
  honesto, pero significa que un reintento puede convertir una respuesta en una
  negativa.
- La defensa contra inyección en el texto del manual neutraliza los marcadores
  de la valla, no la prosa. Una instrucción escrita en un manual sigue llegando
  al modelo; lo que la acota es la validación posterior de las citas.
- Que una cita sea válida significa que apunta a un fragmento que se recuperó
  de verdad. **No** significa que el fragmento respalde lo que dice la frase:
  eso no lo comprueba nadie todavía.
- `recall@1` y «pasa» son dos cosas distintas: la segunda acepta el fragmento
  correcto en cualquier posición del top-k. Las dos se informan.
- Los resultados del conjunto reservado se publican una vez. Después, esas
  preguntas pasan al conjunto de ajuste, porque mirarlas ya las gastó. Lo que
  este README llama «reservado» es la tanda de 8 preguntas que todavía no se
  habían visto cuando se midieron.
- El backoff entre reintentos es lineal y sin jitter. Suficiente para un
  reintento acotado; insuficiente si muchos clientes fallan a la vez.
- Si el presupuesto total se agota tras un fallo transitorio, la respuesta es
  `504 model_timeout` y no `503 model_unavailable`: lo que se acabó fue el
  tiempo. Discutible, pero es la causa inmediata.
- `LOG_LEVEL` no se valida: un valor inválido deja arrancar el proceso pero
  hace fallar `create_app()` con un `ValueError` de la stdlib.
- Que las llamadas al modelo no bloqueen el event loop es una garantía de
  diseño (los puertos son asíncronos), no algo que mida un test.
- mypy no avisa si una implementación de un `Protocol` **renombra** el
  parámetro; sí avisa de un tipo o un retorno equivocados, de un parámetro de
  más y de un método ausente. Lo comprobé con casos de prueba. Por eso los
  puertos declaran sus parámetros como posicional-only (`/`).
- El índice se reconstruye entero en memoria al cargarlo y se reescribe entero
  al guardarlo. Con 17 chunks da igual; con cientos de miles no.
- La ingesta no tiene bloqueo de archivos: dos ingestas simultáneas sobre el
  mismo directorio pueden pisarse. La comprobación de consistencia al cargar
  lo detectaría, pero el arreglo sería `--rebuild`, no una fusión.
- Un guardado interrumpido se **detecta**, no se repara: la recuperación es
  `ingest --rebuild`, que vuelve a embeber todo.
- `IndexFlatIP` hace búsqueda exhaustiva. Es exacta, pero el coste crece
  linealmente con el número de chunks.
- La extracción de texto del PDF es la de `pypdf`: con PDFs escaneados o con
  columnas el resultado será pobre. Los PDFs de ejemplo son de texto simple.
- mypy y los tests todavía no corren en CI; eso llega en la etapa 7.
- Probado únicamente en Windows 11 con Python 3.13.5.

## Nota

Este proyecto se desarrolló con asistencia de IA (Claude Code). El diseño, las
decisiones y la revisión son míos.
