# Arquitectura

Cómo está construido, por qué, y cómo se opera. Los resultados de las
mediciones están en [evaluación](evaluacion.md).

- [Volver al README](../README.md)
- [Método de evaluación, tablas completas y costo](evaluacion.md)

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

## La API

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

## Un índice por backend

Dos interruptores independientes deciden si el proceso sale a la red, y cada
uno cuesta por separado:

| Variable | Qué enciende |
|---|---|
| `EMBEDDING_BACKEND=openai` | Embeddings reales. Afecta a la ingesta y a la búsqueda. |
| `OPENAI_CHAT_MODEL=<id>` | Modelo de chat real. Afecta solo a la respuesta. |

Son independientes a propósito: embeddings reales con el modelo de chat falso
es exactamente lo que necesita la comparación de recuperación, y sería un error
que uno implicara el otro.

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

1. **Limpiar y detectar idioma.** Dos rechazos distintos, y conviene no
   confundirlos: una pregunta vacía o de más de 2000 caracteres no llega
   hasta aquí, la rechaza pydantic con `422 validation_error`; una que solo
   trae espacios sí pasa `min_length=1` y la rechaza el servicio con
   `400 invalid_request`.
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

Son tres funciones, y la diferencia entre ellas importa. Empezaron siendo una,
y ahí estaban los dos errores que se describen más abajo.

- `detect_language` responde «¿en qué idioma hay que contestar?» y **cae a
  inglés** cuando no puede decidir. Se usa sobre la pregunta, que siempre hay
  que contestar en algo.
- `written_in` responde «¿en qué está escrito esto?» con **tres** respuestas
  posibles, y no da lo mismo confundir dos de ellas: uno de los dos idiomas,
  `"other"` para un alfabeto que no cubre, y `None` cuando no hay nada que
  contar.
- `is_wrong_language` responde «¿está esto claramente en otro idioma?». Es la
  que deciden el reintento y el error, y la que usa también la evaluación: si
  el medidor y la aplicación leyeran la respuesta con reglas distintas, el
  informe contaría como fallo del modelo lo que es un fallo del medidor.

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

El segundo error era el contrario, y tardó más en verse: **no saber tampoco era
inglés**. Mientras un empate —incluido el caso de no tener ninguna palabra
funcional— se leía como inglés, estas tres respuestas a preguntas en español

```
10 horas. [1]        Rosca izquierda. [1]        450 Nm [1]
```

se leían como inglés, se reintentaban y, si el modelo repetía lo mismo, se
devolvían como `502 wrong_language`. Las tres son correctas: el dato de estos
manuales es un número y una unidad, y una respuesta que es solo el dato no
tiene palabras funcionales en ningún idioma. Hoy eso es `None`, y sobre `None`
no se hace nada: no hay evidencia que contradecir, y actuar cuesta una llamada
y puede convertir una respuesta buena en un error. Otro alfabeto sí es
evidencia, y se sigue rechazando.

El idioma se usa para tres cosas:

1. Elegir el texto de la negativa, que la escribe la aplicación.
2. **Ordenárselo al modelo de forma explícita**: el prompt no dice «responde en
   el idioma de la pregunta», dice `Write the whole answer in Spanish`. La
   aplicación ya detectó el idioma; pedirle al modelo que lo deduzca es darle
   una oportunidad más de equivocarse.
3. Comprobar la respuesta al volver. Solo si hay **evidencia clara** de otro
   idioma se reintenta **una vez**,
   mostrándole al modelo lo que contestó y qué estaba mal: un reintento idéntico
   no sirve de nada con `temperature=0`. Si vuelve a fallar, `502
   wrong_language`. Ni devolver la respuesta, que el lector podría no saber
   leer, ni devolver una negativa, que afirmaría en falso que los manuales no
   cubren la pregunta.

Con la instrucción explícita, en 63 llamadas medidas **no hizo falta ni un solo
reintento**: 16/16 y 8/8 en idioma, en las seis corridas.

Sigue siendo una heurística deliberadamente tonta, y su límite está escrito en
los límites conocidos: un idioma de alfabeto latino, como el francés o el
italiano, se seguiría clasificando como uno de los dos. Por eso el idioma de
una pregunta del conjunto de evaluación no es texto libre sino uno de los dos
valores que la aplicación sabe contestar, validado al cargar el archivo: un
tercer idioma ahí no se podría satisfacer, y cada respuesta a esa pregunta se
contaría como idioma equivocado, que parece un fallo del modelo.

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

1. **`no_network`** hace que cualquier intento de salir a la red lance
   `NetworkCallInTests`. Cubre la conexión (`connect`, `connect_ex`) y también
   la **resolución de nombres** (`getaddrinfo` y el antiguo `gethostbyname`);
   solo deja pasar loopback. La resolución va primero, así que sin ella la
   suite dependía de la máquina: sin DNS fallaba con `socket.gaierror` en vez
   del error de la guarda, y con DNS mandaba una consulta de verdad a un
   servidor de nombres antes de que nada la parara. Comprobado corriendo la
   suite entera con el resolutor del sistema fallando: 391 tests pasan.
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
archivos generados: costaron dinero y son la evidencia de las cifras que
publica la [evaluación](evaluacion.md). Los del modelo falso no, porque regenerarlos es gratis.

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
| `LLM_REASONING_EFFORT`      | vacío (`none` en .env.example) | `none`…`max`; vacío no envía el campo |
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
que es lo que permite barrer el umbral sin tocar el código. Por eso en
`.env.example` va **comentada**: escrita ahí, cambiar a `EMBEDDING_BACKEND=openai`
dejaría en pie el umbral del backend falso, y la diferencia no se anuncia —
la recuperación simplemente devuelve fragmentos que debía haber descartado.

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
  la documentación llama «reservado» es la tanda de 8 preguntas que todavía no
  se habían visto cuando se midieron.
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
