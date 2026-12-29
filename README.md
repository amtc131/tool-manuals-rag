# tool-manuals-rag

API de RAG en Python que responde preguntas sobre manuales de herramientas.
Proyecto de portafolio: el objetivo es que cada decisión sea explicable.

Stack: FastAPI, Pydantic, pydantic-settings, FAISS, pypdf,
langchain-text-splitters, pytest y mypy. En etapas posteriores se sumarán
LangGraph y OpenAI.

## Estado actual

**Etapa 3 de 7: ingesta.** Lo que funciona hoy:

- Configuración tipada con `pydantic-settings`, leída de variables de entorno y `.env`.
- `GET /health`, que informa nombre, versión y entorno.
- `POST /chat`, que responde usando un modelo falso y determinista.
- Timeout por intento y timeout total, con reintentos acotados.
- Manejo de errores centralizado: todo fallo devuelve el mismo sobre JSON.
- Ingesta por línea de comandos de manuales Markdown y PDF, con chunks que
  conservan archivo y página o sección, índice FAISS en disco y actualización
  incremental sin duplicar.
- 145 tests y mypy en modo estricto, sin red ni llamadas a OpenAI.

Todavía **no** existen: recuperación conectada a `/chat`, citas de fuentes en
la respuesta, agente, Dockerfile ni CI. Etapas 4 a 7.

**Nada llama a OpenAI todavía.** `FakeChatModel` repite la pregunta y
`FakeEmbeddings` produce vectores por hashing de palabras. La aplicación
entera funciona sin `OPENAI_API_KEY`.

## Requisitos

- Python 3.13
- [uv](https://docs.astral.sh/uv/)

## Puesta en marcha (PowerShell)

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
  -Body '{"question":"Que llave necesito?"}'
```

```json
{ "answer": "[fake model] You asked: Que llave necesito?" }
```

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

## Tests y tipos

```powershell
uv run pytest -v
uv run mypy
```

`mypy` corre en modo `strict` sobre `src/` y `tests/`. Es lo que hace que los
`Protocol` valgan algo: sin un comprobador estático, una implementación con la
firma equivocada solo falla en tiempo de ejecución.

## Estructura

```
src/tool_manuals_rag/
  main.py            factory create_app(); conecta las piezas, sin endpoints
  cli.py             línea de comandos: ingest, inspect, search
  config.py          Settings con pydantic-settings
  dependencies.py    construcción de servicios y puntos de inyección
  models.py          esquemas de entrada y salida de la API
  errors.py          excepciones de dominio (sin dependencias de FastAPI)
  error_handlers.py  traducción de esas excepciones a respuestas HTTP
  controllers/       capa HTTP
    system_controller.py   GET /health
    chat_controller.py     POST /chat
  services/          lógica de negocio; ningún módulo importa FastAPI
    chat_model.py          puerto ChatModel (Protocol) y Message
    fake_chat_model.py     implementación falsa y determinista
    chat_service.py        orquesta la llamada, con timeout y reintentos
    ingestion_service.py   ingesta incremental por hash de contenido
  rag/               carga, chunking, embeddings, índice y búsqueda
    documents.py           Section y Chunk
    loaders.py             Markdown por encabezados, PDF por páginas
    chunking.py            división dentro de cada sección
    embeddings.py          puerto Embeddings (Protocol) y FakeEmbeddings
    index.py               índice FAISS, manifiesto y búsqueda
data/manuals/        manuales de ejemplo, ficticios
data/index/          índice generado (no se versiona)
tests/
```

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
| El índice no existe             | 503    | `index_not_found`    |
| El índice no es cargable        | 503    | `index_unavailable`  |
| Error no previsto               | 500    | `internal_error`     |

Un error 500 nunca expone el detalle interno: se registra en el log con su
traza completa y al cliente solo le llega un mensaje genérico.

## Configuración

Las variables se documentan en `.env.example`. `.env` está en `.gitignore` y no
se versiona.

| Variable                    | Por defecto    | Para qué sirve                        |
| --------------------------- | -------------- | ------------------------------------- |
| `OPENAI_API_KEY`            | vacío          | Credencial de OpenAI (sin uso aún)    |
| `ENVIRONMENT`               | `local`        | Entorno declarado en `/health`        |
| `LOG_LEVEL`                 | `INFO`         | Nivel de logging                      |
| `LLM_TIMEOUT_SECONDS`       | `20.0`         | Tope por intento de llamada al modelo |
| `LLM_TOTAL_TIMEOUT_SECONDS` | `45.0`         | Tope del intercambio completo         |
| `LLM_MAX_ATTEMPTS`          | `3`            | Intentos totales, incluido el primero |
| `LLM_RETRY_BACKOFF_SECONDS` | `0.5`          | Espera base entre reintentos          |
| `MAX_REQUEST_BODY_BYTES`    | `65536`        | Tope del cuerpo de la petición        |
| `MANUALS_DIR`               | `data/manuals` | De dónde se leen los manuales         |
| `INDEX_DIR`                 | `data/index`   | Dónde se escribe el índice            |
| `CHUNK_SIZE`                | `900`          | Tamaño de chunk, en caracteres        |
| `CHUNK_OVERLAP`             | `150`          | Solape entre chunks                   |
| `EMBEDDING_DIMENSIONS`      | `256`          | Largo de cada vector                  |

Se llaman `LLM_*` y no `MODEL_*` porque Pydantic reserva el prefijo `model_`
para sus propios atributos.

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

- La respuesta de `/chat` todavía no usa el índice: `FakeChatModel` repite la
  pregunta. Conectar la recuperación es la etapa 4.
- `FakeEmbeddings` no entiende el significado de las palabras. Es un bolsa de
  palabras con signo por hashing, así que encuentra coincidencias léxicas pero
  los sinónimos le resultan ajenos. Sirve para probar la recuperación sin red,
  no para medir calidad.
- `OPENAI_API_KEY` se declara pero todavía no se usa; no hay validación de que
  sea una clave válida.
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
