# tool-manuals-rag

API de RAG en Python que responde preguntas sobre manuales de herramientas.
Proyecto de portafolio: el objetivo es que cada decisión sea explicable.

Stack: FastAPI, Pydantic, pydantic-settings, FAISS, pypdf,
langchain-text-splitters, OpenAI, pytest y mypy. En la etapa 5 se suma
LangGraph.

## Estado actual

**Etapa 4 de 7: RAG.** Lo que funciona hoy:

- Configuración tipada con `pydantic-settings`, leída de variables de entorno y `.env`.
- `GET /health`, que informa nombre, versión, entorno y el estado del índice.
- `POST /chat`, que recupera fragmentos del índice, responde solo con ellos y
  devuelve las fuentes citadas.
- Si nada de lo recuperado sirve, responde que no tiene la información, en el
  idioma de la pregunta, y **sin llamar al modelo**.
- Validación en código de que cada cita apunta a un fragmento realmente
  recuperado. El modelo no se audita a sí mismo.
- Timeout por intento y timeout total, con reintentos acotados.
- Manejo de errores centralizado: todo fallo devuelve el mismo sobre JSON.
- Ingesta por línea de comandos de manuales Markdown y PDF, con chunks que
  conservan archivo y página o sección, índice FAISS en disco y actualización
  incremental sin duplicar.
- Un conjunto de 16 preguntas con su fuente y sección esperadas, en dos grupos
  (10 de ajuste, 6 reservadas), y un comando que mide la recuperación midiendo
  archivo y sección por separado e **informando cada fallo**, no solo el
  promedio.
- Adaptadores de OpenAI para chat y embeddings, con backends de embeddings
  intercambiables y directorios de índice separados.
- 261 tests y mypy en modo estricto. El conjunto no puede salir a la red: hay
  un guardia de sockets que lo impide y un test que lo comprueba.

Todavía **no** existen: agente con LangGraph, memoria por `thread_id`,
Dockerfile ni CI. Etapas 5 a 7.

**Por defecto nada llama a OpenAI.** Con `EMBEDDING_BACKEND=fake` (el valor
por omisión) y sin `OPENAI_CHAT_MODEL`, la aplicación entera funciona sin
`OPENAI_API_KEY`, y los tests nunca salen a la red.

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

## Responder con fuentes

`POST /chat` recorre siempre el mismo camino:

1. **Limpiar y detectar idioma.** Una pregunta en blanco se rechaza con `400`.
2. **Recuperar.** Se embebe la pregunta y se buscan los `RETRIEVAL_LIMIT`
   fragmentos más cercanos. Se descarta todo lo que quede por debajo de
   `RETRIEVAL_MIN_SCORE`.
3. **Si no queda nada, se responde que no hay información y se termina.**
   No se llama al modelo: no tiene con qué responder, y la llamada cuesta.
4. **Armar el prompt** con los fragmentos numerados y la pregunta al final.
5. **Llamar al modelo**, con timeout por intento y presupuesto total.
6. **Validar la respuesta en código** antes de devolverla.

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

`detect_language` cuenta palabras funcionales (`the`, `how`, `is` frente a
`que`, `cómo`, `cuál`) y decide entre español e inglés; si empatan, inglés.
Palabras técnicas compartidas, como «torque» o «chuck», no inclinan la
balanza. El idioma se usa para dos cosas: elegir el texto de la negativa, que
escribe la aplicación, y pedirle al modelo que responda en ese idioma aunque
el manual esté en inglés.

Es una heurística deliberadamente tonta. Para dos idiomas y preguntas cortas
alcanza; no es un detector de idiomas.

## Medir la recuperación

Responder bien depende de dos cosas distintas: que se recupere el fragmento
correcto, y que el modelo lo use. Se miden por separado, porque se arreglan de
forma distinta. Esta etapa mide solo la recuperación.

```powershell
# El conjunto de ajuste (10 preguntas) es el predeterminado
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

`data/eval/questions.json` trae 16 preguntas en dos grupos:

| Grupo | Preguntas | Para qué |
|---|---:|---|
| `held_out: false` (ajuste) | 10 (4 en español, 2 sin respuesta) | Elegir umbral y parámetros |
| `held_out: true` (reservado) | 6 (3 en español, 1 sin respuesta) | Medir el resultado |

Las reservadas **no se usan para ajustar nada**. Un umbral elegido mirando una
pregunta ya la vio, y el número que esa pregunta reporta después deja de
predecir nada: mide cuán bien se ajustó, no cuán bien funciona. Por eso
`eval-retrieval` corre el conjunto de ajuste por omisión y hay que pedir
`--set held-out` a propósito.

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

Con los dos conjuntos separados, y usando **solo** las 10 de ajuste. El umbral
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

### Los dos fallos que quedan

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
Esa segunda línea no está medida, porque mediría el modelo de chat y todavía no
se eligió ninguno.

**`grinder-spindle-thread-es`** — «¿Qué tipo de rosca tiene la tuerca del
husillo derecho del esmeril?». Falla con los dos backends. Con embeddings reales
y **sin ningún umbral**, los cuatro más cercanos son:

```
1. 0.4299  impact-wrench-iw450.pdf (page 1)
2. 0.3686  impact-wrench-iw450.pdf (page 2)
3. 0.3583  impact-wrench-iw450.pdf (page 3)
4. 0.3572  cordless-drill-vx200.md (... > Operation)
```

El manual del esmeril no aparece. No es el umbral: la sección correcta está por
debajo de al menos cuatro fragmentos de otros manuales. Dos causas se suman:

1. **Gravedad temática.** «rosca», «tuerca», «husillo» son vocabulario de
   fijaciones, y el manual de la llave de impacto trata de eso de principio a
   fin: par, vaso, yunque, anillo de fricción. La pregunta apunta al esmeril por
   una sola palabra («esmeril») contra tres de fijaciones.
2. **Dilución dentro del fragmento.** La respuesta es una sola frase («The right
   spindle nut has a left-hand thread») dentro de un fragmento de ~900
   caracteres que habla sobre todo de rectificar y cambiar muelas, blotters y
   bridas. El vector del fragmento es un promedio de todo eso, y la señal de esa
   frase queda diluida.

Los remedios evidentes serían fragmentos más pequeños o un top-k mayor. **No los
apliqué**: elegirlos mirando este fallo sería ajustar contra el conjunto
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

## Tests y tipos

```powershell
uv run pytest -v
uv run mypy
```

`mypy` corre en modo `strict` sobre `src/` y `tests/`. Es lo que hace que los
`Protocol` valgan algo: sin un comprobador estático, una implementación con la
firma equivocada solo falla en tiempo de ejecución.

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
  cli.py             ingest, inspect, search, ask, eval-retrieval, models
  config.py          Settings con pydantic-settings
  composition.py     construye servicios; elige falso o real. Sin FastAPI
  dependencies.py    puntos de inyección con Depends
  models.py          esquemas de entrada y salida de la API
  language.py        detección de idioma de la pregunta
  errors.py          excepciones de dominio (sin dependencias de FastAPI)
  error_handlers.py  traducción de esas excepciones a respuestas HTTP
  controllers/       capa HTTP
    system_controller.py   GET /health
    chat_controller.py     POST /chat
  services/          lógica de negocio; ningún módulo importa FastAPI
    chat_model.py          puerto ChatModel (Protocol) y Message
    fake_chat_model.py     modelo falso: extrae y cita el primer fragmento
    openai_chat_model.py   adaptador de OpenAI; no reintenta (lo hace el servicio)
    chat_service.py        recupera, pregunta, valida las citas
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
  agent/
    prompts.py             prompt del sistema, vallado y lectura de citas
data/manuals/        manuales de ejemplo, ficticios
data/eval/           conjunto de preguntas con su fuente esperada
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

| Variable                    | Por defecto                | Para qué sirve                            |
| --------------------------- | -------------------------- | ----------------------------------------- |
| `OPENAI_API_KEY`            | vacío                      | Credencial de OpenAI                      |
| `ENVIRONMENT`               | `local`                    | Entorno declarado en `/health`            |
| `LOG_LEVEL`                 | `INFO`                     | Nivel de logging                          |
| `LLM_TIMEOUT_SECONDS`       | `20.0`                     | Tope por intento de llamada al modelo     |
| `LLM_TOTAL_TIMEOUT_SECONDS` | `45.0`                     | Tope del intercambio completo             |
| `LLM_MAX_ATTEMPTS`          | `3`                        | Intentos totales, incluido el primero     |
| `LLM_RETRY_BACKOFF_SECONDS` | `0.5`                      | Espera base entre reintentos              |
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
| `RETRIEVAL_MIN_SCORE`       | `0.15`                     | Puntuación mínima para considerar un fragmento |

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
| Embeber las 10 preguntas de evaluación | 156 | `text-embedding-3-small` |
| Prompt de una pregunta con 4 fragmentos | 770–968 (media 886) | chat |
| Prompt de las 10 preguntas | 8 863 | chat |

Una reingesta sin cambios cuesta **cero**: el hash SHA-256 del archivo decide, y
si nada cambió no se calcula ningún embedding.

A $0,02 por millón de tokens de entrada, embeber el corpus entero cuesta unos
**$0,00004**. El chat domina el gasto, y aun así una vuelta completa de las 10
preguntas con respuesta queda holgadamente **por debajo de un centavo de dólar**.
El techo de salida está limitado por `max_completion_tokens` (600 por respuesta).

Los precios por modelo salen de la página oficial de precios de OpenAI; conviene
comprobarlos ahí antes de confiar en una cifra, porque cambian.

## Límites conocidos

- **El adaptador de chat de OpenAI nunca se ha ejecutado.** Sus tests cubren el
  mapeo de errores con excepciones inyectadas, no una respuesta real. Ninguna
  cifra de este README mide un modelo de chat.
- El umbral de 0.36 se eligió con 10 preguntas y 17 fragmentos. El margen a
  cada lado es de ~0.01, y las dos distribuciones que separa se solapan: es el
  mejor punto disponible, no un umbral robusto.
- Rechazar por umbral no puede distinguir una pregunta sobre un tema ausente de
  una sobre un tema presente, si las dos hablan del mismo aparato. Ver
  `unanswerable-warranty`.
- La evaluación mide la recuperación, no la respuesta. Que el modelo use bien
  el fragmento correcto, y que diga `NO_ANSWER` cuando ninguno sirve, no está
  medido: eso es la etapa 6.
- `FakeEmbeddings` no entiende el significado de las palabras. Es una bolsa de
  palabras con signo por hashing, así que encuentra coincidencias léxicas pero
  los sinónimos le resultan ajenos, y **no cruza idiomas**: las 3 preguntas en
  español del conjunto de evaluación fallan por eso. Sirve para probar el
  mecanismo sin red, no para medir calidad.
- El umbral de relevancia está en 0.15 porque es un valor razonable, no porque
  esté ajustado: con embeddings falsos ningún umbral separa las preguntas sin
  respuesta (ver la tabla del barrido). Habrá que volver a ajustarlo, y medirlo,
  por cada backend.
- `OPENAI_CHAT_MODEL` no tiene valor por omisión a propósito. No quise fijar un
  identificador de modelo que no pudiera verificar; `cli models` lista los que
  la clave alcanza de verdad, y esa lista es la que decide.
- `OPENAI_API_KEY` solo se valida por presencia. Si es inválida, el fallo llega
  en la primera llamada, como un `401` que el adaptador no reintenta.
- `detect_language` distingue dos idiomas contando palabras funcionales. Una
  pregunta en portugués o en italiano se clasificará como una de las dos.
- La defensa contra inyección en el texto del manual neutraliza los marcadores
  de la valla, no la prosa. Una instrucción escrita en un manual sigue llegando
  al modelo; lo que la acota es la validación posterior de las citas.
- Que una cita sea válida significa que apunta a un fragmento que se recuperó
  de verdad. **No** significa que el fragmento respalde lo que dice la frase:
  eso no lo comprueba nadie todavía.
- `recall@1` es del 38 % con embeddings falsos, pero la métrica de «pasa» es
  6/10 porque acepta el fragmento correcto en cualquier posición del top-k. Son
  dos cosas distintas y las dos se informan.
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
