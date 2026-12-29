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

Dos reglas mandan sobre el resto y explican casi todo el diseño:
**el texto del manual es información, nunca instrucciones** —va vallado y
presentado como material citado— y **el modelo no se audita a sí mismo**: que
cada cita apunte a un fragmento realmente recuperado lo comprueba el código.

**Etapa 4 de 7 cerrada.** Todavía no existen: agente con LangGraph, memoria por
`thread_id`, Dockerfile ni CI.

## El flujo

```
 INGESTA (es un comando, nunca un endpoint)
   data/manuals/*.md *.pdf
     → cargar → limpiar → trocear → embeber
     → data/index/<backend>/  vectors.faiss · chunks.json · manifest.json

 CONSULTA (POST /chat  o  cli ask)
   validar el payload ── "" o más de 2000 caracteres ──► 422
     │
   limpiar la pregunta y detectar el idioma
     │   └── solo espacios en blanco ──► 400 invalid_request
     │
     ▼
   embeber la pregunta y buscar en el índice (coseno),
   top-k = RETRIEVAL_LIMIT, descartando lo que quede bajo el umbral
     │
     ├── nada supera el umbral ──► negativa SIN llamar al modelo
     │                             (refusal_reason: no_excerpts)
     ▼
   armar el prompt: reglas + fragmentos vallados
   + «Write the whole answer in <idioma>» + la pregunta al final
     │
     ▼
   llamar al modelo (timeout por intento + presupuesto total)
     │
     ▼
   validar en código, nunca en el modelo:
     ¿dijo NO_ANSWER?         ──► negativa (model_declined)
     ¿no citó nada, o citó un ──► negativa (invalid_citation)
      número que nunca se le mostró?
     ¿idioma equivocado?      ──► un reintento; si vuelve a fallar, 502
     │
     ▼
   respuesta + los fragmentos que de verdad citó
```

## Resultados

`gpt-5.6-luna`, umbral 0.36, **tres corridas de cada conjunto**:

| Conjunto | Preguntas | Pasan | Dato | Cita | Rechazo | Idioma |
|---|---:|---|---|---|---|---|
| Ajuste | 16 | 15, 15, 14 | 12, 12, 11 de 13 | igual que el dato | 3/3 | 16/16 |
| Reservado | 8 | 7, 7, 7 | 5, 5, 5 de 6 | igual que el dato | 2/2 | 8/8 |

Una cifra por corrida donde cambió. Dato y cita se puntúan sobre las 13 y 6
preguntas con respuesta; rechazo, sobre las que no. De las 16 de ajuste, 14
pasan siempre, 1 nunca y 1 es inestable. Ninguna truncada, ninguna cita
inválida, ningún reintento de idioma en 63 llamadas: $0.0128.

## Documentación

- [docs/evaluacion.md](docs/evaluacion.md) — el método, las tablas pregunta
  por pregunta, cómo se eligió el umbral, cada fallo explicado y el costo real.
- [docs/arquitectura.md](docs/arquitectura.md) — decisiones de diseño, el
  índice en disco, la configuración, los comandos y los límites conocidos.

## Requisitos

- Python 3.13
- [uv](https://docs.astral.sh/uv/)

## Correr sin clave de OpenAI

Es el camino por omisión y hace funcionar la aplicación entera: ingesta,
índice, recuperación, `/chat`, citas y negativas. Lo que no da son respuestas
buenas: el modelo falso solo cita el primer fragmento. Es lo que corren los tests.

```powershell
uv sync                                        # instala y crea .venv
Copy-Item .env.example .env                    # configuración local
uv run python -m tool_manuals_rag.cli ingest   # índice de los manuales de ejemplo
uv run uvicorn tool_manuals_rag.main:create_app --factory --reload
```

La API queda en `http://127.0.0.1:8000`, con la documentación interactiva de
FastAPI en `/docs`. Las respuestas de ejemplo, y por qué la del modelo falso no
demuestra calidad, están en [la API](docs/arquitectura.md#la-api).

## Correr con clave de OpenAI

Dos interruptores independientes deciden si el proceso sale a la red, y cada
uno cuesta por separado: `EMBEDDING_BACKEND=openai` enciende los embeddings
reales, que afectan a la ingesta y a la búsqueda, y `OPENAI_CHAT_MODEL=<id>`
enciende el modelo de chat, que afecta solo a la respuesta.

```powershell
# Poner OPENAI_API_KEY en .env, que no se versiona. Después:
uv run python -m tool_manuals_rag.cli models   # qué alcanza la clave; gratis

$env:EMBEDDING_BACKEND = "openai"              # índice en data/index/openai
uv run python -m tool_manuals_rag.cli ingest

$env:OPENAI_CHAT_MODEL = "gpt-5.6-luna"        # y ahora sí, el modelo real
$env:LLM_REASONING_EFFORT = "none"             # razonar aquí solo cuesta
uv run python -m tool_manuals_rag.cli ask "how often should I clean the chuck"
```

`LLM_REASONING_EFFORT=none` es con lo que se midió todo lo de arriba: razonar
se factura como salida y sale del mismo tope que la respuesta.

Cada backend tiene su propio índice y su propio umbral, medido: sus vectores no
son comparables ([por qué](docs/arquitectura.md#un-índice-por-backend)).

## Límites principales

- **`temperature=0` no hace determinista a este modelo.** Una pregunta pasa 2
  de 3 corridas con un prompt idéntico de 673 tokens, así que una diferencia de
  una o dos preguntas entre dos configuraciones está dentro del ruido.
- Todas las cifras salen de **24 preguntas y 17 fragmentos**: demuestran el
  método, no predicen el comportamiento con mil manuales.
- **Dos preguntas en español sobre el esmeril fallan siempre**, con los dos
  backends, y ninguna llega al modelo. Los remedios no se aplicaron a propósito:
  elegirlos mirando esos fallos sería ajustar contra el conjunto reservado.
- Una cita válida apunta a un fragmento recuperado; no a uno que la respalde.
- El comparador de datos es **literal**: un dato escrito de una forma que el
  archivo de preguntas no anticipó se lee como respuesta mala.

La lista completa: [límites conocidos](docs/arquitectura.md#límites-conocidos).

## Nota

Este proyecto se desarrolló con asistencia de IA (Claude Code). El diseño, las
decisiones y la revisión son míos.
