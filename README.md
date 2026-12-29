# tool-manuals-rag

API de RAG en Python que responde preguntas sobre manuales de herramientas.
Proyecto de portafolio: el objetivo es que cada decisión sea explicable.

Stack: FastAPI, Pydantic, pydantic-settings, pytest. En etapas posteriores se
sumarán LangChain, LangGraph, FAISS y OpenAI.

## Estado actual

**Etapa 2 de 7: chat con modelo falso.** Lo que funciona hoy:

- Configuración tipada con `pydantic-settings`, leída de variables de entorno y `.env`.
- `GET /health`, que informa nombre, versión y entorno.
- `POST /chat`, que responde usando un modelo falso y determinista.
- Timeout y reintentos acotados en las llamadas al modelo.
- Manejo de errores centralizado: todo fallo devuelve el mismo sobre JSON.
- 39 tests, ninguno hace red ni llama a OpenAI.

Todavía **no** existen: ingesta de manuales, índice vectorial, recuperación,
citas de fuentes, agente, Dockerfile ni CI. Etapas 3 a 7.

**El modelo es falso.** `FakeChatModel` devuelve `[fake model] You asked: ...`.
No hay ninguna llamada a OpenAI en el código todavía, y la API funciona sin
`OPENAI_API_KEY`.

## Requisitos

- Python 3.13
- [uv](https://docs.astral.sh/uv/)

## Puesta en marcha (PowerShell)

```powershell
# 1. Instalar dependencias (crea .venv automáticamente)
uv sync

# 2. Crear el archivo de configuración local
Copy-Item .env.example .env

# 3. Levantar la API en modo desarrollo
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

## Tests

```powershell
uv run pytest -v
```

## Estructura

```
src/tool_manuals_rag/
  main.py            factory create_app(); conecta las piezas, sin endpoints
  config.py          Settings con pydantic-settings
  dependencies.py    puntos de inyección para Depends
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
| El modelo no responde a tiempo  | 504    | `model_timeout`      |
| El modelo falla tras reintentos | 503    | `model_unavailable`  |
| Error no previsto               | 500    | `internal_error`     |

Un error 500 nunca expone el detalle interno: se registra en el log con su
traza completa y al cliente solo le llega un mensaje genérico.

## Configuración

Las variables se documentan en `.env.example`. `.env` está en `.gitignore` y no
se versiona.

| Variable                    | Por defecto | Para qué sirve                        |
| --------------------------- | ----------- | ------------------------------------- |
| `OPENAI_API_KEY`            | vacío       | Credencial de OpenAI (sin uso aún)    |
| `ENVIRONMENT`               | `local`     | Entorno declarado en `/health`        |
| `LOG_LEVEL`                 | `INFO`      | Nivel de logging                      |
| `LLM_TIMEOUT_SECONDS`       | `20.0`      | Tope por intento de llamada al modelo |
| `LLM_MAX_ATTEMPTS`          | `3`         | Intentos totales, incluido el primero |
| `LLM_RETRY_BACKOFF_SECONDS` | `0.5`       | Espera base entre reintentos          |

Se llaman `LLM_*` y no `MODEL_*` porque Pydantic reserva el prefijo `model_`
para sus propios atributos.

### Timeout y reintentos

Cada intento de llamada al modelo está acotado por `LLM_TIMEOUT_SECONDS`. Se
reintenta solo lo que tiene sentido reintentar: un timeout o un error que el
adaptador marque como transitorio (`TransientModelError`). Cualquier otra
excepción se propaga en el primer intento, porque reintentar una petición
malformada o un bug solo gasta tiempo y dinero.

## Límites conocidos

- La respuesta no viene de un modelo real ni de ningún manual: `FakeChatModel`
  repite la pregunta. La recuperación llega en las etapas 3 y 4.
- `OPENAI_API_KEY` se declara pero todavía no se usa; no hay validación de que
  sea una clave válida.
- El backoff entre reintentos es lineal y sin jitter. Suficiente para un
  reintento acotado; insuficiente si muchos clientes fallan a la vez.
- `LOG_LEVEL` no se valida: un valor inválido deja arrancar el proceso pero
  hace fallar `create_app()` con un `ValueError` de la stdlib.
- Que las llamadas al modelo no bloqueen el event loop es una garantía de
  diseño (el puerto `ChatModel` es asíncrono), no algo que mida un test.
- El `Protocol` `ChatModel` solo lo verifica un comprobador de tipos estático,
  y el proyecto todavía no ejecuta ninguno. Hoy, una implementación con la
  firma equivocada falla en tiempo de ejecución, no antes. Pendiente para la
  etapa 7 (mypy en CI).
- `/health` solo confirma que el proceso responde. No comprueba dependencias
  externas, porque aún no hay ninguna.
- El logging se configura con `logging.basicConfig`, en texto plano. Suficiente
  para desarrollo local, no para producción.
- No hay autenticación, CORS ni límite de peticiones.
- Probado únicamente en Windows 11 con Python 3.13.5.

## Nota

Este proyecto se desarrolló con asistencia de IA (Claude Code). El diseño, las
decisiones y la revisión son míos.
