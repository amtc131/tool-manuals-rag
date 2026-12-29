# tool-manuals-rag

API de RAG en Python que responde preguntas sobre manuales de herramientas.
Proyecto de portafolio: el objetivo es que cada decisión sea explicable.

Stack: FastAPI, Pydantic, pydantic-settings, pytest. En etapas posteriores se
sumarán LangChain, LangGraph, FAISS y OpenAI.

## Estado actual

**Etapa 1 de 7: base.** Lo que funciona hoy:

- Configuración tipada con `pydantic-settings`, leída de variables de entorno y `.env`.
- `GET /health`, que informa nombre, versión y entorno.
- Manejo de errores centralizado: todo fallo devuelve el mismo sobre JSON.
- 18 tests, ninguno hace red ni llama a OpenAI.

Todavía **no** existen: `/chat`, ingesta de manuales, índice vectorial, agente,
Dockerfile ni CI. Están planificados en las etapas 2 a 7.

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
# Probar el endpoint
Invoke-RestMethod http://127.0.0.1:8000/health
```

Respuesta:

```json
{
  "status": "ok",
  "app_name": "tool-manuals-rag",
  "version": "0.1.0",
  "environment": "local"
}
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

| Situación                     | Estado | `code`             |
| ----------------------------- | ------ | ------------------ |
| Recurso inexistente           | 404    | `not_found`        |
| Petición inválida del dominio | 400    | `invalid_request`  |
| Payload que no valida         | 422    | `validation_error` |
| Error no previsto             | 500    | `internal_error`   |

Un error 500 nunca expone el detalle interno: se registra en el log con su
traza completa y al cliente solo le llega un mensaje genérico.

## Configuración

Las variables se documentan en `.env.example`. `.env` está en `.gitignore` y no
se versiona.

| Variable         | Por defecto       | Para qué sirve                      |
| ---------------- | ----------------- | ----------------------------------- |
| `OPENAI_API_KEY` | vacío             | Credencial de OpenAI (sin uso aún)  |
| `ENVIRONMENT`    | `local`           | Entorno declarado en `/health`      |
| `LOG_LEVEL`      | `INFO`            | Nivel de logging                    |

## Límites conocidos

- `OPENAI_API_KEY` se declara pero todavía no se usa; no hay validación de que
  sea una clave válida.
- `/health` solo confirma que el proceso responde. No comprueba dependencias
  externas, porque aún no hay ninguna.
- El logging se configura con `logging.basicConfig`, en texto plano. Suficiente
  para desarrollo local, no para producción.
- No hay autenticación, CORS ni límite de peticiones.
- Probado únicamente en Windows 11 con Python 3.13.5.

## Nota

Este proyecto se desarrolló con asistencia de IA (Claude Code). El diseño, las
decisiones y la revisión son míos.
