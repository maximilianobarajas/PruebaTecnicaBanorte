# PT BanFinal - GenAI Transaction Processor

Backend para estandarizacion de transacciones bancarias y analisis conversacional via LLM.

## Arquitectura

Hexagonal (Puertos y Adaptadores):

```
src/
  domain/          # Entidades, errores, puertos (interfaces abstractas)
  application/     # Casos de uso: StandardizeBatch, AssessQuality, ConversationalAgent, SessionManager
  infrastructure/  # Adaptadores: OpenAI, Redis, CSV, Pandas, FastAPI, CLI
```

## Requisitos

- Python 3.11+
- Redis (local o Docker)
- API Key de OpenAI

## Instalacion

```bash
pip install -e .
```

O con pip directo:

```bash
pip install openai fastapi uvicorn redis pandas pydantic pydantic-settings typer python-dotenv tenacity structlog httpx python-multipart
```

## Configuracion

```bash
cp .env.example .env
# Editar .env con tu OPENAI_API_KEY
```

Variables de entorno:

| Variable | Default | Descripcion |
|---|---|---|
| `OPENAI_API_KEY` | requerido | API key de OpenAI |
| `OPENAI_STANDARDIZATION_MODEL` | `gpt-4o-mini` | Modelo para estandarizacion |
| `OPENAI_CONVERSATION_MODEL` | `gpt-4o` | Modelo para chat |
| `REDIS_URL` | `redis://localhost:6379/0` | URL de Redis |
| `DATASET_INPUT_PATH` | `Dataset_GenAI_reto1.csv` | CSV de entrada |
| `DATASET_OUTPUT_PATH` | `standardized_output.csv` | CSV de salida |
| `BATCH_SIZE` | `10` | Tamano de lote para llamadas LLM |
| `BATCH_CONCURRENCY` | `5` | Concurrencia maxima de llamadas |

## Redis

```bash
docker run -d -p 6379:6379 redis:7-alpine
```

## Uso - API REST

```bash
uvicorn src.infrastructure.api.main:app --host 0.0.0.0 --port 8000 --reload
```

Documentacion interactiva: http://localhost:8000/docs

### Endpoints

#### Health check
```
GET /health
```

#### Estandarizacion
```
POST /api/v1/standardize
{
  "input_path": "Dataset_GenAI_reto1.csv",
  "output_path": "standardized_output.csv",
  "batch_size": 10,
  "concurrency": 5
}
```

#### Calidad
```
POST /api/v1/standardize/quality
{
  "output_path": "standardized_output.csv",
  "sample_size": 30
}
```

#### Chat conversacional
```
POST /api/v1/chat
{
  "message": "Cuanto se gasto por categoria?",
  "session_id": null
}
```

Respuesta incluye `session_id` para continuar la conversacion, `queries_executed` con las herramientas y parametros usados, y `is_out_of_scope` cuando la pregunta no puede responderse con el dataset.

#### Eliminar sesion
```
DELETE /api/v1/chat/{session_id}
```

#### Recargar dataset
```
POST /api/v1/chat/reload-dataset
{"path": "standardized_output.csv"}
```

## Uso - CLI

```bash
# Estandarizar
python -m src.infrastructure.cli.main standardize

# Evaluar calidad
python -m src.infrastructure.cli.main quality --sample-size 50

# Chat interactivo
python -m src.infrastructure.cli.main chat

# Continuar sesion existente
python -m src.infrastructure.cli.main chat --session-id <uuid>
```

## Flujo recomendado

1. Configurar `.env`
2. Levantar Redis
3. `POST /api/v1/standardize` (primera vez tarda ~5-10 min para 310 registros; llamadas posteriores usan cache)
4. `POST /api/v1/standardize/quality` para validar calidad
5. `POST /api/v1/chat` para analisis conversacional

## Decisiones tecnicas

**SDK nativo OpenAI vs LangChain**: se usa el SDK nativo para control total del ciclo agentico, menor superficie de error y trazabilidad directa de tool_calls.

**Pandas vs DuckDB**: 310 registros no justifican overhead de DuckDB. Pandas ofrece todas las operaciones requeridas con menor latencia de setup.

**Redis**: cache de estandarizaciones (TTL 24h por hash SHA-256 del contenido) y almacenamiento de sesiones de conversacion (TTL 1h). Falla de Redis no interrumpe el servicio, solo omite cache.

**Tool calling con schema cerrado**: el agente LLM no genera codigo libre. Solo puede invocar herramientas predefinidas con columnas restringidas por enum, eliminando alucinaciones de columnas inexistentes.

**Concurrencia controlada**: `asyncio.Semaphore` limita llamadas paralelas a OpenAI para respetar rate limits sin sacrificar throughput.

**Retry con backoff exponencial**: `tenacity` maneja rate limits y errores de conexion transitorios automaticamente.
