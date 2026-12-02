# LangChain: componentes y pipelines

Repositorio público del curso en español. Construye pipelines pequeños y observables con LangChain 1.x sobre **Meridian Logistics**, una empresa y un conjunto de datos completamente ficticios.

El curso usa Python 3.12 y fija todas las dependencias en `uv.lock`. Los demos hacen llamadas reales; los ejercicios se comprueban con modelos y embeddings deterministas para que `make check` no necesite claves ni red.

## Preparación en tres comandos

```powershell
git clone <URL-DEL-REPO> langchain-pipelines-course
cd langchain-pipelines-course
uv sync --frozen --python 3.12
```

Comprueba el entorno con:

```powershell
uv run python -m langchain_pipelines_course.config --check
```

## Elegir proveedor

Sin opciones, el código usa Anthropic si existe su clave, después OpenAI si existe la suya y, sin claves, el perfil de suscripción `claude-sub`. Ollama solo se activa con `--provider ollama`.

- Anthropic oficial: define `ANTHROPIC_API_KEY` y usa `--provider anthropic`. El modelo fijado es `claude-haiku-5-5`.
- OpenAI oficial: define `OPENAI_API_KEY` y usa `--provider openai`. Chat usa `gpt-6-luna`; embeddings usa `text-embedding-3-small`.
- Claude Code: usa `--provider claude-sub`. Es una alternativa opcional para quien ya tiene una suscripción y una sesión activa del CLI.

No copies claves en `.env.example`, capturas, comandos o logs. Este repo no carga `.env` automáticamente: las credenciales se leen del entorno del proceso.

### Sin tarjeta: modelos locales

Ollama queda como camino opcional para estudiar sin tarjeta y no forma parte de las capturas del curso. Usa `--provider ollama` con `qwen3:4b`; las lecciones de recuperación aceptan además `--embed-provider ollama` con `embeddinggemma:300m`. Instala y descarga ambos modelos fuera del repo.

### Sin clave de API: usar tu suscripción de Claude Code

El perfil `claude-sub` usa `langchain-claude-agent-sdk==0.2.0` y el CLI `claude` autenticado. Instala y autentica Claude Code siguiendo su documentación y prueba:

```powershell
claude -p "Responde solo: hola" --model haiku --output-format json
uv run python -m langchain_pipelines_course.config --check --provider claude-sub
```

Es un adaptador comunitario en estado alfa, no el transporte oficial `ChatAnthropic`. Claude Code añade su propio system prompt y caché. Por eso sus tokens, cache, latencia y costo reportados **no son cifras comparables con la API** y no se usan en las lecciones de costos o rendimiento. `with_structured_output` funciona mediante JSON indicado en el prompt; no equivale al JSON Schema nativo de la API. Para el chat plano, la fábrica desactiva tools y aísla los settings/MCP del usuario: así el CLI no puede leer el workspace, conectores o datos que no estaban en el prompt.

En esta versión sobre Windows, el adaptador pasó `invoke`, streaming por bloques, salida estructurada y tools directas. Su reanudación de sesión falló en la segunda vuelta de `create_agent`; para esa capacidad concreta el repo usa `chat_model("claude-sub", capability="langgraph")`, un wrapper pequeño que llama `claude -p --output-format json`, serializa el historial y deja que LangGraph ejecute la tool. Ese protocolo tampoco es la API nativa. Para estudiantes y producción, la ruta oficial sigue siendo `ChatAnthropic` con una clave de API.

También se evaluó `langchain-claude-code==0.1.0`. No quedó como dependencia:
su ruta de suscripción exige inyectar un token OAuth aparte de la sesión ya
abierta del CLI y no conserva `usage_metadata`/`tool_calls` con el contrato que
necesitan estas lecciones. `langchain-claude-agent-sdk` delega la autenticación
al CLI, expone esas estructuras de LangChain y fue el adaptador que pasó los
probes reales de este equipo. Ambos son proyectos comunitarios.

## Qué enseña cada sección

1. Modelos, mensajes y prompts: fábrica de proveedores, mensajes, `invoke`, `stream`, `batch` y caché.
2. LCEL y control de flujo: pipe, paralelo, passthrough, routing, retry, fallback y configuración.
3. Salida estructurada: modelos Pydantic, JSON Schema, error visible y una sola reparación.
4. Datos y RAG: `Document`, chunking, embeddings, vector store, retrieval y citas validadas.
5. Pipelines de trabajo: map-reduce, extracción por lotes, SQL de solo lectura e historial acotado.
6. Tools y agentes: protocolo manual, `create_agent`, límites, redacción de PII y manifiesto de traza.
7. Migración: detector de imports y abstracciones de LangChain 0.x.

## Ejecutar los demos

Todos los comandos parten de la raíz. Sustituye `openai` por `anthropic` o `claude-sub` en los demos con chat.

```powershell
uv run python -m langchain_pipelines_course.lessons.lc_1_1 --provider openai
uv run python -m langchain_pipelines_course.lessons.lc_1_2 --provider openai
uv run python -m langchain_pipelines_course.lessons.lc_1_3 --provider openai
uv run python -m langchain_pipelines_course.lessons.lc_1_4 --provider openai

uv run python -m langchain_pipelines_course.lessons.lc_2_1 --provider openai
uv run python -m langchain_pipelines_course.lessons.lc_2_2 --provider openai
uv run python -m langchain_pipelines_course.lessons.lc_2_3 --provider openai
uv run python -m langchain_pipelines_course.lessons.lc_2_4 --provider claude-sub --fallback-provider openai

uv run python -m langchain_pipelines_course.lessons.lc_3_1 --provider openai
uv run python -m langchain_pipelines_course.lessons.lc_3_2 --provider openai

uv run python -m langchain_pipelines_course.lessons.lc_4_1
uv run python -m langchain_pipelines_course.lessons.lc_4_2
uv run python -m langchain_pipelines_course.lessons.lc_4_3 --provider openai
uv run python -m langchain_pipelines_course.lessons.lc_4_4 --provider openai
uv run python -m langchain_pipelines_course.lessons.lc_4_5 --provider claude-sub --embed-provider openai

uv run python -m langchain_pipelines_course.lessons.lc_5_1 --provider openai
uv run python -m langchain_pipelines_course.lessons.lc_5_2 --provider openai
uv run python -m langchain_pipelines_course.lessons.lc_5_3 --provider openai
uv run python -m langchain_pipelines_course.lessons.lc_5_4 --provider openai

uv run python -m langchain_pipelines_course.lessons.lc_6_1 --provider openai
uv run python -m langchain_pipelines_course.lessons.lc_6_2 --provider openai
uv run python -m langchain_pipelines_course.lessons.lc_6_3 --provider openai
uv run python -m langchain_pipelines_course.lessons.lc_6_4 --provider openai

uv run python -m langchain_pipelines_course.lessons.lc_7_1
```

Añade `--capture` para guardar `command.txt`, `stdout.txt`, `result.json`, `manifest.json`, `usage.json` y `checks.txt` bajo `artifacts/captures/<lección>/`.

## Ejercicios y checks

Cada carpeta `exercises/s01` a `exercises/s07` contiene el enunciado, `starter.py` y una solución de referencia fuera del paquete importable. Ejecuta todo o una sección:

```powershell
make check
make check-s1
make check-s2
make check-s3
make check-s4
make check-s5
make check-s6
make check-s7
```

En Windows sin `make`, el equivalente general es:

```powershell
uv run pytest -q
```

## Rehacer capturas

El runner ejecuta un demo a la vez, nunca imprime secretos y genera el índice desde los archivos reales:

```powershell
uv run python scripts/capture_all.py --provider openai --only lc-1-1 lc-1-2
uv run python scripts/capture_all.py --provider claude-sub
uv run python scripts/capture_all.py --provider anthropic
```

`anthropic` y `openai` requieren su clave en el entorno y aplican el presupuesto. `--only` acepta IDs separados por espacio o coma. `claude-sub` registra cantidad de llamadas, pero sus cifras de costo/tokens se marcan como no narrables.

## Límites deliberados

`InMemoryCache` e `InMemoryVectorStore` desaparecen al terminar el proceso. SQLite se abre con `mode=ro` en el demo. El middleware reduce riesgo, pero no reemplaza permisos, aislamiento o aprobación humana. Meridian Logistics, sus envíos, facturas, personas y políticas son ficticios.

## Licencia

MIT © 2026 Victor Miguel Velazquez Espitia.
