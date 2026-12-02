# Ejercicio de la sección 1

Completa `starter.py` para clasificar incidencias ficticias de Meridian con:

1. un `ChatPromptTemplate` que contenga mensajes de sistema y dos ejemplos;
2. `batch(..., max_concurrency=2)` para tres entradas independientes;
3. validación de `type` y `priority`;
4. un `InMemoryCache` cuyo segundo `invoke` idéntico no llame otra vez al modelo.

La solución de referencia está en `solution.py`. Los checks usan un chat fake y no
necesitan clave, Ollama ni GPU:

```powershell
uv run --frozen pytest -q tests/s01
```
