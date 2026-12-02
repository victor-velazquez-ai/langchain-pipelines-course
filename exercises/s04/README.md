# Ejercicio de la sección 4

Agrega la política ficticia de cadena fría a un `InMemoryVectorStore` junto a
las políticas existentes. Después valida que cada cita de una respuesta sea el
ID de un documento recuperado.

Completa `build_store` y `citations_are_valid` en `starter.py`. La solución no
usa Ollama en el test: recibe una implementación de `Embeddings`, por lo que el
check es determinista.

```powershell
uv run --frozen pytest -q tests/s04
```
