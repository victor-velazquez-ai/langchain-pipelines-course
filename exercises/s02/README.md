# Ejercicio de la sección 2

Construye en `starter.py` un pipeline que:

1. conserva el ticket y agrega datos independientes con `RunnableParallel`;
2. agrega el contexto con `RunnablePassthrough.assign`;
3. ejecuta cuatro rutas mediante `RunnableBranch`;
4. reintenta sólo dos veces un fallo transitorio y ejecuta un fallback;
5. separa `run_name`, tags y metadatos de la lógica.

Comprueba la solución sin servicios externos:

```powershell
uv run --frozen pytest -q tests/s02
```
