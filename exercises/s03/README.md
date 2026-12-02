# Ejercicio de la sección 3

Completa `validate_or_repair_once` en `starter.py`.

El contrato exige validar primero el borrador con
`BusinessShipmentException`. Si Pydantic produce una `ValidationError`, entrega
ese error concreto a `repair` y acepta un solo resultado. No hay un bucle de
reintentos y un segundo fallo se propaga de forma explícita.

Comprueba la solución de referencia con:

```powershell
uv run --frozen pytest -q tests/s03
```
