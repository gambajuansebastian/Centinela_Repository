# Proyecto Centinela

Investigación académica sobre el nivel del río Cauca en la estación La Virginia–AUT. (26177030), con series del IDEAM y radar Sentinel-1. **Tomás Rendón Bustamante y Juan Sebastián Gamba Aguirre**, Maestría en Ciencia de Datos, Universidad Santo Tomás. La aplicación es experimental. Los modelos carecen de validación para emitir alertas operativas.

## Navegación

| Ruta | Contenido |
| --- | --- |
| `notebooks/fase_01_02/` | Fase 1 con series IDEAM y Fase 2 con Sentinel-1. La v5 es la versión ampliada. El cuaderno FINAL conserva la referencia histórica. |
| `notebooks/fase_03/` | Clasificación histórica y revisión de regresión visual y temporal v2. |
| `notebooks/complementarios/` | Dos variantes del laboratorio de sustentación. |
| `notebooks/evidence/` | Originales completos con sus salidas y metadatos, disponibles en el repositorio local. |
| `Scripts/` | Preprocesamiento y CNN SAR en `visual.py`, GRU/LSTM en `temporal.py`, evaluación de antigüedad, aumento y pipelines. Las rutas conservan los imports originales. |
| `API/` y `tests/` | Servicio temporal v2, servicio GRU ONNX histórico y pruebas originales de la API v2. |
| `data/`, `Modelos/`, `results/` | Datos, insumos intermedios, pesos, resultados y visualizaciones originales locales. |
| `docs/scientific/` | Propuesta, informes históricos, borrador, bitácoras y sustentaciones originales locales. |
| [Auditoría](docs/audit/CONSOLIDATION_REPORT.md) | Inventario, decisiones de selección, validación científica y pendientes. |

## Verificación y ejecución

Desde la raíz, en un entorno Python aislado. El entorno íntegro de Colab y los pesos de terceros tienen requisitos adicionales recogidos en la auditoría.

```powershell
python tools/verify_repository.py
python -m pip install torch pandas numpy fastapi uvicorn httpx pytest
python -m pytest tests/test_api.py -q
python -m uvicorn API.main:app
```

La última prueba requiere `Modelos/temporal.pt`; para ejecutar el subconjunto sin ese archivo, use `python -m pytest tests/test_api.py -q -k "not modelo_real"`. Por defecto la API usa persistencia si falta ese peso. El entrenamiento temporal lee el CSV de la estación y guarda una ejecución nueva. Desde la raíz local:

```powershell
python -m Scripts.temporal --csv data/raw/ideam/0026177030-NIVEL_H.csv --salida .runs/temporal/nuevo --epocas 8
```

La API ONNX histórica mantiene su propio contrato. Instale sus dependencias con `python -m pip install -r API/onnx_historica/requirements.txt` y arranque con `python -m uvicorn API.onnx_historica.api_temporal:app`. La configuración y el modelo se resuelven de forma local junto al módulo o con `RUTA_CONFIG_TEMPORAL` y `RUTA_MODELO_TEMPORAL`.

### Cuadernos en Colab

Use `python tools/materialize_legacy.py --profile fase3-v2 --name colab-v2` para preparar una copia de los insumos mínimos. Si trabaja en Colab con acceso privado, lleve `D1` y `D2` de esa copia a su Drive de trabajo. Ajuste `ORIGEN` y `ROOT` en la sección 1 del notebook corregido. La rama visual requiere `torchgeo`, pesos Sentinel-1 preentrenados, PyTorch/TensorFlow, ONNX y GPU para comparar AMP y VRAM. `requirements.txt` conserva el manifiesto de los autores. La guía original del notebook y el [informe de auditoría](docs/audit/CONSOLIDATION_REPORT.md) describen las dependencias no fijadas y sus límites.

Para recuperar los árboles con rutas históricas, use el perfil `historico`. La copia de ejecución omite archivos de caché y fragmentos del NPZ que ya están reunidos. Trabaje con copias de Drive desechables. Fases 1/2 v5 contiene celdas de mantenimiento que borran intermedios. Revise su alcance y omítalas en una revisión de solo lectura. Las credenciales de Copernicus se solicitan mediante secretos de Colab o entrada interactiva. Use únicamente NPZ y pesos procedentes de un origen autorizado.

La copia Git de cada notebook conserva el código y el Markdown de sus celdas. Las salidas, los contadores y los metadatos de ejecución permanecen en los originales locales. Se mantiene pendiente la revisión de licencias, atribuciones y alcance de publicación.

