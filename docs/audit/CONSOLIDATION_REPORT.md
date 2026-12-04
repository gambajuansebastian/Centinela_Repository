# Auditoría y consolidación del Proyecto Centinela

Auditoría del **4 de diciembre de 2026**, hora de Bogotá. La investigación es de **Tomás Rendón Bustamante y Juan Sebastián Gamba Aguirre**, Universidad Santo Tomás. El repositorio de trabajo se llama `Centinela_Repository`.

## Qué se consolidó

| Origen | Carpeta de descarga | Archivos | Bytes |
| --- | --- | ---: | ---: |
| D1 | `Centinela-20261204T074016Z-1-001` | 1.026 | 1.685.966.267 |
| D2 | `Centinela_Tomas_Rendon_y_Sebastian_Gamba-main-20261204T073916Z-1-001` | 70 | 624.788.106 |
| **Total** | Incluye las carpetas internas de ambas descargas | **1.096** | **2.310.754.373** |

Se conservaron **1.073 archivos originales**, con **2.169.388.247 bytes**. El balance de entradas incluye 14 copias exactas redundantes en 13 grupos SHA-256, cuatro fragmentos equivalentes del NPZ completo y cinco cachés Python regenerables. El único grupo idéntico entre descargas es el CSV crudo del IDEAM de 5.214.434 bytes. Los demás grupos de duplicación exacta están dentro de una misma descarga. Las copias de trabajo de los seis cuadernos, sin salidas, y los archivos de auditoría son nuevos y quedan fuera de este conteo.

La inspección de ambas descargas buscó en todo el árbol un directorio o puntero `.git` y no encontró metadatos de Git. La CLI tampoco reconoció las raíces de descarga ni sus raíces internas como repositorios. Git inicializó `main` sin remoto. La escritura de `.git/index.lock` siguió denegada por Windows tras otorgarse el permiso para esa ruta, de modo que el primer commit queda pendiente. Se comprobaron las reglas de exclusión sobre el árbol local. La autoría se conserva en los documentos y archivos originales. Un ZIP descargado con sufijo `-main` constituye evidencia del árbol de archivos, y recuperar el historial requeriría la URL o un respaldo Git original.

## Método y trazabilidad

- Cada ruta se recorrió recursivamente. Se registraron nombre, ruta relativa, tamaño, fecha de modificación UTC, precisión de tiempo del sistema de archivos, SHA-256, fase, categoría y resumen del contenido. Las fechas representan el archivo local. La selección se basó en alcance científico, correspondencia con insumos, evidencia de ejecución y compatibilidad.
- Los CSV se leyeron con su separador y se registraron filas, columnas y discrepancias de ancho. Los seis notebooks se compararon por código, Markdown, salidas y contadores. Se extrajo texto de los cinco PDF y las dos presentaciones. También se visualizaron las 26 páginas originales y se identificaron módulos, importaciones, modelos, cabeceras de matrices y estructuras de archivo. Para el ZIP nacional de precipitación se inspeccionaron su tabla de 4.450 miembros y tres muestras de contenido.
- [INVENTORY.csv](INVENTORY.csv) contiene 1.096 filas. [DUPLICATES.csv](DUPLICATES.csv) registra candidatos y canon de cada grupo. [VERSION_COMPARISON.csv](VERSION_COMPARISON.csv) contiene 66 comparaciones de homónimos, variantes lógicas y empaques. [FILE_ORIGIN_MAP.csv](FILE_ORIGIN_MAP.csv) relaciona cada entrada con su decisión, destino, hash de verificación y ruta de compatibilidad.
- Cuando varias salidas idénticas pertenecen a experimentos distintos, el mapa conserva cada vínculo. Así ocurre con tres rutas del checkpoint `mejor.pt` del clasificador, y con los archivos de sensibilidad «Definitivo» y «Todos» de antigüedad. Se guardó una copia por SHA-256. Los cinco recortes individuales que quedan fuera del NPZ también se conservaron.
- En los siete CSV históricos homónimos de Fase 3, la carpeta `resultados/` es la referencia primaria de la corrida documentada y la raíz conserva una variante. Por ejemplo, el archivo ONNX de la raíz resume lotes por tamaño y el de `resultados/` describe lotes reales; el archivo Edge cambia esquema de latencia y métricas. Ambas series quedan disponibles con sus hashes y rutas.

## Selecciones principales

| Experimento o documento | Elección trazable |
| --- | --- |
| Línea base hidrológica y radar (fases 1 y 2) | `FINAL_v5` como cuaderno ampliado, con 118 celdas, 59 de código y 52 con salidas. Añade experimentos preentrenados y complementarios. `FINAL` aporta la referencia de ejecución histórica, con 38 contadores para 41 celdas de código, frente a 11 contadores en v5. Ambos se conservan. El informe `modelo_entrenado` de 13 páginas complementa y amplía el de 7 páginas. |
| Clasificador visual histórico (fase 3) | `Centinela_Fase3_FINAL.ipynb`, con salidas en las 11 celdas de código, su informe histórico, curvas, checkpoints, ResNet-18 ONNX y artefacto Keras. |
| Regresión visual v2 (fase 3) | `CORREGIDA_v2`, scripts `visual.py`, `pipeline.py`, `aumento.py`, CSV de partición y resultados, pesos ResNet-50 SAR y exportaciones. Las nueve celdas de código del notebook carecen de salidas; la evidencia está en archivos independientes. El informe de dos páginas mantiene su estado de borrador. FP32 queda como referencia de evaluación, con INT8 conservado para estudiar degradación. |
| Rama temporal y frescura (fase 3) | Para la reconstrucción de nivel, `Scripts/temporal.py`, `Modelos/temporal.pt`, su tabla de tres semillas y la API v2. Hay un GRU ONNX histórico de tres clases con API y normalización propias. El experimento de antigüedad conserva sus evidencias por horizonte y procedencia. |
| Sustentación | La variante `Centinela_Laboratorio (1).ipynb` añade interacción y búsqueda de archivos. Se preservaron ambas variantes sin salidas y las dos presentaciones. |

## Relaciones y rutas de reproducción

| Flujo | Entrada y proceso | Evidencia y consumidores |
| --- | --- | --- |
| IDEAM → fase 1 | `data/raw/ideam/0026177030-NIVEL_H.csv` → serie definitiva y tabla de rezagos en `data/processed/fase_01/` → celdas 1.x del notebook conjunto. | `results/fase_01/`, informe Fases 1/2 y entrada común de la rama temporal. |
| Sentinel-1 → fase 2 | Los catálogos, la cola, el control y las variables por escena de `data/processed/fase_02/` se enlazan con escenas, HydroRIVERS y fechas IDEAM. `data/geospatial/fase_02/` conserva GeoTIFF y GeoPackage de preprocesamiento. | Tabla multimodal de 271 escenas, controles temporales y de órbita, bootstrap, ramas A/B/C, figuras, pesos y recurrencias. La tabla alimenta `Scripts/antiguedad.py`. |
| Recortes → fase 3 | `data/processed/fase_03/sar/` contiene 276 NPY, NPZ completo e índice. La preparación histórica está en las celdas 2.24a o 3.1, según el cuaderno. | El clasificador histórico usa tres canales. `Scripts/visual.py` entrega solo VV/VH normalizados para la revisión ResNet-50 SAR y alimenta `aumento.py` y `pipeline.py`. Selección, normalización y Edge se vinculan a `Modelos/visual_v2/`. |
| Precipitación y modelos auxiliares | `data/raw/lluvia/` aporta el ZIP nacional y metadatos de estaciones. El notebook v5 contiene el análisis complementario de lluvia, Chronos-2 y radar. | `results/fase_02/complementarios/` y figuras. Las últimas tablas de lluvia se comparan dentro de su propia muestra y protocolo. |
| API | `API/main.py` consume el `Modelo` de `Scripts/temporal.py` y `Modelos/temporal.pt`. `API/onnx_historica/` usa su propia configuración JSON y ONNX. | `tests/test_api.py` corresponde a la API v2. Las evidencias originales de ambas API tienen rutas distintas. |

La estructura de trabajo conserva los módulos Python originales sin refactorizar. Los árboles de compatibilidad se pueden materializar en `.runs/`, que está excluido de Git. El README describe qué rutas de Colab ajustar y las implicaciones de las celdas de mantenimiento que borran intermedios.

## Peso, privacidad y publicación

- Hay **36 archivos fuente de al menos 10 MiB**. Permanecen 30 ejemplares grandes dentro del repositorio local. Seis superan 100.000.000 bytes: el ZIP nacional de precipitación y cinco checkpoints históricos. Se mantienen fuera del índice de Git junto con datos de terceros, modelos, resultados y documentos originales. Los pesos y datos de terceros requieren procedencia, atribución y revisión de condiciones de redistribución. La guía de los autores identifica IDEAM, Copernicus y HydroRIVERS.
- El notebook v5 contiene tres coincidencias de correo en la salida 1 de la celda 106, usando numeración de celdas desde 1. Se conserva el original local y se excluye de Git. La revisión buscó patrones de tokens, claves privadas, asignaciones, URL autenticadas, rutas personales y correos en fuentes, salidas de texto y documentos extraídos. No aparecieron patrones de claves o tokens en el texto inspeccionado. Los nombres de variables Copernicus para capturar secretos permanecen en el código. La búsqueda automatizada de patrones tiene cobertura limitada sobre binarios, material incrustado y formatos de secreto desconocidos.
- Los objetos NumPy con metadatos de tipo objeto se revisaron con lectura de cabeceras y análisis de opcodes y cadenas. Se preservan como entrada de confianza documentada del proyecto. La deserialización se limita a insumos autorizados en las ejecuciones futuras.
- GitHub queda pendiente de autorización expresa tras la revisión de la auditoría. El repositorio local se prepara sin remoto de publicación. [Pendientes de aprobación y reproducción](PENDING_TASKS.md).

## Comprobaciones de entrega

Los recálculos y diferencias de protocolo se detallan en [SCIENTIFIC_VALIDATION.md](SCIENTIFIC_VALIDATION.md). La verificación repetible de inventario, destino, cuadernos de trabajo y originales está en `tools/verify_repository.py`.


Se volvieron a calcular los hashes de los 1.096 archivos de origen y los 1.073 canónicos. Coincidieron también el conjunto de rutas, los tamaños y las fechas de modificación de ambas descargas. Se verificaron la copia de ejecución v2 de 13 archivos y 30 archivos candidatos a Git, con los originales y cargas pesadas excluidos por las reglas locales. Las cinco pruebas de la API v2 pasaron, y se probaron la API histórica y las cinco exportaciones ONNX en CPU.
