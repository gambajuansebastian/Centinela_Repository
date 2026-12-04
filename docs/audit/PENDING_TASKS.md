# Pendientes de revisión del Proyecto Centinela

| Prioridad | Pendiente | Evidencia de cierre |
| --- | --- | --- |
| Alta | Registrar el commit inicial local cuando esté disponible la escritura de los metadatos Git. Windows denegó la creación del índice incluso tras conceder el permiso sobre `.git`. | Commit en la rama local `main` con los archivos candidatos revisados y las exclusiones aplicadas. |
| Antes de publicar | Los autores revisan el informe, determinan la visibilidad futura y autorizan el alcance exacto de archivos. | Autorización expresa. Hasta ese momento el repositorio permanece local y sin push. |
| Antes de publicar | Confirmar condiciones de redistribución, atribución y licencia para IDEAM, Copernicus, HydroRIVERS, lluvia, pesos preentrenados y derivados; revisar originales con figuras y salidas. | Inventario de activos autorizados. Datos, checkpoints, resultados y originales excluidos de Git por ahora. |
| Antes de publicar | Revisar el correo en la salida de la celda 106 de v5, salidas HTML, adjuntos, metadatos y documentos antes de liberar una evidencia original. | Revisar versión final del árbol Git y ejecutar un escaneo de secretos sobre todo el historial local que se quiera publicar. |
| Alta | Cerrar la corrida visual v2. El cuaderno y el borrador están incompletos como registro de corrida. La auditoría ya reprodujo la inferencia de los pesos exportados. | Notebook ejecutado asociado a laboratorio, fecha, hardware, semillas, paquetes, hashes de entrada y métricas. Informe actualizado y aprobado por los autores. |
| Alta | Separar las pruebas de contrato de API y de inferencia con artefactos. Registrar versiones compatibles de Python y dependencias de API, ONNX, PyTorch, TensorFlow, TorchGeo y geoprocesamiento. | Entornos fijados, comandos reproducibles y prueba desde copia limpia con los artefactos que correspondan. |
| Alta | Repetir experimentos temporales y de antigüedad con particiones explícitas y tiempos de disponibilidad en origen. Comparar contra persistencia en la misma muestra con métricas acordadas antes de mirar prueba. | Manifiesto de partición por ID, verificación de ventanas y evaluación prospectiva o externa con intervalos de incertidumbre. |
| Alta | Mantener INT8 visual como variante de investigación hasta comprobar tolerancias de MAE, F1, recall y acuerdo. Verificar latencia, consumo y paridad en el dispositivo previsto. | Reporte de paridad y rendimiento con protocolo fijo, hardware real y criterios cumplidos. |
| Media | Refactorizar los pasos reutilizables después de validar la línea base. Parametrizar rutas, extraer preprocesamiento de notebooks y conservar CLI, formatos y resultados históricos. | Cambios acotados con regresiones verificadas contra la auditoría y sin sobreescribir originales. |
| Media | Recuperar historial real de los autores si existe una URL o respaldo autenticado. | Ramas, commits, autores y base de comparación verificados antes de integrar historias. |

