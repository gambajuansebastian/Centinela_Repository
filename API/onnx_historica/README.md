# API de la rama temporal (Centinela)

Ejecutar en local: `uvicorn api_temporal:app --port 8000` dentro de esta carpeta.
POST /predecir con {"niveles": [14 numeros en cm]} devuelve probabilidad, umbral y clase.
No registra coordenadas ni imagenes; el servicio no se expone ni se aloja en servidores de pago (solo prueba local).
