import os, json
from typing import List
import numpy as np
import onnxruntime as ort
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

AQUI = os.path.dirname(os.path.abspath(__file__))
RUTA_MODELO = os.environ.get("RUTA_MODELO_TEMPORAL", os.path.join(AQUI, "gru_temporal_centinela.onnx"))
RUTA_CONFIG = os.environ.get("RUTA_CONFIG_TEMPORAL", os.path.join(AQUI, "gru_temporal_config.json"))
CFG = json.load(open(RUTA_CONFIG, encoding="utf-8"))
SESION = ort.InferenceSession(RUTA_MODELO, providers=["CPUExecutionProvider"])
CLASES, UMBRAL, VENTANA = CFG["clases"], float(CFG["umbral_sube"]), int(CFG["ventana"])

app = FastAPI(title="Centinela - rama temporal", version="1.0",
              description="Probabilidad de que el nivel del rio Cauca en La Virginia suba mas de 4 cm en 24 h, a partir de 14 niveles (cada 12 h).")

class Entrada(BaseModel):
    niveles: List[float]          # 14 niveles en cm, de mas antiguo a mas reciente

@app.get("/salud")
def salud():
    return {"estado": "ok", "ventana": VENTANA, "umbral_sube": UMBRAL}

@app.post("/predecir")
def predecir(e: Entrada):
    x = np.asarray(e.niveles, dtype=np.float32)
    if x.shape != (VENTANA,) or not np.isfinite(x).all():
        raise HTTPException(status_code=422, detail=f"Se esperan exactamente {VENTANA} niveles finitos (cm).")
    z = SESION.run(None, {"niveles": x[None, :]})[0][0]
    p = np.exp(z - z.max()); p = p / p.sum()
    p_sube = float(p[2])
    return {"probabilidad": p_sube, "umbral": UMBRAL, "clase": "sube" if p_sube >= UMBRAL else "no_sube",
            "probabilidades": {c: float(v) for c, v in zip(CLASES, p)}}
