from pathlib import Path
from datetime import datetime, timezone
import os, math
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
app=FastAPI(title='Centinela – prototipo académico')
class Entrada(BaseModel):
    niveles_cm:list[float]=Field(min_length=14,max_length=14)
    fecha_ultima:datetime
@app.get('/health')
def health():return {'estado':'ok','uso':'academico','alertas_automaticas':False}
@app.post('/predict')
def predict(e:Entrada):
    if e.fecha_ultima.tzinfo is None:raise HTTPException(422,'Se requiere zona horaria')
    if not all(math.isfinite(x) and x>=0 for x in e.niveles_cm):raise HTTPException(422,'Nivel inválido')
    edad=(datetime.now(timezone.utc)-e.fecha_ultima).total_seconds()/3600
    if edad<0:raise HTTPException(422,'Lectura futura')
    r={'estado':'informacion_insuficiente' if edad>1 else 'experimental','edad_h':edad,'alerta':False,'horizonte_h':24,'fecha_ancla':e.fecha_ultima.isoformat()}
    if edad>1:return r
    r.update({'persistencia_cm':e.niveles_cm[-1],'modelo_respaldo':'persistencia','advertencia':'No usar para alertas; revisión humana obligatoria'})
    ruta=Path(os.getenv('CENTINELA_TEMPORAL','Modelos/temporal.pt'))
    if ruta.is_file():
        import torch
        from Scripts.temporal import Modelo
        ck=torch.load(ruta,map_location='cpu',weights_only=True);m=Modelo(ck['tipo']);m.load_state_dict(ck['modelo']);m.eval();x=torch.tensor(e.niveles_cm,dtype=torch.float32).view(1,14,1);x=(x-ck['media'])/ck['desv']
        with torch.no_grad():cambio=m(x).item()*ck['desv_y']+ck['media_y']
        r.update({'prediccion_experimental_cm':e.niveles_cm[-1]+cambio,'modelo_experimental':ck['tipo']})
    return r
