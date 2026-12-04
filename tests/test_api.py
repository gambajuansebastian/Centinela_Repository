from datetime import datetime,timezone,timedelta
from fastapi.testclient import TestClient
from API.main import app
c=TestClient(app)
def test_health():assert c.get('/health').json()['alertas_automaticas'] is False
def test_reciente():
    r=c.post('/predict',json={'niveles_cm':[200]*14,'fecha_ultima':datetime.now(timezone.utc).isoformat()});assert r.status_code==200 and r.json()['persistencia_cm']==200 and not r.json()['alerta']
def test_vencido():
    r=c.post('/predict',json={'niveles_cm':[200]*14,'fecha_ultima':(datetime.now(timezone.utc)-timedelta(hours=2)).isoformat()});assert r.json()['estado']=='informacion_insuficiente' and 'persistencia_cm' not in r.json()
def test_formato():assert c.post('/predict',json={'niveles_cm':[1],'fecha_ultima':'2026-01-01'}).status_code==422
def test_modelo_real():
    from pathlib import Path
    assert Path('Modelos/temporal.pt').is_file()
    r=c.post('/predict',json={'niveles_cm':[200]*14,'fecha_ultima':datetime.now(timezone.utc).isoformat()});assert r.status_code==200 and r.json()['modelo_experimental'] in ['GRU','LSTM'] and isinstance(r.json()['prediccion_experimental_cm'],float)
