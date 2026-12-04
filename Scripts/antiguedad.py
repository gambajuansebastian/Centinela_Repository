"""Experimento retrospectivo emparejado; la fecha observada no certifica disponibilidad real."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline

def analizar(csv, escenas, salida, origen='definitivo', horizonte='ancla'):
    d=pd.read_csv(csv); d.fechaObservacion=pd.to_datetime(d.fechaObservacion)
    d=d.dropna(subset=['valorObservado']).sort_values('fechaObservacion')
    definitivo=d[d.nivelAprobacion.str.strip().eq('Definitivo')].drop_duplicates('fechaObservacion')
    obs=(definitivo if origen=='definitivo' else d.drop_duplicates('fechaObservacion',keep='last')).set_index('fechaObservacion').valorObservado
    verdad=definitivo.set_index('fechaObservacion').valorObservado
    s=pd.read_csv(escenas); s.hora_colombia=pd.to_datetime(s.hora_colombia); s.fecha_hora_ideam=pd.to_datetime(s.fecha_hora_ideam)
    s=s.sort_values('hora_colombia').reset_index(drop=True)
    assert s.etiqueta.is_unique and (s.fecha_hora_ideam<=s.hora_colombia).all()
    s['objetivo']=s.fecha_hora_ideam+pd.Timedelta(hours=24) if horizonte=='ancla' else (s.hora_colombia+pd.Timedelta(hours=24)).dt.ceil('h')
    s['real']=verdad.reindex(s.objetivo).to_numpy(); s['nivel_antiguo']=verdad.reindex(s.fecha_hora_ideam).to_numpy()
    reciente=pd.merge_asof(s[['hora_colombia']],obs.rename('nivel_reciente').rename_axis('fecha_reciente').reset_index(),left_on='hora_colombia',right_on='fecha_reciente',direction='backward',tolerance=pd.Timedelta('12h'))
    s=s.join(reciente[['fecha_reciente','nivel_reciente']]); s['edad_original_h']=(s.hora_colombia-s.fecha_hora_ideam).dt.total_seconds()/3600; s['edad_reciente_h']=(s.hora_colombia-s.fecha_reciente).dt.total_seconds()/3600
    s['horizonte_efectivo_h']=(s.objetivo-s.hora_colombia).dt.total_seconds()/3600
    for h in [12,24,48,72]:s[f'rezago_{h}']=obs.reindex(s.fecha_reciente-pd.Timedelta(hours=h)).to_numpy()
    s['hora_seno']=np.sin(2*np.pi*s.hora_colombia.dt.hour/24);s['hora_coseno']=np.cos(2*np.pi*s.hora_colombia.dt.hour/24);s['dia_seno']=np.sin(2*np.pi*s.hora_colombia.dt.dayofyear/365.25);s['dia_coseno']=np.cos(2*np.pi*s.hora_colombia.dt.dayofyear/365.25)
    sar=[f'{p}_{i}' for p in ['VV','VH'] for i in range(10)];assert set(sar)<=set(s.columns),'Faltan las 20 medidas SAR'
    for c in sar:s['prev_'+c]=s[c].shift(1)
    s=s.dropna(subset=['real','nivel_antiguo','nivel_reciente']).reset_index(drop=True)
    if len(s)<30:raise ValueError('Menos de 30 escenas emparejadas; no se estima efecto.')
    temp=['nivel_reciente','edad_reciente_h','edad_original_h','horizonte_efectivo_h','hora_seno','hora_coseno','dia_seno','dia_coseno']+[f'rezago_{h}' for h in [12,24,48,72]]
    grupos={'Serie reciente + edad':temp,'Serie reciente + edad + SAR':temp+sar,'SAR anterior':temp+['prev_'+c for c in sar]}
    cortes=np.linspace(len(s)//2,len(s),6,dtype=int);resultados=[]
    for k,(a,b) in enumerate(zip(cortes[:-1],cortes[1:])):
        te=s.iloc[a:b];tr=s.iloc[:a];tr=tr[tr.objetivo<te.hora_colombia.min()];assert len(tr)>10
        preds={'Persistencia original':te.nivel_antiguo.to_numpy(),'Persistencia reciente':te.nivel_reciente.to_numpy()}
        def pred(train,test,cols):
            return np.mean([make_pipeline(SimpleImputer(strategy='median'),GradientBoostingRegressor(n_estimators=150,max_depth=2,learning_rate=.05,subsample=.8,random_state=i)).fit(train[cols],train.real-train.nivel_reciente).predict(test[cols]) for i in range(5)],axis=0)+test.nivel_reciente.to_numpy()
        for nombre,cols in grupos.items():preds[nombre]=pred(tr,te,cols)
        a1,b1=tr.copy(),te.copy();rng=np.random.default_rng(42+k)
        for t in [a1,b1]:t[sar]=t[sar].to_numpy()[rng.permutation(len(t))]
        preds['SAR barajado']=pred(a1,b1,temp+sar)
        for nombre,p in preds.items():
            r=te[['etiqueta','hora_colombia','objetivo','edad_original_h','edad_reciente_h','horizonte_efectivo_h','real']].copy();r['bloque']=k+1;r['modelo']=nombre;r['pred']=p;r['error']=abs(r.real-r.pred);resultados.append(r)
    r=pd.concat(resultados,ignore_index=True);salida=Path(salida);salida.mkdir(parents=True,exist_ok=True);r.to_csv(salida/'predicciones_antiguedad.csv',index=False)
    print(r.groupby('modelo').error.agg(['count','mean']).to_string());r.groupby(['bloque','modelo']).error.mean().to_csv(salida/'mae_bloques.csv')
    r['franja']=pd.cut(r.edad_original_h,[-.001,1,3,6,12],include_lowest=True);r.groupby(['franja','modelo'],observed=True).error.agg(['count','mean']).to_csv(salida/'mae_antiguedad.csv')
    wide=r.pivot(index=['bloque','hora_colombia','etiqueta'],columns='modelo',values='error').sort_index();rng=np.random.default_rng(7);rows=[]
    for a,b in [('Persistencia reciente','Persistencia original'),('Serie reciente + edad + SAR','Serie reciente + edad'),('Serie reciente + edad + SAR','Persistencia reciente')]:
        dif=(wide[a]-wide[b]).to_numpy();n=len(dif);boot=[]
        for _ in range(2000):
            ix=rng.integers(0,max(1,n-4),size=int(np.ceil(n/5)));boot.append(np.concatenate([dif[i:i+5] for i in ix])[:n].mean())
        rows.append([a,b,dif.mean(),*np.percentile(boot,[2.5,97.5])])
    pd.DataFrame(rows,columns=['modelo','referencia','delta_mae','ic95_inf','ic95_sup']).to_csv(salida/'contrastes.csv',index=False);return r
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--csv',required=True);p.add_argument('--escenas',required=True);p.add_argument('--salida',required=True);p.add_argument('--origen',choices=['definitivo','todos'],default='definitivo');p.add_argument('--horizonte',choices=['ancla','emision'],default='ancla');a=p.parse_args();analizar(a.csv,a.escenas,a.salida,a.origen,a.horizonte)
