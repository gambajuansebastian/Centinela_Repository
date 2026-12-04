"""Rama B: reconstrucción independiente, 14 pasos de 12 h, objetivo +24 h y purga."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
class Modelo(nn.Module):
    def __init__(self,tipo):
        super().__init__(); self.recurrente={'GRU':nn.GRU,'LSTM':nn.LSTM}[tipo](1,32,batch_first=True);self.cabeza=nn.Sequential(nn.Linear(32,16),nn.ReLU(),nn.Linear(16,1))
    def forward(self,x):return self.cabeza(self.recurrente(x)[0][:,-1,:]).squeeze(-1)
def ejecutar(csv,salida,epocas=8):
    torch.set_num_threads(2);d=pd.read_csv(csv);d=d[d.nivelAprobacion.str.strip().eq('Definitivo')].copy();d.fechaObservacion=pd.to_datetime(d.fechaObservacion);s=d.drop_duplicates('fechaObservacion').set_index('fechaObservacion').valorObservado.sort_index();f=s.index
    X=np.column_stack([s.reindex(f-pd.Timedelta(hours=12*j)).to_numpy() for j in range(13,-1,-1)]);y=s.reindex(f+pd.Timedelta(hours=24)).to_numpy();ok=np.isfinite(X).all(1)&np.isfinite(y)&(f.year>=2020)&(f.year<=2025);X=X[ok];y=y[ok]-X[:,-1];f=f[ok];n=len(f);a,b=int(.7*n),int(.85*n);tr=np.where(f+pd.Timedelta(hours=24)<f[a])[0];va=np.where((f>=f[a])&(f+pd.Timedelta(hours=24)<f[b]))[0];te=np.arange(b,n);mu=float(X[tr].mean());sd=float(X[tr].std());my=float(y[tr].mean());sy=float(y[tr].std());xt=torch.tensor((X-mu)/sd,dtype=torch.float32).unsqueeze(-1);yt=torch.tensor((y-my)/sy,dtype=torch.float32);out=Path(salida);out.mkdir(parents=True,exist_ok=True);rows=[];states=[]
    for tipo in ['GRU','LSTM']:
        for seed in [0,1,2]:
            torch.manual_seed(seed);m=Modelo(tipo);opt=torch.optim.Adam(m.parameters(),lr=.001);best=float('inf');bad=0
            for ep in range(epocas):
                m.train()
                for ids in torch.randperm(len(tr)).split(256):
                    ii=tr[ids.numpy()];opt.zero_grad();loss=nn.functional.mse_loss(m(xt[ii]),yt[ii]);loss.backward();opt.step()
                m.eval()
                with torch.no_grad():v=float((m(xt[va])*sy+my-torch.tensor(y[va])).abs().mean())
                if v<best:best=v;state={k:t.detach().clone() for k,t in m.state_dict().items()};bad=0
                else:bad+=1
                if bad>=5:break
            m.load_state_dict(state);m.eval()
            with torch.no_grad():pred=m(xt[te]).numpy()*sy+my
            rows.append({'modelo':tipo,'semilla':seed,'parametros':sum(p.numel() for p in m.parameters()),'mae_val':best,'mae_prueba':float(np.abs(pred-y[te]).mean())});states.append((tipo,seed,best,state))
    rows.append({'modelo':'Persistencia','semilla':-1,'parametros':0,'mae_val':float(abs(y[va]).mean()),'mae_prueba':float(abs(y[te]).mean())});r=pd.DataFrame(rows);r.to_csv(out/'temporal_metricas.csv',index=False);print(r.to_string(index=False));print(r.groupby('modelo')[['mae_val','mae_prueba']].mean());print('Cortes',f[a],f[b],'n',len(tr),len(va),len(te));
    tipo=r[r.modelo!='Persistencia'].groupby('modelo').mae_val.mean().idxmin();best=min((p for p in states if p[0]==tipo),key=lambda x:x[2]);torch.save({'tipo':tipo,'modelo':best[3],'media':mu,'desv':sd,'media_y':my,'desv_y':sy},out/'temporal.pt');print('Elegido por validación:',tipo,best[1])
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--csv',required=True);p.add_argument('--salida',required=True);p.add_argument('--epocas',type=int,default=8);a=p.parse_args();ejecutar(a.csv,a.salida,a.epocas)
