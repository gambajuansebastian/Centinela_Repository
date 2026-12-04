"""Funciones para industrializar la regresión visual heredada (Rama A)."""
import os,time,copy,json,platform,tempfile,shutil
from pathlib import Path
from collections import Counter
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader,TensorDataset
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error,f1_score,recall_score,accuracy_score

def datos(ruta_npz,ruta_csv):
    d=pd.read_csv(ruta_csv);d=d[d.nivelAprobacion.str.strip().eq('Definitivo')];s=d.assign(fechaObservacion=pd.to_datetime(d.fechaObservacion)).drop_duplicates('fechaObservacion').set_index('fechaObservacion').valorObservado.sort_index();z=np.load(ruta_npz,allow_pickle=True);f=pd.DatetimeIndex(pd.to_datetime(z['fecha']));assert f.is_monotonic_increasing
    ok=np.ones(len(f),bool)
    for j in range(14):ok &= s.reindex(f-pd.Timedelta(hours=12*j)).notna().to_numpy()
    ok &= s.reindex(f+pd.Timedelta(hours=24)).notna().to_numpy()
    x=z['X'][ok].astype('float32');y=z['cambio_24h_cm'][ok].astype('float32');f=f[ok];ids=z['etiqueta'][ok];assert len(set(ids))==len(ids) and np.isfinite(x).all() and np.isfinite(y).all();n=len(y);a,b=int(n*.7),int(n*.85);part=[np.arange(a),np.arange(a,b),np.arange(b,n)]
    assert tuple(map(len,part))==(184,39,40),f'Partición distinta: {list(map(len,part))}; revisar Fase 2 antes de comparar.'
    # Conserva partición histórica; no afirma que tenga purga. Exporta diagnóstico de fronteras.
    print('Cruces de objetivo entre particiones:',int((f[part[0]]+pd.Timedelta(hours=24)>=f[a]).sum()),int((f[part[1]]+pd.Timedelta(hours=24)>=f[b]).sum()))
    return x,y,f,ids,part

def normalizar(x,tr):
    mu=x[tr,:2].mean((0,2,3),keepdims=True);sd=x[tr,:2].std((0,2,3),keepdims=True);assert (sd>0).all()
    return torch.from_numpy((x[:,:2]-mu)/sd),mu,sd

def red_sar():
    from torchgeo.models import resnet50,ResNet50_Weights
    m=resnet50(weights=ResNet50_Weights.SENTINEL1_ALL_MOCO)
    if hasattr(m,'reset_classifier'):m.reset_classifier(0)
    else:m.fc=nn.Identity()
    return m

class Regresor(nn.Module):
    def __init__(self,backbone):
        super().__init__();self.backbone=backbone;self.backbone.requires_grad_(False);self.head=nn.Linear(2048,1)
    def forward(self,x):return self.head(self.backbone(x)).squeeze(1)
    def train(self,mode=True):super().train(mode);self.backbone.eval();return self

def latency(fn,x,device='cpu',n=100):
    def sync():
        if str(device).startswith('cuda'):torch.cuda.synchronize()
    for _ in range(20):fn(x)
    times=[]
    for _ in range(n):
        sync();t=time.perf_counter();fn(x);sync();times.append((time.perf_counter()-t)*1000)
    q=np.percentile(times,[25,50,75]);return dict(mediana_ms=float(q[1]),ric_ms=float(q[2]-q[0]),q1_ms=float(q[0]),q3_ms=float(q[2]))

@torch.no_grad()
def comparar(xraw,x,y,part,device):
    from torchvision import models
    tr,va,te=part;lim=np.percentile(xraw[tr],[1,99],axis=(0,2,3));im=np.clip((xraw-lim[0,:,None,None])/np.maximum(lim[1,:,None,None]-lim[0,:,None,None],1e-6),0,1).astype('float32');im=torch.from_numpy(im);im=(im-torch.tensor([.485,.456,.406])[None,:,None,None])/torch.tensor([.229,.224,.225])[None,:,None,None]
    r18=models.resnet18(weights=models.ResNet18_Weights.DEFAULT);r18.fc=nn.Identity();eff=models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.DEFAULT);eff.classifier=nn.Identity();rows=[];sar=None;ridge=None
    for name,m,t,depth in [('ResNet18',r18,im,'18'),('EfficientNetB0',eff,im,'7 etapas MBConv'),('ResNet50 SAR',red_sar(),x,'50')]:
        m.requires_grad_(False).to(device).eval();F=torch.cat([m(t[i:i+16].to(device)).cpu() for i in range(0,len(t),16)]).numpy();sc=StandardScaler().fit(F[tr]);Fs=sc.transform(F);cands=[]
        for a in [1,10,100,1000,10000]:
            r=Ridge(alpha=a).fit(Fs[tr],y[tr]);cands.append((mean_absolute_error(y[va],r.predict(Fs[va])),a,r))
        mv,a,r=min(cands,key=lambda v:v[0]);row={'modelo':name,'profundidad':depth,'parametros_backbone':sum(p.numel() for p in m.parameters()),'parametros_entrenables_backbone':0,'parametros_cabeza':F.shape[1]+1,'alpha':a,'mae_val':mv,'mae_prueba':mean_absolute_error(y[te],r.predict(Fs[te]))};row.update({'gpu_'+k:v for k,v in latency(m,t[va[:1]].to(device),device).items()} if device.type=='cuda' else {});m.cpu();row.update({'cpu_'+k:v for k,v in latency(m,t[va[:1]],'cpu').items()});rows.append(row)
        if name=='ResNet50 SAR':
            sar=m;ridge=Regresor(copy.deepcopy(m));ridge.head.weight.copy_(torch.tensor(r.coef_/sc.scale_,dtype=torch.float32)[None]);ridge.head.bias.copy_(torch.tensor([r.intercept_-(r.coef_*sc.mean_/sc.scale_).sum()],dtype=torch.float32))
    return pd.DataFrame(rows),sar,ridge

def entrenar(backbone,x,y,part,device,out,amp,epocas=8,interrumpir=3):
    tr,va,_=part;out=Path(out);out.mkdir(parents=True,exist_ok=True);torch.manual_seed(42);m=Regresor(copy.deepcopy(backbone)).to(device);opt=torch.optim.AdamW(m.head.parameters(),lr=.001);sc=torch.amp.GradScaler('cuda',enabled=amp);print('GradScaler activo:',sc.is_enabled());hist=[];best=float('inf');picos=[]
    def save(path,st):torch.save(st,path)
    for ep in range(1,epocas+1):
        if ep==interrumpir+1:
            del m,opt,sc;m=Regresor(copy.deepcopy(backbone)).to(device);opt=torch.optim.AdamW(m.head.parameters(),lr=.001);sc=torch.amp.GradScaler('cuda',enabled=amp);ck=torch.load(out/'ultimo.pt',map_location=device,weights_only=True);m.load_state_dict(ck['modelo']);opt.load_state_dict(ck['optimizador']);sc.load_state_dict(ck['scaler']);hist=ck['historial'];best=ck['mejor_val'];assert ck['epoca']+1==ep;print('REANUDADO desde época',ep,'historial',len(hist))
        torch.manual_seed(42+ep);dl=DataLoader(TensorDataset(x[tr],torch.from_numpy(y[tr])),batch_size=16,shuffle=True);m.train();losses=[]
        if device.type=='cuda':torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats()
        t=time.perf_counter()
        for xb,yb in dl:
            xb,yb=xb.to(device),yb.to(device);opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type,dtype=torch.float16,enabled=amp):p=m(xb);loss=nn.functional.mse_loss(p.float(),yb)
            sc.scale(loss).backward();sc.step(opt);sc.update();losses.append(loss.item())
        if device.type=='cuda':torch.cuda.synchronize();picos.append(torch.cuda.max_memory_allocated())
        elapsed=time.perf_counter()-t;m.eval()
        with torch.no_grad():p=torch.cat([m(x[i:min(i+16,va[-1]+1)].to(device)).cpu() for i in range(va[0],va[-1]+1,16)]).numpy()
        v=float(np.mean((p-y[va])**2));hist.append(dict(epoca=ep,mse_train=float(np.mean(losses)),mse_val=v,mae_val=float(np.abs(p-y[va]).mean()),segundos=elapsed));improve=v<best;best=min(best,v);st=dict(epoca=ep,mejor_val=best,modelo=m.state_dict(),optimizador=opt.state_dict(),scaler=sc.state_dict(),historial=hist);save(out/'ultimo.pt',st)
        if improve:save(out/'mejor.pt',st)
    m.load_state_dict(torch.load(out/'mejor.pt',map_location=device,weights_only=True)['modelo']);df=pd.DataFrame(hist);df.to_csv(out/'historial.csv',index=False);print(df.to_string(index=False));return m.cpu().eval(),df,(max(picos)/1e6 if picos else None)

def clase(y):return np.where(y<-4,0,np.where(y>4,2,1))

def exportar(m,x,y,part,out):
    import onnx,onnxruntime as ort
    from onnxruntime.quantization import quantize_static,CalibrationDataReader,QuantFormat,QuantType
    out=Path(out);out.mkdir(parents=True,exist_ok=True);tr,va,te=part;m.cpu().eval();torch.set_num_threads(1);torch.save(m.state_dict(),out/'visual.pth');fp=out/'visual_fp32.onnx';q=out/'visual_int8.onnx';
    with tempfile.TemporaryDirectory() as td:
        pth=Path(td)/'visual.pth';shutil.copy2(out/'visual.pth',pth);reloaded=copy.deepcopy(m);reloaded.load_state_dict(torch.load(pth,map_location='cpu',weights_only=True));reloaded.eval()
        with torch.no_grad():assert torch.allclose(m(x[va[:8]]),reloaded(x[va[:8]]),atol=1e-4,rtol=0)
    try:
        torch.onnx.export(m,(x[va[:2]],),str(fp),input_names=['sar'],output_names=['cambio_cm'],dynamic_shapes=({0:torch.export.Dim('lote')},),external_data=False,dynamo=True)
    except Exception as e:
        print('Exportador moderno falló:',repr(e));print('Alternativa heredada, documentada');torch.onnx.export(m,x[va[:2]],str(fp),input_names=['sar'],output_names=['cambio_cm'],dynamic_axes={'sar':{0:'lote'},'cambio_cm':{0:'lote'}},opset_version=17,dynamo=False)
    class Reader(CalibrationDataReader):
        def __init__(self):self.rewind()
        def rewind(self):self.it=iter([{'sar':x[i:i+1].numpy()} for i in tr[np.linspace(0,len(tr)-1,50,dtype=int)]])
        def get_next(self):return next(self.it,None)
    quantize_static(str(fp),str(q),Reader(),quant_format=QuantFormat.QDQ,per_channel=True,activation_type=QuantType.QUInt8,weight_type=QuantType.QInt8)
    opt=ort.SessionOptions();opt.intra_op_num_threads=1;opt.inter_op_num_threads=1;rows=[];ref=None
    with tempfile.TemporaryDirectory() as td:
        for p in [fp,q]:
            g=onnx.load(str(p),load_external_data=False);assert not any(t.data_location==onnx.TensorProto.EXTERNAL for t in g.graph.initializer);onnx.checker.check_model(g);ops=Counter(n.op_type for n in g.graph.node);print(p.name,dict(ops));producers={o:n for n in g.graph.node for o in n.output};qconv=sum(n.op_type=='Conv' and any(producers.get(i) is not None and producers[i].op_type=='DequantizeLinear' for i in n.input[:2]) for n in g.graph.node);print('Conv con entrada QDQ:',qconv);assert p==fp or qconv>0 or ops['QLinearConv']>0 or ops['ConvInteger']>0
            target=Path(td)/p.name;shutil.copy2(p,target);s=ort.InferenceSession(str(target),opt,providers=['CPUExecutionProvider']);fn=lambda a:s.run(None,{'sar':a.numpy()})[0].reshape(-1)
            with torch.no_grad():pt=m(x[va[:8]]).numpy()
            if p==fp:assert np.allclose(fn(x[va[:8]]),pt,atol=1e-4,rtol=0),float(np.max(abs(fn(x[va[:8]])-pt)))
            pred=fn(x[te]);real=y[te];c=clase(pred);r=clase(real);ref=pred if ref is None else ref;row=dict(formato=p.name,MB=p.stat().st_size/1e6,MAE_cm=mean_absolute_error(real,pred),F1_macro=f1_score(r,c,labels=[0,1,2],average='macro',zero_division=0),accuracy=accuracy_score(r,c),recall_sube=recall_score(r==2,c==2,zero_division=0),error_max_vs_fp32_cm=float(abs(pred-ref).max()),coincidencia_clase=float((c==clase(ref)).mean()),equipo=platform.processor() or platform.machine(),motor='ONNX Runtime CPU',hilos=1,conv_qdq=qconv);row.update(latency(fn,x[va[:1]]));rows.append(row)
    df=pd.DataFrame(rows);df.to_csv(out/'edge.csv',index=False);print(df.to_string(index=False));print('Tolerancias predefinidas: +1 cm MAE, -0.05 F1, -0.05 recall sube y acuerdo >= 0.95; no certifican seguridad.');a,b=rows;print('Cumple tolerancias:',b['MAE_cm']-a['MAE_cm']<=1 and b['F1_macro']-a['F1_macro']>=-.05 and b['recall_sube']-a['recall_sube']>=-.05 and b['coincidencia_clase']>=.95);return df
