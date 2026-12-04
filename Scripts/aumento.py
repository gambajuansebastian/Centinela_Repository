"""Ensayo corto de aumento geométrico común a VV y VH; brillo fuerte descartado."""
import copy
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import TensorDataset,DataLoader
from torchvision.transforms import functional as TF
from Scripts.visual import Regresor,clase
from sklearn.metrics import f1_score,accuracy_score

def aumentar(x):
    # La misma geometría para ambos canales. Desplazamiento y rotación pequeños.
    return TF.affine(x,angle=float(torch.empty(1).uniform_(-5,5)),translate=[int(torch.randint(-4,5,(1,))),int(torch.randint(-4,5,(1,)))],scale=float(torch.empty(1).uniform_(.97,1.03)),shear=[0.,0.],interpolation=TF.InterpolationMode.BILINEAR,fill=0.)

def ensayo(backbone,x,y,part,device):
    import matplotlib.pyplot as plt
    tr,va,_=part;fig,ax=plt.subplots(3,3,figsize=(8,8));torch.manual_seed(42)
    for i in range(3):
        for j,v in enumerate([x[tr[i]],aumentar(x[tr[i]]),aumentar(x[tr[i]])]):ax[i,j].imshow(v[0],cmap='gray');ax[i,j].set_title('Original' if j==0 else 'Aumento');ax[i,j].axis('off')
    plt.tight_layout();plt.show();rows=[]
    for modo in ['original','aumento','mixup']:
        for seed in [0,1,2]:
            torch.manual_seed(seed);rng=np.random.default_rng(seed);m=Regresor(copy.deepcopy(backbone)).to(device);opt=torch.optim.AdamW(m.head.parameters(),lr=.001);dl=DataLoader(TensorDataset(x[tr],torch.from_numpy(y[tr])),batch_size=16,shuffle=True)
            for ep in range(5):
                m.train()
                for a,b in dl:
                    if modo!='original':a=torch.stack([aumentar(v) for v in a])
                    if modo=='mixup':lam=float(rng.beta(.2,.2));ix=torch.randperm(len(a));a=lam*a+(1-lam)*a[ix];b=lam*b+(1-lam)*b[ix]
                    a,b=a.to(device),b.to(device);opt.zero_grad();loss=nn.functional.mse_loss(m(a),b);loss.backward();opt.step()
                m.eval()
                with torch.no_grad():p=torch.cat([m(x[i:min(i+16,va[-1]+1)].to(device)).cpu() for i in range(va[0],va[-1]+1,16)]).numpy()
                rows.append(dict(modo=modo,semilla=seed,epoca=ep+1,MAE_val=float(abs(p-y[va]).mean()),exactitud=accuracy_score(clase(y[va]),clase(p)),F1_macro=f1_score(clase(y[va]),clase(p),labels=[0,1,2],average='macro',zero_division=0)))
    return pd.DataFrame(rows)
