"""Mismo lote, entrada normalizada, CPU y pausa simulada para ambos frameworks."""
import time
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader,TensorDataset

def medir(x,y,tr):
    import tensorflow as tf
    tf.config.set_visible_devices([], 'GPU');a=x[tr].contiguous();b=torch.from_numpy(y[tr]);rows=[]
    for nombre,ds in [('base',DataLoader(TensorDataset(a,b),batch_size=16,shuffle=True,num_workers=0)),('optimizado',DataLoader(TensorDataset(a,b),batch_size=16,shuffle=True,num_workers=2,prefetch_factor=2,persistent_workers=True,pin_memory=False))]:
        for ep in range(3):
            t=time.perf_counter();n=0
            for xb,yb in ds:n+=len(xb);time.sleep(.02)
            assert n==len(a);rows.append(['PyTorch',nombre,ep+1,time.perf_counter()-t])
    base=tf.data.Dataset.from_tensor_slices((a.numpy(),b.numpy()));
    for nombre,ds in [('base',base.shuffle(len(a),seed=42).batch(16)),('optimizado',base.map(lambda u,v:(tf.identity(u),v),num_parallel_calls=tf.data.AUTOTUNE).cache().shuffle(len(a),seed=42).batch(16).prefetch(tf.data.AUTOTUNE))]:
        for ep in range(3):
            t=time.perf_counter();n=0
            for xb,yb in ds:n+=int(xb.shape[0]);time.sleep(.02)
            assert n==len(a);rows.append(['TensorFlow',nombre,ep+1,time.perf_counter()-t])
    return pd.DataFrame(rows,columns=['framework','configuracion','epoca','segundos'])
