"""Reproducción del defecto identificado durante la asistencia del 2 de diciembre de 2026."""
import numpy as np
# Fragmento literal inicialmente generado por ChatGPT:
# x[i:i+16].to(device)).cpu() for i in range(va[0],va[-1]+1,16)
x=np.arange(263);va=np.arange(184,223)
original=np.concatenate([x[i:i+16] for i in range(va[0],va[-1]+1,16)])
corregido=np.concatenate([x[i:min(i+16,va[-1]+1)] for i in range(va[0],va[-1]+1,16)])
print('Original:',len(original),'esperados:',len(va),'indices de prueba leidos:',original[original>va[-1]].tolist())
print('Corregido:',len(corregido),'esperados:',len(va),'coincide:',np.array_equal(corregido,va));assert np.array_equal(corregido,va)
