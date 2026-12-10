import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from cycler import cycler
plt.rcParams['axes.prop_cycle'] = cycler(color=['#536d82', '#9a795d', '#74866c', '#777777', '#88778b'])
rng = np.random.default_rng(42)
def save(name='result'):
    plt.tight_layout()
    plt.savefig(Path(__file__).with_name(Path(__file__).stem+'_'+name+'.png'), dpi=150)
    plt.close()
X0=np.array([8.,6.]); Sigma=np.array([[.8,.15],[.15,.5]])
X=X0+rng.multivariate_normal([0,0],Sigma)
def angle(x): return np.arctan2(x[...,1],x[...,0])
def wrap(x): return (x+np.pi)%(2*np.pi)-np.pi
def grad(x): return np.array([-x[1],x[0]])/(x@x)
p=angle(X); var=grad(X)@Sigma@grad(X)
q=angle(X0)+rng.normal(0,.08); vq=.08**2
fused=wrap(p+var/(var+vq)*wrap(q-p))

import sympy as sp
x,y=sp.symbols('x y',real=True); theta=sp.atan2(y,x)
print('Градиент:',[sp.diff(theta,v) for v in (x,y)])
P=angle(X0+rng.multivariate_normal([0,0],Sigma,10000)); E=wrap(P-angle(X0))
print('Пеленг (град):',np.degrees(p),'Дисперсия:',var,'Монте-Карло:',E.var(),'Смещение:',E.mean())
plt.hist(np.degrees(E),bins=40); plt.xlabel('Ошибка пеленга, градусы'); save()
