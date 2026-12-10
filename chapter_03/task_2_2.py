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
# Единая матрица Y для главы 3: два различных подпространства.
A=np.array([[1,.8,0,0,.2],[0,.2,1,.7,0]])
B=np.array([[0,0,.1,1,.8],[.8,-1,0,0,.3]])
Y=np.vstack([rng.normal(size=(500,2))@A,rng.normal(size=(500,2))@B])+rng.normal(0,.06,(1000,5))
def lr_distance(z,X,k):
    _,_,Rt=np.linalg.svd(X,full_matrices=False)
    R=Rt[:k].T
    return np.linalg.norm(z-R@(R.T@z))

z=Y[300]; d=[lr_distance(z,X,2) for X in (Y[:200],Y[-200:])]
print('Z:',z); print('Расстояния:',d,'Класс:',np.argmin(d)+1)
