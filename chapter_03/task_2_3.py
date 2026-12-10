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

indices=[250,300,450,550,650,750]
for k in (1,2,3):
    correct=0
    for i in indices:
        d=[lr_distance(Y[i],X,k) for X in (Y[:200],Y[-200:])]
        pred=np.argmin(d)+1; correct+=pred==(1 if i<500 else 2)
        print(f'k={k} i={i}: {d[0]:.4f}, {d[1]:.4f}, класс {pred}')
    print('Accuracy:',correct/len(indices))
