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

Y1,Y2=Y[:200],Y[-200:]
for i,X in enumerate([Y1,Y2],1):
    L,s,Rt=np.linalg.svd(X,full_matrices=False)
    print(i,L.shape,s.shape,Rt.shape,'s:',s,'check:',np.allclose(X,(L*s)@Rt))
    plt.plot(range(1,6),s,'o-',label=f'Y{i}')
plt.xlabel('Номер компоненты'); plt.ylabel('Сингулярное значение'); plt.legend(); save()
