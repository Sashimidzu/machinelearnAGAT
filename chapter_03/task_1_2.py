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

def power_svd(X):
    C=X.T@X; V=[]; values=[]
    for _ in range(X.shape[1]):
        v=rng.normal(size=X.shape[1]); v/=np.linalg.norm(v)
        for step in range(10000):
            w=C@v
            for q in V: w-=q*(q@w)
            w/=np.linalg.norm(w)
            if min(np.linalg.norm(w-v),np.linalg.norm(w+v))<1e-12:
                v=w; break
            v=w
        V.append(v); values.append(np.linalg.norm(X@v))
    R=np.array(V).T; s=np.array(values); L=X@R/s
    return L,s,R.T
L,s,Rt=power_svd(Y); U,ref,Vt=np.linalg.svd(Y,full_matrices=False)
print('Степенной метод:',s); print('NumPy:',ref)
print('Значения совпадают:',np.allclose(s,ref)); print('Восстановление:',np.allclose(Y,(L*s)@Rt))
print('Ошибка нормы:',np.linalg.norm(Y-(L*s)@Rt))
