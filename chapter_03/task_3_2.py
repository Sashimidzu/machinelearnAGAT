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

X=Y[:20]; U,s,Vt=np.linalg.svd(X,full_matrices=False)
P=(Vt.T*np.where(s>1e-15*s.max(),1/s,0))@U.T
print('Совпадение:',np.allclose(P,np.linalg.pinv(X)))
A=np.array([[1,1],[2,-1],[1,-2.]]) ; b=np.array([3,1,-1.5])
z=np.linalg.pinv(A)@b; print('Решение:',z,'Невязка:',np.linalg.norm(A@z-b))
x=np.linspace(-1,4,150)
for i,(a,c) in enumerate(A): plt.plot(x,(b[i]-a*x)/c,label=f'Прямая {i+1}')
plt.scatter(*z,color='black',label='МНК'); plt.xlabel('x1'); plt.ylabel('x2'); plt.legend(); save()
