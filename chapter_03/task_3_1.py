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

X=Y[:20]; P=np.linalg.pinv(X)
for left,right in [(X@P@X,X),(P@X@P,P),((X@P).T,X@P),((P@X).T,P@X)]:
    print(np.allclose(left,right),'норма ошибки:',np.linalg.norm(left-right))
