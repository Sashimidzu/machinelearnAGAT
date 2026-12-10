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
centers=[[-3,0],[2,3],[3,-3]]
covs=[[[1,.3],[.3,.7]],[[.8,-.25],[-.25,1.1]],[[.6,0],[0,1.2]]]
X=np.vstack([rng.multivariate_normal(c,v,100) for c,v in zip(centers,covs)])
y=np.repeat(np.arange(3),100)

for i in range(3):
    print(i,'центр:',X[y==i].mean(0),'ковариация:',np.cov(X[y==i].T))
    plt.scatter(*X[y==i].T,s=14,label=f'Группа {i+1}')
plt.legend(); plt.xlabel('x1'); plt.ylabel('x2'); save()
