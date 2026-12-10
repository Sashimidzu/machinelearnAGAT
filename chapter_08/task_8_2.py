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
from sklearn.datasets import make_blobs
from sklearn.model_selection import train_test_split
X,y=make_blobs(n_samples=400,centers=[[-1.2,-1],[1.2,1]],cluster_std=.85,random_state=42)
a,b,c,d=train_test_split(X,y,test_size=.3,random_state=42,stratify=y)
w=np.zeros(2); bias=0.; states=[]; errors=[]
for epoch in range(30):
    for i in rng.permutation(len(a)):
        err=c[i]-int(a[i]@w+bias>=0); w+=.05*err*a[i]; bias+=.05*err
    states.append((w.copy(),bias)); errors.append(np.mean((a@w+bias>=0)!=c))

from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
m=LinearDiscriminantAnalysis().fit(a,c)
print('LDA:',m.score(b,d),'Персептрон:',np.mean((b@w+bias>=0)==d))
plt.scatter(*b.T,c=d,cmap='cividis',s=15); x=np.linspace(-4,4,100)
for v,h,name in [(w,bias,'Персептрон'),(m.coef_[0],m.intercept_[0],'LDA')]: plt.plot(x,-(v[0]*x+h)/v[1],label=name)
plt.ylim(-4,4); plt.legend(); save()
