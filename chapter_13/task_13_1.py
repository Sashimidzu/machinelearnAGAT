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
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
M=[2,40,200,1000]; scores=[]
for seed in range(20):
    X=rng.normal(size=(100,1000)); y=(X[:,0]+X[:,1]+rng.normal(0,.5,100)>0).astype(int); a,b,c,d=train_test_split(X,y,test_size=.4,random_state=seed,stratify=y)
    scores.append([LogisticRegression(max_iter=1000).fit(a[:,:m],c).score(b[:,:m],d) for m in M])
s=np.array(scores); print('Средние:',s.mean(0),'Стандартные отклонения:',s.std(0)); plt.errorbar(M,s.mean(0),yerr=s.std(0),fmt='o-'); plt.xscale('log'); plt.xticks(M,M); plt.xlabel('Число признаков'); plt.ylabel('Accuracy'); save()
