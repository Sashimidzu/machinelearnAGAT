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
from sklearn.linear_model import Perceptron
from sklearn.model_selection import train_test_split
X,y=make_blobs(n_samples=300,centers=[[-2,-2],[2,2]],cluster_std=.7,random_state=42); a,b,c,d=train_test_split(X,y,test_size=.3,random_state=42)
m=Perceptron(random_state=42,shuffle=False); errors=[]; test=[]
for ep in range(30):
    m.eta0=.3/(1+.1*ep); i=rng.permutation(len(a)); m.partial_fit(a[i],c[i],classes=[0,1]); errors.append(1-m.score(a,c)); test.append(1-m.score(b,d))
print('Устойчивое разделение:',next((i+1 for i in range(len(errors)-4) if max(errors[i:i+5])==0),None),'Accuracy:',1-test[-1])
plt.plot(range(1,31),errors,label='Обучение'); plt.plot(range(1,31),test,'--',label='Тест'); plt.legend(); plt.xlabel('Эпоха'); plt.ylabel('Доля ошибок'); save()
