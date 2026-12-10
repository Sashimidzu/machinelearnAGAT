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
for d in [100,500,1000]:
    vals=[]
    for _ in range(200):
        X=rng.normal(size=(100,d)); X-=X.mean(0); X/=np.linalg.norm(X,axis=0); vals.append(np.max(X[:,0]@X[:,1:]))
    print(d,'средний максимум:',np.mean(vals),'95% квантиль:',np.quantile(vals,.95)); plt.hist(vals,bins=np.linspace(.15,.55,25),alpha=.45,label=str(d))
plt.xlabel('Максимальная корреляция'); plt.ylabel('Частота'); plt.legend(); save()
