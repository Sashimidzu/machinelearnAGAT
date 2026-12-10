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
from scipy.interpolate import Rbf
from time import perf_counter
x=np.linspace(0,6,20); y=np.sin(x); z=np.linspace(0,6,1000)
start=perf_counter(); W=np.exp(-.5*((z[:,None]-x)/.22)**2); p=W@y/W.sum(1); t1=perf_counter()-start
start=perf_counter(); model=Rbf(x,y,function='gaussian',epsilon=.4); q=model(z); t2=perf_counter()-start
for name,v,t in [('GRNN',p,t1),('RBF',q,t2)]: print(name,'RMSE:',np.sqrt(np.mean((v-np.sin(z))**2)),'сек:',t)
plt.scatter(x,y,s=18); plt.plot(z,p,label='GRNN'); plt.plot(z,q,'--',label='RBF'); plt.legend(); save()
