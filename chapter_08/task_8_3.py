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
from sklearn.neural_network import MLPRegressor
from sklearn.metrics import mean_squared_error
x=np.sort(rng.uniform(-3,3,40)); f=lambda x:np.sin(x)*np.exp(-x*x); y=f(x)+rng.normal(0,.05,len(x)); z=np.linspace(-3,3,300)
plt.scatter(x,y,s=12); plt.plot(z,f(z),'k--',label='Истина')
for h in [4,16,64]:
    m=MLPRegressor(hidden_layer_sizes=(h,h),activation='tanh',solver='lbfgs',alpha=.001,max_iter=1500,random_state=42).fit(x[:,None],y)
    p=m.predict(z[:,None]); print(h,'train:',mean_squared_error(y,m.predict(x[:,None])),'test:',mean_squared_error(f(z),p)); plt.plot(z,p,label=str(h))
plt.legend(); save()
