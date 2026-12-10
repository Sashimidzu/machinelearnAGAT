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
x=np.linspace(1,10,30); y=2.5*x+rng.normal(0,1,len(x)); mu0=2.; v0=.25; sigma2=1.
v=1/(1/v0+x@x/sigma2); mu=v*(mu0/v0+x@y/sigma2)
print('МНК:',x@y/(x@x),'Апостериорное среднее:',mu,'Дисперсия:',v)
from scipy.stats import norm
a=np.linspace(1,3.2,400); plt.plot(a,norm.pdf(a,mu0,np.sqrt(v0)),label='Априорное'); plt.plot(a,norm.pdf(a,mu,np.sqrt(v)),label='Апостериорное'); plt.legend(); save()
