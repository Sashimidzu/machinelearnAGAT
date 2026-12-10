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
x=np.linspace(1,10,30); a0=2.5; y=a0*x+rng.normal(0,1,len(x))
a=np.linalg.lstsq(x[:,None],y,rcond=None)[0][0]
print('Истинный a:',a0,'МНК:',a,'MSE:',np.mean((y-a*x)**2))
plt.scatter(x,y); plt.plot(x,a*x); plt.xlabel('x'); plt.ylabel('y'); save()
