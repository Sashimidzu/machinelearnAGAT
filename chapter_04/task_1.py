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
t=np.linspace(0,8,200)
latent=np.vstack([np.sin(t),np.cos(2*t),.15*t])
X=np.vstack([latent[i//4]+rng.normal(0,.07,len(t)) for i in range(10)])

from scipy.cluster.hierarchy import linkage,fcluster,dendrogram
S=(X-X.mean(1,keepdims=True))/X.std(1,keepdims=True)
Z=linkage(S,'ward'); print('Группы 2:',fcluster(Z,2,criterion='maxclust')); print('Группы 3:',fcluster(Z,3,criterion='maxclust'))
dendrogram(Z,labels=[str(i+1) for i in range(10)]); save()
