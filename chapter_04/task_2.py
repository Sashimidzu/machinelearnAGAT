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
from scipy.spatial.distance import squareform
C=np.corrcoef(X); D=np.clip(1-C,0,2); np.fill_diagonal(D,0)
def sign_distance(X):
    S=np.sign(np.diff(X,axis=1)); return np.mean(S[:,None,:]!=S[None,:,:],axis=2)
fig,axes=plt.subplots(1,2,figsize=(9,4))
for ax,d,name in zip(axes,[D,sign_distance(X)],['Корреляция','Знаки приращений']):
    Z=linkage(squareform(d,checks=False),'average'); print(name,fcluster(Z,3,criterion='maxclust')); dendrogram(Z,ax=ax); ax.set_title(name)
save()
