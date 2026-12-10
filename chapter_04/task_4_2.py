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
centers=[[-3,0],[2,3],[3,-3]]
covs=[[[1,.3],[.3,.7]],[[.8,-.25],[-.25,1.1]],[[.6,0],[0,1.2]]]
X=np.vstack([rng.multivariate_normal(c,v,100) for c,v in zip(centers,covs)])
y=np.repeat(np.arange(3),100)

from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score,silhouette_score
from scipy.cluster.hierarchy import linkage,fcluster,dendrogram
km=KMeans(n_clusters=3,n_init=10,random_state=42).fit_predict(X)
Z=linkage(X,method='ward'); hc=fcluster(Z,3,criterion='maxclust')
for name,p in [('KMeans',km),('Ward',hc)]: print(name,'ARI:',adjusted_rand_score(y,p),'Silhouette:',silhouette_score(X,p))
plt.figure(figsize=(8,4)); dendrogram(Z,truncate_mode='lastp',p=20); plt.ylabel('Расстояние'); save()
