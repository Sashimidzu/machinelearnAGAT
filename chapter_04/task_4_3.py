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
from scipy.cluster.hierarchy import linkage,fcluster
from scipy.spatial import ConvexHull
fig,axes=plt.subplots(1,2,figsize=(9,4))
for ax,labels,name in zip(axes,[KMeans(n_clusters=3,n_init=10,random_state=42).fit_predict(X),fcluster(linkage(X,'ward'),3,criterion='maxclust')],['KMeans','Ward']):
    for k in np.unique(labels):
        P=X[labels==k]; h=ConvexHull(P); Q=P[np.r_[h.vertices,h.vertices[0]]]
        color=ax.scatter(*P.T,s=10).get_facecolor()[0]; ax.plot(*Q.T,color=color)
    ax.set_title(name); ax.set_xlabel('x1'); ax.set_ylabel('x2')
save()
