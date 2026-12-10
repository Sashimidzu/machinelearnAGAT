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
from scipy.spatial import ConvexHull
from sklearn.svm import SVC
A=rng.multivariate_normal([1,3.5],[[.5,.1],[.1,.6]],100)
B=rng.multivariate_normal([-1,-3.5],[[.6,-.1],[-.1,.5]],100)
hA,hB=ConvexHull(A),ConvexHull(B)
P=np.vstack([A[hA.vertices],B[hB.vertices]]); y=np.repeat([1,-1],[len(hA.vertices),len(hB.vertices)])

model=SVC(kernel='linear',C=1e5,tol=1e-10).fit(P,y); w=model.coef_[0]; b=model.intercept_[0]
for X,h in [(A,hA),(B,hB)]:
    plt.scatter(*X.T,s=13); Q=X[np.r_[h.vertices,h.vertices[0]]]; plt.plot(*Q.T)
x=np.linspace(-4,4,100)
for level in [-1,0,1]: plt.plot(x,(level-b-w[0]*x)/w[1],color='gray',linestyle='-' if level==0 else '--')
plt.scatter(*model.support_vectors_.T,facecolors='none',edgecolors='black',s=90,label='Опорные векторы'); plt.legend(); plt.xlabel('x1'); plt.ylabel('x2'); save()
