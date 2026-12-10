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
# Синтетический пятикомпонентный эталонный ряд.
t=np.arange(1000); H=np.column_stack([np.sin(t/13),np.cos(t/27),np.sin(t/45)])
Y=H@np.array([[1,.8,.2,-.4,.7],[.1,.5,1,.6,-.5],[.4,-.2,.3,1,.5]])+rng.normal(0,.035,(1000,5))
def predict(Y,r,end=400):
    n=200+r
    # 200+r пар: X(t) и Y(t+r), без доступа к будущему тесту.
    X=Y[end-r-n:end-r]; y=Y[end-n:end]
    Z=np.column_stack([X,y]); C=np.cov(Z,rowvar=False)
    m=X.shape[1]; Cxx=C[:m,:m]; Cxy=C[:m,m:]
    B=np.linalg.pinv(Cxx)@Cxy
    ay=y[-20:].mean(0); ax=X[-20:].mean(0)
    return ay+(Y[end-r:end]-ax)@B
def projections(X,threshold=.9):
    mu=X.mean(0); _,s,Rt=np.linalg.svd(X-mu,full_matrices=False)
    energy=np.cumsum(s*s)/np.sum(s*s); k=np.searchsorted(energy,threshold,side='right')+1
    return mu,Rt[:k].T,energy

r=15; mu,R,energy=projections(Y[:400]); P=(Y-mu)@R
p=predict(P,r)@R.T+mu; direct=predict(Y,r); actual=Y[400:400+r]
print('k:',R.shape[1],'RMSE проекции:',np.sqrt(np.mean((p-actual)**2)),'RMSE прямой:',np.sqrt(np.mean((direct-actual)**2)))
fig,axes=plt.subplots(5,1,figsize=(8,9),sharex=True)
for i,ax in enumerate(axes): ax.plot(actual[:,i]); ax.plot(p[:,i],'--'); ax.set_ylabel(f'Y{i+1}')
axes[0].legend(['Факт','Прогноз SVD']); save()
