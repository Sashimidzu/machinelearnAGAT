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

r=10; n=200+r; end=400
X=Y[end-r-n:end-r]; y=Y[end-n:end,0]; Z=np.column_stack([X,y]); C=np.cov(Z,rowvar=False)
print('X:',X.shape,'Z:',Z.shape,'C:',C.shape)
print('Cxx:',C[:5,:5]); print('Cxy:',C[:5,5]); print('Cyy:',C[5,5]); print('ay:',y[-20:].mean())
p=predict(Y,r)[:,0]; print('Прогноз:',p); print('RMSE:',np.sqrt(np.mean((p-Y[end:end+r,0])**2)))
