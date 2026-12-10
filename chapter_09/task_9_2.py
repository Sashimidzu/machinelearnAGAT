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
from sklearn.linear_model import LinearRegression
t=np.arange(110)*.1; y=np.sin(np.pi*t); X=np.column_stack([y[:98],y[1:99]]); target=y[2:100]
m=LinearRegression().fit(X,target); hist=list(y[:100]); pred=[]
for _ in range(10):
    v=m.predict([hist[-2:]])[0]; pred.append(v); hist.append(v)
print('Коэффициенты:',m.coef_,'RMSE:',np.sqrt(np.mean((np.array(pred)-y[100:])**2)))
plt.plot(t[85:],y[85:],label='Факт'); plt.plot(t[100:],pred,'--',label='Прогноз'); plt.legend(); save()
