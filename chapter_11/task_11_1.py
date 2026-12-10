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
import torch
from torch import nn
torch.manual_seed(42); torch.set_num_threads(1)
x=np.sort(rng.uniform(-2,2,100)); y=np.sin(2*x)+.2*x*x; z=np.linspace(-2,2,300)
class ANFIS(nn.Module):
    def __init__(self):
        super().__init__(); self.c=nn.Parameter(torch.linspace(-2,2,4)); self.log_s=nn.Parameter(torch.zeros(4)); self.a=nn.Parameter(torch.zeros(4)); self.b=nn.Parameter(torch.zeros(4))
    def forward(self,x):
        w=torch.softmax(-.5*((x-self.c)/self.log_s.exp())**2,dim=1); return (w*(x*self.a+self.b)).sum(1,keepdim=True)
T=lambda x:torch.tensor(x[:,None],dtype=torch.float32)
for name,m in [('ANFIS',ANFIS()),('MLP',nn.Sequential(nn.Linear(1,5),nn.Tanh(),nn.Linear(5,1)))]:
    opt=torch.optim.Adam(m.parameters(),lr=.025)
    for ep in range(800):
        opt.zero_grad(); loss=((m(T(x))-T(y))**2).mean(); loss.backward(); opt.step()
    p=m(T(z)).detach().numpy().ravel(); print(name,'параметры:',sum(v.numel() for v in m.parameters()),'MSE:',np.mean((p-(np.sin(2*z)+.2*z*z))**2)); plt.plot(z,p,label=name)
plt.plot(z,np.sin(2*z)+.2*z*z,'k--',label='Истина'); plt.legend(); save()
