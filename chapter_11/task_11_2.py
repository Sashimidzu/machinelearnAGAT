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
import random
random.seed(42)
try:
    from deap import tools
except ImportError:
    tools=None
    print('DEAP отсутствует: ручные операторы')
def optimize(make,loss,mate,mutate,strategy='roulette',gens=100,size=60):
    pop=[make() for _ in range(size)]; history=[]; best=None; bestval=np.inf
    for g in range(gens+1):
        scores=np.array([loss(p) for p in pop]); j=int(scores.argmin())
        if scores[j]<bestval: bestval=float(scores[j]); best=pop[j][:]
        history.append(bestval)
        if g==gens: break
        weights=1/(1+scores)
        if tools:
            from deap import base,creator
            if not hasattr(creator,'LabFitness'): creator.create('LabFitness',base.Fitness,weights=(1.,))
            if not hasattr(creator,'LabIndividual'): creator.create('LabIndividual',list,fitness=creator.LabFitness)
            pool=[creator.LabIndividual(p) for p in pop]
            for p,w in zip(pool,weights): p.fitness.values=(float(w),)
            chosen=tools.selRoulette(pool,size-1) if strategy=='roulette' else tools.selTournament(pool,size-1,tournsize=3)
            new=[list(p) for p in chosen]
        else:
            idx=rng.choice(size,size-1,p=weights/weights.sum()) if strategy=='roulette' else [min(rng.integers(size,size=3),key=lambda j:scores[j]) for _ in range(size-1)]
            new=[pop[i][:] for i in idx]
        for i in range(0,len(new)-1,2):
            if rng.random()<.8: mate(new[i],new[i+1])
        for p in new:
            if rng.random()<.35: mutate(p)
        pop=[best[:]]+new
    return best,bestval,history

from sklearn.datasets import make_moons
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from scipy.special import expit
X,y=make_moons(n_samples=400,noise=.15,random_state=42); a,b,c,d=train_test_split(X,y,test_size=.3,random_state=42,stratify=y)
def pred(p,X):
    p=np.asarray(p); h=np.tanh(X@p[:10].reshape(2,5)+p[10:15]); return expit(h@p[15:20]+p[20])
def loss(p):
    q=np.clip(pred(p,a),1e-12,1-1e-12); return -np.mean(c*np.log(q)+(1-c)*np.log(1-q))
def make(): return rng.normal(size=21).tolist()
def mate(a,b):
    if tools: tools.cxBlend(a,b,.3)
    else:
        k=rng.uniform(-.3,1.3,21); aa=np.array(a); bb=np.array(b); a[:]=(k*aa+(1-k)*bb).tolist(); b[:]=(k*bb+(1-k)*aa).tolist()
def mutate(p):
    if tools: tools.mutGaussian(p,0,.4,.2)
    else:
        for i in range(len(p)):
            if rng.random()<.2: p[i]+=rng.normal(0,.4)
p,v,h=optimize(make,loss,mate,mutate,'tournament',gens=160)
m=MLPClassifier(hidden_layer_sizes=(5,),activation='tanh',solver='lbfgs',alpha=0,max_iter=1500,random_state=42).fit(a,c)
print('ГА accuracy:',np.mean((pred(p,b)>=.5)==d),'MLP accuracy:',m.score(b,d),'ГА logloss:',v)
plt.plot(h); plt.xlabel('Поколение'); plt.ylabel('Log loss'); save()
