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

C=rng.uniform(0,10,(10,2)); D=np.linalg.norm(C[:,None]-C[None,:],axis=2)
def make(): return rng.permutation(10).tolist()
def loss(p): return D[p,np.roll(p,-1)].sum()
def mate(a,b):
    if tools: tools.cxOrdered(a,b); return
    i,j=sorted(rng.choice(10,2,replace=False)); aa=a[:]; bb=b[:]
    for child,parent,other in [(a,aa,bb),(b,bb,aa)]:
        seg=parent[i:j+1]; rest=[v for v in other[j+1:]+other[:j+1] if v not in seg]; child[i:j+1]=seg
        for k,v in zip(list(range(j+1,10))+list(range(i)),rest): child[k]=v
def mutate(p):
    i,j=rng.choice(10,2,replace=False); p[i],p[j]=p[j],p[i]
p,v,h=optimize(make,loss,mate,mutate); rh=np.minimum.accumulate([min(loss(make()) for _ in range(60)) for _ in h])
print('Маршрут:',p,'ГА:',v,'Случайный:',rh[-1]); Q=C[p+[p[0]]]
plt.plot(*Q.T,'o-'); save('route')
plt.plot(h,label='ГА'); plt.plot(rh,label='Случайный поиск'); plt.legend(); save('convergence')
