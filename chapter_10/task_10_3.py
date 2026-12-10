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
def decode(p):
    return np.array([-2+4*int(''.join(map(str,p[i:i+16])),2)/65535 for i in (0,16)])
def loss(p):
    x,y=decode(p); return (1-x)**2+100*(y-x*x)**2
def make(): return rng.integers(0,2,32).tolist()
def mate(a,b):
    if tools: tools.cxOnePoint(a,b)
    else:
        k=int(rng.integers(1,len(a))); a[k:],b[k:]=b[k:],a[k:]
def mutate(p):
    if tools: tools.mutFlipBit(p,indpb=.05)
    else:
        for i in range(len(p)):
            if rng.random()<.05: p[i]=1-p[i]

for strategy in ['roulette','tournament']:
    histories=[]
    for seed in range(5):
        rng=np.random.default_rng(seed); random.seed(seed); _,_,h=optimize(make,loss,mate,mutate,strategy); histories.append(h)
    median=np.median(histories,axis=0); print(strategy,'медиана финала:',median[-1]); plt.semilogy(np.maximum(median,1e-14),label=strategy)
plt.xlabel('Поколение'); plt.ylabel('Медиана лучшего f'); plt.legend(); save()
