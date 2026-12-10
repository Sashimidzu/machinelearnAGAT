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
import networkx as nx
nodes=['Инвестиции','ОТ','Дороги','Авто','Пробки','Выбросы','Доступность','Качество']
edges=[(0,1,.6),(0,2,.4),(1,3,-.4),(1,6,.5),(2,4,-.4),(3,4,.6),(3,5,.5),(4,6,-.5),(4,5,.4),(5,7,-.5),(6,7,.6),(4,7,-.3)]
G=nx.DiGraph(); G.add_nodes_from(nodes); G.add_weighted_edges_from((nodes[i],nodes[j],w) for i,j,w in edges); A=nx.to_numpy_array(G,nodelist=nodes)
def simulate(u,steps=10):
    p=np.zeros(8); x=np.zeros(8); hist=[x.copy()]
    for t in range(steps):
        p=A.T@p+u[t]; x=x+p; hist.append(x.copy())
    return np.array(hist)

u=np.zeros((10,8)); u[0,0]=1; h=simulate(u)
print('Цели по шагам:',h[:,6:]); plt.plot(h[:,6],label='Доступность'); plt.plot(h[:,7],label='Качество'); plt.xlabel('Шаг'); plt.legend(); save()
