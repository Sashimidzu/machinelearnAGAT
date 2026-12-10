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
nodes=['Время','Мотивация','Сон','Стресс','Посещаемость','Знания','Оценки','Нагрузка']
edges=[(0,5,.7),(1,0,.8),(2,5,.6),(3,2,-.6),(4,5,.7),(5,6,.9),(7,3,.8),(7,0,-.4),(6,1,.3),(3,5,-.5)]
G=nx.DiGraph(); G.add_nodes_from(nodes)
G.add_weighted_edges_from((nodes[i],nodes[j],w) for i,j,w in edges)
A=nx.to_numpy_array(G,nodelist=nodes)
np.save(Path(__file__).with_name('adjacency.npy'),A)
print('Факторы:',nodes); print(A)
plt.figure(figsize=(8,5)); pos=nx.circular_layout(G)
nx.draw(G,pos,with_labels=True,node_color='#d9e0e5',node_size=1900,font_size=9,arrows=True,edge_color=['#536d82' if d['weight']>0 else '#9a795d' for _,_,d in G.edges(data=True)])
nx.draw_networkx_edge_labels(G,pos,edge_labels=nx.get_edge_attributes(G,'weight'),font_size=8)
save()
