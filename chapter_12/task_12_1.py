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

pos=nx.circular_layout(G); plt.figure(figsize=(8,5)); nx.draw(G,pos,with_labels=True,node_size=1900,node_color=['#b5c5d0']*3+['#ddd2c5']*3+['#b9c9b4']*2,font_size=9); nx.draw_networkx_edge_labels(G,pos,edge_labels=nx.get_edge_attributes(G,'weight'),font_size=8); save()
print('Факторы:',nodes); print(A)
