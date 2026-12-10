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
rules=[({'посещение','практика'},'знания'),({'знания','зачёт'},'допуск')]
facts={'посещение','практика','зачёт'}
while True:
    new=facts|{out for cond,out in rules if cond<=facts}
    if new==facts: break
    facts=new
print('Допуск:', 'допуск' in facts,'Факты:',sorted(facts))
G=nx.DiGraph(); G.add_edges_from([('посещение','знания'),('практика','знания'),('знания','допуск'),('зачёт','допуск')])
print('Путь:',nx.shortest_path(G,'посещение','допуск'))
print('Предшественники:',sorted(nx.ancestors(G,'допуск')))
plt.figure(figsize=(7,4)); nx.draw(G,nx.spring_layout(G,seed=42),with_labels=True,node_color='#d9e0e5',node_size=1800,font_size=9); save()
