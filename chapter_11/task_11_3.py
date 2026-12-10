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
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import train_test_split
X=rng.integers(0,2,(800,6)); rules=[(0,1),(2,3),(4,5)]
def inference(X): return np.any([X[:,i]&X[:,j] for i,j in rules],axis=0).astype(int)
y=inference(X); y=y^(rng.random(len(y))<.08); a,b,c,d=train_test_split(X,y,test_size=.3,random_state=42,stratify=y)
m=MLPClassifier(hidden_layer_sizes=(8,),max_iter=1500,random_state=42).fit(a,c)
values=[np.mean(inference(b)==d),m.score(b,d)]; print('Правила, MLP:',values); print('Правила:',rules)
plt.bar(['Правила','MLP'],values); plt.ylim(0,1); plt.ylabel('Accuracy'); save()
