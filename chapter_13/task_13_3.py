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
from sklearn.datasets import make_classification
from sklearn.naive_bayes import GaussianNB
from sklearn.model_selection import train_test_split
X,y=make_classification(n_samples=600,n_features=20,n_informative=6,n_redundant=0,random_state=42); a,b,c,d=train_test_split(X,y,test_size=.3,random_state=42,stratify=y); t=np.median(a,axis=0)
raw=GaussianNB().fit(a,c).score(b,d); binary=GaussianNB().fit(a>t,c).score(b>t,d)
print('Исходные:',raw,'Бинарные:',binary); plt.bar(['Числовые','Бинарные'],[raw,binary]); plt.ylim(0,1); plt.ylabel('Accuracy'); save()
