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
from sklearn.tree import DecisionTreeClassifier, export_text, plot_tree
from sklearn.model_selection import train_test_split
X=rng.integers(0,101,(500,3)); y=((X[:,0]>=55)&((X[:,1]>=50)|(X[:,2]>=70))).astype(int)
a,b,c,d=train_test_split(X,y,test_size=.3,random_state=42)
model=DecisionTreeClassifier(max_depth=4,random_state=42).fit(a,c)
print(export_text(model,feature_names=['attendance','test','practice']))
t=model.tree_; rules=[]
def walk(i,conditions):
    if t.children_left[i]==-1:
        rules.append((conditions,model.classes_[np.argmax(t.value[i])]))
    else:
        j,v=t.feature[i],t.threshold[i]
        walk(t.children_left[i],conditions+[(j,v,True)])
        walk(t.children_right[i],conditions+[(j,v,False)])
walk(0,[])
matches=np.array([np.logical_and.reduce([b[:,j]<=v if left else b[:,j]>v for j,v,left in cond]) for cond,_ in rules])
conflicts=sum(len(set(label for flag,(_,label) in zip(col,rules) if flag))>1 for col in matches.T)
print('Правил:',len(rules),'Полнота:',np.mean(matches.any(axis=0)),'Противоречий:',conflicts,'Accuracy:',model.score(b,d))
plt.figure(figsize=(9,4)); plot_tree(model,feature_names=['attendance','test','practice'],class_names=['fail','pass'],fontsize=7); save()
