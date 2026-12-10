import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_moons
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

X, y = make_moons(n_samples=1000, noise=0.3, random_state=42)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y)
tree = DecisionTreeClassifier(random_state=42)
tree.fit(X_train, y_train)
a1 = accuracy_score(y_test, tree.predict(X_test))
rng = np.random.RandomState(42)
trees = []
for i in range(10):
    idx = rng.choice(len(X_train), len(X_train), replace=True)
    t = DecisionTreeClassifier(random_state=i)
    t.fit(X_train[idx], y_train[idx])
    trees.append(t)
def predict_bag(X):
    return np.mean([t.predict_proba(X) for t in trees],
                   axis=0).argmax(axis=1)
a2 = accuracy_score(y_test, predict_bag(X_test))
print(f'Дерево: {a1:.2%}; бэггинг: {a2:.2%}')
plt.figure(figsize=(7, 3.5))
plt.bar(['Одно дерево', 'Бэггинг'], [a1, a2])
plt.ylim(0, 1); plt.ylabel('Accuracy')
plt.tight_layout(); plt.show()
