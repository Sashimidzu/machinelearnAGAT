import numpy as np
import matplotlib.pyplot as plt
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

np.random.seed(42)
X1 = np.random.multivariate_normal([2, 2],
    [[1, 0.5], [0.5, 1]], 200)
X2 = np.random.multivariate_normal([5, 5],
    [[1.5, -0.3], [-0.3, 1]], 200)
X = np.vstack((X1, X2))
y = np.repeat([0, 1], 200)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y)
model = SVC(kernel='linear').fit(X_train, y_train)
accuracy = accuracy_score(y_test, model.predict(X_test))
print(f'Accuracy: {accuracy:.2%}')
w = model.coef_[0]
b = model.intercept_[0]
x_line = np.linspace(X[:, 0].min(), X[:, 0].max(), 200)
y_line = -(w[0] * x_line + b) / w[1]
plt.figure(figsize=(8, 4))
plt.scatter(*X1.T, alpha=0.6, label='Класс 0')
plt.scatter(*X2.T, alpha=0.6, label='Класс 1')
plt.plot(x_line, y_line, 'k-', label='Граница классов')
plt.xlabel('Признак X1'); plt.ylabel('Признак X2')
plt.legend(); plt.grid(alpha=0.3); plt.tight_layout()
plt.show()
