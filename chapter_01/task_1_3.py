import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline
from sklearn.metrics import mean_squared_error

np.random.seed(42)
def f(x):
    return np.sin(2 * np.pi * x)
X_train = np.sort(np.random.rand(25)).reshape(-1, 1)
y_train = f(X_train.ravel()) + np.random.normal(0, 0.2, 25)
X_test = np.sort(np.random.rand(300)).reshape(-1, 1)
y_test = f(X_test.ravel()) + np.random.normal(0, 0.2, 300)
degrees = [1, 3, 10]
train_errors, test_errors = [], []
x = np.linspace(0, 1, 500).reshape(-1, 1)
fig, axes = plt.subplots(1, 3, figsize=(11, 3.5))
for ax, d in zip(axes, degrees):
    model = make_pipeline(PolynomialFeatures(d, include_bias=False),
                          LinearRegression())
    model.fit(X_train, y_train)
    train_errors.append(mean_squared_error(y_train, model.predict(X_train)))
    test_errors.append(mean_squared_error(y_test, model.predict(X_test)))
    ax.scatter(X_train, y_train, s=12, label='Данные')
    ax.plot(x, f(x.ravel()), '--', label='Истинная функция')
    ax.plot(x, model.predict(x), label='Модель')
    ax.set_title(f'Степень {d}'); ax.set_ylim(-2, 2)
    ax.set_xlabel('X'); ax.grid(alpha=0.3)
axes[0].legend(fontsize=7)
plt.tight_layout(); plt.show()
plt.figure(figsize=(7, 3.5))
plt.plot(degrees, train_errors, 'o-', label='Обучение')
plt.plot(degrees, test_errors, 's-', label='Тестирование')
plt.xticks(degrees); plt.xlabel('Степень полинома')
plt.ylabel('MSE'); plt.legend(); plt.grid(alpha=0.3)
plt.tight_layout(); plt.show()
print(list(zip(degrees, train_errors, test_errors)))
