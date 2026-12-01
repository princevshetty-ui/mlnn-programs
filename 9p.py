import matplotlib.pyplot as plt
from sklearn.datasets import make_classification
from sklearn.linear_model import Perceptron

X, y=make_classification(n_samples=100, n_features=2, n_redundant=0, random_state=42)

model=Perceptron(random_state=42)
model.fit(X,y)
plt.scatter(X[:, 0], X[:, 1], c=y)

plt.plot([-3, 3],
[-(model.coef_[0][0]*(-3)+model.intercept_[0])/model.coef_[0][1], -(model.coef_[0][0]*3+model.intercept_[0])/model.coef_[0][1]])
plt.title("Perceptron Decison Boundary")
plt.xlabel("Feature 1")
plt.ylabel("Feature 2")
plt.show()    