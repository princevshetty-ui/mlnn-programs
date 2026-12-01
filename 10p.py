import matplotlib.pyplot as plt
from sklearn.datasets import make_moons
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score

X, y = make_moons(n_samples=200, noise=0.2, random_state=42)
X_train, X_test, y_train, y_test = train_test_split(X,y, test_size=0.2, random_state=42)
model=MLPClassifier(hidden_layer_sizes=(10, ),max_iter=1000, random_state=42)
model.fit(X_test, y_test)
y_pred=model.predict(X_test)
print("Accuracy: ", accuracy_score(y_pred, y_test))
plt.scatter(X[:, 0], X[:, 1], c=y)
plt.title("MLP Classifier Decision Boundary")
plt.show()
plt.plot(model.loss_curve_)
plt.title("Training Data")
plt.xlabel("Iterations")
plt.ylabel("Loss")
plt.show()