import numpy as np
from sklearn.linear_model import Perceptron

X = np.array([[0,0], [0,1], [1,0], [1,1]])
y = np.array([0,1,1,0])

model = Perceptron(max_iter=1000, random_state=42)
model.fit(X, y)

pred = model.predict(X)

print("Predictions:", pred)
print("Actual:", y)
print("Correct:", np.array_equal(pred, y))