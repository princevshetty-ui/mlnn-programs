import numpy as np
import matplotlib.pyplot as plt
X=np.linspace(-10, 10, 100)


step=np.where(X > 0,1,0)
sigmoid=1/(1+np.exp(-X))
tanh=np.tanh(X)
relu=np.maximum(0,X)

plt.figure(figsize=(10, 8))

plt.subplot(2, 2, 1)
plt.plot(X, step)
plt.title("Step Function")
plt.subplot(2, 2, 2)
plt.plot(X, sigmoid)
plt.title("Sigmoid Function")
plt.subplot(2, 2, 3)
plt.plot(X, tanh)
plt.title("Tanh Function")
plt.subplot(2, 2, 4)
plt.plot(X, relu)
plt.title("ReLU Function")
plt.tight_layout();
plt.show();