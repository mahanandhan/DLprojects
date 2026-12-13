import numpy as np
class Linear:
    def __init__(self, in_feature, out_feature):
        self.weight = np.random.randn(out_feature, in_feature)*0.1
        self.bias = np.zeros((out_feature, 1))
    def forward(self, X):
        self.X = X
        return np.dot(self.weight, self.X) + self.bias
    def backward(self, grad_out):
        self.weight_grad = np.dot(grad_out, self.X.T)
        self.bias_grad = np.sum(grad_out, axis=1, keepdims=True)
        grad_input = np.dot(self.weight.T, grad_out)
        return grad_input
    def update(self, learning_rate=0.1):
        self.weight = self.weight - (learning_rate*self.weight_grad)
        self.bias = self.bias - (learning_rate*self.bias_grad)
        return self.weight, self.bias
class ReLU:
    def forward(self, X):
        self.X = X
        return np.maximum(0, X)
    def backward(self, grad_out):
        grad_input = np.where(self.X > 0, grad_out, 0)
        return grad_input
class MSE:
    def forward(self, y_pred, y):
        self.y_pred = y_pred
        self.y = y
        loss = np.mean((self.y_pred - self.y)**2)
        return loss
    def backward(self):
        grad_input = (2/self.y_pred.size)*(self.y_pred - self.y)
        return grad_input
class FNN:
    def __init__(self):
        self.linear1 = Linear(2, 3)
        self.relu = ReLU()
        self.linear2 = Linear(3, 1)
    def forward(self, X):
        z1 = self.linear1.forward(X)
        a1 = self.relu.forward(z1)
        z2 = self.linear2.forward(a1)
        return z2
    def backward(self, grad_out):
        grad = self.linear2.backward(grad_out)
        grad = self.relu.backward(grad)
        grad = self.linear1.backward(grad)
        return grad
    def update(self, learning_rate=0.1):
        self.linear1.update(learning_rate)
        self.linear2.update(learning_rate)
X = np.array([
    [1, 2, 1, 2, 3],
    [1, 1, 2, 2, 1]
], dtype=float)

y = np.array([
    [5, 7, 8, 10, 9]
], dtype=float)

fnn = FNN()
mse = MSE()

learning_rate = 0.01
epochs = 10000

for epoch in range(epochs):

    y_pred = fnn.forward(X)

    loss = mse.forward(y_pred, y)

    grad = mse.backward()

    fnn.backward(grad)

    fnn.update(learning_rate)

    if epoch % 1000 == 0:
        print(f"Epoch: {epoch}, Loss: {loss:.6f}")


predictions = fnn.forward(X)

print("\nActual values:")
print(y)

print("\nPredicted values:")
print(predictions)

print("\nFinal Loss:")
print(mse.forward(predictions, y))