import numpy as np
from model import LinearModel

class Client:
    def __init__(self, x, y, learning_rate=0.01):
        self.x = x
        self.y = y
        self.lr = learning_rate
        self.model = LinearModel()

    def train(self, global_params, epochs=5):
        self.model.set_params(global_params)

        for _ in range(epochs):
            y_pred = self.model.predict(self.x)
            error = y_pred - self.y

            dw = np.mean(error * self.x)
            db = np.mean(error)

            self.model.w -= self.lr * dw
            self.model.b -= self.lr * db

        return self.model.get_params()
