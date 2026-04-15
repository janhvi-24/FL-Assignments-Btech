import numpy as np

class LinearModel:
    def __init__(self):
        self.w = np.random.randn()
        self.b = np.random.randn()

    def predict(self, x):
        return self.w * x + self.b

    def get_params(self):
        return np.array([self.w, self.b])

    def set_params(self, params):
        self.w, self.b = params
