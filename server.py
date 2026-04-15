import numpy as np
from model import LinearModel

class Server:
    def __init__(self):
        self.global_model = LinearModel()

    def aggregate(self, client_params):
        return np.mean(client_params, axis=0)

    def federated_round(self, clients):
        global_params = self.global_model.get_params()
        collected_params = []

        for client in clients:
            updated_params = client.train(global_params)
            collected_params.append(updated_params)

        new_global_params = self.aggregate(collected_params)
        self.global_model.set_params(new_global_params)

        return new_global_params
