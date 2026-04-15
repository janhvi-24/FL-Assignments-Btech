import pandas as pd
import numpy as np
from client import Client
from server import Server

# Load dataset
data = pd.read_csv("dataset.csv")

# Select numeric columns for training
x = data["Quantity"].values
y = data["Sales"].values

# Split data among clients (privacy preserved)
num_clients = 3
client_data = np.array_split(list(zip(x, y)), num_clients)

clients = []
for split in client_data:
    split = np.array(split)
    clients.append(Client(split[:, 0], split[:, 1]))

# Initialize server
server = Server()

# Federated learning rounds
rounds = 5
for r in range(rounds):
    print(f"\n--- Federated Learning Round {r+1} ---")
    w, b = server.federated_round(clients)
    print(f"Global Model Parameters -> w: {w:.4f}, b: {b:.4f}")
