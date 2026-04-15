# Federated Learning Simulation

This project demonstrates a basic Federated Learning system where:
- Multiple clients train models locally on private data
- Raw data is never shared
- A central server aggregates model parameters using Federated Averaging

## Files
- dataset.csv : Input dataset
- model.py : Linear regression model
- client.py : Local client training
- server.py : Federated averaging server
- main.py : Execution script

## Run
python main.py