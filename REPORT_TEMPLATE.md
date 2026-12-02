# Project Report: Traffic Flow Prediction Using Graph Neural Networks

## Objective
Forecast traffic flow one time step ahead from 12 historical observations and a road-network graph.

## Dataset and preprocessing
Dataset: PEMS04, 307 sensors, 16,992 time steps. Feature index 0 is used as flow in the current notebook pipeline. Verify feature definitions and time interval against the dataset documentation.

## Graph construction
Document the source of edges, distance/cost interpretation, directionality, symmetrization, self-loops and normalization.

## Model
A GCN aggregates spatial information at each historical time step. A shared LSTM models temporal behavior for each sensor. A linear layer predicts one future flow value per sensor.

## Evaluation
Record split dates/indices, random seed, optimizer, learning rate, batch size, epochs, training curves and checkpoint. Report MAE, RMSE and R² on the held-out test split in original units. Compare persistence and other baselines on identical test windows.

## Application
FastAPI provides `/health` and `/predict`; Streamlit uploads a 12 × 307 CSV and visualizes all 307 predictions.

## Limitations
One-step forecast, graph construction assumptions, one global scaler, and need for reproducible evaluation.
