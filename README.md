# Traffic Flow Prediction Using GCN-LSTM

A local prototype with a PyTorch GCN-LSTM model, FastAPI inference API, and Streamlit dashboard. The checkpoint and preprocessing parameters must come from your own training run.

## Folder contents

- `model_def.py` — GCN-LSTM architecture
- `app.py` — FastAPI API (`/`, `/health`, `/predict`)
- `streamlit_app.py` — dashboard
- `test_api.py` — smoke test for health and prediction
- `sample_input.csv` — sample-shaped 12 × 307 file for interface testing only
- `gcn_lstm_checkpoint.pth` — **you must copy this from your Colab runtime**
- `requirements.txt` — Python packages

## 1. Install Python

Use Python 3.10–3.12 if possible for smoother compatibility with PyTorch and common ML packages. Open this folder in VS Code and open **Terminal → New Terminal**.

Create and activate a virtual environment.

### Windows PowerShell
```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If PowerShell blocks activation, use Command Prompt:
```bat
.venv\Scripts\activate.bat
```

PyTorch installation can vary by CPU/GPU and platform. If `pip install -r requirements.txt` fails for PyTorch, follow the official PyTorch install selector and install the matching build. A CPU-only build is sufficient to test this project.

## 2. Copy the checkpoint

Copy `gcn_lstm_checkpoint.pth` from your Colab runtime into this project folder, next to `app.py`.

In Colab, download it with:
```python
from google.colab import files
files.download("/content/traffic_project/gcn_lstm_checkpoint.pth")
```

Then put the downloaded file into this folder. The app cannot make real predictions without the checkpoint.

**Security:** The API uses `torch.load(..., weights_only=False)` because the checkpoint contains NumPy objects. Only load your own trusted checkpoint. Never use a checkpoint from an untrusted source.

## 3. Start the API

In VS Code terminal 1:
```bash
uvicorn app:app --host 127.0.0.1 --port 8000
```

Open `http://127.0.0.1:8000/health` or `http://127.0.0.1:8000/docs`. Health should show `model_loaded: true`.

## 4. Start Streamlit

In VS Code terminal 2, activate the same virtual environment and run:
```bash
streamlit run streamlit_app.py
```

Streamlit prints a local URL, usually `http://localhost:8501`. Open that URL in your browser. Keep both terminals running.

In the dashboard, upload a CSV with exactly 12 rows and 307 columns of raw traffic-flow values, no header row, and click **Predict next time step**.

## 5. Test the API

With the API running, in another terminal:
```bash
python test_api.py
```

This smoke test checks API wiring only. It does not validate model accuracy.

## Input and output

`POST /predict` accepts:
```json
{"sensor_history": [[/* 307 values */], [/* 307 values */]]}
```
The actual request must contain exactly 12 rows, each containing 307 non-negative raw flow values. The API uses the min/max values and normalized adjacency stored in the checkpoint and returns 307 next-step predictions.

## Important research note

Do not claim model performance from a successful UI response alone. Recalculate MAE, RMSE and R² on chronological held-out test data using the final checkpoint. Compare baselines on the same test windows before claiming superiority.
