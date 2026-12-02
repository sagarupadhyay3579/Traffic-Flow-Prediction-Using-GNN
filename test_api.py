import sys
import requests

BASE_URL = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8000"

health = requests.get(f"{BASE_URL}/health", timeout=10)
print("Health status:", health.status_code)
print(health.json())
health.raise_for_status()

# Minimal smoke test. This confirms endpoint/input/output wiring, not model quality.
sample = [[100.0] * 307 for _ in range(12)]
response = requests.post(
    f"{BASE_URL}/predict",
    json={"sensor_history": sample},
    timeout=120,
)
print("Prediction HTTP status:", response.status_code)
if not response.ok:
    print(response.text)
response.raise_for_status()
result = response.json()
print("Model:", result.get("model"))
print("Number of predictions:", len(result.get("prediction", [])))
print("First five predictions:", result.get("prediction", [])[:5])
