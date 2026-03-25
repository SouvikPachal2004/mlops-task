# MLOps Batch Signal Job

A minimal MLOps-style batch pipeline that loads OHLCV data, computes a rolling mean on `close`, generates a binary signal, and outputs structured metrics + logs.

---

## Project Structure

```
mlops-task/
├── run.py          # Main pipeline script
├── config.yaml     # Job configuration
├── data.csv        # 10,000-row OHLCV dataset
├── requirements.txt
├── Dockerfile
├── README.md
├── metrics.json    # Sample output (success run)
└── run.log         # Sample log (success run)
```

---

## Local Run

### Prerequisites

```bash
pip install -r requirements.txt
```

### Run

```bash
python run.py \
  --input data.csv \
  --config config.yaml \
  --output metrics.json \
  --log-file run.log
```

---

## Docker Build & Run

```bash
docker build -t mlops-task .
docker run --rm mlops-task
```

The container:
- Bundles `data.csv` and `config.yaml`
- Runs the pipeline
- Prints final metrics JSON to stdout
- Exits `0` on success, non-zero on failure

---

## Configuration (`config.yaml`)

| Key       | Type   | Description                        |
|-----------|--------|------------------------------------|
| `seed`    | int    | NumPy random seed for reproducibility |
| `window`  | int    | Rolling mean window size           |
| `version` | string | Pipeline version tag               |

---

## Signal Logic

1. Compute `rolling_mean = close.rolling(window).mean()`
2. The first `window - 1` rows produce `NaN` rolling mean — these rows are **excluded** from signal computation (signal stays `0`)
3. For all remaining rows: `signal = 1 if close > rolling_mean else 0`
4. `signal_rate = mean(signal)` computed over rows with a valid rolling mean

---

## Example `metrics.json`

```json
{
  "version": "v1",
  "rows_processed": 10000,
  "metric": "signal_rate",
  "value": 0.499,
  "latency_ms": 26,
  "seed": 42,
  "status": "success"
}
```

Error output format:

```json
{
  "version": "v1",
  "status": "error",
  "error_message": "Description of what went wrong"
}
```

> Metrics file is always written — on both success and error.
