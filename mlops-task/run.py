"""
MLOps batch job: loads OHLCV data, computes rolling mean on close,
generates binary signal, writes metrics JSON and structured logs.
"""

import argparse
import json
import logging
import sys
import time
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import yaml


def setup_logging(log_file: str) -> logging.Logger:
    logger = logging.getLogger("mlops_job")
    logger.setLevel(logging.DEBUG)
    fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s")

    fh = logging.FileHandler(log_file)
    fh.setFormatter(fmt)
    logger.addHandler(fh)

    ch = logging.StreamHandler(sys.stdout)
    ch.setFormatter(fmt)
    logger.addHandler(ch)

    return logger


def write_metrics(output_path: str, payload: dict, logger: logging.Logger):
    with open(output_path, "w") as f:
        json.dump(payload, f, indent=2)
    logger.info(f"Metrics written to {output_path}")


def load_config(config_path: str, logger: logging.Logger) -> dict:
    logger.info(f"Loading config from {config_path}")
    try:
        with open(config_path, "r") as f:
            cfg = yaml.safe_load(f)
    except FileNotFoundError:
        raise FileNotFoundError(f"Config file not found: {config_path}")
    except yaml.YAMLError as e:
        raise ValueError(f"Invalid YAML in config: {e}")

    required = {"seed", "window", "version"}
    missing = required - set(cfg.keys())
    if missing:
        raise ValueError(f"Config missing required fields: {missing}")

    if not isinstance(cfg["seed"], int):
        raise ValueError("Config 'seed' must be an integer")
    if not isinstance(cfg["window"], int) or cfg["window"] < 1:
        raise ValueError("Config 'window' must be a positive integer")
    if not isinstance(cfg["version"], str):
        raise ValueError("Config 'version' must be a string")

    logger.info(f"Config loaded — seed={cfg['seed']}, window={cfg['window']}, version={cfg['version']}")
    return cfg


def load_data(input_path: str, logger: logging.Logger) -> pd.DataFrame:
    logger.info(f"Loading dataset from {input_path}")
    try:
        df = pd.read_csv(input_path)
    except FileNotFoundError:
        raise FileNotFoundError(f"Input file not found: {input_path}")
    except Exception as e:
        raise ValueError(f"Failed to parse CSV: {e}")

    if df.empty:
        raise ValueError("Input CSV is empty")

    if "close" not in df.columns:
        raise ValueError(f"Required column 'close' not found. Columns present: {list(df.columns)}")

    if df["close"].isnull().all():
        raise ValueError("Column 'close' contains only null values")

    logger.info(f"Dataset loaded — {len(df)} rows, columns: {list(df.columns)}")
    return df


def process(df: pd.DataFrame, window: int, logger: logging.Logger) -> pd.DataFrame:
    logger.info(f"Computing rolling mean on 'close' with window={window}")
    df = df.copy()
    df["rolling_mean"] = df["close"].rolling(window=window).mean()

    # First (window-1) rows will have NaN rolling_mean — exclude from signal
    valid_mask = df["rolling_mean"].notna()
    logger.info(f"Rows with valid rolling mean (used for signal): {valid_mask.sum()} / {len(df)}")

    logger.info("Generating binary signal: 1 if close > rolling_mean, else 0")
    df["signal"] = np.where(valid_mask & (df["close"] > df["rolling_mean"]), 1, 0)

    return df, valid_mask


def main():
    parser = argparse.ArgumentParser(description="MLOps batch signal job")
    parser.add_argument("--input",   required=True, help="Path to input CSV")
    parser.add_argument("--config",  required=True, help="Path to YAML config")
    parser.add_argument("--output",  required=True, help="Path for output metrics JSON")
    parser.add_argument("--log-file", required=True, help="Path for log file")
    args = parser.parse_args()

    logger = setup_logging(args.log_file)
    logger.info("=" * 60)
    logger.info(f"Job started at {datetime.now(timezone.utc).isoformat()}Z")

    start_time = time.time()
    version = "v1"  # fallback before config is loaded

    try:
        # 1. Load & validate config
        cfg = load_config(args.config, logger)
        version = cfg["version"]
        seed = cfg["seed"]
        window = cfg["window"]

        # 2. Set seed for reproducibility
        np.random.seed(seed)
        logger.info(f"Random seed set to {seed}")

        # 3. Load & validate dataset
        df = load_data(args.input, logger)

        # 4. Process: rolling mean + signal
        df, valid_mask = process(df, window, logger)

        # 5. Compute metrics (only over rows with valid rolling mean)
        rows_processed = len(df)
        signal_rate = round(float(df.loc[valid_mask, "signal"].mean()), 4)
        latency_ms = int((time.time() - start_time) * 1000)

        logger.info(f"rows_processed={rows_processed}")
        logger.info(f"signal_rate={signal_rate}")
        logger.info(f"latency_ms={latency_ms}")

        metrics = {
            "version": version,
            "rows_processed": rows_processed,
            "metric": "signal_rate",
            "value": signal_rate,
            "latency_ms": latency_ms,
            "seed": seed,
            "status": "success",
        }

        write_metrics(args.output, metrics, logger)
        logger.info(f"Job completed successfully at {datetime.now(timezone.utc).isoformat()}Z")
        logger.info("=" * 60)

        print(json.dumps(metrics, indent=2))
        sys.exit(0)

    except Exception as e:
        latency_ms = int((time.time() - start_time) * 1000)
        logger.error(f"Job failed: {e}", exc_info=True)

        error_metrics = {
            "version": version,
            "status": "error",
            "error_message": str(e),
        }

        try:
            write_metrics(args.output, error_metrics, logger)
        except Exception as write_err:
            logger.error(f"Could not write error metrics: {write_err}")

        logger.info(f"Job ended with error at {datetime.now(timezone.utc).isoformat()}Z")
        logger.info("=" * 60)

        print(json.dumps(error_metrics, indent=2))
        sys.exit(1)


if __name__ == "__main__":
    main()
