"""Read and update results/metrics.json, one named section per phase."""
import json

from . import config


def load_metrics() -> dict:
    if config.METRICS_PATH.exists():
        return json.loads(config.METRICS_PATH.read_text(encoding="utf-8"))
    return {}


def update_metrics(section: str, values: dict) -> None:
    """Replace one top-level section of metrics.json, keeping the others."""
    metrics = load_metrics()
    metrics[section] = values
    config.METRICS_PATH.parent.mkdir(parents=True, exist_ok=True)
    config.METRICS_PATH.write_text(
        json.dumps(metrics, indent=2, sort_keys=False) + "\n", encoding="utf-8"
    )
