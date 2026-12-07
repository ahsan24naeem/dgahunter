"""Prometheus metrics exposed on /metrics (scraped by Prometheus, shown in Grafana)."""
from prometheus_client import Counter, Gauge, Histogram

REQUESTS = Counter("dgahunter_http_requests_total", "HTTP requests", ["method", "endpoint", "status"])
LATENCY = Histogram(
    "dgahunter_http_request_latency_seconds", "HTTP request latency", ["method", "endpoint"],
    buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5),
)
ERRORS = Counter("dgahunter_errors_total", "Requests that failed", ["endpoint", "type"])
PREDICTIONS = Counter("dgahunter_predictions_total", "Scored domains by risk label", ["risk", "source"])
DGA_PROB = Histogram(
    "dgahunter_dga_probability", "Predicted DGA probability (prediction drift)",
    buckets=tuple(i / 10 for i in range(1, 11)),
)
LM_PPL = Histogram(
    "dgahunter_lm_log_perplexity", "Char-LM log-perplexity of inputs (input drift)",
    buckets=(1.5, 2, 2.5, 3, 3.5, 4, 4.5, 5, 6),
)
DOMAIN_LEN = Histogram(
    "dgahunter_domain_length", "Length of the scored label", buckets=(4, 6, 8, 10, 12, 15, 20, 30, 45, 63),
)
MODEL_READY = Gauge("dgahunter_model_ready", "1 if the primary model is loaded")
DRIFT_SHARE = Gauge("dgahunter_drift_share", "Share of drifted features in the last drift check")
DRIFT_DETECTED = Gauge("dgahunter_drift_detected", "1 if the last drift check found dataset drift")
