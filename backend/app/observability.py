from prometheus_client import Counter, Histogram

ANALYSES = Counter("dermai_analyses_total", "Analyses created", ["status", "quality"])
QUALITY_REJECTIONS = Counter("dermai_quality_rejections_total", "Uploads rejected for poor quality")
INFERENCE_SECONDS = Histogram("dermai_inference_seconds", "Model inference latency (s)", buckets=(.05, .1, .25, .5, 1, 2, 5, 10, 30))
PIPELINE_SECONDS = Histogram("dermai_pipeline_seconds", "Total analysis pipeline latency (s)", buckets=(.1, .25, .5, 1, 2, 5, 10, 30, 60))
LOGINS = Counter("dermai_logins_total", "Login attempts", ["result"])
