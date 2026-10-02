# 🔍 Real-Time Bank Fraud Detection Platform

Streaming fraud scoring on **Kafka + Spark Structured Streaming** with **XGBoost as a distributed Pandas UDF**. Full observability with Prometheus + Grafana, drift detection with PSI, auto-retrain with Airflow + MLflow, explainability with SHAP, data/model versioning with DVC, persistence in PostgreSQL.

> Built to learn production ML systems: micro-batch inference, train/serve contract, pull-based metrics, Grafana-as-code, event-driven retraining, per-prediction explainability.

## How It Works

### Producer

- Splits the dataset once into `legit_df` (`Class=0`) and `fraud_df` (`Class=1`).
- `PRODUCER_SAMPLING_MODE=random` (default): each tick computes `desired = min(0.5, base_fraud_rate * fraud_multiplier)`, rolls a coin against it, then draws one stratified sample: `fraud_df.sample(n=1)` or `legit_df.sample(n=1)`. This reproduces the original class-conditional feature distributions almost exactly, which is why PSI stays ~0.0065.
- `PRODUCER_SAMPLING_MODE=sequential` walks the CSV in row order (`df.iloc[seq_idx]`). Because the original dataset is time-ordered, this creates artificial local correlation: the first 3000 sequential rows measure PSI **1.32** (drifted) vs random's **0.0065** (healthy). See `tools/psi_baseline_check.py`.
- `build_message(row, id, drift_ctrl)` builds the JSON sent to Kafka: `Time, Amount, V1..V28, transaction_id, merchant_id, card_last_four, country, is_fraud_ground_truth`.
- Three independent drift knobs, read from `/tmp/drift.json` and polled every ~1s:
  - `shifts`: additive, `new = old + shift` (covariate shift)
  - `scales`: multiplicative, `new = old * scale` (covariate shift)
  - `fraud_multiplier`: multiplies the sampling probability of drawing a fraud row. This is a **prior/label shift**, not a feature shift, and is invisible to feature-level PSI; it would only show up in `drift_score_psi` (the score-distribution check) or in the ground-truth fraud rate.
- Example: `{"enabled": true, "shifts": {"V1": 3.0}, "scales": {"Amount": 3.0}, "fraud_multiplier": 1.0}`
- Metrics: `producer_drift_injection_active`, `producer_drift_shift{feature}`, `producer_drift_scale{feature}`, `producer_drift_fraud_multiplier`.

### Kafka

- `raw_transactions`: 3 partitions, 24h retention. The producer writes; Spark and drift-monitor both read (fan-out via different consumer groups).
- `fraud_alerts`: written by Spark, including `top_reasons` for high-confidence fraud. This is a Kafka topic, not a Postgres table (see the SHAP gotcha below).
- `__consumer_offsets`: internal.

| Consumer | Group | Reads from | In Kafka UI? |
|---|---|---|---|
| Spark | `spark-kafka-source-...` (auto) | `raw_transactions` latest, `maxOffsetsPerTrigger` 10k | Yes: Topics -> raw_transactions -> Groups |
| drift-monitor | `drift-monitor` | `raw_transactions` latest | Yes |

Spark **is** a Kafka consumer.

### Spark

`readStream.format("kafka")` -> parse JSON with schema -> `pandas_udf` scores partitions in parallel -> `foreachBatch` handles metrics, SHAP for high-confidence fraud, alerts to `fraud_alerts`, and a Postgres upsert on `transaction_id` (`ON CONFLICT ... DO UPDATE`, mainly relevant for idempotent replay after a checkpoint-driven restart).

### Explainability (SHAP)

Banks need "why did you flag this transaction?", not just a score.

- **Training:** `model/train.py` samples 1000 test rows, runs `shap.TreeExplainer(model)`, and saves a global `shap_summary.png` (logged as an MLflow artifact). It shows `V14`, `V4`, `V12` as the top global drivers of fraud: the "why does the model work overall" view. This is wrapped in `try/except` so a SHAP failure never breaks training.
- **Streaming:** only for high-confidence fraud, `fraud_probability >= 0.9`, not every transaction at 39.6 tps. `streaming_job.py` builds one `shap.TreeExplainer(model)` at startup, on the driver only (it is not part of the broadcast model dict and never runs inside the `pandas_udf` on executors). Inside `foreachBatch`, the batch is filtered to `prob >= 0.9` before SHAP runs; for each row the top 3 features are selected by **largest absolute SHAP value** (ranked by impact magnitude, not raw signed value, so a strongly negative contributor still shows up as a top reason). `top_reasons` is then attached to:
  - the Kafka `fraud_alerts` message: `{"top_reasons": {"V14": 6.07, "V17": -0.58, ...}}`
  - `transactions.top_reasons` in Postgres (added via `ALTER TABLE ... ADD COLUMN IF NOT EXISTS`, a safe migration on an existing DB)
  - logs: `TXN-00465582 | Score: 0.9811 | Reasons: V14=6.073, V17=-0.577`
- **Why gate on confidence:** at a 0.2% fraud rate and 39.6 tps that's ~0.08 fraud/sec, and high-confidence fraud is rarer still: roughly one SHAP call every ~30s, ~12ms each. Negligible next to the ~1.3s batch time, so latency stays low while every alert that matters gets an explanation.
- **New metrics on `:8001`:** `spark_shap_explanations_total` (counter), `spark_shap_duration_seconds` (histogram, buckets up to 2s).

> **Gotcha:** the Postgres table `fraud_alerts` is defined in `create_tables()` but is never inserted into. Only the Kafka topic `fraud_alerts` is written, by `AlertProducer`. If you query Postgres expecting alert payloads there, you'll find nothing; Kafka UI is the source of truth for alert messages. Also, rows inserted before SHAP shipped (or any row scoring below 0.9) have `top_reasons = NULL`, which is expected, not a bug.

## Performance (Docker Desktop, Windows)

| Metric | Value |
|---|---|
| Producer | 39.6 tps actual (target 100; sampling + sleep overhead) |
| Batch | ~420 rows / 5s |
| Batch time | ~1.3s (P95 ~2s) |
| Inference | < 10 ms |
| SHAP (per high-confidence fraud) | ~12 ms |
| End-to-end | 5-7s |
| Recovery from checkpoint | 1-2 min |