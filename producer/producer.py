import os
import json
import time
import random
import logging
import pandas as pd
from kafka import KafkaProducer
from kafka.errors import NoBrokersAvailable
from dotenv import load_dotenv
from prometheus_client import (
    start_http_server,
    Counter,
    Histogram,
    Gauge
)

logging.basicConfig(level=logging.INFO, format='%(asctime)s | %(levelname)s | %(message)s', datefmt='%Y-%m-%d %H:%M:%S')
log = logging.getLogger(__name__)

load_dotenv()

KAFKA_BOOTSTRAP_SERVERS = os.getenv('KAFKA_BOOTSTRAP_SERVERS', 'localhost:9092')
KAFKA_TOPIC = os.getenv('KAFKA_TOPIC_TRANSACTIONS', 'raw_transactions')
TRANSACTIONS_PER_SECOND = int(os.getenv('TRANSACTIONS_PER_SECOND', 100))
DATASET_PATH = os.getenv('DATASET_PATH', '../data/creditcard.csv')
PROMETHEUS_PORT = int(os.getenv('PROMETHEUS_PORT', 8000))
SAMPLING_MODE = os.getenv('PRODUCER_SAMPLING_MODE', 'random').lower() # random | sequential

# ── PROMETHEUS ────────────────────────────────────────────────
transactions_sent = Counter('producer_transactions_sent_total', 'Total sent to Kafka')
fraud_sent = Counter('producer_fraud_sent_total', 'Total fraud sent')
send_duration = Histogram('producer_send_duration_seconds', 'Time to send one msg', buckets=[.001, .005, .01, .025, .05, .1, .25, .5])
kafka_errors = Counter('producer_kafka_errors_total', 'Total Kafka send errors')
current_rate = Gauge('producer_current_rate_tps', 'Current tps')


def create_producer(retries=10, wait=5):
    for attempt in range(1, retries+1):
        try:
            log.info(f"Connecting to Kafka at {KAFKA_BOOTSTRAP_SERVERS} (attempt {attempt}/{retries})")
            producer = KafkaProducer(
                bootstrap_servers=KAFKA_BOOTSTRAP_SERVERS,
                value_serializer=lambda v: json.dumps(v).encode('utf-8'),
                key_serializer=lambda k: str(k).encode('utf-8'),
                acks='all', retries=3, retry_backoff_ms=500,
                batch_size=16384, linger_ms=10, compression_type='gzip',
                request_timeout_ms=30000, max_block_ms=60000,
            )
            log.info("✅ Connected to Kafka")
            return producer
        except NoBrokersAvailable:
            log.warning(f"Kafka not ready, waiting {wait}s...")
            time.sleep(wait)
    raise RuntimeError(f"Could not connect after {retries} attempts")

def load_dataset(path):
    log.info(f"📂 Loading dataset from {path}")
    df = pd.read_csv(path)
    log.info(f"   Total: {len(df):,} | Fraud: {df['Class'].sum():,} ({df['Class'].mean()*100:.3f}%)")
    return df

def build_message(row, transaction_id):
    return {
        'transaction_id': f'TXN-{transaction_id:08d}',
        'timestamp': time.time(),
        'timestamp_iso': pd.Timestamp.now().isoformat(),
        'Time': float(row['Time']),
        'Amount': float(row['Amount']),
        **{f'V{i}': float(row[f'V{i}']) for i in range(1, 29)},
        'is_fraud_ground_truth': int(row['Class']),
        'merchant_id': f'MERCHANT-{random.randint(1, 1000):04d}',
        'card_last_four': f'{random.randint(1000, 9999)}',
        'country': random.choice(['US','UK','FR','DE','ES','IT','BR','AU','CA','JP']),
    }

def run_producer():
    start_http_server(PROMETHEUS_PORT)
    log.info(f"📊 Prometheus on :{PROMETHEUS_PORT} | Sampling: {SAMPLING_MODE}")

    df = load_dataset(DATASET_PATH)
    legit_df = df[df['Class']==0]
    fraud_df = df[df['Class']==1]
    base_fraud_rate = len(fraud_df)/len(df)

    producer = create_producer()

    sleep_time = 1.0 / TRANSACTIONS_PER_SECOND
    transaction_id = 0
    loop_count = 0
    start_time = time.time()
    last_log_time = start_time
    seq_idx = 0

    log.info(f"🚀 Starting | Topic: {KAFKA_TOPIC} | Speed: {TRANSACTIONS_PER_SECOND} tps")

    while True:
        loop_count += 1
        if SAMPLING_MODE == 'sequential':
            log.info(f"🔄 Loop {loop_count} sequential")
        
        while True:
            if SAMPLING_MODE == 'sequential' and seq_idx >= len(df):
                seq_idx = 0
                break

            # pick row
            if SAMPLING_MODE == 'random':
                if random.random() < base_fraud_rate and len(fraud_df) > 0:
                    row = fraud_df.sample(n=1).iloc[0]
                else:
                    row = legit_df.sample(n=1).iloc[0]
            else:
                row = df.iloc[seq_idx]
                seq_idx += 1

            transaction_id += 1
            message = build_message(row, transaction_id)
            key = transaction_id

            send_start = time.time()
            try:
                producer.send(topic=KAFKA_TOPIC, key=key, value=message).add_errback(lambda e: (kafka_errors.inc(), log.error(f"Send error: {e}")))
                send_duration.observe(time.time() - send_start)
                transactions_sent.inc()
                if message['is_fraud_ground_truth'] == 1:
                    fraud_sent.inc()
            except Exception as e:
                kafka_errors.inc()
                log.error(f"Error sending: {e}")

            now = time.time()
            if now - last_log_time >= 10:
                actual_tps = transaction_id / (now - start_time)
                current_rate.set(actual_tps)
                log.info(f"📈 Sent: {transaction_id:,} | {actual_tps:.1f} tps | Loop: {loop_count}")
                last_log_time = now

            time.sleep(sleep_time)

            if SAMPLING_MODE == 'sequential':
                continue
            # random mode is infinite, no inner break
        producer.flush()

if __name__ == '__main__':
    try:
        run_producer()
    except KeyboardInterrupt:
        log.info("⛔ Stopped by user")