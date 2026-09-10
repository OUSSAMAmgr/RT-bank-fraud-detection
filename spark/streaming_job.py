import os
import json
import time
import logging
import joblib
import numpy as np
import pandas as pd

from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.types import (
    StructType, StructField,
    StringType, DoubleType,
    IntegerType
)

from dotenv import load_dotenv


# ── LOGGING ───────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s | %(levelname)s | %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S'
)
log = logging.getLogger(__name__)


# ── CONFIG ────────────────────────────────────────────────────
load_dotenv()

KAFKA_BOOTSTRAP_SERVERS = os.getenv(
    'KAFKA_BOOTSTRAP_SERVERS', 'localhost:9092'
)
KAFKA_TOPIC_INPUT = os.getenv(
    'KAFKA_TOPIC_TRANSACTIONS', 'raw_transactions'
)

MODEL_PATH = os.getenv(
    'MODEL_PATH', '/model/fraud_model.pkl'
)
SCALER_PATH = os.getenv(
    'SCALER_PATH', '/model/scaler.pkl'
)

FRAUD_THRESHOLD = float(os.getenv(
    'FRAUD_THRESHOLD', '0.5'
))
BATCH_INTERVAL = int(os.getenv(
    'SPARK_BATCH_INTERVAL', '5'
))


# ── FEATURE CONTRACT ──────────────────────────────────────────
# Single source of truth = metadata.json written by model/train.py.
# Hardcoded list is only a fallback for local runs without artifacts.

METADATA_PATH = os.getenv(
    'METADATA_PATH', '/model/metadata.json'
)

V_FEATURES = [f'V{i}' for i in range(1, 29)]

_FALLBACK_FEATURES = (
    ['Time'] + V_FEATURES + ['Amount']
)

_FALLBACK_SCALED = [
    'Amount',
    'Time'
]


def load_feature_contract(path: str):
    """Read feature order + scaled columns from training metadata."""
    try:
        with open(path) as f:
            meta = json.load(f)

        features = list(meta['features'])
        scaled = list(
            meta.get(
                'scaled_features',
                _FALLBACK_SCALED
            )
        )

        log.info(
            f"📜 Feature contract loaded from {path} "
            f"({len(features)} features, scaled={scaled})"
        )

        return features, scaled

    except Exception as e:
        log.warning(
            f"⚠️ Could not read contract from {path} "
            f"({e}). Using fallback."
        )

        return (
            _FALLBACK_FEATURES,
            _FALLBACK_SCALED
        )


ALL_FEATURES, SCALED_FEATURES = load_feature_contract(
    METADATA_PATH
)


# ═══════════════════════════════════════════════════════════════
# MODEL MANAGER
# ═══════════════════════════════════════════════════════════════

class ModelManager:

    def __init__(
        self,
        model_path,
        scaler_path,
        metadata_path=METADATA_PATH
    ):
        self.model_path = model_path
        self.scaler_path = scaler_path
        self.metadata_path = metadata_path

        self._model = None
        self._scaler = None
        self.features = None
        self.scaled = None
        self.source = None
        self.version = None

    def _load_from_disk(self):

        log.info(
            f"🤖 Local: {self.model_path}"
        )

        self._model = joblib.load(
            self.model_path
        )

        self._scaler = joblib.load(
            self.scaler_path
        )

        self.features, self.scaled = (
            load_feature_contract(
                self.metadata_path
            )
        )

        self.source = 'local'
        self.version = 'pkl'

    def load(self):

        self._load_from_disk()

        log.info(
            f"✅ Model ready — "
            f"source={self.source} "
            f"version={self.version} "
            f"features={len(self.features)} "
            f"scaled={self.scaled}"
        )

        return self


# ═══════════════════════════════════════════════════════════════
# KAFKA MESSAGE SCHEMA
# ═══════════════════════════════════════════════════════════════

def get_transaction_schema() -> StructType:

    v_fields = [
        StructField(
            f'V{i}',
            DoubleType(),
            True
        )
        for i in range(1, 29)
    ]

    return StructType([
        StructField(
            'transaction_id',
            StringType(),
            False
        ),
        StructField(
            'timestamp',
            DoubleType(),
            True
        ),
        StructField(
            'timestamp_iso',
            StringType(),
            True
        ),
        StructField(
            'Time',
            DoubleType(),
            True
        ),
        StructField(
            'Amount',
            DoubleType(),
            True
        ),
        *v_fields,
        StructField(
            'is_fraud_ground_truth',
            IntegerType(),
            True
        ),
        StructField(
            'merchant_id',
            StringType(),
            True
        ),
        StructField(
            'card_last_four',
            StringType(),
            True
        ),
        StructField(
            'country',
            StringType(),
            True
        )
    ])


# ═══════════════════════════════════════════════════════════════
# SPARK SESSION
# ═══════════════════════════════════════════════════════════════

def create_spark_session() -> SparkSession:

    jars = ','.join([
        '/app/spark-sql-kafka.jar',
        '/app/kafka-clients.jar',
        '/app/spark-token-provider-kafka.jar',
        '/app/commons-pool2.jar'
    ])

    spark = (
        SparkSession.builder
        .appName('FraudDetectionStreaming')
        .config('spark.jars', jars)
        .config(
            'spark.streaming.stopGracefullyOnShutdown',
            'true'
        )
        .config(
            'spark.sql.streaming.checkpointLocation',
            '/tmp/spark-checkpoints'
        )
        .config(
            'spark.sql.shuffle.partitions',
            '4'
        )
        .config(
            'spark.default.parallelism',
            '4'
        )
        .config(
            'spark.driver.memory',
            '2g'
        )
        .config(
            'spark.executor.memory',
            '2g'
        )
        .config(
            'spark.ui.enabled',
            'true'
        )
        .config(
            'spark.ui.port',
            '4040'
        )
        .getOrCreate()
    )

    spark.sparkContext.setLogLevel(
        'WARN'
    )

    log.info(
        "✅ Spark session created"
    )

    log.info(
        f"   Spark version : {spark.version}"
    )

    log.info(
        "   Spark UI      : http://localhost:4040"
    )

    return spark


# ═══════════════════════════════════════════════════════════════
# FEATURE SCORING
# ═══════════════════════════════════════════════════════════════

def score_features(
    features: pd.DataFrame,
    model,
    scaler,
    feature_order=None,
    scaled_cols=None
) -> np.ndarray:

    feature_order = (
        feature_order
        or ALL_FEATURES
    )

    scaled_cols = (
        scaled_cols
        or SCALED_FEATURES
    )

    features = features.copy()

    features[scaled_cols] = (
        scaler.transform(
            features[scaled_cols]
        )
    )

    return model.predict_proba(
        features[feature_order]
    )[:, 1]


# ═══════════════════════════════════════════════════════════════
# STREAMING SETUP
# ═══════════════════════════════════════════════════════════════

def run_streaming(
    spark,
    model_manager
):

    schema = get_transaction_schema()

    raw_stream = (
        spark.readStream
        .format('kafka')
        .option(
            'kafka.bootstrap.servers',
            KAFKA_BOOTSTRAP_SERVERS
        )
        .option(
            'subscribe',
            KAFKA_TOPIC_INPUT
        )
        .option(
            'startingOffsets',
            'latest'
        )
        .option(
            'maxOffsetsPerTrigger',
            10000
        )
        .option(
            'failOnDataLoss',
            'false'
        )
        .load()
    )

    parsed_stream = (
        raw_stream
        .select(
            F.from_json(
                F.col('value').cast('string'),
                schema
            ).alias('data'),
            F.col('timestamp').alias(
                'kafka_timestamp'
            ),
            F.col('partition'),
            F.col('offset')
        )
        .select(
            'data.*',
            'kafka_timestamp',
            'partition',
            'offset'
        )
        .filter(
            F.col(
                'transaction_id'
            ).isNotNull()
        )
    )

    log.info(
        "✅ Stream pipeline defined"
    )

    log.info(
        f"   Batch interval  : "
        f"{BATCH_INTERVAL} seconds"
    )

    log.info(
        f"   Fraud threshold : "
        f"{FRAUD_THRESHOLD}"
    )

    query = (
        parsed_stream
        .writeStream
        .foreachBatch(
            lambda df, batch_id:
                process_batch(
                    df,
                    batch_id,
                    model_manager
                )
        )
        .trigger(
            processingTime=
            f'{BATCH_INTERVAL} seconds'
        )
        .option(
            'checkpointLocation',
            '/tmp/spark-checkpoints/'
            'fraud-streaming'
        )
        .start()
    )

    return query


# ═══════════════════════════════════════════════════════════════
# BATCH PROCESSOR
# ═══════════════════════════════════════════════════════════════

def process_batch(
    batch_df,
    batch_id: int,
    model_manager
):

    batch_start = time.time()

    if batch_df.isEmpty():

        log.debug(
            f"Batch {batch_id}: "
            f"empty, skipping"
        )

        return

    pdf = batch_df.toPandas()

    pdf['fraud_probability'] = score_features(
        pdf,
        model_manager._model,
        model_manager._scaler,
        model_manager.features,
        model_manager.scaled
    )

    pdf['is_fraud_predicted'] = (
        pdf['fraud_probability'] >= FRAUD_THRESHOLD
    )

    batch_size = len(pdf)

    fraud_count = int(
        pdf[
            'is_fraud_predicted'
        ].sum()
    )

    fraud_rate = (
        fraud_count / batch_size
        if batch_size > 0
        else 0
    )

    log.info(
        f"\n{'=' * 50}\n"
        f"📦 Batch {batch_id} | "
        f"{batch_size} transactions | "
        f"{fraud_count} fraud "
        f"({fraud_rate * 100:.2f}%)"
    )

    # ── HIGH CONFIDENCE LOGGING ───────────────────────────────

    high_display = pdf[
        pdf['fraud_probability'] >= 0.9
    ]

    if len(high_display) > 0:

        log.info(
            "   ⚠️ HIGH CONFIDENCE fraud:"
        )

        for _, row in (
            high_display.iterrows()
        ):

            log.info(
                f"      "
                f"{row['transaction_id']} | "
                f"${row['Amount']:.2f} | "
                f"Score: "
                f"{row['fraud_probability']:.4f} | "
                f"{row['country']}"
            )

    batch_elapsed_ms = (
        time.time() - batch_start
    ) * 1000

    log.info(
        f"   Total batch time : "
        f"{batch_elapsed_ms:.1f}ms\n"
        f"{'=' * 50}"
    )


# ═══════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════

def main():

    log.info("=" * 60)
    log.info(
        "FRAUD DETECTION STREAMING JOB STARTING"
    )
    log.info("=" * 60)

    # ── LOAD MODEL ────────────────────────────────────────────

    model_manager = (
        ModelManager(
            MODEL_PATH,
            SCALER_PATH
        ).load()
    )

    # ── CREATE SPARK SESSION ─────────────────────────────────

    spark = create_spark_session()

    # ── START STREAMING ──────────────────────────────────────

    query = run_streaming(
        spark,
        model_manager
    )

    log.info(
        "🚀 Streaming query started"
    )

    log.info(
        f"   Query ID : {query.id}"
    )

    try:

        query.awaitTermination()

    except KeyboardInterrupt:

        log.info(
            "⛔ Stopping streaming job..."
        )

        query.stop()
        spark.stop()

        log.info(
            "✅ Stopped cleanly"
        )


# ── ENTRY POINT ───────────────────────────────────────────────

if __name__ == '__main__':
    main()