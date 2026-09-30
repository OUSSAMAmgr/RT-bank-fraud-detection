FROM apache/airflow:2.8.1-python3.10
USER root
RUN apt-get update && apt-get install -y docker.io curl && rm -rf /var/lib/apt/lists/*
USER airflow
COPY requirements.txt /requirements.txt
RUN pip install \
    --no-cache-dir \
    --timeout 300 \
    --retries 10 \
    -r /requirements.txt