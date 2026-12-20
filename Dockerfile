FROM python:3.12-slim-bookworm AS deps
RUN python -m venv /opt/scoring
ENV PATH="/opt/scoring/bin:$PATH"
COPY requirements.txt /tmp/
RUN pip install --no-cache-dir -r /tmp/requirements.txt

FROM apache/airflow:2.10.5-python3.12 AS airflow
USER root
RUN apt-get update && apt-get install -y --no-install-recommends git && rm -rf /var/lib/apt/lists/*
USER airflow
COPY --from=deps /opt/scoring /opt/scoring

FROM deps AS scoring
WORKDIR /project
COPY app app
CMD ["uvicorn","app.main:app","--host","0.0.0.0","--no-access-log"]
