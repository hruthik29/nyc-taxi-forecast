FROM python:3.11-slim-bookworm
RUN apt-get update \
    && apt-get install -y --no-install-recommends openjdk-17-jre-headless libgomp1 \
    && rm -rf /var/lib/apt/lists/*
COPY --from=ghcr.io/astral-sh/uv:0.9.26 /uv /usr/local/bin/uv
WORKDIR /app
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --frozen --no-dev --no-install-project
COPY src ./src
RUN uv sync --frozen --no-dev
RUN useradd --create-home app && mkdir -p /state/data/raw && chown -R app /state
USER app
# Fetch Spark's Kafka connector now, so a restart does not depend on Maven Central.
RUN /app/.venv/bin/python -c "from nyc_taxi_forecast.demand import session; session(kafka=True).stop()"
# MLflow writes ./mlruns beside its database, so run from the directory that is kept.
WORKDIR /state
ENV PATH=/app/.venv/bin:$PATH TAXI_DATA=/state/data MLFLOW_TRACKING_URI=sqlite:////state/mlflow.db
ENTRYPOINT ["nyc-taxi-forecast"]
CMD ["serve", "--host", "0.0.0.0"]
