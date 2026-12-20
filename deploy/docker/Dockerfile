# Boussole -- container image
#
# Builds the application and its synthetic demonstration dataset into one
# image. The language model is deliberately NOT in here: Ollama runs as its
# own service, and baking several gigabytes of weights into an application
# image would make it unusable to pull and impossible to update separately.
# Point OLLAMA_HOST at wherever it runs; without it the dashboard and the data
# views work and questions report that the model is unreachable.
#
#   docker build -f deploy/docker/Dockerfile -t boussole:0.1.0 .
#   docker run --rm -p 8000:8000 boussole:0.1.0
#
# See deploy/STATUS.md for local build and runtime checks.

FROM python:3.12-slim AS build

ENV PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_NO_CACHE_DIR=1 \
    PYTHONDONTWRITEBYTECODE=1

WORKDIR /src

# Dependencies first, so editing the application does not reinstall them.
COPY pyproject.toml README.md ./
RUN python -m venv /opt/venv \
 && /opt/venv/bin/python -m pip install --upgrade pip setuptools wheel \
 && /opt/venv/bin/python -m pip install \
      "fastapi>=0.110,<1.0" "uvicorn>=0.29,<1.0" "pydantic>=2.6,<3.0" \
      "ollama>=0.4,<1.0" "pandas>=2.0,<3.0" "numpy>=1.24,<3.0"

COPY . /src
RUN /opt/venv/bin/python -m pip install --no-deps . \
 && /opt/venv/bin/python cli.py demo \
 && test -f demo/demo_sales.db

# --------------------------------------------------------------------------

FROM python:3.12-slim AS runtime

# A non-root user, and a writable place for the application's own database.
RUN useradd --create-home --uid 10001 boussole \
 && mkdir -p /data && chown boussole:boussole /data

COPY --from=build /opt/venv /opt/venv
COPY --from=build --chown=boussole:boussole /src /app

ENV PATH="/opt/venv/bin:$PATH" \
    PYTHONUNBUFFERED=1 \
    SALES_DB=/app/demo/demo_sales.db \
    APP_DB=/data/app.db \
    BOUSSOLE_MODE=local \
    NO_BROWSER=1 \
    PORT=8000

WORKDIR /app
USER boussole
EXPOSE 8000
VOLUME ["/data"]

# /ready, not /api/status. /api/status aggregates the dashboard's counts and
# was measured at 2.531 s natively, against this check's 4 s timeout -- so on
# a busy machine the container would have been reported unhealthy and
# restarted for being slow to render a dashboard. /ready touches the database
# and nothing else, which is the question a health check is asking.
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
  CMD python -c "import sys,urllib.request; \
sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/ready',timeout=4).status==200 else 1)"

ENTRYPOINT ["python", "cli.py", "serve", "--host", "0.0.0.0", "--no-browser"]
CMD ["--port", "8000"]

# Optional Boussole integration stage
FROM runtime AS boussole_extended
USER root
RUN /opt/venv/bin/python -m pip install --no-cache-dir "chromadb>=0.5,<2.0" && /opt/venv/bin/python -m pip check
USER boussole
FROM runtime AS boussole_default
