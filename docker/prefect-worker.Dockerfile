# Lightweight Prefect 3 Worker image for running registered SafeGuard deployments.

FROM prefecthq/prefect:3.9.5-python3.12

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH="/app"

WORKDIR /app

RUN pip install --no-cache-dir \
    "dvc>=3.50.0,<4.0.0" \
    "evidently>=0.7.0,<1.0.0" \
    "mlflow>=2.22.0,<4.0.0" \
    "sqlalchemy>=2.0.0,<3.0.0" \
    "psycopg[binary]>=3.2.0,<4.0.0" \
    "pyyaml>=6.0,<7.0.0" \
    "pandas>=2.2.0,<3.0.0" \
    "numpy>=1.26.0,<3.0.0" \
    "pillow>=10.0.0,<13.0.0" \
    "pydantic>=2.7.0,<3.0.0" \
    "pydantic-settings>=2.3.0,<3.0.0"

COPY configs ./configs
COPY src ./src
COPY backend/__init__.py ./backend/__init__.py
COPY backend/app/__init__.py ./backend/app/__init__.py
COPY backend/app/config.py ./backend/app/config.py
COPY backend/app/db ./backend/app/db
COPY dvc.yaml dvc.lock params.yaml prefect.yaml ./
COPY scripts/start_prefect_worker.py ./scripts/start_prefect_worker.py
RUN python -m dvc init --no-scm -f -q && python -m dvc config core.no_scm true

CMD ["python", "scripts/start_prefect_worker.py"]
