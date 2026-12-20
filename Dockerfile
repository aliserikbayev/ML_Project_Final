FROM python:3.12-slim
WORKDIR /app
ENV OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
COPY requirements*.txt ./
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*
RUN pip install --no-cache-dir -r requirements-full.txt 'psycopg[binary]>=3.2,<4'
RUN pip install --no-cache-dir torch==2.9.1 --index-url https://download.pytorch.org/whl/cpu
COPY wellmonitor wellmonitor
COPY data/manifest.csv data/event_additions.csv data/flow_holdout.csv data/
CMD ["uvicorn", "wellmonitor.api:app", "--host", "0.0.0.0", "--port", "8000"]
