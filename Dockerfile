FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt 'psycopg[binary]>=3.2,<4'
COPY wellmonitor wellmonitor
COPY data/manifest.csv data/manifest.csv
CMD ["uvicorn", "wellmonitor.api:app", "--host", "0.0.0.0", "--port", "8000"]
