FROM python:3.10-slim

WORKDIR /app

RUN pip install --no-cache-dir fastapi uvicorn duckdb pyarrow pandas requests

COPY configLoader.py /app/configLoader.py
COPY ReferentialData /app/ReferentialData

RUN useradd --create-home --shell /usr/sbin/nologin appuser
USER appuser

ENV QUANT_DATA_LAKE_DIR=/data/datalake
ENV QUANT_SERVER_HOST=0.0.0.0
ENV QUANT_SERVER_PORT=8000

EXPOSE 8000

CMD ["python", "-m", "ReferentialData.dataServer"]
