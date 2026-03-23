FROM python:3.11-slim

WORKDIR /app

COPY pyproject.toml .
COPY docboost/ docboost/

RUN pip install --no-cache-dir -e ".[server]"

EXPOSE 8400

CMD ["uvicorn", "docboost.server:app", "--host", "0.0.0.0", "--port", "8400"]
