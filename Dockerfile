FROM python:3.12-slim

WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PYTHONPATH=/app/src

COPY requirements.txt requirements-optional.txt ./
RUN pip install --no-cache-dir -r requirements.txt -r requirements-optional.txt

COPY . .
# store.db is committed, but rebuild it if it is missing (same seed, same data)
RUN test -f data/store.db || python scripts/build_db.py

EXPOSE 8000 8501
CMD ["uvicorn", "agent.api:app", "--host", "0.0.0.0", "--port", "8000"]
