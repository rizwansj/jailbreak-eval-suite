FROM python:3.12-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

COPY pyproject.toml requirements.txt README.md ./
COPY src ./src
COPY data ./data
COPY dashboard ./dashboard
COPY reports ./reports

RUN pip install --no-cache-dir -e .

EXPOSE 8000

CMD ["jailbreak-eval", "serve", "--host", "0.0.0.0", "--port", "8000"]
