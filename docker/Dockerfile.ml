# Eğitim imajı için temel Dockerfile (iskelet)
FROM python:3.10-slim
WORKDIR /app
COPY pyproject.toml README.md ./
RUN pip install -U pip && pip install -e .
COPY src ./src
COPY data ./data
CMD ["python", "src/train.py"]
