FROM python:3.12-slim

WORKDIR /app

# Устанавливаем системные зависимости
RUN apt-get update && apt-get install -y --no-install-recommends \
    gcc \
    python3-dev \
    && rm -rf /var/lib/apt/lists/*

# Копируем и устанавливаем Python-зависимости
COPY requirements.txt .
RUN pip install --verbose --no-cache-dir -r requirements.txt

# Копируем код и модель
COPY main.py .
COPY best_model_random_forest.joblib .

# Открываем порт
EXPOSE 8000

# Исправленная CMD команда
CMD ["python", "-m", "uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]