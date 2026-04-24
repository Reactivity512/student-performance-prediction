FROM python:3.12-slim

WORKDIR /app

# 1. Копируем требования ДО установки зависимостей
COPY requirements.txt .

# 2. Устанавливаем компиляторы → ставим пакеты → удаляем компиляторы в одном слое
RUN apt-get update && apt-get install -y --no-install-recommends \
    gcc python3-dev \
    && pip install --no-cache-dir -r requirements.txt \
    && apt-get purge -y --auto-remove gcc python3-dev \
    && rm -rf /var/lib/apt/lists/* /root/.cache/pip /tmp/* /var/tmp/*

# 3. Копируем код и модель
COPY main.py .
COPY best_model_random_forest.joblib .

# 4. Безопасный запуск без установки лишних пакетов
RUN echo 'appuser:x:1000:1000::/home/appuser:/sbin/nologin' >> /etc/passwd \
    && chown -R 1000:1000 /app

USER 1000:1000

EXPOSE 8000

# 5. Запуск
CMD ["python", "-m", "uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]