"""
Student Performance Prediction API
FastAPI приложение для предсказания успеваемости студентов
"""

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, validator
import joblib
import pandas as pd
import numpy as np
import logging
import os
import time
from typing import Optional

# --- Настройка логирования ---
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# --- Загрузка модели ---
MODEL_PATH = os.getenv("MODEL_PATH", "best_model_random_forest.joblib")

try:
    model = joblib.load(MODEL_PATH)
    logger.info(f"Модель загружена: {MODEL_PATH}")
except Exception as e:
    logger.error(f"Ошибка загрузки модели: {e}")
    model = None

# --- Pydantic модель для валидации ---
class StudentData(BaseModel):
    """Данные студента для предсказания успеваемости"""
    
    # Числовые признаки
    age: int = Field(..., ge=15, le=22, description="Возраст (15-22)")
    Medu: int = Field(..., ge=0, le=4, description="Образование матери (0-4)")
    Fedu: int = Field(..., ge=0, le=4, description="Образование отца (0-4)")
    traveltime: int = Field(..., ge=1, le=4, description="Время в пути (1-4)")
    studytime: int = Field(..., ge=1, le=4, description="Время на учебу (1-4)")
    failures: int = Field(..., ge=0, le=4, description="Несданные предметы (0-4)")
    famrel: int = Field(..., ge=1, le=5, description="Отношения в семье (1-5)")
    freetime: int = Field(..., ge=1, le=5, description="Свободное время (1-5)")
    goout: int = Field(..., ge=1, le=5, description="Прогулки с друзьями (1-5)")
    Dalc: int = Field(..., ge=1, le=5, description="Алкоголь в будни (1-5)")
    Walc: int = Field(..., ge=1, le=5, description="Алкоголь в выходные (1-5)")
    health: int = Field(..., ge=1, le=5, description="Здоровье (1-5)")
    absences: int = Field(..., ge=0, le=93, description="Пропуски (0-93)")
    
    # Категориальные признаки
    school: str = Field(..., pattern="^(GP|MS)$", description="Школа (GP/MS)")
    sex: str = Field(..., pattern="^(F|M)$", description="Пол (F/M)")
    address: str = Field(..., pattern="^(U|R)$", description="Адрес (U/R)")
    famsize: str = Field(..., pattern="^(LE3|GT3)$", description="Размер семьи (LE3/GT3)")
    Pstatus: str = Field(..., pattern="^(T|A)$", description="Статус родителей (T/A)")
    Mjob: str = Field(..., pattern="^(teacher|health|services|at_home|other)$", description="Профессия матери")
    Fjob: str = Field(..., pattern="^(teacher|health|services|at_home|other)$", description="Профессия отца")
    reason: str = Field(..., pattern="^(home|reputation|course|other)$", description="Причина выбора школы")
    guardian: str = Field(..., pattern="^(mother|father|other)$", description="Опекун")
    schoolsup: str = Field(..., pattern="^(yes|no)$", description="Доп. поддержка в школе")
    famsup: str = Field(..., pattern="^(yes|no)$", description="Семейная поддержка")
    paid: str = Field(..., pattern="^(yes|no)$", description="Платные занятия")
    activities: str = Field(..., pattern="^(yes|no)$", description="Внеклассные активности")
    nursery: str = Field(..., pattern="^(yes|no)$", description="Детский сад")
    higher: str = Field(..., pattern="^(yes|no)$", description="Планы на высшее образование")
    internet: str = Field(..., pattern="^(yes|no)$", description="Интернет дома")
    romantic: str = Field(..., pattern="^(yes|no)$", description="В отношениях")
    
    class Config:
        schema_extra = {
            "example": {
                "age": 18,
                "Medu": 3,
                "Fedu": 2,
                "traveltime": 2,
                "studytime": 2,
                "failures": 0,
                "famrel": 4,
                "freetime": 3,
                "goout": 3,
                "Dalc": 1,
                "Walc": 2,
                "health": 5,
                "absences": 4,
                "school": "GP",
                "sex": "F",
                "address": "U",
                "famsize": "GT3",
                "Pstatus": "T",
                "Mjob": "teacher",
                "Fjob": "other",
                "reason": "course",
                "guardian": "mother",
                "schoolsup": "no",
                "famsup": "yes",
                "paid": "no",
                "activities": "yes",
                "nursery": "yes",
                "higher": "yes",
                "internet": "yes",
                "romantic": "no"
            }
        }

class PredictionResponse(BaseModel):
    """Ответ с предсказанием"""
    predicted_grade: float = Field(..., description="Предсказанная оценка (0-20)")
    grade_category: str = Field(..., description="Категория оценки")
    processing_time_ms: float = Field(..., description="Время обработки (мс)")

# --- Вспомогательные функции ---
def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Создает дополнительные признаки (как при обучении)"""
    df = df.copy()
    df['total_alcohol'] = df['Dalc'] + df['Walc']
    df['parent_edu_avg'] = (df['Medu'] + df['Fedu']) / 2
    df['goout_studytime_ratio'] = df['goout'] / (df['studytime'] + 1)
    df['alcohol_study_interaction'] = df['total_alcohol'] * df['studytime']
    df['failures_squared'] = df['failures'] ** 2
    df['age_squared'] = df['age'] ** 2
    df['health_freetime_ratio'] = df['health'] / (df['freetime'] + 1)
    return df

def categorize_grade(grade: float) -> str:
    """Категоризирует оценку"""
    if grade < 8:
        return "Неудовлетворительно (F)"
    elif grade < 10:
        return "Ниже среднего (D)"
    elif grade < 12:
        return "Средне (C)"
    elif grade < 14:
        return "Хорошо (B)"
    elif grade < 16:
        return "Очень хорошо (A)"
    else:
        return "Отлично (A+)"

# --- Создаем приложение ---
app = FastAPI(
    title="Student Performance Prediction API",
    description="""
    API для предсказания успеваемости студентов.
    
    ## Возможности:
    - **Предсказание оценки**: POST `/predict`
    - **Проверка здоровья**: GET `/health`
    - **Информация о модели**: GET `/model-info`
    
    ## Модель:
    - Обучена на данных португальских школ
    - Предсказывает финальную оценку G3 (0-20 баллов)
    - Использует Random Forest
    """,
    version="1.0.0"
)

# CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# --- Middleware для логирования ---
@app.middleware("http")
async def log_requests(request: Request, call_next):
    start_time = time.time()
    response = await call_next(request)
    process_time = (time.time() - start_time) * 1000
    
    logger.info(f"{request.method} {request.url.path} - {response.status_code} - {process_time:.2f}ms")
    return response

# --- Endpoints ---
@app.get("/")
async def root():
    return {
        "service": "Student Performance Prediction API",
        "version": "1.0.0",
        "docs": "/docs",
        "health": "/health"
    }

@app.get("/health")
async def health():
    """Проверка здоровья сервиса"""
    if model is None:
        return JSONResponse(
            status_code=503,
            content={"status": "degraded", "model_loaded": False}
        )
    return {"status": "healthy", "model_loaded": True}

@app.get("/model-info")
async def model_info():
    """Информация о загруженной модели"""
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    return {
        "model_type": str(type(model)),
        "model_path": MODEL_PATH,
        "ready": True
    }

@app.post("/predict", response_model=PredictionResponse)
async def predict(data: StudentData):
    """
    Предсказание финальной оценки студента
    
    Принимает все признаки студента и возвращает предсказанную оценку G3
    """
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    try:
        start_time = time.time()
        
        # Преобразуем в DataFrame
        input_df = pd.DataFrame([data.dict()])
        
        # Добавляем engineered features
        input_df = engineer_features(input_df)
        
        # Предсказание
        prediction = float(model.predict(input_df)[0])
        
        # Ограничиваем диапазоном 0-20
        prediction = max(0, min(20, prediction))
        
        process_time = (time.time() - start_time) * 1000
        
        # Логируем
        logger.info(f"Prediction: {prediction:.2f} ({categorize_grade(prediction)})")
        
        return PredictionResponse(
            predicted_grade=round(prediction, 2),
            grade_category=categorize_grade(prediction),
            processing_time_ms=round(process_time, 2)
        )
        
    except Exception as e:
        logger.error(f"Prediction error: {e}")
        raise HTTPException(status_code=500, detail=str(e))

# --- Запуск ---
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "main:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
        log_level="info"
    )