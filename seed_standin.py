"""Seed script: регистрирует стенд-ин модель в llm_configs.
Запуск: python seed_standin.py
Берёт параметры из переменных окружения (LLM_STANDIN_*).
Если endpoint не задан — модель не создаётся (будет добавлена вручную через админку).
"""
import os
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from main import Base, LlmConfig

DATABASE_URL = os.getenv("DATABASE_URL", "postgresql://hy3:***@db:5432/hy3db")
endpoint = os.getenv("LLM_STANDIN_ENDPOINT", "").strip()
api_key = os.getenv("LLM_STANDIN_API_KEY", "").strip()
model_id = os.getenv("LLM_STANDIN_MODEL_ID", "debug-standin").strip()
name = os.getenv("LLM_STANDIN_NAME", "Debug Stand-in Model").strip()
context_window = int(os.getenv("LLM_STANDIN_CONTEXT_WINDOW", "8192"))
max_tokens = int(os.getenv("LLM_STANDIN_MAX_TOKENS", "4096"))

if not endpoint:
    print("[seed] LLM_STANDIN_ENDPOINT не задан — пропускаю создание стенд-ин модели.")
    print("[seed] Добавьте модель вручную через POST /api/admin/models.")
    raise SystemExit(0)

engine = create_engine(DATABASE_URL, future=True)
SessionLocal = sessionmaker(bind=engine)
Base.metadata.create_all(bind=engine)

with SessionLocal() as db:
    existing = db.query(LlmConfig).filter(LlmConfig.model_id == model_id).first()
    if existing:
        existing.endpoint = endpoint
        existing.api_key = api_key or None
        existing.is_active = True
        existing.name = name
        existing.context_window = context_window
        existing.max_tokens = max_tokens
        print(f"[seed] Обновлена модель {model_id} -> {endpoint}")
    else:
        llm = LlmConfig(
            model_id=model_id,
            name=name,
            endpoint=endpoint,
            api_key=api_key or None,
            context_window=context_window,
            max_tokens=max_tokens,
            quantization="external",
            requires_subscription=False,
            capabilities="chat,code",
        )
        db.add(llm)
        print(f"[seed] Создана модель {model_id} -> {endpoint}")
    db.commit()
print("[seed] Готово.")
