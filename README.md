# Hy3 Inference Backend

FastAPI backend для Hy3 Inference Platform.

## Запуск

```bash
# Локально
pip install -r requirements.txt
uvicorn main:app --reload

# Docker
docker compose up -d
```

## API Endpoints

- `POST /api/auth/register` - Регистрация
- `POST /api/auth/login` - Вход
- `GET /api/user/me` - Профиль
- `GET/POST /api/keys` - Управление API ключами
- `GET /v1/models` - Список моделей
- `POST /v1/chat/completions` - Генерация (OpenAI-совместимый)
- `GET /health` - Health check
