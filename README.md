# Hy3 Inference Backend

FastAPI backend с PostgreSQL + Redis. Auth по API-ключам, rate limiting по планам, прокси к vLLM.

## Запуск

### Docker (рекомендуется)

```bash
cp .env.example .env
# Отредактируй .env — SECRET_KEY заменить на случайный

DOCKER_COMPOSE="docker compose"
docker compose up -d
```

### Локально (без Docker)

```bash
# 1. PostgreSQL + Redis должны быть запущены отдельно
# 2. Создать БД: createdb hy3db

python -m venv venv
source venv/bin/activate
pip install -r requirements.txt

export DATABASE_URL="postgresql://hy3:hy3_password@localhost:5432/hy3db"
export REDIS_URL="redis://localhost:6379/0"
export SECRET_KEY="your-secret-key"

uvicorn main:app --reload --port 8000
```

## API

| Метод | Эндпоинт | Описание | Auth |
|---|---|---|---|
| POST | `/api/auth/register` | Регистрация | — |
| POST | `/api/auth/login` | Вход | — |
| GET | `/api/user/me` | Профиль | API Key |
| GET | `/api/user/stats` | Статистика | API Key |
| GET | `/api/keys` | Список ключей | API Key |
| POST | `/api/keys` | Создать ключ | API Key |
| DELETE | `/api/keys/{id}` | Отозвать ключ | API Key |
| GET | `/v1/models` | Список моделей | API Key |
| POST | `/v1/chat/completions` | Генерация | API Key |
| GET | `/health` | Health check | — |

## OpenAI-совместимость

```bash
curl http://localhost:8000/v1/chat/completions \
  -H "Authorization: Bearer YOUR_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "qwen3-coder-30b",
    "messages": [{"role": "user", "content": "Hello!"}],
    "max_tokens": 256
  }'
```

## Планы лимитов

| План | Запросов/день |
|---|---|
| starter | 1 000 |
| pro | 5 000 |
| enterprise | ∞ |

## Подключение vLLM

Раскомментируй секцию `vllm` в `docker-compose.yml` и укажи путь к модели.
