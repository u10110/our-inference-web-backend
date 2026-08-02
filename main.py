from fastapi import FastAPI, HTTPException, Depends, status, Request, UploadFile, File, BackgroundTasks
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse, JSONResponse
from pydantic import BaseModel, Field
from typing import Optional, List, Dict, Any, AsyncGenerator
from datetime import datetime, date, timezone, timedelta
from sqlalchemy import create_engine, Column, String, DateTime, Integer, Date, ForeignKey, Boolean, Text, func, UniqueConstraint, JSON
from sqlalchemy.dialects.postgresql import UUID as PGUUID
from sqlalchemy.orm import declarative_base, sessionmaker, Session, relationship
from sqlalchemy.pool import QueuePool
from passlib.context import CryptContext
import redis.asyncio as redis
import httpx
import uuid
import os
import json
import logging
import hashlib
import mimetypes
import billing  # Robokassa-интеграция (Ч.2 Биллинг)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ─── Config ─────────────────────────────────────────────────────
DATABASE_URL = os.getenv("DATABASE_URL", "postgresql://hy3:***@db:5432/hy3db")
REDIS_URL = os.getenv("REDIS_URL", "redis://redis:6379/0")
VLLM_URL = os.getenv("VLLM_URL", "http://vllm:8000/v1/chat/completions")
SECRET_KEY = os.getenv("SECRET_KEY", "change_me_in_production")
CORS_ORIGINS = os.getenv("CORS_ORIGINS", "http://localhost:3000,http://localhost:3001").split(",")

# Стенд-ин LLM для отладки (любой OpenAI-совместимый endpoint).
# Заполняется через .env, без хардкода секретов.
STANDIN_ENDPOINT = os.getenv("LLM_STANDIN_ENDPOINT", "").strip()
STANDIN_API_KEY = os.getenv("LLM_STANDIN_API_KEY", "").strip()
STANDIN_MODEL_ID = os.getenv("LLM_STANDIN_MODEL_ID", "debug-standin").strip()
STANDIN_NAME = os.getenv("LLM_STANDIN_NAME", "Debug Stand-in Model").strip()

# Хранилище файлов (по правилу: все аплоады -> S3, никаких локальных путей).
S3_ENABLED = os.getenv("S3_UPLOADS_ENABLED", "false").lower() in ("1", "true", "yes")
S3_ENDPOINT = os.getenv("S3_ENDPOINT", "").strip()
S3_REGION = os.getenv("S3_REGION", "").strip()
S3_BUCKET = os.getenv("S3_BUCKET", "").strip()
S3_ACCESS_KEY = os.getenv("S3_ACCESS_KEY", "").strip()
S3_SECRET_KEY = os.getenv("S3_SECRET_KEY", "").strip()
S3_PUBLIC_BASE = os.getenv("S3_PUBLIC_BASE", "").strip()  # базовый URL для выдачи ссылок

# Базовые лимиты по плану (если у ключа не заданы явные).
PLAN_CONCURRENT = {"starter": 1, "pro": 3, "enterprise": 8}
PLAN_DAILY_REQUESTS = {"starter": 1000, "pro": 5000, "enterprise": 999999999}

# ─── DB ─────────────────────────────────────────────────────────
engine = create_engine(
    DATABASE_URL,
    poolclass=QueuePool,
    pool_size=10,
    max_overflow=20,
    pool_pre_ping=True,
    future=True,
)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()

pwd_context = CryptContext(schemes=["bcrypt"], deprecated="auto")
security = HTTPBearer(auto_error=False)

# ─── Redis ──────────────────────────────────────────────────────
_redis: Optional[redis.Redis] = None

def get_redis() -> redis.Redis:
    global _redis
    if _redis is None:
        _redis = redis.from_url(REDIS_URL, decode_responses=True)
    return _redis

# ─── Models ─────────────────────────────────────────────────────
class User(Base):
    __tablename__ = "users"
    id = Column(PGUUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    email = Column(String(255), unique=True, nullable=False, index=True)
    password_hash = Column(String(255), nullable=False)
    plan = Column(String(50), default="starter", nullable=False)
    created_at = Column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc))
    updated_at = Column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc), onupdate=lambda: datetime.now(timezone.utc))

    api_keys = relationship("ApiKey", back_populates="user", cascade="all, delete-orphan")
    stats = relationship("UserStats", back_populates="user", uselist=False, cascade="all, delete-orphan")
    subscription = relationship("Subscription", back_populates="user", uselist=False, cascade="all, delete-orphan")
    files = relationship("FileRecord", back_populates="user", cascade="all, delete-orphan")
    payments = relationship("Payment", back_populates="user", cascade="all, delete-orphan")

class Subscription(Base):
    """Подписка пользователя на LLM на период."""
    __tablename__ = "subscriptions"
    id = Column(PGUUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    user_id = Column(PGUUID(as_uuid=True), ForeignKey("users.id", ondelete="CASCADE"), unique=True, nullable=False, index=True)
    plan = Column(String(50), default="pro", nullable=False)
    status = Column(String(20), default="active", nullable=False)  # active | inactive | cancelled
    period_start = Column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc))
    period_end = Column(DateTime(timezone=True), nullable=True)
    budget_period_tokens = Column(Integer, default=1_000_000)
    budget_used_tokens = Column(Integer, default=0)
    created_at = Column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc))
    updated_at = Column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc), onupdate=lambda: datetime.now(timezone.utc))

    user = relationship("User", back_populates="subscription")

class ApiKey(Base):
    __tablename__ = "api_keys"
    id = Column(PGUUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    user_id = Column(PGUUID(as_uuid=True), ForeignKey("users.id", ondelete="CASCADE"), nullable=False, index=True)
    name = Column(String(100), default="default")
    key_hash = Column(String(128), nullable=False, unique=True, index=True)
    key_prefix = Column(String(12), nullable=False)
    is_active = Column(Boolean, default=True)
    created_at = Column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc))
    last_used_at = Column(DateTime(timezone=True), nullable=True)
    request_count = Column(Integer, default=0)
    token_count = Column(Integer, default=0)

    # Лимиты доступа (по ТЗ 5.2)
    rate_limit_rpm = Column(Integer, default=60, nullable=False)        # запросов в минуту
    token_limit_rpm = Column(Integer, default=100_000, nullable=False)  # токенов в минуту
    max_concurrent = Column(Integer, default=1, nullable=False)         # одновременных запросов
    budget_period_tokens = Column(Integer, default=0, nullable=False)   # 0 = без лимита

    user = relationship("User", back_populates="api_keys")
    allowed_models = relationship("ApiKeyModelLink", back_populates="api_key", cascade="all, delete-orphan")

class UserStats(Base):
    __tablename__ = "user_stats"
    id = Column(PGUUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    user_id = Column(PGUUID(as_uuid=True), ForeignKey("users.id", ondelete="CASCADE"), unique=True, nullable=False)
    requests_total = Column(Integer, default=0)
    requests_today = Column(Integer, default=0)
    tokens_total = Column(Integer, default=0)
    tokens_today = Column(Integer, default=0)
    last_request_at = Column(DateTime(timezone=True), nullable=True)
    daily_reset_at = Column(Date, default=date.today)

    user = relationship("User", back_populates="stats")

class LlmConfig(Base):
    """Конфигурация доступных LLM-моделей."""
    __tablename__ = "llm_configs"
    id = Column(PGUUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    model_id = Column(String(100), unique=True, nullable=False, index=True)
    name = Column(String(200), nullable=False)
    endpoint = Column(String(500), nullable=False)
    api_key = Column(String(500), nullable=True)  # опционально, для внешних провайдеров
    context_window = Column(Integer, default=8192)
    max_tokens = Column(Integer, default=4096)
    quantization = Column(String(50), nullable=True)
    is_active = Column(Boolean, default=True)
    requires_subscription = Column(Boolean, default=False)  # платные модели требуют активную подписку
    capabilities = Column(String(200), default="chat,code")
    created_at = Column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc))
    updated_at = Column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc), onupdate=lambda: datetime.now(timezone.utc))

    api_key_links = relationship("ApiKeyModelLink", back_populates="llm_config", cascade="all, delete-orphan")

class ApiKeyModelLink(Base):
    """Разрешённые модели для API-ключа (whitelist)."""
    __tablename__ = "api_key_model_links"
    id = Column(PGUUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    api_key_id = Column(PGUUID(as_uuid=True), ForeignKey("api_keys.id", ondelete="CASCADE"), nullable=False, index=True)
    llm_config_id = Column(PGUUID(as_uuid=True), ForeignKey("llm_configs.id", ondelete="CASCADE"), nullable=False, index=True)

    api_key = relationship("ApiKey", back_populates="allowed_models")
    llm_config = relationship("LlmConfig", back_populates="api_key_links")

    __table_args__ = (
        UniqueConstraint("api_key_id", "llm_config_id", name="uq_key_model"),
    )

class FileRecord(Base):
    """Метаданные загруженного файла (сам файл лежит в S3). ТЗ 4.2/4.3."""
    __tablename__ = "files"
    id = Column(PGUUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    user_id = Column(PGUUID(as_uuid=True), ForeignKey("users.id", ondelete="CASCADE"), nullable=False, index=True)
    filename = Column(String(255), nullable=False)
    storage_key = Column(String(512), nullable=False, unique=True)  # ключ в S3
    content_type = Column(String(128), nullable=False)
    size_bytes = Column(Integer, nullable=False)
    sha256 = Column(String(64), nullable=False, index=True)
    created_at = Column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc))

    user = relationship("User", back_populates="files")

class Payment(Base):
    """Транзакция биллинга (Robokassa). Ч.2 Биллинг.

    Один платёж = одна попытка оплаты подписки. InvId — номер заказа в Robokassa.
    op_key (OpKey) сохраняется зашифрованно для рекуррентных списаний.
    """
    __tablename__ = "payments"
    id = Column(PGUUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    user_id = Column(PGUUID(as_uuid=True), ForeignKey("users.id", ondelete="CASCADE"), nullable=False, index=True)
    inv_id = Column(String(32), nullable=False, unique=True, index=True)  # Robokassa InvId
    plan = Column(String(32), nullable=False)          # tariff: starter/pro/enterprise
    out_sum = Column(String(32), nullable=False)        # сумма в руб.
    currency = Column(String(8), default="RUB")
    status = Column(String(16), default="pending")      # pending|paid|failed
    op_key = Column(Text, nullable=True)                # OpKey (encrypted) для рекуррента
    robokassa_extra = Column(JSON, nullable=True)       # прочие поля уведомления
    created_at = Column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc))
    paid_at = Column(DateTime(timezone=True), nullable=True)

    user = relationship("User", back_populates="payments")

# ─── DB Dependency (ленивая инициализация схемы) ───────────────
_db_initialized = False

def _ensure_schema():
    global _db_initialized
    if not _db_initialized:
        try:
            Base.metadata.create_all(bind=engine)
            _db_initialized = True
        except Exception as e:
            logger.warning(f"Schema init deferred: {e}")

def get_db() -> Session:
    _ensure_schema()
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()

# ─── Schemas ────────────────────────────────────────────────────
class UserRegister(BaseModel):
    email: str = Field(..., min_length=3, max_length=255)
    password: str = Field(..., min_length=8, max_length=128)

class UserLogin(BaseModel):
    email: str = Field(..., min_length=3, max_length=255)
    password: str = Field(..., min_length=1, max_length=128)

class ApiKeyCreate(BaseModel):
    name: str = Field(..., min_length=1, max_length=100)
    allowed_model_ids: Optional[List[str]] = None
    rate_limit_rpm: Optional[int] = 60
    token_limit_rpm: Optional[int] = 100_000
    max_concurrent: Optional[int] = 1
    budget_period_tokens: Optional[int] = 0

class UserOut(BaseModel):
    id: str
    email: str
    plan: str
    created_at: Optional[datetime]

    class Config:
        from_attributes = True

class ApiKeyOut(BaseModel):
    id: str
    name: str
    key_prefix: str
    is_active: bool
    created_at: Optional[datetime]
    last_used_at: Optional[datetime]
    request_count: int
    allowed_model_ids: List[str] = []
    rate_limit_rpm: int = 60
    token_limit_rpm: int = 100_000
    max_concurrent: int = 1
    budget_period_tokens: int = 0

    class Config:
        from_attributes = True

class ApiKeyWithSecret(BaseModel):
    api_key: str
    api_key_info: ApiKeyOut

class SubscriptionOut(BaseModel):
    id: Optional[str] = None
    plan: str
    status: str
    period_start: Optional[datetime] = None
    period_end: Optional[datetime] = None
    budget_period_tokens: int = 0
    budget_used_tokens: int = 0
    is_active: bool = False

    class Config:
        from_attributes = True

class ChatMessage(BaseModel):
    role: str
    content: str

class ChatRequest(BaseModel):
    model: str
    messages: List[ChatMessage]
    max_tokens: Optional[int] = 1024
    temperature: Optional[float] = 0.7
    top_p: Optional[float] = 0.9
    stream: Optional[bool] = False

class ChatUsage(BaseModel):
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int

class ChatCompletionResponse(BaseModel):
    id: str
    object: str = "chat.completion"
    created: int
    model: str
    choices: List[dict]
    usage: ChatUsage

class StatsOut(BaseModel):
    requests_total: int
    requests_today: int
    tokens_total: int
    tokens_today: int
    plan: str

class HealthOut(BaseModel):
    status: str
    db: str
    redis: str
    vllm: str

class LlmConfigOut(BaseModel):
    id: str
    model_id: str
    name: str
    context_window: int
    max_tokens: int
    quantization: Optional[str]
    is_active: bool
    requires_subscription: bool = False
    capabilities: List[str]

    class Config:
        from_attributes = True

class LlmConfigCreate(BaseModel):
    model_id: str = Field(..., min_length=1, max_length=100)
    name: str = Field(..., min_length=1, max_length=200)
    endpoint: str = Field(..., min_length=1, max_length=500)
    api_key: Optional[str] = None
    context_window: int = Field(default=8192, ge=1024)
    max_tokens: int = Field(default=4096, ge=1)
    quantization: Optional[str] = None
    requires_subscription: bool = False
    capabilities: Optional[str] = "chat,code"

class SubscriptionActivate(BaseModel):
    plan: str = "pro"
    days: int = 30

# ─── Auth helpers ───────────────────────────────────────────────
def hash_password(password: str) -> str:
    return pwd_context.hash(password)

def verify_password(password: str, hashed: str) -> bool:
    return pwd_context.verify(password, hashed)

def generate_api_key() -> str:
    return f"hy3_sk_{uuid.uuid4().hex}"

def hash_api_key(key: str) -> str:
    import hashlib
    return hashlib.sha256(key.encode()).hexdigest()

def get_key_prefix(key: str) -> str:
    return key[:12]

def verify_api_key(credentials: HTTPAuthorizationCredentials = Depends(security), db: Session = Depends(get_db)):
    if not credentials:
        raise HTTPException(status_code=401, detail="API key required")
    key = credentials.credentials
    if key.startswith("Bearer "):
        key = key[7:]
    key_hash = hash_api_key(key)
    api_key = db.query(ApiKey).filter(ApiKey.key_hash == key_hash, ApiKey.is_active == True).first()
    if not api_key:
        raise HTTPException(status_code=401, detail="Invalid API key")
    api_key.last_used_at = datetime.now(timezone.utc)
    api_key.request_count += 1
    stats = db.query(UserStats).filter(UserStats.user_id == api_key.user_id).first()
    if stats:
        if stats.daily_reset_at != date.today():
            stats.requests_today = 0
            stats.tokens_today = 0
            stats.daily_reset_at = date.today()
        stats.requests_total += 1
        stats.requests_today += 1
        stats.last_request_at = datetime.now(timezone.utc)
    db.commit()
    return api_key

def get_user_from_api_key(credentials: HTTPAuthorizationCredentials = Depends(security), db: Session = Depends(get_db)):
    api_key = verify_api_key(credentials, db)
    user = db.query(User).filter(User.id == api_key.user_id).first()
    if not user:
        raise HTTPException(status_code=404, detail="User not found")
    return user

# ─── Subscription / access helpers ──────────────────────────────
def get_subscription(user_id: uuid.UUID, db: Session) -> Optional[Subscription]:
    return db.query(Subscription).filter(Subscription.user_id == user_id).first()

def is_subscription_active(sub: Optional[Subscription]) -> bool:
    if not sub:
        return False
    if sub.status != "active":
        return False
    now = datetime.now(timezone.utc)
    if sub.period_end and sub.period_end < now:
        return False
    return True

# ─── Model helpers ──────────────────────────────────────────────
def get_allowed_models(api_key: ApiKey, db: Session) -> List[LlmConfig]:
    """Получить список разрешённых моделей для API-ключа.
    Если нет явного whitelist — разрешаются все активные модели."""
    links = db.query(ApiKeyModelLink).filter(ApiKeyModelLink.api_key_id == api_key.id).all()
    if not links:
        return db.query(LlmConfig).filter(LlmConfig.is_active == True).all()
    config_ids = [link.llm_config_id for link in links]
    return db.query(LlmConfig).filter(LlmConfig.id.in_(config_ids), LlmConfig.is_active == True).all()

def is_model_allowed(api_key: ApiKey, model_id: str, db: Session) -> bool:
    """Проверить, разрешена ли модель для ключа (с учётом requires_subscription)."""
    llm_config = db.query(LlmConfig).filter(LlmConfig.model_id == model_id).first()
    if not llm_config or not llm_config.is_active:
        return False
    # платные модели требуют активной подписки пользователя
    if llm_config.requires_subscription:
        user = db.query(User).filter(User.id == api_key.user_id).first()
        sub = get_subscription(user.id, db) if user else None
        if not is_subscription_active(sub):
            return False
    links = db.query(ApiKeyModelLink).filter(ApiKeyModelLink.api_key_id == api_key.id).all()
    if not links:
        return True  # no whitelist = all allowed
    allowed_ids = [link.llm_config_id for link in links]
    return llm_config.id in allowed_ids

def get_model_config(model_id: str, db: Session) -> Optional[LlmConfig]:
    return db.query(LlmConfig).filter(LlmConfig.model_id == model_id, LlmConfig.is_active == True).first()

def api_key_has_model(key_id: str, model_id: str, db: Session) -> bool:
    llm_config = db.query(LlmConfig).filter(LlmConfig.model_id == model_id).first()
    if not llm_config:
        return False
    link = db.query(ApiKeyModelLink).filter(
        ApiKeyModelLink.api_key_id == uuid.UUID(key_id),
        ApiKeyModelLink.llm_config_id == llm_config.id
    ).first()
    return link is not None

# ─── Rate limiting (Redis) ──────────────────────────────────────
async def _sliding_window_check(r: redis.Redis, key: str, limit: int, window_sec: int = 60) -> bool:
    """Возвращает True, если лимит НЕ превышен (можно пропустить)."""
    now = datetime.now(timezone.utc).timestamp()
    pipe = r.pipeline()
    pipe.zremrangebyscore(key, 0, now - window_sec)
    pipe.zcard(key)
    pipe.zadd(key, {str(now): now})
    pipe.expire(key, window_sec + 1)
    _, cnt, _, _ = await pipe.execute()
    return cnt <= limit

async def _concurrent_incr(r: redis.Redis, key: str, max_c: int) -> bool:
    """INCR счётчика одновременных запросов. Возвращает True если в лимите."""
    val = await r.incr(key)
    await r.expire(key, 3600)
    if val > max_c:
        await r.decr(key)
        return False
    return True

async def _concurrent_decr(r: redis.Redis, key: str):
    try:
        await r.decr(key)
    except Exception:
        pass

async def check_rate_limit(api_key: ApiKey, db: Session):
    """Per-key контроль доступа: daily plan limit, rpm, concurrent.
    Возвращает redis-клиент для декремента concurrent (через контекст)."""
    user = db.query(User).filter(User.id == api_key.user_id).first()
    # daily plan limit
    daily = PLAN_DAILY_REQUESTS.get(user.plan, 1000) if user else 1000
    stats = db.query(UserStats).filter(UserStats.user_id == api_key.user_id).first()
    if stats and daily != 999999999 and stats.requests_today >= daily:
        raise HTTPException(status_code=429, detail="Daily request limit exceeded for your plan")

    # Для concurrent учитываем приоритет подписки
    sub = get_subscription(api_key.user_id, db) if user else None
    max_concurrent = api_key.max_concurrent
    if is_subscription_active(sub):
        max_concurrent = max(max_concurrent, PLAN_CONCURRENT.get(sub.plan, 3))

    r = get_redis()
    # rpm
    rpm_ok = await _sliding_window_check(r, f"ratelimit:rpm:{api_key.id}", api_key.rate_limit_rpm, 60)
    if not rpm_ok:
        raise HTTPException(status_code=429, detail="Rate limit exceeded: requests per minute")
    # concurrent
    conc_ok = await _concurrent_incr(r, f"ratelimit:conc:{api_key.id}", max_concurrent)
    if not conc_ok:
        raise HTTPException(status_code=429, detail="Too many concurrent requests for this API key")
    # сохраняем флаг, что concurrent инкрементнут (для finally)
    api_key._concurrent_active = True  # type: ignore

# ─── App ────────────────────────────────────────────────────────
app = FastAPI(title="Hy3 Inference API", version="0.5.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=[o.strip() for o in CORS_ORIGINS if o.strip()],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.on_event("startup")
def startup():
    logger.info("Hy3 Inference API starting up")

# ─── Auth Routes ────────────────────────────────────────────────
@app.post("/api/auth/register")
def register(user_data: UserRegister, db: Session = Depends(get_db)):
    existing = db.query(User).filter(func.lower(User.email) == func.lower(user_data.email)).first()
    if existing:
        raise HTTPException(status_code=409, detail="User already exists")

    user = User(
        id=uuid.uuid4(),
        email=user_data.email,
        password_hash=hash_password(user_data.password),
        plan="starter",
    )
    db.add(user)
    db.flush()

    key_full = generate_api_key()
    api_key = ApiKey(
        id=uuid.uuid4(),
        user_id=user.id,
        name="default",
        key_hash=hash_api_key(key_full),
        key_prefix=get_key_prefix(key_full),
    )
    db.add(api_key)

    stats = UserStats(user_id=user.id)
    db.add(stats)
    db.commit()
    db.refresh(user)

    return {
        "user": UserOut(
            id=str(user.id),
            email=user.email,
            plan=user.plan,
            created_at=user.created_at,
        ),
        "api_key": key_full,
    }

@app.post("/api/auth/login")
def login(user_data: UserLogin, db: Session = Depends(get_db)):
    user = db.query(User).filter(func.lower(User.email) == func.lower(user_data.email)).first()
    if not user or not verify_password(user_data.password, user.password_hash):
        raise HTTPException(status_code=401, detail="Invalid email or password")

    key_full = generate_api_key()
    api_key = ApiKey(
        id=uuid.uuid4(),
        user_id=user.id,
        name="auto-login",
        key_hash=hash_api_key(key_full),
        key_prefix=get_key_prefix(key_full),
    )
    db.add(api_key)
    db.commit()

    return {
        "user": UserOut(
            id=str(user.id),
            email=user.email,
            plan=user.plan,
            created_at=user.created_at,
        ),
        "api_key": key_full,
    }

# ─── User Routes ────────────────────────────────────────────────
@app.get("/api/user/me")
def get_me(user: User = Depends(get_user_from_api_key), db: Session = Depends(get_db)):
    return {"user": UserOut(
        id=str(user.id),
        email=user.email,
        plan=user.plan or "starter",
        created_at=user.created_at,
    )}

@app.get("/api/user/stats")
def get_stats(user: User = Depends(get_user_from_api_key), db: Session = Depends(get_db)):
    stats = db.query(UserStats).filter(UserStats.user_id == user.id).first()
    if not stats:
        return {"stats": None}
    today = date.today()
    if stats.daily_reset_at != today:
        stats.requests_today = 0
        stats.tokens_today = 0
        stats.daily_reset_at = today
        db.commit()
    return {
        "stats": StatsOut(
            requests_total=stats.requests_total or 0,
            requests_today=stats.requests_today or 0,
            tokens_total=stats.tokens_total or 0,
            tokens_today=stats.tokens_today or 0,
            plan=user.plan,
        )
    }

# ─── Subscription Routes (кабинет) ──────────────────────────────
@app.get("/api/subscription")
def get_subscription_route(user: User = Depends(get_user_from_api_key), db: Session = Depends(get_db)):
    sub = get_subscription(user.id, db)
    if not sub:
        return {"subscription": SubscriptionOut(plan=user.plan, status="none", is_active=False)}
    return {"subscription": SubscriptionOut(
        id=str(sub.id),
        plan=sub.plan,
        status=sub.status,
        period_start=sub.period_start,
        period_end=sub.period_end,
        budget_period_tokens=sub.budget_period_tokens or 0,
        budget_used_tokens=sub.budget_used_tokens or 0,
        is_active=is_subscription_active(sub),
    )}

@app.post("/api/subscription/activate")
def activate_subscription(
    data: SubscriptionActivate,
    user: User = Depends(get_user_from_api_key),
    db: Session = Depends(get_db),
):
    """Активация подписки на период (для отладки — без платежей)."""
    sub = get_subscription(user.id, db)
    now = datetime.now(timezone.utc)
    if not sub:
        sub = Subscription(user_id=user.id)
        db.add(sub)
    sub.plan = data.plan
    sub.status = "active"
    sub.period_start = now
    sub.period_end = now + timedelta(days=data.days)
    sub.budget_period_tokens = 1_000_000
    sub.budget_used_tokens = 0
    user.plan = data.plan
    db.commit()
    db.refresh(sub)
    return {"subscription": SubscriptionOut(
        id=str(sub.id),
        plan=sub.plan,
        status=sub.status,
        period_start=sub.period_start,
        period_end=sub.period_end,
        budget_period_tokens=sub.budget_period_tokens,
        budget_used_tokens=sub.budget_used_tokens,
        is_active=True,
    )}

# ─── Billing Routes (Ч.2 Биллинг · Robokassa) ───────────────────
@app.post("/billing/subscribe")
def billing_subscribe(
    data: SubscriptionActivate,  # переиспользуем: {plan, days}
    user: User = Depends(get_user_from_api_key),
    db: Session = Depends(get_db),
):
    """Создать платёж и вернуть редирект-ссылку на Robokassa.

    SKELETON: сумма берётся из billing.PLAN_PRICE_RUB; подпись ставит billing.
    """
    plan = data.plan
    out_sum = str(billing.price_for_plan(plan))
    inv_id = billing.new_inv_id()
    payment = Payment(user_id=user.id, inv_id=inv_id, plan=plan, out_sum=out_sum)
    db.add(payment)
    db.commit()
    url = billing.build_payment_url(
        inv_id=inv_id, out_sum=out_sum,
        description=f"Подписка {plan}", user_email=user.email,
    )
    return {"inv_id": inv_id, "payment_url": url, "out_sum": out_sum}


@app.post("/billing/result")
async def billing_result(request: Request, db: Session = Depends(get_db)):
    """Result URL — серверное уведомление от Robokassa (POST).

    Проверяем подпись (Пароль #2), активируем подписку, сохраняем OpKey,
    возвращаем то, что ждёт Robokassa: OK{InvId} (иначе будут повторы).
    """
    form = await request.form()
    params = {k: (v if isinstance(v, str) else v) for k, v in form.items()}
    if not billing.verify_result(params):
        # Подпись не совпала — отказ, Robokassa продолжит слать.
        raise HTTPException(status_code=400, detail="bad signature")
    inv_id = str(params.get("InvId", ""))
    payment = db.query(Payment).filter(Payment.inv_id == inv_id).first()
    if not payment:
        raise HTTPException(status_code=404, detail="unknown inv_id")
    if payment.status == "paid":
        return f"OK{inv_id}"  # идемпотентность: уже обработали
    # Активируем подписку пользователя
    sub = get_subscription(payment.user_id, db)
    now = datetime.now(timezone.utc)
    if not sub:
        sub = Subscription(user_id=payment.user_id)
        db.add(sub)
    sub.plan = payment.plan
    sub.status = "active"
    sub.period_start = now
    sub.period_end = billing.next_period_end(payment.plan)
    db.query(User).filter(User.id == payment.user_id).update({"plan": payment.plan})
    payment.status = "paid"
    payment.paid_at = now
    # OpKey (токен карты) — для рекуррентных списаний; хранить зашифрованно!
    op_key = params.get("OpKey") or params.get("Token")
    if op_key:
        payment.op_key = op_key  # TODO: шифровать (Fernet) перед сохранением
    payment.robokassa_extra = dict(params)
    db.commit()
    return f"OK{inv_id}"


@app.get("/billing/success")
def billing_success(user: User = Depends(get_user_from_api_key)):
    """Страница редиректа после успешной оплаты (ей нужен фронт)."""
    return {"status": "success", "message": "Оплата прошла. Подписка активирована."}


@app.get("/billing/fail")
def billing_fail(user: User = Depends(get_user_from_api_key)):
    """Страница редиректа при отказе/отмене оплаты."""
    return {"status": "fail", "message": "Оплата не завершена."}

# ─── API Key Routes ─────────────────────────────────────────────
@app.get("/api/keys")
def list_keys(user: User = Depends(get_user_from_api_key), db: Session = Depends(get_db)):
    keys = db.query(ApiKey).filter(ApiKey.user_id == user.id).order_by(ApiKey.created_at.desc()).all()
    result = []
    for k in keys:
        allowed = get_allowed_models(k, db)
        result.append(ApiKeyOut(
            id=str(k.id),
            name=k.name,
            key_prefix=k.key_prefix,
            is_active=k.is_active,
            created_at=k.created_at,
            last_used_at=k.last_used_at,
            request_count=k.request_count,
            allowed_model_ids=[m.model_id for m in allowed],
            rate_limit_rpm=k.rate_limit_rpm,
            token_limit_rpm=k.token_limit_rpm,
            max_concurrent=k.max_concurrent,
            budget_period_tokens=k.budget_period_tokens,
        ))
    return {"keys": result}

@app.post("/api/keys")
def create_key(data: ApiKeyCreate, user: User = Depends(get_user_from_api_key), db: Session = Depends(get_db)):
    key_full = generate_api_key()
    api_key = ApiKey(
        id=uuid.uuid4(),
        user_id=user.id,
        name=data.name,
        key_hash=hash_api_key(key_full),
        key_prefix=get_key_prefix(key_full),
        rate_limit_rpm=data.rate_limit_rpm or 60,
        token_limit_rpm=data.token_limit_rpm or 100_000,
        max_concurrent=data.max_concurrent or 1,
        budget_period_tokens=data.budget_period_tokens or 0,
    )
    db.add(api_key)
    db.commit()
    db.refresh(api_key)

    if data.allowed_model_ids:
        for model_id in data.allowed_model_ids:
            llm = db.query(LlmConfig).filter(LlmConfig.model_id == model_id).first()
            if llm:
                link = ApiKeyModelLink(
                    id=uuid.uuid4(),
                    api_key_id=api_key.id,
                    llm_config_id=llm.id,
                )
                db.add(link)
        db.commit()

    allowed = get_allowed_models(api_key, db)
    return {
        "api_key": key_full,
        "api_key_info": ApiKeyOut(
            id=str(api_key.id),
            name=api_key.name,
            key_prefix=api_key.key_prefix,
            is_active=api_key.is_active,
            created_at=api_key.created_at,
            last_used_at=None,
            request_count=0,
            allowed_model_ids=[m.model_id for m in allowed],
            rate_limit_rpm=api_key.rate_limit_rpm,
            token_limit_rpm=api_key.token_limit_rpm,
            max_concurrent=api_key.max_concurrent,
            budget_period_tokens=api_key.budget_period_tokens,
        ),
    }

@app.post("/api/keys/{key_id}/models")
def add_model_to_key(key_id: str, model_id: str, user: User = Depends(get_user_from_api_key), db: Session = Depends(get_db)):
    api_key = db.query(ApiKey).filter(ApiKey.id == uuid.UUID(key_id), ApiKey.user_id == user.id).first()
    if not api_key:
        raise HTTPException(status_code=404, detail="Key not found")
    llm = db.query(LlmConfig).filter(LlmConfig.model_id == model_id).first()
    if not llm:
        raise HTTPException(status_code=404, detail="Model not found")
    existing = db.query(ApiKeyModelLink).filter(
        ApiKeyModelLink.api_key_id == api_key.id,
        ApiKeyModelLink.llm_config_id == llm.id
    ).first()
    if existing:
        raise HTTPException(status_code=409, detail="Model already linked")
    link = ApiKeyModelLink(
        id=uuid.uuid4(),
        api_key_id=api_key.id,
        llm_config_id=llm.id,
    )
    db.add(link)
    db.commit()
    return {"message": f"Model {model_id} added to key"}

@app.delete("/api/keys/{key_id}/models/{model_id}")
def remove_model_from_key(key_id: str, model_id: str, user: User = Depends(get_user_from_api_key), db: Session = Depends(get_db)):
    api_key = db.query(ApiKey).filter(ApiKey.id == uuid.UUID(key_id), ApiKey.user_id == user.id).first()
    if not api_key:
        raise HTTPException(status_code=404, detail="Key not found")
    llm = db.query(LlmConfig).filter(LlmConfig.model_id == model_id).first()
    if not llm:
        raise HTTPException(status_code=404, detail="Model not found")
    link = db.query(ApiKeyModelLink).filter(
        ApiKeyModelLink.api_key_id == api_key.id,
        ApiKeyModelLink.llm_config_id == llm.id
    ).first()
    if link:
        db.delete(link)
        db.commit()
    return {"message": f"Model {model_id} removed from key"}

@app.delete("/api/keys/{key_id}")
def revoke_key(key_id: str, user: User = Depends(get_user_from_api_key), db: Session = Depends(get_db)):
    try:
        key_uuid = uuid.UUID(key_id)
    except ValueError:
        raise HTTPException(status_code=400, detail="Invalid key ID")
    api_key = db.query(ApiKey).filter(ApiKey.id == key_uuid, ApiKey.user_id == user.id).first()
    if not api_key:
        raise HTTPException(status_code=404, detail="Key not found")
    api_key.is_active = False
    db.commit()
    return {"message": "Key revoked"}

# ─── Dashboard / Stats (кабинет) ────────────────────────────────
@app.get("/api/dashboard")
def dashboard(user: User = Depends(get_user_from_api_key), db: Session = Depends(get_db)):
    sub = get_subscription(user.id, db)
    stats = db.query(UserStats).filter(UserStats.user_id == user.id).first()
    keys = db.query(ApiKey).filter(ApiKey.user_id == user.id, ApiKey.is_active == True).all()
    keys_info = []
    for k in keys:
        allowed = get_allowed_models(k, db)
        keys_info.append({
            "id": str(k.id),
            "name": k.name,
            "key_prefix": k.key_prefix,
            "request_count": k.request_count,
            "token_count": k.token_count,
            "rate_limit_rpm": k.rate_limit_rpm,
            "max_concurrent": k.max_concurrent,
            "allowed_models": [m.model_id for m in allowed],
        })
    return {
        "user": {"id": str(user.id), "email": user.email, "plan": user.plan},
        "subscription": {
            "plan": sub.plan if sub else user.plan,
            "status": sub.status if sub else "none",
            "is_active": is_subscription_active(sub),
            "period_end": sub.period_end.isoformat() if sub and sub.period_end else None,
            "budget_period_tokens": sub.budget_period_tokens if sub else 0,
            "budget_used_tokens": sub.budget_used_tokens if sub else 0,
        },
        "stats": {
            "requests_total": stats.requests_total if stats else 0,
            "requests_today": stats.requests_today if stats else 0,
            "tokens_total": stats.tokens_total if stats else 0,
            "tokens_today": stats.tokens_today if stats else 0,
        },
        "keys": keys_info,
    }

# ─── Admin: LLM Config Routes ───────────────────────────────────
@app.post("/api/admin/models")
def create_llm_config(config: LlmConfigCreate, db: Session = Depends(get_db)):
    existing = db.query(LlmConfig).filter(LlmConfig.model_id == config.model_id).first()
    if existing:
        raise HTTPException(status_code=409, detail="Model with this ID already exists")
    llm = LlmConfig(
        id=uuid.uuid4(),
        model_id=config.model_id,
        name=config.name,
        endpoint=config.endpoint,
        api_key=config.api_key,
        context_window=config.context_window,
        max_tokens=config.max_tokens,
        quantization=config.quantization,
        requires_subscription=config.requires_subscription,
        capabilities=config.capabilities or "chat,code",
    )
    db.add(llm)
    db.commit()
    db.refresh(llm)
    return {"model": LlmConfigOut(
        id=str(llm.id),
        model_id=llm.model_id,
        name=llm.name,
        context_window=llm.context_window,
        max_tokens=llm.max_tokens,
        quantization=llm.quantization,
        is_active=llm.is_active,
        requires_subscription=llm.requires_subscription,
        capabilities=(llm.capabilities or "chat,code").split(","),
    )}

@app.get("/api/admin/models")
def list_llm_configs(db: Session = Depends(get_db)):
    configs = db.query(LlmConfig).filter(LlmConfig.is_active == True).all()
    return {"models": [
        LlmConfigOut(
            id=str(c.id),
            model_id=c.model_id,
            name=c.name,
            context_window=c.context_window,
            max_tokens=c.max_tokens,
            quantization=c.quantization,
            is_active=c.is_active,
            requires_subscription=c.requires_subscription,
            capabilities=(c.capabilities or "chat,code").split(","),
        ) for c in configs
    ]}

@app.delete("/api/admin/models/{model_id}")
def deactivate_llm_config(model_id: str, db: Session = Depends(get_db)):
    llm = db.query(LlmConfig).filter(LlmConfig.model_id == model_id).first()
    if not llm:
        raise HTTPException(status_code=404, detail="Model not found")
    llm.is_active = False
    db.commit()
    return {"message": f"Model {model_id} deactivated"}

# ─── Model Routes (OpenAI-compatible) ───────────────────────────
@app.get("/v1/models")
def list_models(credentials: HTTPAuthorizationCredentials = Depends(security), db: Session = Depends(get_db)):
    api_key = verify_api_key(credentials, db)
    allowed_models = get_allowed_models(api_key, db)
    return {
        "object": "list",
        "data": [
            {
                "id": m.model_id,
                "object": "model",
                "owned_by": "hy3-inference",
                "context_window": m.context_window,
                "requires_subscription": m.requires_subscription,
                "capabilities": (m.capabilities or "chat,code").split(","),
            } for m in allowed_models
        ]
    }

# ─── S3 storage helpers (ТЗ 4.2/4.3: все аплоады через S3) ────────
def _s3_client():
    import boto3
    return boto3.client(
        "s3",
        endpoint_url=S3_ENDPOINT or None,
        region_name=S3_REGION or None,
        aws_access_key_id=S3_ACCESS_KEY or None,
        aws_secret_access_key=S3_SECRET_KEY or None,
    )

def _file_sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()

async def _save_to_s3(storage_key: str, data: bytes, content_type: str) -> None:
    """Загрузка содержимого файла в S3. Единственный путь аплоада (без локальных путей)."""
    if not S3_ENABLED:
        raise HTTPException(status_code=503, detail="File storage (S3) is not configured; uploads disabled")
    client = _s3_client()
    extra = {"ContentType": content_type}
    if S3_PUBLIC_BASE:
        extra["ACL"] = "public-read"
    client.put_object(Bucket=S3_BUCKET, Key=storage_key, Body=data, **extra)

def _file_public_url(storage_key: str) -> str:
    if S3_PUBLIC_BASE:
        return f"{S3_PUBLIC_BASE.rstrip('/')}/{storage_key}"
    client = _s3_client()
    return client.generate_presigned_url("get_object", Params={"Bucket": S3_BUCKET, "Key": storage_key}, ExpiresIn=3600)

# ─── Inference Routes ───────────────────────────────────────────
@app.post("/v1/chat/completions")
async def chat_completions(
    request: ChatRequest,
    credentials: HTTPAuthorizationCredentials = Depends(security),
    db: Session = Depends(get_db),
):
    api_key = verify_api_key(credentials, db)
    # контроль доступа: daily + rpm + concurrent
    await check_rate_limit(api_key, db)
    r = get_redis()

    # Проверка разрешённости модели
    if not is_model_allowed(api_key, request.model, db):
        await _concurrent_decr(r, f"ratelimit:conc:{api_key.id}")
        raise HTTPException(status_code=403, detail=f"Model '{request.model}' is not allowed for this API key")

    # Получить endpoint для модели
    llm_config = get_model_config(request.model, db)
    model_endpoint = llm_config.endpoint if llm_config else (VLLM_URL if not STANDIN_ENDPOINT else STANDIN_ENDPOINT)

    headers = {"Content-Type": "application/json", "Accept": "application/json"}
    if llm_config and llm_config.api_key:
        headers["Authorization"] = f"Bearer {llm_config.api_key}"
    elif STANDIN_API_KEY and model_endpoint == STANDIN_ENDPOINT:
        headers["Authorization"] = f"Bearer {STANDIN_API_KEY}"

    payload = {
        "model": request.model,
        "messages": [{"role": msg.role, "content": msg.content} for msg in request.messages],
        "max_tokens": request.max_tokens,
        "temperature": request.temperature,
        "top_p": request.top_p,
        "stream": bool(request.stream),
    }
    if request.stream:
        # просим usage в финальном чанке для учёта токенов
        payload["stream_options"] = {"include_usage": True}

    if not request.stream:
        # ── НЕ-СТРИМ: обычный JSON-ответ ──
        try:
            async with httpx.AsyncClient(timeout=180.0) as client:
                response = await client.post(model_endpoint, json=payload, headers=headers)
                if response.status_code != 200:
                    logger.error(f"LLM error: {response.status_code} - {response.text}")
                    await _concurrent_decr(r, f"ratelimit:conc:{api_key.id}")
                    raise HTTPException(status_code=502, detail=f"Inference server error: {response.status_code}")
                result = response.json()
                usage = result.get("usage", {})
                tokens_used = int(usage.get("total_tokens", 0))
                _account_usage(api_key, tokens_used, db)
                await _concurrent_decr(r, f"ratelimit:conc:{api_key.id}")
                return result
        except httpx.ConnectError:
            logger.error(f"Cannot connect to LLM at {model_endpoint}")
            await _concurrent_decr(r, f"ratelimit:conc:{api_key.id}")
            # По ТЗ: недоступность модели — это ошибка, возвращаемая пользователю, не fallback наружу.
            raise HTTPException(status_code=503, detail=f"LLM endpoint unavailable: {request.model}")
        except HTTPException:
            await _concurrent_decr(r, f"ratelimit:conc:{api_key.id}")
            raise
        except Exception as e:
            logger.error(f"Unexpected error: {e}")
            await _concurrent_decr(r, f"ratelimit:conc:{api_key.id}")
            raise HTTPException(status_code=500, detail="Internal inference error")

    # ── СТРИМ: SSE-поток, транслируем чанки от LLM ──
    async def event_generator() -> AsyncGenerator[str, None]:
        tokens_used = 0
        try:
            async with httpx.AsyncClient(timeout=300.0) as client:
                async with client.stream("POST", model_endpoint, json=payload, headers=headers) as upstream:
                    if upstream.status_code != 200:
                        err = await upstream.aread()
                        await _concurrent_decr(r, f"ratelimit:conc:{api_key.id}")
                        yield f"data: {json.dumps({'error': {'message': f'Inference server error: {upstream.status_code}', 'type': 'server_error'}})}\n\n"
                        yield "data: [DONE]\n\n"
                        return
                    async for line in upstream.aiter_lines():
                        if not line.strip():
                            continue
                        if line.startswith("data:"):
                            data = line[len("data:"):].strip()
                            if data == "[DONE]":
                                yield "data: [DONE]\n\n"
                                continue
                            try:
                                chunk = json.loads(data)
                                # считаем токены из usage в финальном чанке
                                if chunk.get("usage"):
                                    tokens_used = int(chunk["usage"].get("total_tokens", 0))
                            except json.JSONDecodeError:
                                pass
                            yield f"data: {data}\n\n"
        except httpx.ConnectError:
            logger.error(f"Cannot connect to LLM at {model_endpoint}")
            await _concurrent_decr(r, f"ratelimit:conc:{api_key.id}")
            yield f"data: {json.dumps({'error': {'message': f'LLM endpoint unavailable: {request.model}', 'type': 'server_error'}})}\n\n"
            yield "data: [DONE]\n\n"
            return
        except Exception as e:
            logger.error(f"Stream error: {e}")
            await _concurrent_decr(r, f"ratelimit:conc:{api_key.id}")
            yield f"data: {json.dumps({'error': {'message': 'Internal inference error', 'type': 'server_error'}})}\n\n"
            yield "data: [DONE]\n\n"
            return
        # учёт использования после завершения потока
        if tokens_used:
            _account_usage(api_key, tokens_used, db)
        await _concurrent_decr(r, f"ratelimit:conc:{api_key.id}")

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no", "Connection": "keep-alive"},
    )


def _account_usage(api_key: ApiKey, tokens_used: int, db: Session) -> None:
    """Списание токенов с подписки/ключа + лимит бюджета (ТЗ 5.2)."""
    sub = get_subscription(api_key.user_id, db)
    if sub and sub.budget_period_tokens and sub.budget_used_tokens + tokens_used > sub.budget_period_tokens:
        raise HTTPException(status_code=429, detail="Subscription token budget exhausted")
    stats = db.query(UserStats).filter(UserStats.user_id == api_key.user_id).first()
    if stats:
        stats.tokens_total += tokens_used
        stats.tokens_today += tokens_used
    api_key.token_count += tokens_used
    if sub:
        sub.budget_used_tokens += tokens_used
    db.commit()



# ─── Files (ТЗ 4.2 / 4.3: загрузка, список, скачивание — всё через S3) ──
MAX_UPLOAD_BYTES = int(os.getenv("MAX_UPLOAD_BYTES", "25")) * 1024 * 1024  # 25 МБ по умолчанию

class FileOut(BaseModel):
    id: str
    filename: str
    content_type: str
    size_bytes: int
    sha256: str
    url: str
    created_at: str

    class Config:
        from_attributes = True

@app.post("/v1/files", response_model=FileOut)
async def upload_file(
    file: UploadFile = File(...),
    user: User = Depends(get_user_from_api_key),
    db: Session = Depends(get_db),
):
    """Загрузка файла пользователя. Сохраняется только в S3 (локальные пути не используются)."""
    if not S3_ENABLED:
        raise HTTPException(status_code=503, detail="File storage (S3) is not configured; uploads disabled")
    data = await file.read()
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail=f"File too large (max {MAX_UPLOAD_BYTES} bytes)")
    if not file.filename:
        raise HTTPException(status_code=400, detail="Missing filename")

    content_type = file.content_type or mimetypes.guess_type(file.filename)[0] or "application/octet-stream"
    digest = _file_sha256(data)
    # уникальный ключ: user_id / sha256_имя
    safe_name = "".join(c for c in file.filename if c.isalnum() or c in "._-")[:120]
    storage_key = f"{user.id}/{digest}_{safe_name}"

    await _save_to_s3(storage_key, data, content_type)

    rec = FileRecord(
        user_id=user.id,
        filename=file.filename,
        storage_key=storage_key,
        content_type=content_type,
        size_bytes=len(data),
        sha256=digest,
    )
    db.add(rec)
    db.commit()
    db.refresh(rec)
    return FileOut(
        id=str(rec.id),
        filename=rec.filename,
        content_type=rec.content_type,
        size_bytes=rec.size_bytes,
        sha256=rec.sha256,
        url=_file_public_url(rec.storage_key),
        created_at=rec.created_at.isoformat(),
    )

@app.get("/v1/files", response_model=List[FileOut])
async def list_files(
    user: User = Depends(get_user_from_api_key),
    db: Session = Depends(get_db),
    limit: int = 100,
):
    recs = db.query(FileRecord).filter(FileRecord.user_id == user.id).order_by(FileRecord.created_at.desc()).limit(limit).all()
    return [
        FileOut(
            id=str(r.id),
            filename=r.filename,
            content_type=r.content_type,
            size_bytes=r.size_bytes,
            sha256=r.sha256,
            url=_file_public_url(r.storage_key),
            created_at=r.created_at.isoformat(),
        )
        for r in recs
    ]

@app.get("/v1/files/{file_id}")
async def get_file(
    file_id: str,
    user: User = Depends(get_user_from_api_key),
    db: Session = Depends(get_db),
):
    rec = db.query(FileRecord).filter(FileRecord.id == file_id, FileRecord.user_id == user.id).first()
    if not rec:
        raise HTTPException(status_code=404, detail="File not found")
    if S3_PUBLIC_BASE:
        return JSONResponse({"id": str(rec.id), "url": _file_public_url(rec.storage_key)})
    # отдаём presigned-ссылку для скачивания
    return JSONResponse({"id": str(rec.id), "url": _file_public_url(rec.storage_key), "filename": rec.filename})


# ─── Health ─────────────────────────────────────────────────────
@app.get("/health")
def health(db: Session = Depends(get_db)):
    db_ok = "ok"
    redis_ok = "ok"
    vllm_ok = "unknown"
    try:
        db.execute("SELECT 1")
    except Exception:
        db_ok = "error"
    try:
        rr = get_redis()
        if rr:
            rr.ping()
    except Exception:
        redis_ok = "error"
    return {"status": "healthy", "db": db_ok, "redis": redis_ok, "vllm": vllm_ok}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
