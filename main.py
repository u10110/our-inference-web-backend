from fastapi import FastAPI, HTTPException, Depends, status, Request
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import Optional, List
from datetime import datetime, date, timezone
from sqlalchemy import create_engine, Column, String, DateTime, Integer, Date, ForeignKey, Boolean, Text, func
from sqlalchemy.dialects.postgresql import UUID as PGUUID
from sqlalchemy.orm import declarative_base, sessionmaker, Session, relationship
from sqlalchemy.pool import QueuePool
from passlib.context import CryptContext
import redis.asyncio as redis
import httpx
import uuid
import os
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ─── Config ─────────────────────────────────────────────────────
DATABASE_URL = os.getenv("DATABASE_URL", "postgresql://hy3:hy3_password@db:5432/hy3db")
REDIS_URL = os.getenv("REDIS_URL", "redis://redis:6379/0")
VLLM_URL = os.getenv("VLLM_URL", "http://vllm:8000/v1/chat/completions")
DEFAULT_API_URL = os.getenv("DEFAULT_API_URL", os.getenv("VLLM_URL", "http://vllm:8000"))
SECRET_KEY = os.getenv("SECRET_KEY", "change_me_in_production")
CORS_ORIGINS = os.getenv("CORS_ORIGINS", "http://localhost:3000,http://localhost:3001").split(",")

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
    
    user = relationship("User", back_populates="api_keys")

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

# ─── DB Dependency ──────────────────────────────────────────────
def get_db() -> Session:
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
    
    class Config:
        from_attributes = True

class ApiKeyWithSecret(BaseModel):
    api_key: str
    api_key_info: ApiKeyOut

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

class ChatChoice(BaseModel):
    index: int
    message: ChatMessage
    finish_reason: Optional[str]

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
    # Support Bearer prefix for OpenAI compat
    if key.startswith("Bearer "):
        key = key[7:]
    key_hash = hash_api_key(key)
    api_key = db.query(ApiKey).filter(ApiKey.key_hash == key_hash, ApiKey.is_active == True).first()
    if not api_key:
        raise HTTPException(status_code=401, detail="Invalid API key")
    # Update usage
    api_key.last_used_at = datetime.now(timezone.utc)
    api_key.request_count += 1
    # User stats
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

# ─── Rate limiting ─────────────────────────────────────────────
async def check_rate_limit(api_key: ApiKey, db: Session):
    plan_limits = {
        "starter": 1000,
        "pro": 5000,
        "enterprise": 999999999,
    }
    user = db.query(User).filter(User.id == api_key.user_id).first()
    limit = plan_limits.get(user.plan, 1000)
    
    stats = db.query(UserStats).filter(UserStats.user_id == api_key.user_id).first()
    if stats and stats.requests_today >= limit:
        raise HTTPException(status_code=429, detail="Daily request limit exceeded")

# ─── App ────────────────────────────────────────────────────────
app = FastAPI(title="Hy3 Inference API", version="0.3.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=[o.strip() for o in CORS_ORIGINS if o.strip()],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.on_event("startup")
def startup():
    Base.metadata.create_all(bind=engine)
    logger.info("Tables created (if not exist)")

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
    
    # Create default API key
    key_full = generate_api_key()
    api_key = ApiKey(
        id=uuid.uuid4(),
        user_id=user.id,
        name="default",
        key_hash=hash_api_key(key_full),
        key_prefix=get_key_prefix(key_full),
    )
    db.add(api_key)
    
    # Create stats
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

    # Generate a fresh API key on login for convenience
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
        plan=user.plan,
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

# ─── API Key Routes ─────────────────────────────────────────────
@app.get("/api/keys")
def list_keys(user: User = Depends(get_user_from_api_key), db: Session = Depends(get_db)):
    keys = db.query(ApiKey).filter(ApiKey.user_id == user.id).order_by(ApiKey.created_at.desc()).all()
    return {"keys": [
        ApiKeyOut(
            id=str(k.id),
            name=k.name,
            key_prefix=k.key_prefix,
            is_active=k.is_active,
            created_at=k.created_at,
            last_used_at=k.last_used_at,
            request_count=k.request_count,
        ) for k in keys
    ]}

@app.post("/api/keys")
def create_key(data: ApiKeyCreate, user: User = Depends(get_user_from_api_key), db: Session = Depends(get_db)):
    key_full = generate_api_key()
    api_key = ApiKey(
        id=uuid.uuid4(),
        user_id=user.id,
        name=data.name,
        key_hash=hash_api_key(key_full),
        key_prefix=get_key_prefix(key_full),
    )
    db.add(api_key)
    db.commit()
    db.refresh(api_key)
    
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
        )
    }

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

# ─── Model Routes ───────────────────────────────────────────────
@app.get("/v1/models")
def list_models():
    return {
        "object": "list",
        "data": [
            {
                "id": "qwen3-coder-30b",
                "object": "model",
                "owned_by": "hy3-inference",
                "context_window": 128000,
                "capabilities": ["chat", "code"],
            }
        ]
    }

# ─── Inference Routes ───────────────────────────────────────────
@app.post("/v1/chat/completions")
async def chat_completions(
    request: ChatRequest,
    api_key: ApiKey = Depends(verify_api_key),
    db: Session = Depends(get_db),
):
    await check_rate_limit(api_key, db)
    
    # Forward to vLLM / local LLM
    user = db.query(User).filter(User.id == api_key.user_id).first()
    
    try:
        async with httpx.AsyncClient(timeout=120.0) as client:
            payload = {
                "model": request.model if request.model else "qwen3-coder-30b",
                "messages": [{"role": msg.role, "content": msg.content} for msg in request.messages],
                "max_tokens": request.max_tokens,
                "temperature": request.temperature,
                "top_p": request.top_p,
                "stream": False,
            }
            response = await client.post(VLLM_URL, json=payload)
            
            if response.status_code != 200:
                logger.error(f"vLLM error: {response.status_code} - {response.text}")
                raise HTTPException(status_code=502, detail=f"Inference server error: {response.status_code}")
            
            result = response.json()
            
            # Track token usage
            usage = result.get("usage", {})
            tokens_used = usage.get("total_tokens", 0)
            
            stats = db.query(UserStats).filter(UserStats.user_id == api_key.user_id).first()
            if stats:
                stats.tokens_total += tokens_used
                stats.tokens_today += tokens_used
            api_key.token_count += tokens_used
            db.commit()
            
            return result
            
    except httpx.ConnectError:
        logger.error(f"Cannot connect to VLLM at {VLLM_URL}")
        # Fallback: return mock if VLLM unavailable
        return {
            "id": f"chatcmpl-{uuid.uuid4().hex[:12]}",
            "object": "chat.completion",
            "created": int(datetime.now(timezone.utc).timestamp()),
            "model": request.model,
            "choices": [
                {
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "content": "⚠️ vLLM не подключён. Сообщение: " + request.messages[-1].content[:200] if request.messages else "",
                    },
                    "finish_reason": "stop",
                }
            ],
            "usage": {
                "prompt_tokens": 10,
                "completion_tokens": 20,
                "total_tokens": 30,
            },
        }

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
        r = get_redis()
        if r:
            r.ping()
    except Exception:
        redis_ok = "error"
    
    return {"status": "healthy", "db": db_ok, "redis": redis_ok, "vllm": vllm_ok}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
