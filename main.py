from fastapi import FastAPI, HTTPException, Depends, status
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from pydantic import BaseModel
from typing import Optional, List
import redis
import uuid
import hashlib

app = FastAPI(title="Hy3 Inference API", version="0.1.0")
security = HTTPBearer()

# In-memory storage (replace with PostgreSQL + Redis in production)
users_db = {}
api_keys_db = {}
subscriptions_db = {}

def hash_password(password: str) -> str:
    return hashlib.sha256(f"{password}_hy3_salt".encode()).hexdigest()

def verify_api_key(credentials: HTTPAuthorizationCredentials = Depends(security)):
    api_key = credentials.credentials
    for user_id, user in users_db.items():
        if user.get("api_key") == api_key:
            return user
    raise HTTPException(status_code=401, detail="Invalid API key")

# Models
class UserRegister(BaseModel):
    email: str
    password: str

class UserLogin(BaseModel):
    email: str
    password: str

class ApiKeyCreate(BaseModel):
    name: str

class ChatMessage(BaseModel):
    role: str
    content: str

class ChatRequest(BaseModel):
    model: str
    messages: List[ChatMessage]
    max_tokens: Optional[int] = 1024
    temperature: Optional[float] = 0.7

# Auth endpoints
@app.post("/api/auth/register")
def register(user: UserRegister):
    if user.email in users_db:
        raise HTTPException(status_code=409, detail="User already exists")
    
    user_id = str(uuid.uuid4())
    api_key = f"hy3_sk_{uuid.uuid4().hex}"
    
    users_db[user.email] = {
        "id": user_id,
        "email": user.email,
        "password_hash": hash_password(user.password),
        "api_key": api_key,
        "plan": "starter"
    }
    
    subscriptions_db[user_id] = {
        "plan": "starter",
        "requests_today": 0,
        "last_reset": "2026-07-28"
    }
    
    return {"user": {"id": user_id, "email": user.email, "plan": "starter"}, "api_key": api_key}

@app.post("/api/auth/login")
def login(user: UserLogin):
    db_user = users_db.get(user.email)
    if not db_user or db_user["password_hash"] != hash_password(user.password):
        raise HTTPException(status_code=401, detail="Invalid credentials")
    
    return {"user": {"id": db_user["id"], "email": db_user["email"], "plan": db_user["plan"]}, "api_key": db_user["api_key"]}

# User endpoints
@app.get("/api/user/me")
def get_me(user = Depends(verify_api_key)):
    return {"user": {"id": user["id"], "email": user["email"], "plan": user["plan"]}}

# API Keys endpoints
@app.get("/api/keys")
def list_keys(user = Depends(verify_api_key)):
    user_keys = [k for k in api_keys_db.values() if k["user_id"] == user["id"]]
    return {"keys": user_keys}

@app.post("/api/keys")
def create_key(data: ApiKeyCreate, user = Depends(verify_api_key)):
    key_id = str(uuid.uuid4())
    api_key = f"hy3_sk_{uuid.uuid4().hex}"
    
    api_keys_db[key_id] = {
        "id": key_id,
        "user_id": user["id"],
        "name": data.name,
        "key": api_key,
        "created_at": "2026-07-28"
    }
    
    return {"key": api_keys_db[key_id]}

# Inference endpoints (OpenAI-compatible)
@app.get("/v1/models")
def list_models():
    return {
        "data": [
            {"id": "hy3", "object": "model", "owned_by": "hy3-inference", "context_window": 128000}
        ]
    }

@app.post("/v1/chat/completions")
def chat_completions(request: ChatRequest, user = Depends(verify_api_key)):
    # TODO: Connect to vLLM for actual inference
    # For now, return a mock response
    return {
        "id": f"chatcmpl-{uuid.uuid4().hex[:8]}",
        "object": "chat.completion",
        "created": 1700000000,
        "model": request.model,
        "choices": [
            {
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": "Это тестовый ответ от Hy3 Inference API. Подключите vLLM для реальной генерации."
                },
                "finish_reason": "stop"
            }
        ],
        "usage": {
            "prompt_tokens": 10,
            "completion_tokens": 20,
            "total_tokens": 30
        }
    }

@app.get("/health")
def health():
    return {"status": "healthy"}
