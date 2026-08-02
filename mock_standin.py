"""Локальный mock OpenAI-совместимого LLM-стенд-ина для проверки SSE-стриминга.
Отдаёт SSE-поток чанков, совместимый с /v1/chat/completions.
Запуск: uvicorn mock_standin:app --host 0.0.0.0 --port 8002
"""
import json
import asyncio
from fastapi import FastAPI, Request
from fastapi.responses import StreamingResponse

app = FastAPI()

def _chunk(delta, finish=False, usage=None):
    obj = {
        "id": "chatcmpl-mock",
        "object": "chat.completion.chunk",
        "model": "debug-standin",
        "choices": [{"index": 0, "delta": delta, "finish_reason": ("stop" if finish else None)}],
    }
    if usage is not None:
        obj["usage"] = usage
    return f"data: {json.dumps(obj)}\n\n"

@app.post("/v1/chat/completions")
async def chat(req: Request):    # noqa: ANN001
    body = await req.json()
    stream = bool(body.get("stream"))
    if not stream:
        return {
            "id": "chatcmpl-mock",
            "object": "chat.completion",
            "model": "debug-standin",
            "choices": [{"index": 0, "message": {"role": "assistant", "content": "mock reply"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 5, "completion_tokens": 2, "total_tokens": 7},
        }
    words = ["Привет, ", "это ", "потоковый ", "ответ ", "от ", "mock-стенд-ина."]

    async def gen():
        for i, w in enumerate(words):
            await asyncio.sleep(0.05)
            finish = (i == len(words) - 1)
            yield _chunk({"content": w}, finish=finish)
        yield _chunk({}, finish=True, usage={"prompt_tokens": 5, "completion_tokens": 9, "total_tokens": 14})
        yield "data: [DONE]\n\n"

    return StreamingResponse(gen(), media_type="text/event-stream")
