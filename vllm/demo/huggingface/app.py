import gradio as gr
import requests
import datetime
import os

# ===== Конфиг Hy3 демо (Вариант 2: свой vLLM на GPU) =====
DAILY_LIMIT = 500
MODEL_NAME = os.environ.get("MODEL_NAME", "Qwen2.5-7B-Instruct-GPTQ-Int4")
# vLLM поднимается локально скриптом start_vllm.sh
VLLM_URL = os.environ.get("VLLM_URL", "http://localhost:8000/v1/chat/completions")
# Опционально: публичный HF Inference API (fallback, нужен HF_TOKEN)
HF_API = "https://api-inference.huggingface.co/models/Qwen/Qwen2.5-7B-Instruct"
HF_TOKEN = os.environ.get("HF_TOKEN", "")

_state = {"date": None, "count": 0}

def _check_and_bump():
    today = datetime.date.today().isoformat()
    if _state["date"] != today:
        _state["date"] = today
        _state["count"] = 0
    if _state["count"] >= DAILY_LIMIT:
        return False, DAILY_LIMIT - _state["count"]
    _state["count"] += 1
    return True, DAILY_LIMIT - _state["count"]

def _call_vllm(message):
    resp = requests.post(
        VLLM_URL,
        json={
            "model": MODEL_NAME,
            "messages": [{"role": "user", "content": message}],
            "max_tokens": 400,
            "temperature": 0.7,
        },
        timeout=90,
    )
    if resp.status_code != 200:
        raise RuntimeError(f"vLLM {resp.status_code}: {resp.text[:200]}")
    return resp.json()["choices"][0]["message"]["content"]

def _call_hf_api(message):
    if not HF_TOKEN:
        raise RuntimeError("нет HF_TOKEN для fallback")
    resp = requests.post(
        HF_API,
        headers={"Authorization": f"Bearer {HF_TOKEN}"},
        json={"inputs": message, "parameters": {"max_new_tokens": 400}},
        timeout=90,
    )
    if resp.status_code != 200:
        raise RuntimeError(f"HF API {resp.status_code}")
    data = resp.json()
    if isinstance(data, list):
        return data[0].get("generated_text", "")
    return data.get("generated_text", str(data))

def chat(message, history):
    ok, left = _check_and_bump()
    if not ok:
        return history + [{"role": "assistant",
            "content": "⛔ Дневной лимит исчерпан (500 запросов/день). В продукте Hy3 этот лимит снимается оплаченным тарифом."}], left

    try:
        answer = _call_vllm(message)
    except Exception as e_vllm:
        # fallback на публичный HF API (если задан токен)
        try:
            answer = _call_hf_api(message)
        except Exception as e_hf:
            return history + [{"role": "assistant",
                "content": f"⚠️ vLLM недоступен ({e_vllm}). Запустите start_vllm.sh на GPU-инстансе или задайте HF_TOKEN для fallback."}], left

    return history + [{"role": "assistant", "content": answer}], left

def remaining():
    today = datetime.date.today().isoformat()
    if _state["date"] != today:
        return DAILY_LIMIT
    return max(0, DAILY_LIMIT - _state["count"])

with gr.Blocks(title="Hy3 Inference — демо") as demo:
    gr.Markdown(
        "# Hy3 Inference — демо LLM-инференса из России\n"
        "Живой чат на open-weight модели **Qwen2.5-7B** через собственный vLLM-эндпоинт. "
        "Работает на бесплатном GPU-инстансе Hugging Face.\n\n"
        "**Концепт продукта:** единый API к LLM, предсказуемая цена, доступность 24/7 из РФ, "
        "безлимитные тарифы с дневным лимитом запросов (здесь — 500/день для демо)."
    )
    chatbot = gr.Chatbot(height=420, type="messages")
    msg = gr.Textbox(label="Ваш запрос", placeholder="Задайте вопрос модели…")
    with gr.Row():
        send = gr.Button("Отправить")
        clear = gr.ClearButton([msg, chatbot])
    counter = gr.Markdown(f"Осталось запросов сегодня: **{remaining()}** из {DAILY_LIMIT}")

    def respond(message, history):
        history, left = chat(message, history)
        return history, gr.update(value=f"Осталось запросов сегодня: **{left}** из {DAILY_LIMIT}")

    send.click(respond, [msg, chatbot], [chatbot, counter])
    msg.submit(respond, [msg, chatbot], [chatbot, counter])

demo.launch()
