import gradio as gr
import datetime
import os

# ===== Конфиг Hy3 демо (HF Space: ZeroGPU) =====
DAILY_LIMIT = 500
MODEL_NAME = os.environ.get("MODEL_NAME", "Qwen/Qwen2.5-7B-Instruct")

# Ленивый загрузчик модели: на ZeroGPU GPU выделяется только внутри
# @spaces.GPU-функции, поэтому и модель, и генерацию держим там.
_PIPELINE = None


def _get_pipeline():
    """Грузим transformers-пайплайн внутри GPU-контекста (с кэшем)."""
    global _PIPELINE
    if _PIPELINE is None:
        import torch
        from transformers import pipeline
        print(f"[hy3] загружаем {MODEL_NAME} на GPU…")
        _PIPELINE = pipeline(
            "text-generation",
            model=MODEL_NAME,
            torch_dtype=torch.bfloat16,
            device_map="auto",
        )
        print("[hy3] модель готова")
    return _PIPELINE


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


def _generate(message):
    """Генерация под @spaces.GPU — GPU доступен только здесь."""
    from spaces import GPU  # ZeroGPU: декоратор даёт доступ к GPU на время вызова
    @GPU
    def _run(msg):
        pipe = _get_pipeline()
        out = pipe(
            f"<|im_start|>user\n{msg}<|im_end|>\n<|im_start|>assistant\n",
            max_new_tokens=400,
            temperature=0.7,
            do_sample=True,
            return_full_text=False,
        )
        return out[0]["generated_text"]
    return _run(message)


def chat(message, history):
    ok, left = _check_and_bump()
    if not ok:
        return history + [{
            "role": "assistant",
            "content": "⛔ Дневной лимит исчерпан (500 запросов/день). В продукте Hy3 этот лимит снимается оплаченным тарифом.",
        }], left

    try:
        answer = _generate(message)
    except Exception as e:
        return history + [{
            "role": "assistant",
            "content": f"⚠️ Инференс недоступен ({e}). Проверьте, что в Settings выбран ZeroGPU и модель доступна.",
        }], left

    return history + [{"role": "assistant", "content": answer}], left


def remaining():
    today = datetime.date.today().isoformat()
    if _state["date"] != today:
        return DAILY_LIMIT
    return max(0, DAILY_LIMIT - _state["count"])


with gr.Blocks(title="Hy3 Inference — демо") as demo:
    gr.Markdown(
        "# Hy3 Inference — демо LLM-инференса из России\n"
        "Живой чат на open-weight модели **Qwen2.5-7B-Instruct** через собственный "
        "инференс на бесплатном GPU-инстансе Hugging Face (ZeroGPU).\n\n"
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
