# Hy3 Inference — Demo Space (Hugging Face)

Бесплатное демо LLM-инференса из России. Запускается на Hugging Face Space
(cpu / free GPU), чтобы показать живую работу шлюза Hy3 без затрат на железо.

## Что внутри
- `app.py` — Gradio-чат, который держит дневной лимит запросов (500/день) и
  стучится в vLLM-совместимый endpoint. Для демо endpoint = локальный vLLM
  (если Space с GPU) либо публичный open-weight API.
- `requirements.txt` — зависимости.
- `start_vllm.sh` — команда поднять vLLM с Qwen2.5-7B на GPU (для Spaces с GPU).

## Деплой на Hugging Face
1. Создать Space: https://huggingface.co/new-space → выбрать Gradio SDK.
2. Запушить этот репозиторий в ветку `main`.
3. В Settings → Hardware выбрать бесплатный `ZeroGPU` или `T4 small`.
4. Готово — публичная ссылка на живое демо.

## Примечание
Демо работает на бесплатном инстансе (не 24/7, без SLA). Продакшн-версия
Hy3 крутится на выделенной RTX 4090 и даёт предсказуемую цену + дневной лимит
для платных клиентов.
