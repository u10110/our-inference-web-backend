---
title: Hy3 Inference — LLM демо из России
emoji: 🇷🇺
colorFrom: blue
colorTo: red
sdk: gradio
sdk_version: "4.44.0"
app_file: app.py
pinned: false
---

# Hy3 Inference — Demo Space (Hugging Face)

Бесплатное демо LLM-инференса из России. Запускается на Hugging Face Space
(ZeroGPU), чтобы показать живую работу шлюза Hy3 без затрат на железо.

## Что внутри
- `app.py` — Gradio-чат на open-weight модели **Qwen2.5-7B-Instruct**,
  который держит дневной лимит запросов (500/день) и генерирует текст
  локально на выделенном GPU через `@spaces.GPU`.
- `requirements.txt` — зависимости.
- `start_vllm.sh` — альтернативный вариант с собственным vLLM-сервером
  (для выделенных GPU-инстансов, не ZeroGPU).

## Деплой на Hugging Face
1. Создать Space: https://huggingface.co/new-space → выбрать Gradio SDK.
2. Запушить этот репозиторий в ветку `main`.
3. В Settings → Hardware выбрать бесплатный `ZeroGPU`.
4. Готово — публичная ссылка на живое демо.

## Примечание
Демо работает на бесплатном инстансе (не 24/7, без SLA). Продакшн-версия
Hy3 крутится на выделенной RTX 4090 и даёт предсказуемую цену + дневной лимит
для платных клиентов.
