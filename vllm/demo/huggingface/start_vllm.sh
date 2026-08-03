#!/bin/bash
# Вариант 2: поднимаем свой vLLM с Qwen2.5-7B на GPU-инстансе HF Space (ZeroGPU/T4)
# Этот скрипт запускается ДО app.py (например, в sleep-команде Space или в Docker).
# На HF Space проще: выбрать Hardware = ZeroGPU и запустить vLLM через этот скрипт.

set -e
pip install vllm -q

python -m vllm.entrypoints.openai.api_server \
  --model Qwen/Qwen2.5-7B-Instruct-GPTQ-Int4 \
  --dtype auto \
  --gpu-memory-utilization 0.90 \
  --max-model-len 4096 \
  --port 8000 \
  --host 0.0.0.0 &
