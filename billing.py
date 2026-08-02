"""Биллинг: интеграция с Robokassa (Ч.2 Бэкенд Web).

SKELETON — рабочая структура, без реальных ключей и без подключения к PSP.
Логика оплаты и подписок держится рядом с БД доступа (источник истины по лимитам),
поэтому модуль импортируется из main.py и пишет туда же.

Поток (см. схему):
  1. POST /billing/subscribe  -> создаём Payment(pending), возвращаем редирект-ссылку
  2. юзер платит на стороне Robokassa
  3. POST /billing/result    -> verify(Пароль#2), activate(Subscription), сохр. OpKey, OK{InvId}
  4. крон: рекуррент по OpKey раз в период (recurring billing)
"""

from __future__ import annotations
import hashlib
import hmac
import os
import uuid
from datetime import datetime, timedelta, timezone
from typing import Optional

# ─── Конфиг (через .env; секреты не хардкодим) ──────────────────
ROBOKASSA_MERCHANT_LOGIN = os.getenv("ROBOKASSA_MERCHANT_LOGIN", "")
ROBOKASSA_PASSWORD1 = os.getenv("ROBOKASSA_PASSWORD1", "")  # подпись исходящей ссылки
ROBOKASSA_PASSWORD2 = os.getenv("ROBOKASSA_PASSWORD2", "")  # проверка входящего webhook
ROBOKASSA_IS_TEST = os.getenv("ROBOKASSA_IS_TEST", "1") == "1"
ROBOKASSA_BASE_URL = "https://auth.robokassa.ru/Merchant/Index.aspx"

# Тарифы (совпадают с PLAN_* в main.py; суммы в руб.)
PLAN_PRICE_RUB = {"starter": 990, "pro": 2990, "enterprise": 9990}
PLAN_PERIOD_DAYS = {"starter": 30, "pro": 30, "enterprise": 30}


# ─── Подпись (по статье: MD5(Login:OutSum:InvId:Pass1)) ─────────
def _md5_signature(*parts: str) -> str:
    raw = ":".join(str(p) for p in parts)
    return hashlib.md5(raw.encode("utf-8")).hexdigest().upper()


def compute_payment_signature(out_sum: str, inv_id: str) -> str:
    """Подпись для формирования ссылки на оплату (Пароль #1)."""
    return _md5_signature(ROBOKASSA_MERCHANT_LOGIN, out_sum, inv_id, ROBOKASSA_PASSWORD1)


def compute_result_signature(out_sum: str, inv_id: str) -> str:
    """Подпись для проверки входящего webhook (Пароль #2)."""
    return _md5_signature(ROBOKASSA_MERCHANT_LOGIN, out_sum, inv_id, ROBOKASSA_PASSWORD2)


def verify_result(params: dict) -> bool:
    """Проверяет подлинность уведомления от Robokassa (Result URL).

    params: словарь с ключами OutSum, InvId, SignatureValue (+ опц. опции Email).
    Возвращает True, если подпись совпадает.
    """
    out_sum = str(params.get("OutSum", ""))
    inv_id = str(params.get("InvId", ""))
    got = str(params.get("SignatureValue", "")).upper()
    expected = compute_result_signature(out_sum, inv_id)
    # hmac.compare_digest — защита от timing-атак
    return hmac.compare_digest(got, expected)


# ─── Формирование ссылки на оплату ──────────────────────────────
def build_payment_url(inv_id: str, out_sum: str, description: str,
                      user_email: Optional[str] = None) -> str:
    """Возвращает URL платёжной страницы Robokassa с подписью."""
    signature = compute_payment_signature(out_sum, inv_id)
    qs = (
        f"MerchantLogin={ROBOKASSA_MERCHANT_LOGIN}"
        f"&OutSum={out_sum}"
        f"&InvId={inv_id}"
        f"&Description={description}"
        f"&SignatureValue={signature}"
    )
    if user_email:
        qs += f"&Email={user_email}"
    if ROBOKASSA_IS_TEST:
        qs += "&IsTest=1"
    return f"{ROBOKASSA_BASE_URL}?{qs}"


# ─── SKELETON: бизнес-операции (реализуются в main.py с БД) ─────
def new_inv_id() -> str:
    """Уникальный номер заказа (InvId) для Robokassa."""
    return uuid.uuid4().hex[:16]


def price_for_plan(plan: str) -> int:
    return PLAN_PRICE_RUB.get(plan, PLAN_PRICE_RUB["starter"])


def next_period_end(plan: str) -> datetime:
    return datetime.now(timezone.utc) + timedelta(days=PLAN_PERIOD_DAYS.get(plan, 30))


# Заглушки для будущих рекуррентных списаний (token billing через OpKey).
# OpKey приходит в уведомлении Result2 при первом платеже и хранится зашифрованно.
def build_recurring_url(op_key: str, inv_id: str, out_sum: str) -> str:
    """SKELETON: повторное списание по сохранённой карте (OpKey).

    Реальный эндпоинт Robokassa: /Merchant/Payment/Single
    Документация: docs.robokassa.ru -> Дополнительные интерфейсы -> Recurring.
    """
    raise NotImplementedError("recurring billing через OpKey — реализовать при подключении")
