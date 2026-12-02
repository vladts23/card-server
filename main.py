"""Сервер («кухня»): принимает фото товара и возвращает тексты для WB и Ozon."""
import base64
import io
import json
import os
import re
from typing import List, Optional

import anthropic
from fastapi import FastAPI, File, Form, Header, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image

# Ключи берутся из секретных настроек хостинга, в коде их нет.
ANTHROPIC_API_KEY = os.environ.get("ANTHROPIC_API_KEY", "")
APP_TOKEN = os.environ.get("APP_TOKEN", "")  # ваш пароль от сервера
MODEL = os.environ.get("CLAUDE_MODEL", "claude-sonnet-5-5")

app = FastAPI(title="Photo to marketplace cards")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

PROMPT = """Ты эксперт по карточкам товаров на российских маркетплейсах. По фото товара составь карточки для Wildberries и Ozon.
Не выдумывай то, чего не видно: неизвестное оставь пустой строкой "" и добавь название поля в "uncertain".
Верни ТОЛЬКО JSON без markdown:
{"category":"предполагаемая категория",
"wb":{"title":"до 60 символов, без капса и эмодзи","description":"1000-2000 символов, связный текст с ключевыми словами","characteristics":{"Бренд":"","Цвет":"","Материал":"","Страна производства":"","Комплектация":""},"keywords":["10-15 поисковых фраз"]},
"oz":{"title":"Тип + Бренд + Модель + ключевые признаки, до 200 символов","annotation":"1000-3000 символов, структурированное описание","characteristics":{"Тип":"","Бренд":"","Цвет":"","Материал":"","Страна-изготовитель":"","Комплектация":""},"keywords":["10-15 слов"],"hashtags":["5-10 хештегов без #"]},
"infographic":{"headline":"до 22 символов","benefits":["3-4 преимущества до 26 символов"],"badge":"до 12 символов"},
"uncertain":["поля для проверки"]}
Добавь в characteristics другие характеристики, которые видны на фото. Пиши по-русски."""


def prepare_image(raw: bytes) -> str:
    """Уменьшает фото и превращает в текст (base64), как требует Claude."""
    img = Image.open(io.BytesIO(raw)).convert("RGB")
    img.thumbnail((1568, 1568))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=85)
    return base64.standard_b64encode(buf.getvalue()).decode("utf-8")


@app.get("/")
def health():
    return {"status": "ok"}


def run_cards(raw_photos: List[bytes], hint: Optional[str], token: Optional[str]):
    if APP_TOKEN and token != APP_TOKEN:
        raise HTTPException(status_code=401, detail="Неверный пароль")
    if not ANTHROPIC_API_KEY:
        raise HTTPException(status_code=500, detail="На сервере не задан ANTHROPIC_API_KEY")
    if not raw_photos or len(raw_photos) > 4:
        raise HTTPException(status_code=400, detail="Нужно от 1 до 4 фото")

    content = []
    for raw in raw_photos:
        try:
            data = prepare_image(raw)
        except Exception:
            raise HTTPException(status_code=400, detail="Не удалось прочитать фото")
        content.append({"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": data}})

    text = PROMPT
    if hint:
        text += "\nПодсказка от продавца: " + hint[:500]
    content.append({"type": "text", "text": text})

    try:
        client = anthropic.Anthropic(api_key=ANTHROPIC_API_KEY)
        resp = client.messages.create(
            model=MODEL, max_tokens=3000, messages=[{"role": "user", "content": content}]
        )
        raw_text = "".join(b.text for b in resp.content if b.type == "text")
        match = re.search(r"\{.*\}", raw_text, re.S)
        return json.loads(match.group(0))
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"Ошибка при обращении к Claude: {e}")


@app.post("/cards")
async def make_cards(
    photos: List[UploadFile] = File(...),
    hint: Optional[str] = Form(None),
    x_app_token: Optional[str] = Header(None),
):
    """Для приложения: до 4 фото сразу."""
    return run_cards([await p.read() for p in photos], hint, x_app_token)


@app.post("/test")
async def test_card(
    photo: UploadFile = File(...),
    hint: Optional[str] = Form(None),
    x_app_token: Optional[str] = Header(None),
):
    """Для проверки на странице /docs: одно фото, обычная кнопка выбора файла."""
    return run_cards([await photo.read()], hint, x_app_token)
