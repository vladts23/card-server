"""Сервер («кухня»): принимает фото товара и возвращает тексты для WB и Ozon."""
import base64
import io
import os
from typing import List, Optional

import anthropic
import httpx
from fastapi import FastAPI, File, Form, Header, HTTPException, Response, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image, ImageFilter
from starlette.concurrency import run_in_threadpool

# Ключи берутся из секретных настроек хостинга, в коде их нет.
ANTHROPIC_API_KEY = os.environ.get("ANTHROPIC_API_KEY", "")
APP_TOKEN = os.environ.get("APP_TOKEN", "")  # ваш пароль от сервера
MODEL = os.environ.get("CLAUDE_MODEL", "claude-sonnet-5-5")
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "")
GEMINI_MODEL = os.environ.get("GEMINI_MODEL", "gemini-nano-banana-2.1")

app = FastAPI(title="Photo to marketplace cards")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

PROMPT = """Ты эксперт по карточкам товаров на российских маркетплейсах. По фото товара составь карточки для Wildberries и Ozon и обязательно заполни форму, вызвав инструмент save_cards. Больше ничего не пиши, только вызови инструмент.
Правила:
- Не выдумывай то, чего не видно на фото: неизвестное оставь пустой строкой и добавь название поля в uncertain.
- WB: название до 60 символов, без капса и эмодзи; описание 1000-2000 символов, связный текст с ключевыми словами; 10-15 поисковых фраз.
- Ozon: название по формуле Тип + Бренд + Модель + ключевые признаки, до 200 символов; аннотация 1000-3000 символов, структурированная; 10-15 ключевых слов; 5-10 хештегов без символа #.
- Характеристики: Бренд, Цвет, Материал, Страна производства, Комплектация и другие, которые видны на фото.
- Инфографика: заголовок до 22 символов, 3-4 преимущества до 26 символов каждое, бейдж до 12 символов.
Пиши по-русски."""

STR = {"type": "string"}
STR_LIST = {"type": "array", "items": STR}
DICT = {"type": "object", "additionalProperties": STR}

SCHEMA = {
    "type": "object",
    "properties": {
        "category": STR,
        "wb": {
            "type": "object",
            "properties": {"title": STR, "description": STR, "characteristics": DICT, "keywords": STR_LIST},
            "required": ["title", "description", "characteristics", "keywords"],
        },
        "oz": {
            "type": "object",
            "properties": {
                "title": STR, "annotation": STR, "characteristics": DICT,
                "keywords": STR_LIST, "hashtags": STR_LIST,
            },
            "required": ["title", "annotation", "characteristics", "keywords", "hashtags"],
        },
        "infographic": {
            "type": "object",
            "properties": {"headline": STR, "benefits": STR_LIST, "badge": STR},
            "required": ["headline", "benefits", "badge"],
        },
        "uncertain": STR_LIST,
    },
    "required": ["category", "wb", "oz", "infographic", "uncertain"],
}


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

    client = anthropic.Anthropic(api_key=ANTHROPIC_API_KEY)
    last_reason = ""
    for attempt in range(2):
        try:
            resp = client.messages.create(
                model=MODEL,
                max_tokens=8000,
                tools=[{"name": "save_cards", "description": "Сохранить готовые карточки товара", "input_schema": SCHEMA}],
                tool_choice={"type": "auto"},
                messages=[{"role": "user", "content": content}],
            )
        except Exception as e:
            raise HTTPException(status_code=502, detail=f"Ошибка при обращении к Claude: {e}")
        last_reason = resp.stop_reason
        for block in resp.content:
            if block.type == "tool_use":
                return block.input
    if last_reason == "max_tokens":
        raise HTTPException(status_code=502, detail="Ответ получился слишком длинным, попробуйте ещё раз")
    raise HTTPException(status_code=502, detail="Claude не вернул карточку, попробуйте ещё раз")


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


STUDIO_PROMPT = (
    "Using the provided photo as the reference, create a clean studio product photograph for an online marketplace listing. "
    "Show exactly the same product: keep its shape, proportions, colors, logo, printed text and packaging details unchanged. "
    "Place it in the center on a pure white background (#FFFFFF), with soft even studio lighting and a soft natural shadow under it. "
    "Do not add any other objects, people, text, watermarks or decorations. Do not redraw or invent details that are not visible in the photo."
)


@app.post("/studio")
async def studio(
    photo: UploadFile = File(...),
    ratio: str = Form("1:1"),
    x_app_token: Optional[str] = Header(None),
):
    """Фото товара -> студийный кадр на белом фоне (Nano Banana). ratio: 1:1 (Ozon) или 3:4 (WB)."""
    if APP_TOKEN and x_app_token != APP_TOKEN:
        raise HTTPException(status_code=401, detail="Неверный пароль")
    if not GEMINI_API_KEY:
        raise HTTPException(status_code=500, detail="На сервере не задан GEMINI_API_KEY")
    if ratio not in ("1:1", "3:4"):
        raise HTTPException(status_code=400, detail="ratio должен быть 1:1 или 3:4")
    try:
        img_b64 = prepare_image(await photo.read())
    except Exception:
        raise HTTPException(status_code=400, detail="Не удалось прочитать фото")

    body = {
        "model": GEMINI_MODEL,
        "input": [
            {"type": "text", "text": STUDIO_PROMPT},
            {"type": "image", "mime_type": "image/jpeg", "data": img_b64},
        ],
        "response_format": {"type": "image", "mime_type": "image/jpeg", "aspect_ratio": ratio, "image_size": "1K"},
    }
    headers = {"x-goog-api-key": GEMINI_API_KEY, "Content-Type": "application/json", "Api-Revision": "2026-05-20"}
    try:
        async with httpx.AsyncClient(timeout=180) as client:
            r = await client.post("https://generativelanguage.googleapis.com/v1beta/interactions", headers=headers, json=body)
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"Не удалось связаться с Google: {type(e).__name__}")
    if r.status_code != 200:
        raise HTTPException(status_code=502, detail=f"Ошибка Google ({r.status_code}): {r.text[:600]}")

    data = r.json()
    found = None
    for step in data.get("steps", []):
        if step.get("type") == "model_output":
            for block in step.get("content", []):
                if block.get("type") == "image" and block.get("data"):
                    found = block
    if not found and isinstance(data.get("output_image"), dict) and data["output_image"].get("data"):
        found = data["output_image"]
    if not found:
        raise HTTPException(status_code=502, detail=f"Google не вернул картинку: {str(data)[:600]}")
    return Response(content=base64.b64decode(found["data"]), media_type=found.get("mime_type", "image/jpeg"))


# ---------- Бесплатный вариант: вырезаем фон маленькой моделью (u2netp) ----------
MODEL_URL = "https://github.com/danielgatis/rembg/releases/download/v0.0.0/u2netp.onnx"
MODEL_PATH = "/tmp/u2netp.onnx"
_sess = None


def get_session():
    """Модель (около 5 МБ) скачивается при первом запросе и держится в памяти."""
    global _sess
    if _sess is None:
        import onnxruntime as ort

        if not os.path.exists(MODEL_PATH) or os.path.getsize(MODEL_PATH) < 1_000_000:
            r = httpx.get(MODEL_URL, follow_redirects=True, timeout=120)
            r.raise_for_status()
            with open(MODEL_PATH, "wb") as f:
                f.write(r.content)
        so = ort.SessionOptions()
        so.intra_op_num_threads = 1
        so.enable_cpu_mem_arena = False
        so.enable_mem_pattern = False
        _sess = ort.InferenceSession(MODEL_PATH, sess_options=so, providers=["CPUExecutionProvider"])
    return _sess


def cutout(img: Image.Image) -> Image.Image:
    """Вырезает товар: возвращает картинку с прозрачным фоном (RGBA)."""
    import numpy as np

    sess = get_session()
    small = img.convert("RGB").resize((320, 320), Image.LANCZOS)
    arr = np.asarray(small, dtype=np.float32)
    arr = arr / max(float(arr.max()), 1e-6)
    arr = (arr - np.array([0.485, 0.456, 0.406], dtype=np.float32)) / np.array([0.229, 0.224, 0.225], dtype=np.float32)
    arr = arr.transpose(2, 0, 1)[None].astype(np.float32)
    out = sess.run(None, {sess.get_inputs()[0].name: arr})[0][0][0]
    mi, ma = float(out.min()), float(out.max())
    out = (out - mi) / (ma - mi + 1e-8)
    mask = Image.fromarray((out * 255).astype("uint8"), "L").resize(img.size, Image.LANCZOS)
    mask = mask.point(lambda v: 0 if v < 25 else (255 if v > 230 else v))
    rgba = img.convert("RGBA")
    rgba.putalpha(mask)
    return rgba


def compose_on_white(cut: Image.Image, ratio: str) -> bytes:
    """Ставит вырезанный товар (RGBA) по центру белого холста с мягкой тенью."""
    size = (1200, 1200) if ratio == "1:1" else (900, 1200)
    bbox = cut.getbbox()
    if bbox:
        cut = cut.crop(bbox)
    max_w, max_h = int(size[0] * 0.84), int(size[1] * 0.84)
    scale = min(max_w / cut.width, max_h / cut.height)
    new_size = (max(1, int(cut.width * scale)), max(1, int(cut.height * scale)))
    cut = cut.resize(new_size, Image.LANCZOS)

    canvas = Image.new("RGB", size, (255, 255, 255))
    x = (size[0] - cut.width) // 2
    y = (size[1] - cut.height) // 2

    # мягкая тень под товаром
    blur = max(4, int(size[0] * 0.015))
    alpha = cut.split()[3].point(lambda a: int(a * 0.28)).filter(ImageFilter.GaussianBlur(blur))
    shadow = Image.new("RGBA", cut.size, (0, 0, 0, 255))
    shadow.putalpha(alpha)
    canvas.paste(shadow, (x, y + int(size[1] * 0.012)), shadow)
    canvas.paste(cut, (x, y), cut)

    buf = io.BytesIO()
    canvas.save(buf, format="JPEG", quality=92)
    return buf.getvalue()


def process_free(raw: bytes, ratio: str) -> bytes:
    img = Image.open(io.BytesIO(raw)).convert("RGB")
    img.thumbnail((1000, 1000))
    return compose_on_white(cutout(img), ratio)


@app.post("/studio-free")
async def studio_free(
    photo: UploadFile = File(...),
    ratio: str = Form("1:1"),
    x_app_token: Optional[str] = Header(None),
):
    """Бесплатно: вырезаем фон и ставим настоящий товар на белый фон. ratio: 1:1 (Ozon) или 3:4 (WB)."""
    if APP_TOKEN and x_app_token != APP_TOKEN:
        raise HTTPException(status_code=401, detail="Неверный пароль")
    if ratio not in ("1:1", "3:4"):
        raise HTTPException(status_code=400, detail="ratio должен быть 1:1 или 3:4")
    raw = await photo.read()
    try:
        data = await run_in_threadpool(process_free, raw, ratio)
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"Не удалось обработать фото: {type(e).__name__}: {str(e)[:300]}")
    return Response(content=data, media_type="image/jpeg")
