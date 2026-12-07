import os
import cv2
import httpx
import numpy as np
from fastapi import FastAPI, Request, Response, Query
from scipy import ndimage

app = FastAPI(title="WhatsApp Rice Grain Analyzer v5")

WHATSAPP_TOKEN = os.getenv("WHATSAPP_TOKEN", "")
PHONE_NUMBER_ID = os.getenv("PHONE_NUMBER_ID", "")
VERIFY_TOKEN = os.getenv("VERIFY_TOKEN", "rice_bot_2026")
ALLOWED_NUMBERS = os.getenv("ALLOWED_NUMBERS", "*")

GRAPH_API_VERSION = "v20.0"


def is_allowed(sender: str) -> bool:
    if ALLOWED_NUMBERS.strip() == "*" or not ALLOWED_NUMBERS.strip():
        return True
    allowed_set = {n.strip().lstrip("+") for n in ALLOWED_NUMBERS.split(",") if n.strip()}
    return sender.lstrip("+") in allowed_set


def analyze_rice_image(image_bytes: bytes) -> str:
    np_arr = np.frombuffer(image_bytes, np.uint8)
    img = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
    if img is None:
        return "Could not read the image. Please send a clear photo of rice grains on a dark, plain background."

    # Resize very large images for faster processing while keeping detail
    h, w = img.shape[:2]
    max_dim = 1600
    if max(h, w) > max_dim:
        scale = max_dim / max(h, w)
        img = cv2.resize(img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)

    # Segment light grains from a darker background using Otsu thresholding
    _, thresh = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    # Clean small noise and separate lightly touching grains
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    opening = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel, iterations=2)
    dist = ndimage.distance_transform_edt(opening)
    local_max = dist > (0.35 * dist.max())
    markers, _ = ndimage.label(local_max)

    contours, _ = cv2.findContours(opening, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    grains = []
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < 40:
            continue
        rect = cv2.minAreaRect(cnt)
        (_, _), (rw, rh), _ = rect
        length = max(rw, rh)
        width = min(rw, rh)
        if width <= 0 or length <= 0:
            continue

        # Measure brightness & saturation inside each grain for chalky / discoloured estimates
        mask = np.zeros(gray.shape, dtype=np.uint8)
        cv2.drawContours(mask, [cnt], -1, 255, -1)
        mean_v = cv2.mean(hsv[:, :, 2], mask=mask)[0]
        mean_s = cv2.mean(hsv[:, :, 1], mask=mask)[0]

        grains.append({
            "length": length,
            "width": width,
            "ratio": length / width,
            "area": area,
            "val": mean_v,
            "sat": mean_s,
        })

    total = len(grains)
    if total < 5:
        return (
            "Too few rice grains detected. "
            "Spread the grains in a single layer on a dark/black matte background with good lighting and try again."
        )

    lengths = np.array([g["length"] for g in grains])
    widths = np.array([g["width"] for g in grains])
    ratios = np.array([g["ratio"] for g in grains])

    # Estimate full-grain reference length using the 75th percentile
    ref_length = float(np.percentile(lengths, 75))
    broken_threshold = 0.75 * ref_length

    broken_count = int(np.sum(lengths < broken_threshold))
    whole_count = total - broken_count
    broken_pct = (broken_count / total) * 100.0
    whole_pct = (whole_count / total) * 100.0

    # Chalky: very high brightness + very low saturation
    chalky_count = sum(1 for g in grains if g["val"] > 205 and g["sat"] < 35)
    chalky_pct = (chalky_count / total) * 100.0

    # Discoloured / damaged: noticeably darker or higher colour saturation
    discoloured_count = sum(1 for g in grains if g["val"] < 140 or g["sat"] > 95)
    discoloured_pct = (discoloured_count / total) * 100.0

    avg_ratio = float(np.mean(ratios))
    if avg_ratio >= 3.0:
        shape_class = "Slender"
    elif avg_ratio >= 2.0:
        shape_class = "Medium"
    else:
        shape_class = "Bold / Short"

    report = (
        "*Rice Grain Analysis Report*\n"
        "-------------------------\n"
        f"Total Grains Counted: {total}\n"
        f"Whole Grains: {whole_count} ({whole_pct:.1f}%)\n"
        f"Broken Grains (<75% len): {broken_count} ({broken_pct:.1f}%)\n"
        f"Avg L/W Ratio: {avg_ratio:.2f} ({shape_class})\n"
        f"Chalky Grains (est.): {chalky_count} ({chalky_pct:.1f}%)\n"
        f"Discoloured Grains (est.): {discoloured_count} ({discoloured_pct:.1f}%)\n"
        "-------------------------\n"
        "_Tip: Spread grains without overlapping on a dark background for best accuracy._"
    )
    return report


async def download_whatsapp_media(media_id: str) -> bytes:
    headers = {"Authorization": f"Bearer {WHATSAPP_TOKEN}"}
    async with httpx.AsyncClient(timeout=30.0) as client:
        meta_url = f"https://graph.facebook.com/{GRAPH_API_VERSION}/{media_id}"
        meta_resp = await client.get(meta_url, headers=headers)
        meta_resp.raise_for_status()
        media_url = meta_resp.json()["url"]

        img_resp = await client.get(media_url, headers=headers)
        img_resp.raise_for_status()
        return img_resp.content


async def send_whatsapp_text(to: str, body: str) -> None:
    url = f"https://graph.facebook.com/{GRAPH_API_VERSION}/{PHONE_NUMBER_ID}/messages"
    headers = {
        "Authorization": f"Bearer {WHATSAPP_TOKEN}",
        "Content-Type": "application/json",
    }
    payload = {
        "messaging_product": "whatsapp",
        "to": to,
        "type": "text",
        "text": {"body": body},
    }
    async with httpx.AsyncClient(timeout=20.0) as client:
        resp = await client.post(url, headers=headers, json=payload)
        resp.raise_for_status()


@app.get("/")
async def health():
    return {"status": "ok", "service": "whatsapp_rice_analyzer_v5"}


@app.get("/webhook")
async def verify_webhook(
    hub_mode: str = Query(None, alias="hub.mode"),
    hub_verify_token: str = Query(None, alias="hub.verify_token"),
    hub_challenge: str = Query(None, alias="hub.challenge"),
):
    if hub_mode == "subscribe" and hub_verify_token == VERIFY_TOKEN:
        return Response(content=hub_challenge or "", media_type="text/plain")
    return Response(content="Forbidden", status_code=403)


@app.post("/webhook")
async def receive_webhook(request: Request):
    data = await request.json()
    try:
        entries = data.get("entry", [])
        for entry in entries:
            for change in entry.get("changes", []):
                value = change.get("value", {})
                messages = value.get("messages", [])
                for msg in messages:
                    sender = msg.get("from", "")
                    if not sender or not is_allowed(sender):
                        continue

                    msg_type = msg.get("type")
                    if msg_type == "image":
                        media_id = msg["image"]["id"]
                        img_bytes = await download_whatsapp_media(media_id)
                        reply_text = analyze_rice_image(img_bytes)
                        await send_whatsapp_text(sender, reply_text)
                    else:
                        await send_whatsapp_text(
                            sender,
                            "Please send a photo of rice grains spread on a dark background to get an analysis report.",
                        )
    except Exception as e:
        print(f"Webhook error: {e}")

    return {"status": "received"}
