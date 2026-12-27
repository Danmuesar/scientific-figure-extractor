import io
import json
import os
import secrets
import tempfile
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from threading import Lock
from typing import List

import fitz
from starlette.background import BackgroundTask
from fastapi import FastAPI, File, Header, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, RedirectResponse

params = {
    "min_shape_area": 10,
    "max_page_area_frac": 0.1,
    "caption_gap": 3.175,
    "iterations": 9,
    "expansion_step": 1.175,
    "max_expansion": 2.0,
    "initial_w_margin_factor": 0.50,
    "initial_h_margin_factor": 0.175,
    "band_min_area": 10.0,
    "band_aspect_low": 0.2,
    "band_aspect_high": 5.0,
    "label_margin": 3,
    "label_max_words": 8,
    "label_max_fontsize": 20.0,
}


app = FastAPI(title="Figure Extractor API")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

BASE_DIR = Path(__file__).resolve().parent
FRONTEND_FILE = BASE_DIR / "figure_extractor_local.html"
REPORT_IMAGE_PREVIEW_LIMIT = 50
UPLOAD_CHUNK_SIZE = 1024 * 1024
DEFAULT_ANON_MONTHLY_PAGE_LIMIT = int(os.getenv("ANON_MONTHLY_PAGE_LIMIT", "25"))
USAGE_STORE_PATH = Path(os.getenv("USAGE_STORE_PATH", str(BASE_DIR / "usage_store.json")))
PAID_ACCOUNTS_PATH = Path(os.getenv("PAID_ACCOUNTS_PATH", str(BASE_DIR / "paid_accounts.json")))
MASTER_API_KEY = os.getenv("MASTER_API_KEY", "")
PAYSTACK_SECRET_KEY = os.getenv("PAYSTACK_SECRET_KEY", "")
PAYSTACK_PLAN_CODE = os.getenv("PAYSTACK_PLAN_CODE", "")
PAID_MONTHLY_PAGE_LIMIT = int(os.getenv("PAID_MONTHLY_PAGE_LIMIT", "500"))
PUBLIC_BASE_URL = os.getenv("PUBLIC_BASE_URL", "")
usage_lock = Lock()


def is_caption(text: str) -> bool:
    normalized = text.strip().lower()
    return normalized.startswith(("figure", "fig.", "fig ", "plate"))


def current_usage_month() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m")


def load_usage_store() -> dict:
    if not USAGE_STORE_PATH.exists():
        return {}
    try:
        return json.loads(USAGE_STORE_PATH.read_text(encoding="utf-8"))
    except Exception:
        return {}


def save_usage_store(store: dict) -> None:
    USAGE_STORE_PATH.write_text(json.dumps(store, ensure_ascii=True, indent=2), encoding="utf-8")


def load_paid_accounts() -> dict:
    if not PAID_ACCOUNTS_PATH.exists():
        return {}
    try:
        return json.loads(PAID_ACCOUNTS_PATH.read_text(encoding="utf-8"))
    except Exception:
        return {}


def save_paid_accounts(accounts: dict) -> None:
    PAID_ACCOUNTS_PATH.write_text(json.dumps(accounts, ensure_ascii=True, indent=2), encoding="utf-8")


def configured_api_keys() -> dict:
    keys = {}
    raw = os.getenv("API_KEYS", "").strip()
    if not raw:
        return keys
    for item in raw.split(","):
        if not item.strip():
            continue
        key, _, limit = item.partition("=")
        key = key.strip()
        if key:
            keys[key] = int(limit.strip() or "0") or None
    return keys


def get_client_id(request: Request, api_key: str | None) -> str:
    if api_key:
        return f"key:{api_key}"
    forwarded_for = request.headers.get("x-forwarded-for", "")
    ip = forwarded_for.split(",")[0].strip() if forwarded_for else (request.client.host if request.client else "unknown")
    return f"anon:{ip}"


def get_monthly_limit(api_key: str | None) -> int | None:
    if api_key and MASTER_API_KEY and api_key == MASTER_API_KEY:
        return None
    keys = configured_api_keys()
    if api_key:
        if api_key in keys:
            return keys[api_key]
        account = load_paid_accounts().get(api_key)
        if account and account.get("active", True):
            return int(account.get("monthly_page_limit", PAID_MONTHLY_PAGE_LIMIT))
        if api_key not in keys:
            raise HTTPException(status_code=401, detail="Invalid API key.")
    return DEFAULT_ANON_MONTHLY_PAGE_LIMIT


def get_usage(client_id: str) -> int:
    month = current_usage_month()
    with usage_lock:
        store = load_usage_store()
        return int(store.get(month, {}).get(client_id, 0))


def ensure_usage_available(client_id: str, monthly_limit: int | None, pages: int) -> None:
    if monthly_limit is None:
        return
    used = get_usage(client_id)
    if used + pages > monthly_limit:
        raise HTTPException(
            status_code=402,
            detail=f"Monthly page limit exceeded. Used {used}/{monthly_limit}; this PDF has {pages} pages.",
        )


def record_usage(client_id: str, pages: int) -> None:
    month = current_usage_month()
    with usage_lock:
        store = load_usage_store()
        month_usage = store.setdefault(month, {})
        month_usage[client_id] = int(month_usage.get(client_id, 0)) + pages
        save_usage_store(store)


def count_pdf_pages(pdf_path: Path) -> int:
    doc = fitz.open(pdf_path)
    try:
        return doc.page_count
    finally:
        doc.close()


def merge_rectangles(rects: List[fitz.Rect]) -> fitz.Rect:
    return fitz.Rect(
        min(r.x0 for r in rects),
        min(r.y0 for r in rects),
        max(r.x1 for r in rects),
        max(r.y1 for r in rects),
    )


def is_ignorable_shape(shape, page_area: float) -> bool:
    rect = fitz.Rect(shape.get("rect", (0, 0, 0, 0)))
    area = rect.width * rect.height
    if area <= 0:
        return True
    if area < params["min_shape_area"]:
        return True
    if area > page_area * params["max_page_area_frac"]:
        return True
    width = shape.get("width")
    if isinstance(width, (int, float)) and width == 0:
        return True
    return False


def clamp_rect_to_page(rect: fitz.Rect, page_rect: fitz.Rect) -> fitz.Rect:
    return fitz.Rect(
        max(rect.x0, page_rect.x0),
        max(rect.y0, page_rect.y0),
        min(rect.x1, page_rect.x1),
        min(rect.y1, page_rect.y1),
    )


def expand_with_labels_and_shapes(
    figure_rect: fitz.Rect,
    text_blocks: List[dict],
    vector_rects: List[fitz.Rect],
    captions: List[fitz.Rect],
) -> fitz.Rect:
    expanded = fitz.Rect(figure_rect)
    w_margin = figure_rect.width * params["initial_w_margin_factor"]
    h_margin = figure_rect.height * params["initial_h_margin_factor"]

    for _ in range(params["iterations"]):
        new_added = False

        top_strip = fitz.Rect(expanded.x0, expanded.y0 - h_margin, expanded.x1, expanded.y0)
        bottom_strip = fitz.Rect(expanded.x0, expanded.y1, expanded.x1, expanded.y1 + h_margin)
        left_strip = fitz.Rect(expanded.x0 - w_margin, expanded.y0, expanded.x0, expanded.y1)
        right_strip = fitz.Rect(expanded.x1, expanded.y0, expanded.x1 + w_margin, expanded.y1)

        for tb in text_blocks:
            tb_rect = tb["rect"]
            if not tb["text"]:
                continue
            if any(tb_rect.intersects(cap) for cap in captions):
                continue
            if tb["words"] > params["label_max_words"]:
                continue
            if tb["max_size"] > params["label_max_fontsize"]:
                continue

            if (
                top_strip.intersects(tb_rect)
                or bottom_strip.intersects(tb_rect)
                or left_strip.intersects(tb_rect)
                or right_strip.intersects(tb_rect)
            ):
                expanded = expanded | tb_rect
                new_added = True

        for vrect in vector_rects:
            if any(vrect.intersects(cap) for cap in captions):
                continue
            if expanded.intersects(vrect):
                continue
            if (
                top_strip.intersects(vrect)
                or bottom_strip.intersects(vrect)
                or left_strip.intersects(vrect)
                or right_strip.intersects(vrect)
            ):
                expanded = expanded | vrect
                new_added = True

        if not new_added:
            break

        w_margin *= params["expansion_step"]
        h_margin *= params["expansion_step"]
        if w_margin > figure_rect.width * params["max_expansion"]:
            break

    expanded = clamp_rect_to_page(expanded, fitz.Rect(0, 0, 1e9, 1e9))
    margin = params.get("label_margin", 0)
    return fitz.Rect(
        expanded.x0 - margin,
        expanded.y0 - margin,
        expanded.x1 + margin,
        expanded.y1 + margin,
    )


def extract_figures_from_document(doc: fitz.Document) -> List[dict]:
    figures = []
    for page_index, page in enumerate(doc):
        page_area = page.rect.width * page.rect.height

        raw_shapes = page.get_drawings()
        vector_shapes = [fitz.Rect(s["rect"]) for s in raw_shapes if not is_ignorable_shape(s, page_area)]

        blocks_dict = page.get_text("dict")["blocks"]
        raster_rects = []
        for block in blocks_dict:
            if block.get("type") == 1:
                raster_rects.append(fitz.Rect(block["bbox"]))

        try:
            for img in page.get_images(full=True):
                xref = img[0]
                try:
                    for rect in page.get_image_rects(xref):
                        image_rect = fitz.Rect(rect)
                        if not any(image_rect == existing for existing in raster_rects):
                            raster_rects.append(image_rect)
                except Exception:
                    pass
        except Exception:
            pass

        shape_items = [{"rect": r, "type": "vector"} for r in vector_shapes]
        shape_items.extend({"rect": r, "type": "raster"} for r in raster_rects)

        text_blocks = []
        captions = []
        caption_text_by_y0 = {}
        for block in blocks_dict:
            if block.get("type") != 0:
                continue

            rect = fitz.Rect(block["bbox"])
            text = "".join(span["text"] for line in block["lines"] for span in line["spans"]).strip()
            if not text:
                continue

            max_size = max(
                (span.get("size", 0) for line in block["lines"] for span in line["spans"]),
                default=0,
            )
            text_blocks.append(
                {
                    "rect": rect,
                    "text": text,
                    "max_size": max_size,
                    "words": len(text.split()),
                }
            )

            if is_caption(text):
                captions.append(rect)
                caption_text_by_y0[rect.y0] = text

        captions.sort(key=lambda rect: rect.y0)
        if not captions:
            continue

        all_vector_rects = [item["rect"] for item in shape_items if item["type"] == "vector"]
        page_figure_index = 0

        for idx, caption_rect in enumerate(captions):
            prev_cap_bottom = 0 if idx == 0 else captions[idx - 1].y1 + params["caption_gap"]
            curr_cap_top = caption_rect.y0
            band_rect = fitz.Rect(page.rect.x0, prev_cap_bottom, page.rect.x1, curr_cap_top)

            band_items = [
                item for item in shape_items if item["rect"].intersects(band_rect) or band_rect.contains(item["rect"])
            ]

            filtered_shapes = []
            for item in band_items:
                rect = item["rect"]
                if item["type"] == "vector":
                    area = rect.width * rect.height
                    if area < params["band_min_area"]:
                        continue
                    aspect = rect.width / rect.height if rect.height > 0 else 0
                    if aspect < params["band_aspect_low"] or aspect > params["band_aspect_high"]:
                        continue
                filtered_shapes.append(rect)

            if not filtered_shapes:
                continue

            figure_box = merge_rectangles(filtered_shapes)
            expanded = expand_with_labels_and_shapes(figure_box, text_blocks, all_vector_rects, captions)
            expanded.y1 = min(expanded.y1, curr_cap_top - params["caption_gap"])
            expanded = clamp_rect_to_page(expanded, page.rect)

            if expanded.width <= 0 or expanded.height <= 0:
                continue

            page_figure_index += 1
            figures.append(
                {
                    "page": page_index + 1,
                    "figure_index": page_figure_index,
                    "caption": caption_text_by_y0.get(caption_rect.y0, ""),
                    "rect": [expanded.x0, expanded.y0, expanded.x1, expanded.y1],
                }
            )

    return figures


def extract_figures_from_path(pdf_path: Path) -> List[dict]:
    doc = fitz.open(pdf_path)
    try:
        return extract_figures_from_document(doc)
    finally:
        doc.close()


def extract_figures(pdf_bytes: bytes) -> List[dict]:
    doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    try:
        return extract_figures_from_document(doc)
    finally:
        doc.close()


def rect_to_bbox(rect: fitz.Rect) -> dict:
    return {
        "x0": rect.x0,
        "y0": rect.y0,
        "x1": rect.x1,
        "y1": rect.y1,
        "width": rect.width,
        "height": rect.height,
        "unit": "pdf_points",
    }


def format_coord(value: float) -> str:
    return f"{value:.2f}"


def insert_wrapped_text(page: fitz.Page, rect: fitz.Rect, text: str, fontsize: float = 10) -> None:
    page.insert_textbox(
        rect,
        text,
        fontsize=fontsize,
        fontname="helv",
        color=(0.12, 0.12, 0.12),
        lineheight=1.2,
    )


def add_coordinates_report_page(
    report: fitz.Document,
    item: dict,
    source_name: str = "",
    image_bytes: bytes | None = None,
    image_omitted: bool = False,
) -> None:
    bbox = item["bbox"]
    page = report.new_page(width=595, height=842)
    page.insert_text((50, 55), "Figure Coordinates Report", fontsize=18, fontname="helv")
    if source_name:
        page.insert_text((50, 78), f"Source PDF: {source_name}", fontsize=10, fontname="helv")
    page.insert_text(
        (50, 100 if source_name else 85),
        f"Page {item['page']} | Figure {item['figure_index']}",
        fontsize=12,
        fontname="helv",
    )

    coord_text = (
        "Final bounding box coordinates in PDF points, measured from the top-left of the page.\n"
        f"x0: {format_coord(bbox['x0'])}\n"
        f"y0: {format_coord(bbox['y0'])}\n"
        f"x1: {format_coord(bbox['x1'])}\n"
        f"y1: {format_coord(bbox['y1'])}\n"
        f"width: {format_coord(bbox['width'])}\n"
        f"height: {format_coord(bbox['height'])}"
    )
    insert_wrapped_text(page, fitz.Rect(50, 130 if source_name else 115, 545, 240), coord_text, fontsize=10)

    caption = item.get("caption") or "No caption detected."
    insert_wrapped_text(page, fitz.Rect(50, 250, 545, 330), f"Caption: {caption}", fontsize=9)

    image_rect = fitz.Rect(50, 355, 545, 790)
    page.draw_rect(image_rect, color=(0.75, 0.75, 0.75), width=0.5)
    if image_bytes:
        page.insert_image(image_rect, stream=image_bytes, keep_proportion=True)
    elif image_omitted:
        insert_wrapped_text(
            page,
            fitz.Rect(70, 535, 525, 610),
            "Preview omitted to keep the report small. The full PNG crop is included in the figures folder.",
            fontsize=10,
        )


def build_coordinates_pdf(report_items: List[dict], source_name: str = "") -> bytes:
    report = fitz.open()
    try:
        if not report_items:
            page = report.new_page(width=595, height=842)
            page.insert_text((50, 70), "Figure Coordinates Report", fontsize=18, fontname="helv")
            insert_wrapped_text(
                page,
                fitz.Rect(50, 105, 545, 160),
                "No figures were detected in this PDF.",
                fontsize=11,
            )
            return report.tobytes()

        for item in report_items:
            add_coordinates_report_page(report, item, source_name, item.get("image_bytes"))

        return report.tobytes()
    finally:
        report.close()


def write_empty_coordinates_report(report_path: Path, source_name: str = "") -> None:
    report = fitz.open()
    try:
        page = report.new_page(width=595, height=842)
        page.insert_text((50, 70), "Figure Coordinates Report", fontsize=18, fontname="helv")
        if source_name:
            page.insert_text((50, 95), f"Source PDF: {source_name}", fontsize=10, fontname="helv")
        insert_wrapped_text(
            page,
            fitz.Rect(50, 125, 545, 180),
            "No figures were detected in this PDF.",
            fontsize=11,
        )
        report.save(report_path)
    finally:
        report.close()


def build_zip(pdf_bytes: bytes, figures: List[dict], source_name: str = "") -> bytes:
    source_doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    try:
        buffer = io.BytesIO()
        manifest = []
        report_items = []

        with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_DEFLATED) as archive:
            for figure in figures:
                page = source_doc[figure["page"] - 1]
                rect = fitz.Rect(figure["rect"])
                pixmap = page.get_pixmap(matrix=fitz.Matrix(2, 2), clip=rect, alpha=False)
                image_bytes = pixmap.tobytes("png")
                image_name = (
                    f"figures/page_{figure['page']:03d}_fig_{figure['figure_index']:02d}.png"
                )
                archive.writestr(image_name, image_bytes)
                bbox = rect_to_bbox(rect)
                manifest.append(
                    {
                        "page": figure["page"],
                        "figure_index": figure["figure_index"],
                        "caption": figure["caption"],
                        "rect": figure["rect"],
                        "bbox": bbox,
                        "crop_path": image_name,
                    }
                )
                report_items.append(
                    {
                        "page": figure["page"],
                        "figure_index": figure["figure_index"],
                        "caption": figure["caption"],
                        "bbox": bbox,
                        "image_bytes": image_bytes,
                    }
                )

            archive.writestr("figures.json", json.dumps(manifest, ensure_ascii=True, indent=2))
            archive.writestr("figure_coordinates.pdf", build_coordinates_pdf(report_items, source_name))

        return buffer.getvalue()
    finally:
        source_doc.close()


def build_zip_to_path(pdf_path: Path, zip_path: Path, figures: List[dict], source_name: str = "") -> None:
    source_doc = fitz.open(pdf_path)
    report = fitz.open()
    report_path = Path(tempfile.NamedTemporaryFile(delete=False, suffix=".pdf").name)
    try:
        manifest = []

        with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
            for figure_index, figure in enumerate(figures):
                page = source_doc[figure["page"] - 1]
                rect = fitz.Rect(figure["rect"])
                pixmap = page.get_pixmap(matrix=fitz.Matrix(2, 2), clip=rect, alpha=False)
                image_bytes = pixmap.tobytes("png")
                image_name = f"figures/page_{figure['page']:03d}_fig_{figure['figure_index']:02d}.png"
                archive.writestr(image_name, image_bytes)

                bbox = rect_to_bbox(rect)
                manifest_item = {
                    "page": figure["page"],
                    "figure_index": figure["figure_index"],
                    "caption": figure["caption"],
                    "rect": figure["rect"],
                    "bbox": bbox,
                    "crop_path": image_name,
                }
                manifest.append(manifest_item)

                add_coordinates_report_page(
                    report,
                    manifest_item,
                    source_name,
                    image_bytes if figure_index < REPORT_IMAGE_PREVIEW_LIMIT else None,
                    image_omitted=figure_index >= REPORT_IMAGE_PREVIEW_LIMIT,
                )
                del pixmap, image_bytes

            archive.writestr("figures.json", json.dumps(manifest, ensure_ascii=True, indent=2))

            if figures:
                report.save(report_path)
            else:
                report.close()
                report = None
                write_empty_coordinates_report(report_path, source_name)
            archive.write(report_path, "figure_coordinates.pdf")
    finally:
        if report is not None:
            report.close()
        source_doc.close()
        safe_unlink(report_path)


def safe_unlink(path: Path) -> None:
    try:
        path.unlink(missing_ok=True)
    except Exception:
        pass


async def save_upload_to_temp(file: UploadFile) -> Path:
    suffix = Path(file.filename or "").suffix or ".pdf"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp_path = Path(tmp.name)
        while True:
            chunk = await file.read(UPLOAD_CHUNK_SIZE)
            if not chunk:
                break
            tmp.write(chunk)
    return tmp_path


def cleanup_paths(*paths: Path) -> None:
    for path in paths:
        safe_unlink(path)


@app.get("/health")
def healthcheck():
    return {"status": "ok"}


@app.get("/usage")
def usage(request: Request, x_api_key: str | None = Header(default=None)):
    monthly_limit = get_monthly_limit(x_api_key)
    client_id = get_client_id(request, x_api_key)
    used = get_usage(client_id)
    return {
        "used_pages": used,
        "monthly_page_limit": monthly_limit,
        "remaining_pages": None if monthly_limit is None else max(0, monthly_limit - used),
        "authenticated": bool(x_api_key),
    }


@app.post("/billing/create-checkout-session")
async def create_checkout_session(request: Request):
    if not PAYSTACK_SECRET_KEY or not PAYSTACK_PLAN_CODE:
        raise HTTPException(status_code=503, detail="Paystack checkout is not configured.")

    body = await request.json()
    email = str(body.get("email", "")).strip()
    if not email or "@" not in email:
        raise HTTPException(status_code=400, detail="Enter a valid email address to continue.")
    base_url = PUBLIC_BASE_URL or str(request.base_url).rstrip("/")
    payload = json.dumps({
        "email": email,
        "plan": PAYSTACK_PLAN_CODE,
        "callback_url": f"{base_url}/billing/callback",
        "metadata": {"product": "scientific-figure-extractor"},
    }).encode("utf-8")
    req = urllib.request.Request(
        "https://api.paystack.co/transaction/initialize",
        data=payload,
        headers={"Authorization": f"Bearer {PAYSTACK_SECRET_KEY}", "Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=20) as response:
            result = json.loads(response.read().decode("utf-8"))
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
        raise HTTPException(status_code=502, detail="Could not reach Paystack. Please try again.") from exc
    if not result.get("status") or not result.get("data", {}).get("authorization_url"):
        raise HTTPException(status_code=502, detail="Paystack could not start checkout.")
    return {"checkout_url": result["data"]["authorization_url"]}


@app.get("/billing/callback")
def billing_callback(reference: str | None = None):
    if not reference or not PAYSTACK_SECRET_KEY:
        return RedirectResponse("/")

    verify_req = urllib.request.Request(
        f"https://api.paystack.co/transaction/verify/{urllib.parse.quote(reference, safe='')}",
        headers={"Authorization": f"Bearer {PAYSTACK_SECRET_KEY}"},
        method="GET",
    )
    try:
        with urllib.request.urlopen(verify_req, timeout=20) as response:
            result = json.loads(response.read().decode("utf-8"))
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError):
        return HTMLResponse("<h2>Payment verification failed</h2><p>Please contact support.</p>", status_code=502)

    transaction = result.get("data", {})
    if not result.get("status") or transaction.get("status") != "success":
        return HTMLResponse("<h2>Payment was not completed</h2><p>No access key was issued.</p>", status_code=402)

    with usage_lock:
        accounts = load_paid_accounts()
        existing_key = next(
            (key for key, account in accounts.items() if account.get("reference") == reference),
            None,
        )
        api_key = existing_key or secrets.token_urlsafe(24)
        if not existing_key:
            accounts[api_key] = {
                "email": transaction.get("customer", {}).get("email", ""),
                "reference": reference,
                "monthly_page_limit": PAID_MONTHLY_PAGE_LIMIT,
                "active": True,
                "created_at": datetime.now(timezone.utc).isoformat(),
            }
            save_paid_accounts(accounts)

    key_for_js = json.dumps(api_key)
    return HTMLResponse(f"""
        <!doctype html><html><body>
        <h2>Payment confirmed</h2>
        <p>Your paid access is being activated.</p>
        <script>
          localStorage.setItem('figureExtractorApiKey', {key_for_js});
          window.location.replace('/');
        </script>
        <p>If you are not redirected, <a href='/'>return to the app</a>.</p>
        </body></html>
    """)


@app.get("/")
def index():
    if not FRONTEND_FILE.exists():
        raise HTTPException(status_code=404, detail="Frontend file not found.")
    return FileResponse(FRONTEND_FILE)


@app.post("/extract")
async def extract(
    request: Request,
    file: UploadFile = File(...),
    x_api_key: str | None = Header(default=None),
):
    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Please upload a PDF file.")

    pdf_path = await save_upload_to_temp(file)
    zip_path = Path(tempfile.NamedTemporaryFile(delete=False, suffix=".zip").name)
    safe_unlink(zip_path)
    if pdf_path.stat().st_size == 0:
        safe_unlink(pdf_path)
        raise HTTPException(status_code=400, detail="Uploaded PDF was empty.")

    try:
        monthly_limit = get_monthly_limit(x_api_key)
        client_id = get_client_id(request, x_api_key)
        page_count = count_pdf_pages(pdf_path)
        ensure_usage_available(client_id, monthly_limit, page_count)
        figures = extract_figures_from_path(pdf_path)
        build_zip_to_path(pdf_path, zip_path, figures, file.filename)
        record_usage(client_id, page_count)
    except HTTPException:
        cleanup_paths(pdf_path, zip_path)
        raise
    except Exception as exc:
        cleanup_paths(pdf_path, zip_path)
        raise HTTPException(status_code=500, detail=f"Extraction failed: {exc}") from exc

    return FileResponse(
        zip_path,
        media_type="application/zip",
        filename="figures.zip",
        background=BackgroundTask(cleanup_paths, pdf_path, zip_path),
    )
