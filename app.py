import argparse
import base64
import io
import os
import socket
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import webbrowser

import gradio as gr
import numpy as np
import uvicorn
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageOps

from src.detection import (
    analyze_freshness,
    analyze_freshness_structured,
    get_model_info,
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
STATIC_DIR = os.path.join(BASE_DIR, "static")
SAMPLES_DIR = os.path.join(STATIC_DIR, "samples")
MAX_IMAGE_BYTES = 10 * 1024 * 1024  # 10 MB

SAMPLE_PRESETS = [
    {
        "id": "fresh_apple",
        "name": "Fresh Red Apple",
        "category": "Fruit",
        "filename": "fresh_apple.png",
        "description": "Smooth glossy skin with uniform coloration and minimal surface blemishes.",
    },
    {
        "id": "fresh_tomato",
        "name": "Fresh Vine Tomato",
        "category": "Vegetable",
        "filename": "fresh_tomato.png",
        "description": "Firm bright red epidermis with healthy stem calyx and high surface smoothness.",
    },
    {
        "id": "aging_banana",
        "name": "Ripening / Aging Banana",
        "category": "Fruit",
        "filename": "aging_banana.png",
        "description": "Moderate sugar spotting and localized browning along the peel surface.",
    },
    {
        "id": "spoiled_onion",
        "name": "Spoiled Red Onion",
        "category": "Vegetable",
        "filename": "spoiled_onion.png",
        "description": "Pronounced dark fungal/rot patches and dehydrated epidermal wrinkling.",
    },
]
PRESET_MAP = {item["id"]: item for item in SAMPLE_PRESETS}


def _decode_image_bytes(raw_bytes):
    """Decode uploaded or downloaded image bytes into a normalized RGB numpy array."""
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="The provided image is empty.")
    if len(raw_bytes) > MAX_IMAGE_BYTES:
        raise HTTPException(
            status_code=413,
            detail="Image exceeds the 10 MB upload limit. Please use a smaller file.",
        )
    try:
        with Image.open(io.BytesIO(raw_bytes)) as img:
            img = ImageOps.exif_transpose(img)
            rgb_img = img.convert("RGB")
            return np.asarray(rgb_img, dtype=np.uint8)
    except Exception as exc:
        raise HTTPException(
            status_code=400,
            detail="Unsupported or corrupted image file. Use JPEG, PNG, or WebP.",
        ) from exc


def _fetch_image_from_url(url):
    """Fetch an image from an HTTP/HTTPS URL with strict size and content checks."""
    cleaned = url.strip()
    parsed = urllib.parse.urlparse(cleaned)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise HTTPException(
            status_code=400,
            detail="Please enter a valid http:// or https:// image URL.",
        )

    req = urllib.request.Request(
        cleaned,
        headers={"User-Agent": "VegetableQualityChecker/2.0"},
    )
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            content_type = resp.headers.get("Content-Type", "")
            if content_type and not content_type.lower().startswith("image/"):
                raise HTTPException(
                    status_code=400,
                    detail=f"URL did not return an image (Content-Type: {content_type}).",
                )
            data = resp.read(MAX_IMAGE_BYTES + 1)
            if len(data) > MAX_IMAGE_BYTES:
                raise HTTPException(
                    status_code=413,
                    detail="Remote image exceeds the 10 MB limit.",
                )
            return data
    except HTTPException:
        raise
    except urllib.error.HTTPError as exc:
        raise HTTPException(
            status_code=400,
            detail=f"Failed to download image (HTTP {exc.code}).",
        ) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=400,
            detail="Could not fetch image from the provided URL. Check that it is publicly reachable.",
        ) from exc


def _encode_png_data_uri(rgb_array, max_dim=1280):
    """Encode an RGB numpy array into a base64 PNG data URI for crisp display."""
    img = Image.fromarray(rgb_array)
    if max(img.size) > max_dim:
        img.thumbnail((max_dim, max_dim), Image.Resampling.LANCZOS)
    buffer = io.BytesIO()
    img.save(buffer, format="PNG", optimize=True)
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    return f"data:image/png;base64,{encoded}"


def create_fastapi_app():
    """Create the FastAPI application serving the modern quality inspection UI and API."""
    api = FastAPI(
        title="Vegetable Quality Checker",
        description="Hybrid MobileNetV3-Small & OpenCV freshness and spoilage inspection web app.",
        version="2.0.0",
    )

    if os.path.isdir(STATIC_DIR):
        api.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

    @api.get("/")
    async def serve_index():
        index_path = os.path.join(STATIC_DIR, "index.html")
        if not os.path.exists(index_path):
            return JSONResponse(
                status_code=500,
                content={"detail": "Frontend assets missing in static/index.html."},
            )
        return FileResponse(index_path)

    @api.get("/api/health")
    async def health():
        info = get_model_info()
        return {"status": "ok", **info}

    @api.get("/api/presets")
    async def list_presets():
        presets = []
        for item in SAMPLE_PRESETS:
            sample_path = os.path.join(SAMPLES_DIR, item["filename"])
            if os.path.exists(sample_path):
                presets.append(
                    {
                        "id": item["id"],
                        "name": item["name"],
                        "category": item["category"],
                        "description": item["description"],
                        "image_url": f"/static/samples/{item['filename']}",
                    }
                )
        return {"presets": presets}

    @api.post("/api/analyze")
    async def analyze_endpoint(
        file: UploadFile = File(default=None),
        image_url: str = Form(default=""),
        preset_id: str = Form(default=""),
        sensitivity: float = Form(default=1.0),
        target_usage: str = Form(default="retail"),
        min_freshness: int = Form(default=75),
    ):
        start_ts = time.perf_counter()
        source_name = "Uploaded Image"

        if file is not None and file.filename:
            raw_bytes = await file.read()
            source_name = file.filename
        elif preset_id.strip():
            preset = PRESET_MAP.get(preset_id.strip())
            if preset is None:
                raise HTTPException(status_code=400, detail="Unknown sample preset.")
            sample_path = os.path.join(SAMPLES_DIR, preset["filename"])
            if not os.path.exists(sample_path):
                raise HTTPException(status_code=404, detail="Sample preset file missing.")
            with open(sample_path, "rb") as f:
                raw_bytes = f.read()
            source_name = preset["name"]
        elif image_url.strip():
            raw_bytes = _fetch_image_from_url(image_url)
            parsed = urllib.parse.urlparse(image_url.strip())
            source_name = os.path.basename(parsed.path) or parsed.netloc
        else:
            raise HTTPException(
                status_code=400,
                detail="Please upload an image, capture a camera frame, pick a sample preset, or paste an image URL.",
            )

        rgb_image = _decode_image_bytes(raw_bytes)
        normalized_usage = (
            target_usage.strip().lower()
            if target_usage.strip().lower() in ("retail", "processing", "export")
            else "retail"
        )

        analysis = analyze_freshness_structured(
            rgb_image,
            sensitivity=sensitivity,
            target_usage=normalized_usage,
            min_freshness=min_freshness,
        )
        if analysis is None:
            raise HTTPException(
                status_code=422, detail="Unable to process the supplied image."
            )

        elapsed_ms = round((time.perf_counter() - start_ts) * 1000.0, 1)

        return {
            "model_loaded": analysis["model_loaded"],
            "mode": analysis["mode"],
            "architecture": analysis["architecture"],
            "ai_status": analysis["ai_status"],
            "ai_confidence": analysis["ai_confidence"],
            "status": analysis["status"],
            "grade": analysis["grade"],
            "freshness_score": analysis["freshness_score"],
            "spoilage_percent": analysis["spoilage_percent"],
            "texture_smoothness": analysis["texture_smoothness"],
            "sensitivity": analysis["sensitivity"],
            "sensitivity_label": analysis["sensitivity_label"],
            "heuristic_override": analysis["heuristic_override"],
            "target_usage": analysis["target_usage"],
            "min_freshness": analysis["min_freshness"],
            "passes_threshold": analysis["passes_threshold"],
            "verdict": analysis["verdict"],
            "estimated_fresh_days_min": analysis["estimated_fresh_days_min"],
            "estimated_fresh_days_max": analysis["estimated_fresh_days_max"],
            "estimated_fresh_label": analysis["estimated_fresh_label"],
            "ambient_days_label": analysis["ambient_days_label"],
            "refrigerated_days_label": analysis["refrigerated_days_label"],
            "storage_tip": analysis["storage_tip"],
            "roi_box": analysis["roi_box"],
            "image_size": analysis["image_size"],
            "explanation": analysis["explanation"],
            "source_name": source_name,
            "analysis_ms": elapsed_ms,
            "original_image": _encode_png_data_uri(analysis["rgb"]),
            "overlay_image": _encode_png_data_uri(analysis["viz_overlay"]),
            "heatmap_image": _encode_png_data_uri(analysis["viz_hard"]),
        }

    return api


# --- Legacy Gradio UI (preserved via --ui gradio) ---
def run_detection(image, sensitivity):
    """Function called by legacy Gradio interface."""
    if image is None:
        return "Please upload an image.", None

    _, details, viz = analyze_freshness(image, sensitivity)
    return details, viz


def build_gradio_demo():
    """Build the classic Gradio Blocks interface."""
    with gr.Blocks(title="Food Quality Detection System (AI Edition)") as demo:
        gr.Markdown("# Food Quality Detection System (AI Powered)")
        gr.Markdown(
            "Using MobileNetV3-Small + OpenCV heuristics to identify fresh vs rotten produce."
        )

        with gr.Row():
            with gr.Column():
                food_input = gr.Image(label="Upload Food Image", type="numpy")
                sensitivity_slider = gr.Slider(
                    minimum=0.1,
                    maximum=2.0,
                    value=1.0,
                    label="Heuristic Sensitivity",
                    info="Adjust how strictly the backup heuristic flags dark spots.",
                )
                detect_btn = gr.Button("Analyze Quality", variant="primary")
                gr.Markdown("### Legend:")
                gr.Markdown(
                    "- <span style='color:red'>Red Highlights</span>: Detected Spoilage (Heuristic Backup)"
                )

            with gr.Column():
                result_output = gr.Textbox(label="AI Analysis Results", lines=8)
                viz_output = gr.Image(label="Spoilage Heatmap")

        detect_btn.click(
            fn=run_detection,
            inputs=[food_input, sensitivity_slider],
            outputs=[result_output, viz_output],
        )

    return demo


def find_available_port(preferred_port, search_range):
    """Pick preferred_port if free, otherwise return the next free port in range."""
    for port in range(preferred_port, preferred_port + max(search_range, 1)):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            if sock.connect_ex(("127.0.0.1", port)) != 0:
                return port
    return preferred_port


app = create_fastapi_app()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Run Vegetable Quality Checker web app."
    )
    parser.add_argument(
        "--host",
        default="0.0.0.0",
        help="Host/IP to bind the server (default: 0.0.0.0)",
    )
    parser.add_argument(
        "--port", type=int, default=7873, help="Preferred port (default: 7873)"
    )
    parser.add_argument(
        "--port-search-range",
        type=int,
        default=20,
        help="How many ports to try if preferred port is busy",
    )
    parser.add_argument(
        "--ui",
        choices=["modern", "gradio"],
        default="modern",
        help="Select web interface mode: modern (FastAPI UI) or gradio (classic Blocks UI)",
    )
    parser.add_argument(
        "--no-browser",
        action="store_true",
        help="Do not automatically open the browser on startup",
    )
    args = parser.parse_args()

    preferred_port = args.port
    selected_port = find_available_port(preferred_port, args.port_search_range)

    if selected_port != preferred_port:
        print(
            f"Port {preferred_port} is busy. Starting on port {selected_port} instead."
        )

    local_url = f"http://127.0.0.1:{selected_port}"
    print(f"Starting {args.ui} UI server on {local_url}")

    if args.ui == "gradio":
        demo = build_gradio_demo()
        demo.launch(
            server_name=args.host,
            server_port=selected_port,
            inbrowser=not args.no_browser,
        )
    else:
        if not args.no_browser:
            threading.Timer(1.2, lambda: webbrowser.open(local_url)).start()
        uvicorn.run(app, host=args.host, port=selected_port, log_level="info")
