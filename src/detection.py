import os
import cv2
import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from skimage.feature import graycomatrix, graycoprops
from torchvision import models, transforms

# Global variables for model
_MODEL = None
_DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
_MODEL_PATH = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "food_model.pth")
)
_TRANSFORM = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])


def load_ai_model():
    """Load the trained MobileNetV3-Small classifier if weights exist."""
    global _MODEL
    if _MODEL is not None:
        return _MODEL

    candidate_paths = [_MODEL_PATH, "food_model.pth"]
    model_path = next((p for p in candidate_paths if os.path.exists(p)), None)
    if model_path is None:
        return None

    model = models.mobilenet_v3_small()
    num_ftrs = model.classifier[3].in_features
    model.classifier[3] = nn.Linear(num_ftrs, 2)

    try:
        state_dict = torch.load(model_path, map_location=_DEVICE)
        model.load_state_dict(state_dict)
        model.to(_DEVICE)
        model.eval()
        _MODEL = model
        print("AI Model loaded successfully.")
    except Exception as exc:
        print(f"Error loading model: {exc}")
        return None

    return _MODEL


def get_model_info():
    """Return runtime status of the deep learning model and compute device."""
    model = load_ai_model()
    return {
        "model_loaded": model is not None,
        "architecture": "MobileNetV3-Small",
        "mode": "hybrid_ai_cv" if model is not None else "heuristic_cv",
        "device": str(_DEVICE),
        "weights_path": os.path.basename(_MODEL_PATH),
    }


def _normalize_rgb_image(image):
    """Ensure input image is a contiguous 3-channel uint8 RGB numpy array."""
    if image is None:
        return None
    arr = np.asarray(image)
    if arr.ndim == 2:
        arr = cv2.cvtColor(arr, cv2.COLOR_GRAY2RGB)
    elif arr.ndim == 3 and arr.shape[2] == 4:
        arr = cv2.cvtColor(arr, cv2.COLOR_RGBA2RGB)
    elif arr.ndim != 3 or arr.shape[2] != 3:
        return None
    if arr.dtype != np.uint8:
        arr = np.clip(arr, 0, 255).astype(np.uint8)
    return arr


def _segment_produce_foreground(gray, hsv):
    """
    Segment one or more produce items from the background using multi-contour
    edge detection combined with light-backdrop foreground extraction.
    """
    height, width = gray.shape[:2]
    total_area = max(height * width, 1)

    edges = cv2.Canny(gray, 35, 120)
    edges = cv2.dilate(edges, np.ones((5, 5), np.uint8), iterations=2)
    edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    contour_mask = np.zeros_like(gray)
    if contours:
        max_area = max(cv2.contourArea(c) for c in contours)
        if max_area > 0:
            min_keep = max(max_area * 0.08, total_area * 0.008)
            kept = [c for c in contours if cv2.contourArea(c) >= min_keep]
            cv2.drawContours(contour_mask, kept, -1, 255, -1)

    # Sample outer borders to detect clean light/neutral studio backgrounds
    pad_h = min(6, max(1, height // 20))
    pad_w = min(6, max(1, width // 20))
    border_hsv = np.concatenate(
        [
            hsv[:pad_h, :, :].reshape(-1, 3),
            hsv[-pad_h:, :, :].reshape(-1, 3),
            hsv[:, :pad_w, :].reshape(-1, 3),
            hsv[:, -pad_w:, :].reshape(-1, 3),
        ],
        axis=0,
    )
    med_s = float(np.median(border_hsv[:, 1]))
    med_v = float(np.median(border_hsv[:, 2]))

    if med_s < 40.0 and med_v > 170.0:
        # Exclude light neutral studio background while keeping dark rot & colored produce
        fg = ((hsv[:, :, 1] >= 28) | (hsv[:, :, 2] < max(0.0, med_v - 45.0))).astype(
            np.uint8
        ) * 255
        fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, np.ones((11, 11), np.uint8))
        fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
        food_mask = fg if np.sum(fg > 0) > (total_area * 0.02) else contour_mask
    else:
        food_mask = contour_mask

    if np.sum(food_mask > 0) <= (total_area * 0.01):
        food_mask = np.full_like(gray, 255)

    pts = cv2.findNonZero(food_mask)
    if pts is not None:
        rx, ry, rw, rh = cv2.boundingRect(pts)
        roi_box = {
            "x_pct": round((rx / max(width, 1)) * 100.0, 2),
            "y_pct": round((ry / max(height, 1)) * 100.0, 2),
            "w_pct": round((rw / max(width, 1)) * 100.0, 2),
            "h_pct": round((rh / max(height, 1)) * 100.0, 2),
        }
    else:
        roi_box = {"x_pct": 0.0, "y_pct": 0.0, "w_pct": 100.0, "h_pct": 100.0}

    return food_mask, roi_box


def _detect_spoilage_mask(hsv, food_mask):
    """
    Detect necrotic black rot, dark brown/maroon bruising, and moldy patches
    inside the segmented produce region.
    """
    hue = hsv[:, :, 0]
    sat = hsv[:, :, 1]
    val = hsv[:, :, 2]

    # Deep black / dark necrotic tissue regardless of hue or low saturation
    rot_dark = val <= 72
    # Dark brown, maroon, or bruised skin (covers both orange-brown and red-black hues)
    rot_brown = (val <= 108) & (sat >= 18) & ((hue <= 36) | (hue >= 158))
    # Dull greenish-gray surface mold
    rot_mold = (val <= 132) & (sat >= 12) & (sat <= 85) & (hue >= 32) & (hue <= 85)

    fg_active = food_mask > 0
    rot_mask = ((rot_dark | rot_brown | rot_mold) & fg_active).astype(np.uint8) * 255
    severe_mask = (val <= 58) & fg_active
    return rot_mask, severe_mask


def _compute_analysis(image, sensitivity=1.0):
    """Run MobileNetV3-Small inference (if available) plus OpenCV/GLCM heuristics."""
    rgb = _normalize_rgb_image(image)
    if rgb is None or rgb.size == 0:
        return None

    sensitivity = float(np.clip(sensitivity, 0.1, 2.0))
    height, width = rgb.shape[:2]

    # --- 1. AI Model Analysis ---
    ai_status = "Unavailable"
    ai_confidence = 0.0
    model = load_ai_model()

    if model is not None:
        with torch.no_grad():
            pil_img = Image.fromarray(rgb)
            input_tensor = _TRANSFORM(pil_img).unsqueeze(0).to(_DEVICE)
            outputs = model(input_tensor)
            probabilities = torch.softmax(outputs, dim=1)
            confidence, predicted = torch.max(probabilities, 1)

            ai_status = "Fresh" if predicted.item() == 0 else "Rotten"
            ai_confidence = float(confidence.item() * 100.0)

    # --- 2. Heuristic Analysis (Multi-Item ROI, HSV/Lesion Spoilage, GLCM Texture) ---
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)

    food_mask, roi_box = _segment_produce_foreground(gray, hsv)
    food_pixel_count = max(int(np.sum(food_mask > 0)), 1)

    rot_mask, severe_mask = _detect_spoilage_mask(hsv, food_mask)
    rot_ratio = float(np.sum(rot_mask > 0) / food_pixel_count)
    severe_ratio = float(np.sum(severe_mask) / food_pixel_count)

    num_labels, _, stats, _ = cv2.connectedComponentsWithStats(rot_mask)
    largest_blob_ratio = (
        max((stats[i, cv2.CC_STAT_AREA] for i in range(1, num_labels)), default=0)
        / food_pixel_count
    )

    glcm = graycomatrix(
        gray, distances=[5], angles=[0], levels=256, symmetric=True, normed=True
    )
    homogeneity = float(graycoprops(glcm, "homogeneity")[0, 0])

    # --- 3. Combined Decision ---
    if model is None:
        rot_penalty = min(rot_ratio * 420.0 + severe_ratio * 320.0, 90.0) * sensitivity
        texture_bonus = max(min((homogeneity - 0.2) * 50.0, 18.0), -18.0)
        final_score = max(0.0, min(100.0, 76.0 - rot_penalty + texture_bonus))
    else:
        final_score = 100.0 - ai_confidence if ai_status == "Rotten" else ai_confidence

    heuristic_override = (
        rot_ratio > 0.12 * (1.0 / sensitivity)
        or severe_ratio > 0.03 * (1.0 / sensitivity)
        or (largest_blob_ratio > 0.018 * (1.0 / sensitivity) and rot_ratio > 0.05)
    )
    if heuristic_override:
        final_score = min(final_score, 28.0)

    if final_score <= 30.0:
        status = "ROTTEN / SPOILED"
    elif final_score < 60.0:
        status = "STALE / AGING"
    else:
        status = "FRESH"

    # Hard-mask image for legacy Gradio compatibility
    viz_hard = rgb.copy()
    viz_hard[rot_mask > 0] = [255, 0, 0]

    # Blended translucent overlay for crisp inspection UI
    viz_overlay = rgb.copy()
    rot_pixels = rot_mask > 0
    if np.any(rot_pixels):
        red_tint = np.array([239, 68, 68], dtype=np.float32)
        blended = (
            viz_overlay[rot_pixels].astype(np.float32) * 0.42 + red_tint * 0.58
        )
        viz_overlay[rot_pixels] = np.clip(blended, 0, 255).astype(np.uint8)

    return {
        "model_loaded": model is not None,
        "ai_status": ai_status,
        "ai_confidence": round(ai_confidence, 1) if model is not None else None,
        "status": status,
        "final_score": round(float(final_score), 1),
        "rot_ratio": rot_ratio,
        "spoilage_percent": round(rot_ratio * 100.0, 1),
        "severe_spoilage_percent": round(severe_ratio * 100.0, 1),
        "largest_lesion_percent": round(largest_blob_ratio * 100.0, 2),
        "homogeneity": round(homogeneity, 2),
        "sensitivity": round(sensitivity, 2),
        "heuristic_override": bool(heuristic_override),
        "roi_box": roi_box,
        "image_size": {"width": int(width), "height": int(height)},
        "viz_hard": viz_hard,
        "viz_overlay": viz_overlay,
        "rgb": rgb,
    }


def _estimate_freshness_duration(result):
    """
    Estimate remaining freshness duration (shelf life in days) from the
    computed freshness score, spoilage percentage, necrotic severity, and texture.
    """
    score = float(result["final_score"])
    spoilage = float(result["spoilage_percent"])
    severe = float(result.get("severe_spoilage_percent", 0.0))
    smoothness = float(result["homogeneity"])
    override = bool(result["heuristic_override"])

    if override or score <= 30.0 or severe >= 3.0 or spoilage >= 14.0:
        return {
            "estimated_fresh_days_min": 0,
            "estimated_fresh_days_max": 0,
            "estimated_fresh_label": "0 days (Spoiled)",
            "ambient_days_label": "0 days",
            "refrigerated_days_label": "0 days",
            "storage_tip": (
                "Active spoilage or necrotic rot detected. Do not store for fresh use; "
                "discard spoiled produce to avoid contaminating nearby items."
            ),
        }

    if score >= 88.0 and spoilage < 1.5 and smoothness >= 0.45:
        return {
            "estimated_fresh_days_min": 5,
            "estimated_fresh_days_max": 7,
            "estimated_fresh_label": "5–7 days",
            "ambient_days_label": "2–3 days",
            "refrigerated_days_label": "5–7 days",
            "storage_tip": (
                "Peak freshness. Keep refrigerated (2–5°C) in a ventilated crisper drawer "
                "to maintain crispness for 5–7 days, or 2–3 days at cool room temperature."
            ),
        }

    if score >= 75.0 and spoilage < 4.0:
        return {
            "estimated_fresh_days_min": 3,
            "estimated_fresh_days_max": 5,
            "estimated_fresh_label": "3–5 days",
            "ambient_days_label": "1–2 days",
            "refrigerated_days_label": "3–5 days",
            "storage_tip": (
                "Good freshness. Store dry in the refrigerator at 2–5°C and plan to use "
                "within 3–5 days (1–2 days if kept unrefrigerated)."
            ),
        }

    if score >= 60.0:
        return {
            "estimated_fresh_days_min": 2,
            "estimated_fresh_days_max": 3,
            "estimated_fresh_label": "2–3 days",
            "ambient_days_label": "1 day",
            "refrigerated_days_label": "2–3 days",
            "storage_tip": (
                "Moderate freshness with early surface aging. Refrigerate immediately and "
                "consume or cook within 2–3 days."
            ),
        }

    return {
        "estimated_fresh_days_min": 1,
        "estimated_fresh_days_max": 1,
        "estimated_fresh_label": "< 1–2 days",
        "ambient_days_label": "Use today",
        "refrigerated_days_label": "1–2 days",
        "storage_tip": (
            "Stale / aging produce. Trim minor surface blemishes and cook or process "
            "within 24–48 hours; not recommended for extended storage."
        ),
    }


def _build_explanation(result, target_usage, min_freshness, passes_threshold):
    """Generate a single-source-of-truth explanation grounded in computed metrics."""
    score = result["final_score"]
    spoilage = result["spoilage_percent"]
    severe = result.get("severe_spoilage_percent", 0.0)
    lesion = result.get("largest_lesion_percent", 0.0)
    smoothness = result["homogeneity"]
    sens = result["sensitivity"]
    usage_label = target_usage.capitalize()

    if result["model_loaded"]:
        engine_desc = (
            f"MobileNetV3-Small predicted {result['ai_status']} "
            f"({result['ai_confidence']:.1f}% confidence)"
        )
    else:
        engine_desc = (
            "Heuristic Computer Vision Mode analyzed multi-region dark/necrotic "
            "spoilage masking and GLCM surface smoothness (trained weights "
            "food_model.pth not loaded)"
        )

    if result["heuristic_override"]:
        reason = (
            f"Detected {spoilage:.1f}% surface spoilage ({severe:.1f}% deep necrotic rot, "
            f"largest contiguous lesion {lesion:.1f}%) at sensitivity {sens:.2f}×, "
            f"triggering the spoilage override and capping freshness at {score:.1f}%."
        )
    elif passes_threshold:
        reason = (
            f"The computed freshness score of {score:.1f}% meets your {usage_label} "
            f"minimum threshold ({min_freshness}%), with {spoilage:.1f}% surface "
            f"spoilage pixels and {smoothness:.2f} texture smoothness."
        )
    else:
        gap = round(min_freshness - score, 1)
        reason = (
            f"The computed freshness score ({score:.1f}%) is {gap:.1f} points below "
            f"your {usage_label} minimum threshold ({min_freshness}%), driven by "
            f"{spoilage:.1f}% detected dark/spoiled surface pixels and {smoothness:.2f} "
            f"GLCM texture smoothness."
        )

    return f"{engine_desc}. {reason}"


def analyze_freshness(image, sensitivity=1.0):
    """
    Hybrid food freshness analysis: AI Model (Deep Learning) + Heuristics (Color/Texture).
    Preserves the 3-tuple return signature (status, details, viz) for Gradio callers.
    """
    if image is None:
        return None, "Invalid Image", None

    result = _compute_analysis(image, sensitivity=sensitivity)
    if result is None:
        return None, "Invalid Image", None

    if not result["model_loaded"]:
        ai_line = "AI Prediction: Model unavailable (heuristic mode)"
    else:
        ai_line = (
            f"AI Prediction: {result['ai_status']} "
            f"({result['ai_confidence']:.1f}% confidence)"
        )

    duration = _estimate_freshness_duration(result)
    details = (
        f"{ai_line}\n"
        f"Status: {result['status']}\n"
        f"Freshness Score: {result['final_score']:.1f}%\n"
        f"Estimated Freshness Duration: {duration['estimated_fresh_label']}\n"
        f"-------------------\n"
        f"Detected Spoilage: {result['rot_ratio']:.1%}\n"
        f"Texture Smoothness: {result['homogeneity']:.2f}"
    )

    return result["status"], details, result["viz_hard"]


def analyze_freshness_structured(
    image, sensitivity=1.0, target_usage="retail", min_freshness=75
):
    """
    Structured freshness analysis returning verified metrics, threshold verdict,
    ROI bounding box, and overlay arrays for the web API.
    """
    result = _compute_analysis(image, sensitivity=sensitivity)
    if result is None:
        return None

    min_freshness = int(np.clip(min_freshness, 0, 100))
    score = result["final_score"]
    passes_threshold = score >= min_freshness

    if score >= 80.0:
        grade = "Grade A"
    elif score >= 60.0:
        grade = "Grade B"
    elif score > 30.0:
        grade = "Grade C"
    else:
        grade = "Reject Tier"

    if result["sensitivity"] <= 0.75:
        sensitivity_label = "Low"
    elif result["sensitivity"] <= 1.25:
        sensitivity_label = "Medium"
    else:
        sensitivity_label = "High"

    explanation = _build_explanation(
        result, target_usage=target_usage, min_freshness=min_freshness, passes_threshold=passes_threshold
    )
    duration = _estimate_freshness_duration(result)

    return {
        "model_loaded": result["model_loaded"],
        "mode": "hybrid_ai_cv" if result["model_loaded"] else "heuristic_cv",
        "architecture": "MobileNetV3-Small",
        "ai_status": result["ai_status"],
        "ai_confidence": result["ai_confidence"],
        "status": result["status"],
        "grade": grade,
        "freshness_score": result["final_score"],
        "spoilage_percent": result["spoilage_percent"],
        "texture_smoothness": result["homogeneity"],
        "sensitivity": result["sensitivity"],
        "sensitivity_label": sensitivity_label,
        "heuristic_override": result["heuristic_override"],
        "target_usage": target_usage,
        "min_freshness": min_freshness,
        "passes_threshold": bool(passes_threshold),
        "verdict": "PASS" if passes_threshold else "REJECT",
        "estimated_fresh_days_min": duration["estimated_fresh_days_min"],
        "estimated_fresh_days_max": duration["estimated_fresh_days_max"],
        "estimated_fresh_label": duration["estimated_fresh_label"],
        "ambient_days_label": duration["ambient_days_label"],
        "refrigerated_days_label": duration["refrigerated_days_label"],
        "storage_tip": duration["storage_tip"],
        "roi_box": result["roi_box"],
        "image_size": result["image_size"],
        "explanation": explanation,
        "rgb": result["rgb"],
        "viz_overlay": result["viz_overlay"],
        "viz_hard": result["viz_hard"],
    }


if __name__ == "__main__":
    pass
