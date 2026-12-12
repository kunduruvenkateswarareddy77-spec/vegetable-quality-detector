import io
import os
import sys
import unittest

import cv2
import numpy as np
from fastapi.testclient import TestClient
from PIL import Image

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from app import app, build_gradio_demo, run_detection
from src.detection import analyze_freshness, analyze_freshness_structured


class DetectionEngineTests(unittest.TestCase):
    def test_analyze_freshness_none_returns_three_tuple(self):
        status, details, viz = analyze_freshness(None)
        self.assertIsNone(status)
        self.assertEqual(details, "Invalid Image")
        self.assertIsNone(viz)

    def test_analyze_freshness_structured_on_presets(self):
        samples_dir = os.path.join(ROOT_DIR, "static", "samples")
        scores = {}
        for name in ("fresh_apple.png", "fresh_tomato.png", "aging_banana.png", "spoiled_onion.png"):
            path = os.path.join(samples_dir, name)
            self.assertTrue(os.path.exists(path), f"Missing sample: {path}")
            rgb = np.asarray(Image.open(path).convert("RGB"))
            result = analyze_freshness_structured(
                rgb, sensitivity=1.0, target_usage="retail", min_freshness=75
            )
            self.assertIsNotNone(result)
            self.assertIn(result["status"], ("FRESH", "STALE / AGING", "ROTTEN / SPOILED"))
            self.assertEqual(
                result["verdict"],
                "PASS" if result["freshness_score"] >= 75 else "REJECT",
            )
            self.assertIn("estimated_fresh_label", result)
            self.assertIn("refrigerated_days_label", result)
            self.assertIn("ambient_days_label", result)
            self.assertIn("storage_tip", result)
            self.assertIn("roi_box", result)
            self.assertGreater(result["roi_box"]["w_pct"], 0)
            scores[name] = (result["freshness_score"], result["spoilage_percent"], result["status"])

        # Fresh samples should score clearly higher than spoiled onion
        self.assertGreater(scores["fresh_apple.png"][0], scores["spoiled_onion.png"][0])
        self.assertGreater(scores["fresh_tomato.png"][0], scores["spoiled_onion.png"][0])
        self.assertGreater(scores["spoiled_onion.png"][1], scores["fresh_apple.png"][1])
        self.assertEqual(scores["fresh_apple.png"][2], "FRESH")
        self.assertEqual(scores["fresh_tomato.png"][2], "FRESH")
        self.assertEqual(scores["spoiled_onion.png"][2], "ROTTEN / SPOILED")

    def test_multi_tomato_damaged_detection(self):
        # White studio canvas with three red tomatoes; two have black necrotic rot patches
        canvas = np.full((420, 500, 3), [245, 244, 240], dtype=np.uint8)
        centers = [(130, 125), (355, 145), (220, 305)]
        for cx, cy in centers:
            cv2.circle(canvas, (cx, cy), 72, (210, 42, 32), -1)

        clean_res = analyze_freshness_structured(
            canvas, sensitivity=1.0, target_usage="retail", min_freshness=75
        )
        self.assertEqual(clean_res["status"], "FRESH")
        self.assertEqual(clean_res["verdict"], "PASS")

        # Add black mold/necrotic lesions on the 2nd and 3rd tomatoes
        damaged = canvas.copy()
        cv2.circle(damaged, (345, 130), 22, (24, 18, 16), -1)
        cv2.circle(damaged, (382, 165), 24, (22, 18, 15), -1)
        cv2.circle(damaged, (238, 325), 24, (20, 16, 14), -1)

        damaged_res = analyze_freshness_structured(
            damaged, sensitivity=1.0, target_usage="retail", min_freshness=75
        )
        self.assertEqual(damaged_res["status"], "ROTTEN / SPOILED")
        self.assertEqual(damaged_res["verdict"], "REJECT")
        self.assertTrue(damaged_res["heuristic_override"])
        self.assertEqual(damaged_res["estimated_fresh_days_min"], 0)
        self.assertEqual(damaged_res["estimated_fresh_days_max"], 0)
        self.assertEqual(damaged_res["estimated_fresh_label"], "0 days (Spoiled)")
        self.assertGreater(damaged_res["spoilage_percent"], 5.0)


class FastAPIBackendTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.client = TestClient(app)

    def test_root_serves_html(self):
        res = self.client.get("/")
        self.assertEqual(res.status_code, 200)
        self.assertIn("Vegetable Quality Checker", res.text)
        self.assertIn("/static/app.js", res.text)

    def test_health_endpoint(self):
        res = self.client.get("/api/health")
        self.assertEqual(res.status_code, 200)
        payload = res.json()
        self.assertEqual(payload["status"], "ok")
        self.assertEqual(payload["architecture"], "MobileNetV3-Small")
        self.assertIn("model_loaded", payload)

    def test_presets_endpoint(self):
        res = self.client.get("/api/presets")
        self.assertEqual(res.status_code, 200)
        presets = res.json()["presets"]
        self.assertEqual(len(presets), 4)
        ids = {p["id"] for p in presets}
        self.assertEqual(
            ids, {"fresh_apple", "fresh_tomato", "aging_banana", "spoiled_onion"}
        )

    def test_analyze_preset_and_threshold_consistency(self):
        res = self.client.post(
            "/api/analyze",
            data={
                "preset_id": "fresh_apple",
                "sensitivity": "1.0",
                "target_usage": "retail",
                "min_freshness": "75",
            },
        )
        self.assertEqual(res.status_code, 200)
        data = res.json()
        self.assertEqual(data["source_name"], "Fresh Red Apple")
        self.assertIn("estimated_fresh_label", data)
        self.assertIn("refrigerated_days_label", data)
        self.assertTrue(data["original_image"].startswith("data:image/png;base64,"))
        self.assertTrue(data["overlay_image"].startswith("data:image/png;base64,"))
        self.assertTrue(data["heatmap_image"].startswith("data:image/png;base64,"))
        self.assertEqual(
            data["passes_threshold"],
            data["freshness_score"] >= 75,
        )

    def test_analyze_file_upload(self):
        img = Image.new("RGB", (180, 180), color=(210, 45, 45))
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        buf.seek(0)

        res = self.client.post(
            "/api/analyze",
            files={"file": ("test_fruit.png", buf, "image/png")},
            data={"sensitivity": "1.2", "target_usage": "export", "min_freshness": "88"},
        )
        self.assertEqual(res.status_code, 200)
        data = res.json()
        self.assertEqual(data["source_name"], "test_fruit.png")
        self.assertEqual(data["target_usage"], "export")
        self.assertEqual(data["min_freshness"], 88)

    def test_analyze_error_states(self):
        # Missing source
        res_empty = self.client.post("/api/analyze", data={"sensitivity": "1.0"})
        self.assertEqual(res_empty.status_code, 400)

        # Unknown preset
        res_bad_preset = self.client.post(
            "/api/analyze", data={"preset_id": "does_not_exist"}
        )
        self.assertEqual(res_bad_preset.status_code, 400)

        # Invalid URL scheme
        res_bad_url = self.client.post(
            "/api/analyze", data={"image_url": "file:///etc/passwd"}
        )
        self.assertEqual(res_bad_url.status_code, 400)


class GradioCompatibilityTests(unittest.TestCase):
    def test_legacy_gradio_helpers(self):
        msg, viz = run_detection(None, 1.0)
        self.assertEqual(msg, "Please upload an image.")
        self.assertIsNone(viz)

        sample = np.full((128, 128, 3), [200, 50, 50], dtype=np.uint8)
        details, out_viz = run_detection(sample, 1.0)
        self.assertIn("Freshness Score:", details)
        self.assertEqual(out_viz.shape, sample.shape)

        demo = build_gradio_demo()
        self.assertIsNotNone(demo)


if __name__ == "__main__":
    unittest.main(verbosity=2)
