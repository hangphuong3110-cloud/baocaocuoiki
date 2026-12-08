"""Automated unit tests and Streamlit AppTest suite for TextSense NLP."""

from __future__ import annotations

import json
import unittest
from pathlib import Path

import pandas as pd
from streamlit.testing.v1 import AppTest

from src.inference import load_model_bundles, predict_batch_ab, predict_single_ab
from src.text_features import (
    clean_nlp_text,
    extract_social_metadata,
    validate_model_json,
)

ROOT_DIR = Path(__file__).resolve().parent.parent


class TestTextFeaturesAndInference(unittest.TestCase):
    def test_cp1252_and_negation_normalization(self) -> None:
        raw = "I don\x92t like #PanicBuying! Visit https://t.co/xyz @user"
        cleaned = clean_nlp_text(raw)
        self.assertIn("do not", cleaned)
        self.assertIn("panic buying", cleaned)
        self.assertNotIn("https://", cleaned)
        self.assertNotIn("@user", cleaned)

    def test_social_metadata_dimensions_and_non_negativity(self) -> None:
        feats = extract_social_metadata("No sanitizer!! #Covid19 https://t.co/abc")
        self.assertEqual(len(feats), 11)
        self.assertTrue(all(v >= 0.0 for v in feats))

    def test_json_validation(self) -> None:
        valid_payload = json.dumps(
            {
                "sentiment_3": "NEGATIVE",
                "sentiment_5": "Negative",
                "topic": "PANIC_SUPPLY",
                "negation_detected": True,
                "ambiguous_or_corrupted_emoji": False,
                "evidence": "Key signals: do not, toilet paper",
                "uncertainty": False,
            }
        )
        self.assertTrue(validate_model_json(valid_payload)["parse_ok"])
        bad_payload = json.dumps({"sentiment_3": "INVALID", "uncertainty": "yes"})
        self.assertFalse(validate_model_json(bad_payload)["parse_ok"])

    def test_single_and_batch_inference(self) -> None:
        bundles = load_model_bundles()
        res = predict_single_ab(
            "I don't understand panic buying, prices are crazy!",
            "Logistic Regression",
            bundles["sentiment_3"],
            bundles["sentiment_5"],
            task_key="sentiment_3",
        )
        self.assertIn(res["condition_b"]["label"], {"NEGATIVE", "NEUTRAL", "POSITIVE"})
        self.assertTrue(res["validation"]["parse_ok"])

        sample_df = pd.DataFrame(
            {"original_tweet": ["Great support from nurses!", "Empty shelves everywhere, terrible!"]}
        )
        batch_out = predict_batch_ab(sample_df, "original_tweet", "Support Vector Machine", bundles["sentiment_3"])
        self.assertEqual(len(batch_out), 2)
        self.assertIn("pred_condition_B", batch_out.columns)


class TestStreamlitApp(unittest.TestCase):
    def test_app_initial_load_and_widgets(self) -> None:
        at = AppTest.from_file(str(ROOT_DIR / "app.py"), default_timeout=20).run()
        self.assertFalse(at.exception)
        self.assertEqual(len(at.metric), 4)

        # Switch task mode to 5-class and update text
        at.segmented_control(key="task_mode").set_value("5 lớp cường độ").run()
        self.assertFalse(at.exception)

        at.text_area(key="input_tweet").set_value(
            "Thank you doctors and nurses for protecting everyone during COVID-19!"
        )
        at.button(key="run_predict_btn").click().run()
        self.assertFalse(at.exception)


if __name__ == "__main__":
    unittest.main()
