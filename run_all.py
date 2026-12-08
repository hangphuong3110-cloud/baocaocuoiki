"""Unified runner for Corona NLP preprocessing, training, evaluation, and figures."""

from __future__ import annotations

from src.generate_figures import generate_all
from src.train_and_evaluate import run_pipeline


def main() -> None:
    print("[1/2] Running data preparation, training, and A/B evaluation...")
    run_pipeline()
    print("[2/2] Generating publication figures...")
    generate_all()
    print("Done. Launch web app with: streamlit run app.py")


if __name__ == "__main__":
    main()
