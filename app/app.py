"""Prototype — web interface for multimodal ocular pathology classification.

    python app/app.py --checkpoint results/experiments/h2_grouped/late_fusion/fold_0/best.pt

Opens a local Gradio page where the user uploads the OCTA projection maps and OCT B-scans of one eye
and gets: predicted class, class probabilities and a Grad-CAM map per modality.
See docs/PROTOTYPE_SPEC.md.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from octa500.modelacao.dataset import modality_size  # noqa: E402
from octa500.modelacao.inference import Predictor, _to_gray_array, overlay  # noqa: E402

MODALITY_INPUTS = {
    "octa_proj": ("OCTA projection maps", ["OCTA full", "OCTA ILM–OPL", "OCTA OPL–BM"]),
    "oct_proj": ("OCT projection maps", ["OCT full", "OCT ILM–OPL", "OCT OPL–BM"]),
    "oct_bscan": ("OCT B-scans (around the fovea)", ["B-scan centre−5", "B-scan centre", "B-scan centre+5"]),
}


def build_app(predictor: Predictor):
    import gradio as gr

    slots = []  # (modality, n_images)
    with gr.Blocks(title="OCTA-500 multimodal classifier") as demo:
        gr.Markdown(
            f"## Multimodal ocular pathology classification (prototype)\n"
            f"Task: **{predictor.cfg['task']['description']}** · Model: **{predictor.cfg['model']['name']}**\n\n"
            "Upload at least the first image of each modality; missing channels are filled automatically. "
            "*Research prototype — not for clinical use.*"
        )
        image_inputs = []
        with gr.Row():
            for m in predictor.modalities:
                title, labels = MODALITY_INPUTS.get(m, (m, [f"{m} {i}" for i in range(3)]))
                with gr.Column():
                    gr.Markdown(f"### {title}")
                    for lab in labels:
                        image_inputs.append(gr.Image(label=lab, type="numpy", image_mode="L", height=180))
                slots.append((m, len(labels)))
        btn = gr.Button("Classify", variant="primary")
        with gr.Row():
            label_out = gr.Label(num_top_classes=len(predictor.class_names), label="Prediction")
            cam_out = gr.Gallery(label="Grad-CAM per modality", columns=len(predictor.modalities), height=260)

        def run(*images):
            per_mod, i = {}, 0
            for m, n in slots:
                per_mod[m] = list(images[i:i + n])
                i += n
            res = predictor.predict(per_mod)
            gallery = []
            for m in predictor.modalities:
                first = next(im for im in per_mod[m] if im is not None)
                gray = _to_gray_array(first, modality_size(predictor.cfg, m), predictor.cfg["modalities"][m])
                gallery.append((overlay(gray, res["gradcam"][m]), MODALITY_INPUTS.get(m, (m,))[0]))
            return res["probabilities"], gallery

        btn.click(run, inputs=image_inputs, outputs=[label_out, cam_out])
    return demo


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--share", action="store_true")
    args = ap.parse_args()
    build_app(Predictor(args.checkpoint, args.device)).launch(share=args.share)


if __name__ == "__main__":
    main()
