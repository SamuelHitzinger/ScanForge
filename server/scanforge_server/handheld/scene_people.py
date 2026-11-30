"""People and the user's own body in a Scene recording (docs/SCAN-MODES.md, milestone 7).

    python -m scanforge_server.handheld.scene_people masks <job_dir>

Scene keeps everything static except people and the user's own body. A person standing still is static to every
motion test, and a hand or a foot at the image edge is easily missed by one, so a detector looks for them in every
segmented frame: GroundingDINO boxes for the prompt below, each refined by a SAM 2.1 box-prompted mask, united and
widened by a margin. The pixels become OCCLUDER in the static-world labels (static_world.py): the reconstruction
leaves them out of features, depth, colour and free-space votes, and later clear views still recover what was
behind them. What moves against the static world without being detected is dropped by the reconstruction's own
per-pixel depth check (recon/scene_world.py).

Reads ``hh/mask_request.json`` (``staging``, ``frames``), writes ``<staging>/people/f_<id>.png`` (255 = person or
body) and ``<staging>/people/report.json``. Uses the pinned model revisions of the mask stage (masks.MODEL_REVISIONS).
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

PROMPT = "person. hand. arm. leg. foot. shoe."
SAM_ID = "facebook/sam2.1-hiera-large"
GDINO_ID = "IDEA-Research/grounding-dino-base"
CONFIG = {"detector_threshold": 0.3, "detector_text_threshold": 0.25, "margin": 0.01, "max_box_fraction": 0.9}


class PeopleModels:
    def __init__(self, cache_dir):
        import torch
        from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor, Sam2Model, Sam2Processor

        from .masks import MODEL_REVISIONS

        self.torch = torch
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.dtype = torch.bfloat16 if self.device == "cuda" else torch.float32

        def kw(model_id):
            return dict(cache_dir=cache_dir, revision=MODEL_REVISIONS[model_id])

        self.gproc = AutoProcessor.from_pretrained(GDINO_ID, **kw(GDINO_ID))
        self.gdino = AutoModelForZeroShotObjectDetection.from_pretrained(GDINO_ID, **kw(GDINO_ID)).to(self.device).eval()
        self.iproc = Sam2Processor.from_pretrained(SAM_ID, **kw(SAM_ID))
        self.sam = Sam2Model.from_pretrained(SAM_ID, **kw(SAM_ID), dtype=self.dtype).to(self.device).eval()

    def boxes(self, image: np.ndarray) -> list[list[float]]:
        inp = self.gproc(images=Image.fromarray(image), text=PROMPT, return_tensors="pt").to(self.device)
        with self.torch.inference_mode():
            out = self.gdino(**inp)
        det = self.gproc.post_process_grounded_object_detection(
            out, inp.input_ids, threshold=CONFIG["detector_threshold"], text_threshold=CONFIG["detector_text_threshold"],
            target_sizes=[image.shape[:2]])[0]
        return [box.tolist() for box in det["boxes"].cpu()]

    def box_mask(self, image: np.ndarray, box) -> np.ndarray:
        inputs = self.iproc(images=Image.fromarray(image), input_boxes=[[box]], return_tensors="pt").to(self.device)
        inputs["pixel_values"] = inputs["pixel_values"].to(self.dtype)
        with self.torch.inference_mode():
            out = self.sam(**inputs, multimask_output=False)
        masks = self.iproc.post_process_masks(out.pred_masks.float().cpu(), inputs.original_sizes)[0][0].numpy()
        return masks[0].astype(bool)

    def close(self):
        del self.gdino, self.sam
        if self.torch.cuda.is_available():
            self.torch.cuda.empty_cache()


def people_mask(models, image: np.ndarray) -> tuple[np.ndarray, int]:
    """(mask of people and body parts, number of detections used) of one RGB image."""
    h, w = image.shape[:2]
    mask = np.zeros((h, w), bool)
    used = 0
    for box in models.boxes(image):
        x0, y0, x1, y1 = box
        if (x1 - x0) * (y1 - y0) > CONFIG["max_box_fraction"] * w * h:
            continue                                  # a box over the whole view is no person in it
        mask |= models.box_mask(image, box)
        used += 1
    if mask.any():
        r = max(1, int(round(CONFIG["margin"] * w)))
        mask = cv2.dilate(mask.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))) > 0
    return mask, used


def run(job_dir: Path, models) -> dict:
    job_dir = Path(job_dir)
    request = json.loads((job_dir / "hh/mask_request.json").read_text(encoding="utf-8"))
    out = job_dir / request["staging"] / "people"
    out.mkdir(parents=True, exist_ok=True)
    rows, started = [], time.perf_counter()
    for fid in request["frames"]:
        with Image.open(job_dir / f"hh/track/f_{int(fid):06d}.jpg") as im:
            rgb = np.array(im.convert("RGB"))
        mask, used = people_mask(models, rgb)
        cv2.imwrite(str(out / f"f_{int(fid):06d}.png"), mask.astype(np.uint8) * 255)
        rows.append({"id": int(fid), "detections": used, "fraction": round(float(mask.mean()), 5)})
    report = {"prompt": PROMPT, "config": CONFIG, "frames": rows, "seconds": round(time.perf_counter() - started, 1),
              "frames_with_people": sum(1 for r in rows if r["detections"])}
    (out / "report.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    return report


if __name__ == "__main__":
    if len(sys.argv) != 3 or sys.argv[1] != "masks":
        raise SystemExit("usage: python -m scanforge_server.handheld.scene_people masks <job_dir>")
    root = Path(sys.argv[2])
    request = json.loads((root / "hh/mask_request.json").read_text(encoding="utf-8"))
    cache = request.get("cache_dir")
    if not cache:
        from ..config import settings
        cache = str(settings.models_cache)
    models = PeopleModels(cache)
    try:
        run(root, models)
    finally:
        models.close()
