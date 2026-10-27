"""Module 9 - minimal HTTP inference API (FastAPI, optional dependency): POST an image, get the tree count, boxes
and timings. Single-user demo for the thesis (CLAUDE.md: no multi-user SaaS). Run: python detection/scripts/deploy.py serve --run ..."""
from __future__ import annotations

import io

import numpy as np
from PIL import Image

from detection.deployment.service import CountingService


def create_app(svc: CountingService):
    try:
        from fastapi import FastAPI, File, UploadFile
    except ImportError as e:
        raise ImportError("the API needs: pip install fastapi uvicorn python-multipart") from e
    app = FastAPI(title="Coconut palm counting", version="0.1")

    @app.get("/health")
    def health():
        return {"model": svc.model_name, "postprocess": {"method": svc.method, "iou": svc.iou, "score_thr": svc.score_thr}}

    @app.post("/count")
    async def count(file: UploadFile = File(...)):
        rgb = np.asarray(Image.open(io.BytesIO(await file.read())).convert("RGB"))
        return {"file": file.filename, **svc.count(rgb)}

    return app
