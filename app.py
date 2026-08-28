from __future__ import annotations

import base64
import json
import logging
import os
import time
from contextlib import asynccontextmanager
from typing import Literal

from fastapi import FastAPI, File, HTTPException, Query, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, Response

from palm_validation import (
    InvalidPalmImageError,
    validate_line_evidence,
    validate_palm_image,
)

from inference import (
    CLASS_COLORS,
    CLASS_NAMES,
    DEFAULT_CHECKPOINT,
    PalmLineV9Predictor,
    decode_image,
    encode_png,
)


MAX_UPLOAD_BYTES = int(os.getenv("PALM_MAX_UPLOAD_MB", "20")) * 1024 * 1024
DEVICE = os.getenv("PALM_DEVICE") or None
CHECKPOINT_PATH = os.getenv("PALM_V9_CHECKPOINT", str(DEFAULT_CHECKPOINT))
WARMUP_ENABLED = os.getenv("PALM_WARMUP", "1").lower() not in {"0", "false", "no"}
METRICS_LOG_ENABLED = os.getenv("PALM_LOG_METRICS", "1").lower() not in {"0", "false", "no"}
LOGGER = logging.getLogger("uvicorn.error")
API_VERSION = "1.1.0"


def _log_prediction_metrics(
    *,
    filename: str | None,
    image_quality: dict[str, float | int],
    result,
    elapsed_ms: float,
) -> None:
    if not METRICS_LOG_ENABLED:
        return
    LOGGER.info(
        "V9 METRICS | file=%s | elapsed_ms=%.2f | hand_side=%s | rotation_degrees=%d | crop_fraction=%s | "
        "hand_confidence=%.4f | hand_scores=%s | quality=%s | pixel_counts=%s",
        filename or "unknown",
        elapsed_ms,
        result.hand_side,
        result.rotation_degrees,
        result.crop_fraction,
        result.hand_side_confidence,
        json.dumps(result.hand_side_scores, ensure_ascii=False, separators=(",", ":")),
        json.dumps(image_quality, ensure_ascii=False, separators=(",", ":")),
        json.dumps(result.pixel_counts, ensure_ascii=False, separators=(",", ":")),
    )
    for class_name, detail in result.diagnostics.items():
        LOGGER.info(
            "V9 CLASS | class=%s | detected=%s | presence=%.6f | presence_threshold=%.4f | "
            "segmentation_threshold=%.4f | area=%d | skeleton=%d | mean_probability=%.6f | "
            "max_probability=%.6f | assigned_pixels=%d | decision=%s",
            class_name,
            detail["detected"],
            detail["presence_probability"],
            detail["presence_threshold"],
            detail["segmentation_threshold"],
            detail["largest_component_area"],
            detail["skeleton_length"],
            detail["candidate_mean_probability"],
            detail["candidate_max_probability"],
            detail["assigned_pixels"],
            detail["decision_source"],
        )


def _allowed_origins() -> list[str]:
    raw = os.getenv("PALM_ALLOWED_ORIGINS", "*")
    return [origin.strip() for origin in raw.split(",") if origin.strip()]


@asynccontextmanager
async def lifespan(app: FastAPI):
    predictor = PalmLineV9Predictor(CHECKPOINT_PATH, device=DEVICE)
    if WARMUP_ENABLED:
        predictor.warmup()
    app.state.predictor = predictor
    yield


app = FastAPI(
    title="Palm Line V9 API",
    version=API_VERSION,
    description="Bağımsız testli V9 production modeliyle avuç içi çizgilerini segmentler.",
    lifespan=lifespan,
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=_allowed_origins(),
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
    expose_headers=["X-Palm-Model", "X-Palm-Metadata"],
)


@app.get("/")
def root() -> dict[str, str]:
    return {
        "service": "palm-line-v9",
        "version": API_VERSION,
        "docs": "/docs",
        "health": "/health",
        "predict": "/v1/predict",
    }


@app.get("/health")
def health(request: Request) -> dict[str, object]:
    predictor: PalmLineV9Predictor = request.app.state.predictor
    return {
        "status": "ok",
        "model": "v9",
        "api_version": API_VERSION,
        "device": str(predictor.device),
        "checkpoint": predictor.checkpoint_path.name,
        "checkpoint_sha256": predictor.checkpoint_sha256,
        "classes": CLASS_NAMES,
        "hand_side_detection": "model_based_dual_orientation",
    }


@app.post("/v1/predict")
async def predict(
    request: Request,
    file: UploadFile = File(..., description="JPEG veya PNG avuç içi fotoğrafı"),
    output: Literal["overlay", "color_mask", "labels", "json"] = Query("overlay"),
    opacity: float = Query(0.65, ge=0.0, le=1.0),
    hand_side: Literal["auto", "left", "right"] = Query("auto"),
) -> Response:
    started_at = time.perf_counter()
    if file.content_type and file.content_type not in {"image/jpeg", "image/png", "image/jpg"}:
        raise HTTPException(status_code=415, detail="Yalnızca JPEG ve PNG desteklenir.")
    image_bytes = await file.read(MAX_UPLOAD_BYTES + 1)
    if not image_bytes:
        raise HTTPException(status_code=400, detail="Boş dosya gönderildi.")
    if len(image_bytes) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Görsel izin verilen dosya boyutunu aşıyor.")

    try:
        image_rgb = decode_image(image_bytes)
        image_quality = validate_palm_image(image_rgb)
        predictor: PalmLineV9Predictor = request.app.state.predictor
        result = predictor.predict(image_rgb, opacity=opacity, hand_side=hand_side)
        validate_line_evidence(result.pixel_counts, int(result.labels.size))
        _log_prediction_metrics(
            filename=file.filename,
            image_quality=image_quality.as_dict(),
            result=result,
            elapsed_ms=(time.perf_counter() - started_at) * 1000.0,
        )
    except InvalidPalmImageError as exc:
        if METRICS_LOG_ENABLED:
            LOGGER.warning(
                "V9 REJECTED | file=%s | elapsed_ms=%.2f | reason=%s",
                file.filename or "unknown",
                (time.perf_counter() - started_at) * 1000.0,
                exc,
            )
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=500, detail="V9 model tahmini üretilemedi.") from exc

    metadata = {
        "model": "v9",
        "api_version": API_VERSION,
        "checkpoint_sha256": predictor.checkpoint_sha256,
        "selected_hand_side": result.hand_side,
        "selected_rotation_degrees": result.rotation_degrees,
        "selected_crop_fraction": result.crop_fraction,
        "hand_side_confidence": result.hand_side_confidence,
        "hand_side_scores": result.hand_side_scores,
        "width": int(result.labels.shape[1]),
        "height": int(result.labels.shape[0]),
        "pixel_counts": result.pixel_counts,
        "diagnostics": result.diagnostics,
        "image_quality": image_quality.as_dict(),
        "classes": {
            str(class_id): {"name": name, "rgb": CLASS_COLORS[class_id].tolist()}
            for class_id, name in CLASS_NAMES.items()
        },
    }
    if output == "json":
        return JSONResponse(
            {
                **metadata,
                "overlay_png_base64": base64.b64encode(encode_png(result.overlay_rgb)).decode("ascii"),
                "color_mask_png_base64": base64.b64encode(encode_png(result.color_mask_rgb)).decode("ascii"),
                "labels_png_base64": base64.b64encode(encode_png(result.labels, rgb=False)).decode("ascii"),
            }
        )

    if output == "labels":
        png = encode_png(result.labels, rgb=False)
    elif output == "color_mask":
        png = encode_png(result.color_mask_rgb)
    else:
        png = encode_png(result.overlay_rgb)
    return Response(
        content=png,
        media_type="image/png",
        headers={
            "X-Palm-Model": "v9",
            "X-Palm-Metadata": json.dumps(metadata, ensure_ascii=True, separators=(",", ":")),
            "Content-Disposition": f'inline; filename="palm-v9-{output}.png"',
        },
    )
