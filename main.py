import base64
import io
import os
import sys
from typing import Literal

from fastapi.responses import StreamingResponse

from src.model import DetectResponse

yolo_path = os.path.join(os.path.dirname(__file__), 'yolov7') 
sys.path.append(yolo_path)

from src.detection import run_inference, filter_by_category
from src.logger import setup_logger
from fastapi import FastAPI, File, Form, HTTPException, UploadFile, status
app = FastAPI()
logger = setup_logger()


@app.post("/detect", response_model=DetectResponse)
async def detect_objects(
    categories: Literal["human", "cat", "dog", "car"] = Form(...),
    image: UploadFile = File(...)
) -> DetectResponse:
    """
    Upload JPG image and detect objects using YOLOv7.
    """

    logger.info("Request received: filename=%s, category=%s",
                image.filename, categories)
    
    if image.content_type not in {"image/jpeg", "image/jpg"}:
        logger.warning("Rejected file due to invalid MIME type.")
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Only JPG/JPEG images are allowed."
        )

    if not image.filename.lower().endswith((".jpg", ".jpeg")):
        logger.warning("Rejected file due to invalid extension.")
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="File must have .jpg or .jpeg extension."
        )

    contents = await image.read()

    try:
        labels, img_bytes = run_inference(contents)
    except ValueError as exc:
        logger.error("Inference failed: %s", str(exc))
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc)
        ) from exc

    filtered_labels = filter_by_category(labels, categories)

    if not filtered_labels or filtered_labels[0] == 0:
        logger.info("No matched object found based on the image.")
        return DetectResponse(
            detected_categories=[0],
            result="no matches found"
        )

    logger.info(
        "Request completed: filename=%s, detected=%d",
        image.filename,
        filtered_labels[0]
    )

    base64_encoded = base64.b64encode(img_bytes).decode('utf-8')

    return DetectResponse(
        detected_categories=filtered_labels,
        result="matches are found",
        image=base64_encoded
    )
