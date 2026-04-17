import os
from torch import nn
from models.yolo import IDetect, Model
from src.logger import setup_logger
import io
import sys
from typing import List
import torch
from PIL import Image
from utils.plots import plot_one_box
import cv2
import numpy as np

os.environ["TORCH_FORCE_WEIGHTS_ONLY_LOAD"] = "0"

logger = setup_logger()

sys.path.append("./yolov7")

from models.experimental import attempt_load 
from utils.general import non_max_suppression  
from utils.torch_utils import select_device  

torch.serialization.add_safe_globals([
    Model, 
    IDetect, 
    nn.modules.container.Sequential, 
    nn.modules.container.ModuleList,
    nn.modules.conv.Conv2d,
    nn.modules.batchnorm.BatchNorm2d,
    nn.modules.activation.SiLU
])

DEVICE = select_device("cpu")
WEIGHTS_PATH = "./yolov7/yolov7.pt"

logger.info("Loading YOLOv7 model from local weights...")

model = attempt_load(WEIGHTS_PATH, map_location=DEVICE)
model.eval()

logger.info("YOLOv7 model loaded successfully.")

CLASS_NAMES = model.names

CATEGORY_MAP = {
    "human": ["person"], 
    "objects": ["person", "cat", "dog", "car"]
}

def run_inference(image_bytes: bytes) -> List[str]:
    """
    This function takes the image bytes, converts back to the image, resizes it and runs inference on YOLOv7 and returns the predicted labels.

    Parameters
    ----------
    Param: bytes
        a single image stream of bytes

    Returns
    -------
    List[str]
        Returns the predicted labels from YOLOv7

    Raise
    -----
    ValueError
        If the image file is invaid
    """

    try:
        image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    except Exception as exc:
        logger.warning("Invalid image received for inference.")
        raise ValueError("Invalid image file.") from exc

    image = image.resize((640, 640))
    image0 = np.array(image)

    img_tensor = torch.from_numpy(
        (torch.ByteTensor(torch.ByteStorage.from_buffer(image.tobytes()))
         .float()
         .reshape(640, 640, 3)
         .numpy())
    ).permute(2, 0, 1) / 255.0

    img_tensor = img_tensor.unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        pred = model(img_tensor)[0]

    pred = non_max_suppression(pred, conf_thres=0.25, iou_thres=0.45)

    labels: List[str] = []

    for det in pred:
        if det is not None and len(det):
            for *xyxy, cls in det:
                label = CLASS_NAMES[int(cls)]
                labels.append(label)
                plot_one_box(xyxy, image0, label=label)

    _, buffer = cv2.imencode(".jpg", cv2.cvtColor(image0, cv2.COLOR_RGB2BGR))
    img_bytes = buffer.tobytes()

    logger.info("Inference completed. Detected %d objects.", len(labels))

    return labels, img_bytes


def filter_by_category(labels: List[str], category: str) -> List[int]:
    """
    This function takes the predicted labels and the input category and filters the labels by that category.

    Parameters
    ----------
    Param1: List[str]
        List of output categories
    Param2: String
        The category to filter from the List

    Returns
    -------
    List[str]
        Returns the filter List of Strings

    Example
    -------
    >>> filter_by_category(["person"], "cat")
    returns []

    >>> filter_by_category(["person"], "person")
    returns ["person"]
    """

    filtered = []

    if category in CATEGORY_MAP:
        labels = [
            label for label in labels if label in CATEGORY_MAP[category]
        ]
    else:
        labels = [
            label for label in labels if label == category
        ]

    logger.info(
        "Filtering done. Category='%s', matched=%d",
        category,
        len(labels)
    )

    filtered.append(len(labels))

    return filtered
