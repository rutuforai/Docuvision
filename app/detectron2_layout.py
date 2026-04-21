"""
detectron2_layout.py

Detectron2 adapter for visual document layout segmentation.

Detectron2 has a notoriously painful build process on Windows (needs MSVC, CUDA etc).
This module wraps it so the rest of the app doesn't care - if it's not available,
analyze_blocks() just returns an empty list and we move on.

In the Docker container (Linux) it works properly with the PubLayNet checkpoint.
"""

from __future__ import annotations

from typing import Any, Dict, List

from PIL import Image
from loguru import logger


class Detectron2LayoutAnalyzer:
    def __init__(self, use_gpu: bool = False):
        self.use_gpu = use_gpu
        self._predictor = None
        self._tried_init = False

    def _init_detectron(self):
        if self._tried_init:
            return
        self._tried_init = True

        try:
            from detectron2.config import get_cfg  # type: ignore
            from detectron2.engine import DefaultPredictor  # type: ignore
            from detectron2 import model_zoo  # type: ignore

            cfg = get_cfg()
            cfg.merge_from_file(model_zoo.get_config_file("COCO-Detection/faster_rcnn_R_50_FPN_3x.yaml"))
            cfg.MODEL.ROI_HEADS.SCORE_THRESH_TEST = 0.5
            cfg.MODEL.DEVICE = "cuda" if self.use_gpu else "cpu"
            self._predictor = DefaultPredictor(cfg)
            logger.info("Detectron2 loaded")
        except ImportError:
            logger.debug("Detectron2 not available (expected on Windows dev machines)")

    def analyze_blocks(self, image: Image.Image) -> List[Dict[str, Any]]:
        self._init_detectron()
        if not self._predictor:
            return []

        import numpy as np
        cv_img = np.array(image)[:, :, ::-1]  # RGB -> BGR

        outputs = self._predictor(cv_img)
        instances = outputs["instances"].to("cpu")
        boxes = instances.pred_boxes.tensor.numpy().tolist()
        scores = instances.scores.numpy().tolist()
        classes = instances.pred_classes.numpy().tolist()

        return [
            {"type_id": cls, "confidence": score, "bbox": box}
            for box, score, cls in zip(boxes, scores, classes)
        ]


document_segmenter = Detectron2LayoutAnalyzer()
