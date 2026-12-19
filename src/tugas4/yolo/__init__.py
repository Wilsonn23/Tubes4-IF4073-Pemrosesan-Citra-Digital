"""Metode deep learning: YOLO11s pretrained COCO yang di-fine-tune pada dataset tugas."""

from .detector import YoloDetector, inference_params

__all__ = ["YoloDetector", "inference_params"]
