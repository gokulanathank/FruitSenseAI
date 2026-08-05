"""
FruitSense AI - YOLO Prediction Module

This module provides a wrapper for YOLO model inference for fruit detection.
"""

from typing import Optional, List, Dict, Any, Union, Tuple
from pathlib import Path
import numpy as np
import cv2
from datetime import datetime
import json
from loguru import logger

try:
    from ultralytics import YOLO
    ULTRALYTICS_AVAILABLE = True
except ImportError:
    ULTRALYTICS_AVAILABLE = False
    logger.warning("ultralytics not available. Install with: pip install ultralytics")

from app.utils.image_utils import ImageUtils


class DetectionResult:
    """
    Detection result container.
    
    This class encapsulates all detection results including bounding boxes,
    confidence scores, and class predictions.
    """
    
    def __init__(
        self,
        boxes: np.ndarray,
        confidences: np.ndarray,
        class_ids: np.ndarray,
        class_names: List[str],
        image_shape: Tuple[int, int],
        inference_time_ms: float = 0.0,
    ):
        """
        Initialize detection results.
        
        Args:
            boxes: Bounding boxes (Nx4) in xyxy format
            confidences: Confidence scores (N)
            class_ids: Class IDs (N)
            class_names: Class names list
            image_shape: Original image shape (height, width)
            inference_time_ms: Inference time in milliseconds
        """
        self.boxes = boxes
        self.confidences = confidences
        self.class_ids = class_ids
        self.class_names = class_names
        self.image_shape = image_shape
        self.inference_time_ms = inference_time_ms
        self.timestamp = datetime.now()
    
    @property
    def num_detections(self) -> int:
        """Get number of detections."""
        return len(self.boxes) if self.boxes is not None else 0
    
    @property
    def has_detections(self) -> bool:
        """Check if there are any detections."""
        return self.num_detections > 0
    
    def get_top_detections(self, k: int = 5) -> List[Dict[str, Any]]:
        """
        Get top k detections by confidence.
        
        Args:
            k: Number of detections to return
            
        Returns:
            List[Dict[str, Any]]: Top detections
        """
        if not self.has_detections:
            return []
        
        # Sort by confidence descending
        sorted_indices = np.argsort(self.confidences)[::-1][:k]
        
        results = []
        for idx in sorted_indices:
            box = self.boxes[idx]
            results.append({
                "class_id": int(self.class_ids[idx]),
                "class_name": self.class_names[int(self.class_ids[idx])],
                "confidence": float(self.confidences[idx]),
                "bbox": {
                    "x1": float(box[0]),
                    "y1": float(box[1]),
                    "x2": float(box[2]),
                    "y2": float(box[3]),
                    "width": float(box[2] - box[0]),
                    "height": float(box[3] - box[1]),
                },
            })
        
        return results
    
    def to_dict(self) -> Dict[str, Any]:
        """
        Convert results to dictionary.
        
        Returns:
            Dict[str, Any]: Detection results as dict
        """
        return {
            "num_detections": self.num_detections,
            "detections": self.get_top_detections(self.num_detections),
            "image_shape": {
                "height": self.image_shape[0],
                "width": self.image_shape[1],
            },
            "inference_time_ms": self.inference_time_ms,
            "timestamp": self.timestamp.isoformat(),
        }
    
    def to_json(self) -> str:
        """
        Convert results to JSON string.
        
        Returns:
            str: JSON string
        """
        return json.dumps(self.to_dict(), indent=2)
    
    def __repr__(self) -> str:
        """String representation."""
        return (
            f"DetectionResult(num_detections={self.num_detections}, "
            f"inference_time={self.inference_time_ms:.2f}ms)"
        )


class YOLOPredictor:
    """
    YOLO predictor for fruit detection.
    
    This class wraps Ultralytics YOLO for fruit detection with additional
    functionality for preprocessing, postprocessing, and result formatting.
    """
    
    def __init__(
        self,
        model_path: Union[str, Path],
        device: str = "cpu",
        conf_threshold: float = 0.25,
        iou_threshold: float = 0.45,
        image_size: int = 640,
        max_detections: int = 100,
        classes: Optional[List[int]] = None,
    ):
        """
        Initialize the YOLO predictor.
        
        Args:
            model_path: Path to model weights
            device: Device to use (cpu, cuda, mps)
            conf_threshold: Confidence threshold
            iou_threshold: IoU threshold for NMS
            image_size: Input image size
            max_detections: Maximum detections per image
            classes: List of class IDs to detect (None for all)
            
        Raises:
            ImportError: If ultralytics is not installed
            FileNotFoundError: If model file not found
            ValueError: If model initialization fails
        """
        if not ULTRALYTICS_AVAILABLE:
            raise ImportError(
                "ultralytics is required for YOLO detection. "
                "Install with: pip install ultralytics"
            )
        
        self.model_path = Path(model_path)
        self.device = device
        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold
        self.image_size = image_size
        self.max_detections = max_detections
        self.classes = classes
        
        self._model = None
        self._class_names = []
        
        # Initialize model
        self._initialize_model()
        
        logger.info(
            f"YOLOPredictor initialized: {self.model_path} "
            f"on {self.device} (conf={conf_threshold})"
        )
    
    def _initialize_model(self) -> None:
        """
        Initialize the YOLO model.
        
        Raises:
            FileNotFoundError: If model file not found
            ValueError: If model initialization fails
        """
        if not self.model_path.exists():
            # Try to find model in weights directory
            weights_dir = Path(__file__).parent / "weights"
            model_file = weights_dir / self.model_path.name
            if model_file.exists():
                self.model_path = model_file
            else:
                # Download default model if not exists
                logger.warning(f"Model not found at {self.model_path}, using default")
                self.model_path = Path("models/yolo11n.pt")
                
                # Create directory if needed
                self.model_path.parent.mkdir(parents=True, exist_ok=True)
        
        try:
            self._model = YOLO(str(self.model_path))
            self._class_names = self._model.names
            logger.info(f"Loaded YOLO model with {len(self._class_names)} classes")
        except Exception as e:
            raise ValueError(f"Failed to initialize YOLO model: {e}")
    
    def predict(
        self,
        image: Union[np.ndarray, str, Path],
        conf_threshold: Optional[float] = None,
        iou_threshold: Optional[float] = None,
        image_size: Optional[int] = None,
        max_detections: Optional[int] = None,
        classes: Optional[List[int]] = None,
        augment: bool = False,
        return_result: bool = True,
    ) -> DetectionResult:
        """
        Perform detection on an image.
        
        Args:
            image: Input image (numpy array, path, or file path)
            conf_threshold: Override confidence threshold
            iou_threshold: Override IoU threshold
            image_size: Override image size
            max_detections: Override max detections
            classes: Override class filter
            augment: Use test time augmentation
            return_result: Return DetectionResult
            
        Returns:
            DetectionResult: Detection results
            
        Raises:
            ValueError: If prediction fails
        """
        if self._model is None:
            raise ValueError("Model not initialized")
        
        # Load image if path provided
        if isinstance(image, (str, Path)):
            image = ImageUtils.load_image(str(image))
        
        # Prepare parameters
        conf = conf_threshold or self.conf_threshold
        iou = iou_threshold or self.iou_threshold
        imgsz = image_size or self.image_size
        max_det = max_detections or self.max_detections
        cls_filter = classes or self.classes
        
        try:
            # Run inference
            results = self._model(
                image,
                conf=conf,
                iou=iou,
                imgsz=imgsz,
                device=self.device,
                max_det=max_det,
                classes=cls_filter,
                augment=augment,
                verbose=False,
            )
            
            # Process results
            result = results[0]
            
            if result.boxes is None:
                # No detections
                return DetectionResult(
                    boxes=np.array([]),
                    confidences=np.array([]),
                    class_ids=np.array([]),
                    class_names=self._class_names,
                    image_shape=image.shape[:2],
                    inference_time_ms=0.0,
                )
            
            # Extract data
            boxes = result.boxes.xyxy.cpu().numpy()
            confidences = result.boxes.conf.cpu().numpy()
            class_ids = result.boxes.cls.cpu().numpy().astype(int)
            
            # Get inference time
            inference_time = result.speed.get("inference", 0)
            inference_time_ms = inference_time / 1000 if inference_time else 0
            
            return DetectionResult(
                boxes=boxes,
                confidences=confidences,
                class_ids=class_ids,
                class_names=self._class_names,
                image_shape=image.shape[:2],
                inference_time_ms=inference_time_ms,
            )
            
        except Exception as e:
            logger.error(f"Prediction failed: {e}", exc_info=True)
            raise ValueError(f"Prediction failed: {e}")
    
    def predict_batch(
        self,
        images: List[Union[np.ndarray, str, Path]],
        **kwargs,
    ) -> List[DetectionResult]:
        """
        Perform detection on multiple images.
        
        Args:
            images: List of input images
            **kwargs: Additional arguments for predict
            
        Returns:
            List[DetectionResult]: Detection results for each image
        """
        results = []
        for image in images:
            try:
                result = self.predict(image, **kwargs)
                results.append(result)
            except Exception as e:
                logger.warning(f"Failed to process image: {e}")
                # Return empty result
                if isinstance(image, np.ndarray):
                    shape = image.shape[:2]
                else:
                    shape = (0, 0)
                results.append(DetectionResult(
                    boxes=np.array([]),
                    confidences=np.array([]),
                    class_ids=np.array([]),
                    class_names=self._class_names,
                    image_shape=shape,
                    inference_time_ms=0.0,
                ))
        
        return results
    
    def get_class_names(self) -> List[str]:
        """
        Get class names.
        
        Returns:
            List[str]: Class names
        """
        return self._class_names
    
    def get_class_count(self) -> int:
        """
        Get number of classes.
        
        Returns:
            int: Number of classes
        """
        return len(self._class_names)
    
    def get_model_info(self) -> Dict[str, Any]:
        """
        Get model information.
        
        Returns:
            Dict[str, Any]: Model information
        """
        return {
            "model_path": str(self.model_path),
            "device": self.device,
            "conf_threshold": self.conf_threshold,
            "iou_threshold": self.iou_threshold,
            "image_size": self.image_size,
            "max_detections": self.max_detections,
            "num_classes": self.get_class_count(),
            "class_names": self._class_names[:10],  # First 10 classes
        }
    
    def set_device(self, device: str) -> None:
        """
        Set device for inference.
        
        Args:
            device: Device to use (cpu, cuda, mps)
        """
        self.device = device
        if self._model:
            # Update model device
            self._initialize_model()
        logger.info(f"Device set to: {device}")
    
    def update_thresholds(
        self,
        conf_threshold: Optional[float] = None,
        iou_threshold: Optional[float] = None,
    ) -> None:
        """
        Update confidence and IoU thresholds.
        
        Args:
            conf_threshold: New confidence threshold
            iou_threshold: New IoU threshold
        """
        if conf_threshold is not None:
            self.conf_threshold = conf_threshold
        if iou_threshold is not None:
            self.iou_threshold = iou_threshold
        logger.info(f"Thresholds updated: conf={self.conf_threshold}, iou={self.iou_threshold}")
    
    def __repr__(self) -> str:
        """String representation."""
        return (
            f"YOLOPredictor(model={self.model_path.name}, "
            f"classes={len(self._class_names)}, "
            f"device={self.device})"
        )



