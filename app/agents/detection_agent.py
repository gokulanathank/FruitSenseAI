"""
FruitSense AI - Detection Agent Module

This agent is responsible for fruit detection and classification using YOLO11.
It processes images, identifies fruits, and provides bounding boxes and confidence scores.
"""

import asyncio
import hashlib
from typing import Any, Dict, List, Optional, Union
from pathlib import Path
import numpy as np
import cv2
from loguru import logger

from app.agents.base_agent import BaseAgent, AgentResult
from app.schemas.detection import DetectionResult, DetectedFruit
from app.utils.image_utils import ImageUtils
from app.utils.config import get_config


class DetectionAgent(BaseAgent):
    """
    Agent for fruit detection and classification using YOLO11.
    
    This agent processes images to detect and classify fruits, providing
    bounding boxes, confidence scores, and additional metadata.
    """
    
    def __init__(self, config: Dict[str, Any], **kwargs) -> None:
        """
        Initialize the DetectionAgent with configuration.
        
        Args:
            config: Configuration dictionary containing model path and parameters
            
        Raises:
            ValueError: If model initialization fails
        """
        super().__init__(config)
        self.dependencies = kwargs
        
        # Extract configuration
        self.model_path = config.get("model_path", "models/yolo11n.pt")
        self.confidence_threshold = config.get("confidence_threshold", 0.25)
        self.iou_threshold = config.get("iou_threshold", 0.45)
        self.image_size = config.get("image_size", 640)
        self.device = config.get("device", "cpu")
        self.max_detections = config.get("max_detections", 50)
        
        # Fruit classes mapping (will be loaded from model)
        self.fruit_classes: Dict[int, str] = {}
        self._model = None
        self._model_loaded = False
        
        # Initialize model
        self._initialize_model()
    
    def _initialize_model(self) -> None:
        """
        Initialize the YOLO model.
        
        Raises:
            ValueError: If model initialization fails
        """
        try:
            from ultralytics import YOLO
            
            model_path = Path(self.model_path)
            
            # Check if model exists, if not download default
            if not model_path.exists():
                # Try to find in weights directory
                weights_dir = Path(__file__).parent.parent / "models" / "detection" / "weights"
                model_file = weights_dir / model_path.name
                if model_file.exists():
                    self.model_path = str(model_file)
                else:
                    # Create directory if needed
                    model_path.parent.mkdir(parents=True, exist_ok=True)
                    self.log_info(f"Model not found at {model_path}, will download on first use")
            
            # Load the model
            self._model = YOLO(str(self.model_path))
            
            # Load class names from model properly
            if hasattr(self._model, "names"):
                self.fruit_classes = self._model.names
                self.log_info(f"Loaded {len(self.fruit_classes)} fruit classes from model: {list(self.fruit_classes.values())[:10]}")
            elif hasattr(self._model, "model") and hasattr(self._model.model, "names"):
                self.fruit_classes = self._model.model.names
                self.log_info(f"Loaded {len(self.fruit_classes)} fruit classes from model")
            else:
                self.fruit_classes = {}
                self.log_warning("Could not load class names from model")
            
            self._model_loaded = True
            self.log_info(f"Model initialized successfully on {self.device}")
            
        except ImportError:
            self.log_error("Ultralytics YOLO not installed. Install with: pip install ultralytics")
            self._model_loaded = False
            raise ValueError("Ultralytics YOLO is required for detection. Please install: pip install ultralytics")
        except Exception as e:
            self.log_error(f"Failed to initialize model: {e}")
            self._model_loaded = False
            raise ValueError(f"Model initialization failed: {e}")
    
    async def process(self, input_data: Dict[str, Any]) -> AgentResult:
        """
        Process the input image for fruit detection.
        
        Args:
            input_data: Dictionary containing image data
                - image_path: Path to the image file
                - image_bytes: Raw image bytes (alternative)
                - image_array: NumPy array image (alternative)
                - confidence_threshold: Optional override for confidence threshold
                - max_detections: Optional override for max detections
                
        Returns:
            AgentResult: Detection results with bounding boxes and classifications
        """
        start_time = asyncio.get_event_loop().time()
        success = False
        result_data = {}
        
        try:
            # Validate input
            if not self.validate_input(input_data):
                return AgentResult(
                    success=False,
                    error="Invalid input data",
                    execution_time_ms=0.0,
                    agent_id=self.agent_id
                )
            
            # Check model is loaded
            if not self._model_loaded:
                self.log_error("Model not loaded. Please check the model path and dependencies.")
                return AgentResult(
                    success=False,
                    error="Model not loaded",
                    execution_time_ms=0.0,
                    agent_id=self.agent_id
                )
            
            # Extract optional overrides
            confidence_threshold = input_data.get("confidence_threshold", self.confidence_threshold)
            max_detections = input_data.get("max_detections", self.max_detections)
            
            # Load image
            image = self._load_image(input_data)
            if image is None:
                self.log_error("Failed to load image")
                return AgentResult(
                    success=False,
                    error="Failed to load image",
                    execution_time_ms=0.0,
                    agent_id=self.agent_id
                )
            
            # Perform detection
            detection_result = await self._detect_fruits(image, confidence_threshold, max_detections)
            
            # Log what was detected
            fruit_names = [f.fruit_name for f in detection_result.detected_fruits]
            self.log_info(f"Detection completed: {len(detection_result.detected_fruits)} fruits detected: {fruit_names}")
            
            # Prepare result
            result_data = {
                "detections": detection_result,
                "num_fruits_detected": len(detection_result.detected_fruits),
                "image_shape": list(image.shape) if image.shape else [],
                "model_used": str(self.model_path),
                "confidence_threshold": confidence_threshold,
            }
            
            success = True
            
        except Exception as e:
            self.log_error(f"Detection failed: {e}", exc_info=True)
            result_data = {"error": str(e)}
            
        finally:
            execution_time_ms = (asyncio.get_event_loop().time() - start_time) * 1000
            self.update_metrics(success, execution_time_ms)
            
            return AgentResult(
                success=success,
                data=result_data,
                error=None if success else result_data.get("error"),
                execution_time_ms=execution_time_ms,
                agent_id=self.agent_id
            )
    
    async def _detect_fruits(
        self, 
        image: np.ndarray, 
        confidence_threshold: float,
        max_detections: int
    ) -> DetectionResult:
        """
        Perform fruit detection on the image.
        
        Args:
            image: NumPy array image
            confidence_threshold: Confidence threshold for detections
            max_detections: Maximum number of detections
            
        Returns:
            DetectionResult: Detection results with fruits and metadata
        """
        try:
            # Check if model is loaded
            if not self._model_loaded or self._model is None:
                self.log_warning("Model not loaded, returning empty detection")
                return DetectionResult(
                    detected_fruits=[],
                    total_detections=0,
                    inference_time_ms=0,
                    model_name=str(self.model_path),
                    image_shape=list(image.shape) if image.shape else None
                )
            
            # Run YOLO inference
            results = self._model(
                image,
                conf=confidence_threshold,
                iou=self.iou_threshold,
                imgsz=self.image_size,
                device=self.device,
                max_det=max_detections,
                verbose=False
            )
            
            detected_fruits = []
            inference_time = 0.0
            
            for result in results:
                # Get inference time
                if hasattr(result, "speed"):
                    inference_time = result.speed.get("inference", 0) / 1000  # Convert to milliseconds
                
                if result.boxes is None:
                    continue
                    
                boxes = result.boxes
                for i, (box, conf, cls) in enumerate(zip(
                    boxes.xyxy.cpu().numpy(),
                    boxes.conf.cpu().numpy(),
                    boxes.cls.cpu().numpy().astype(int)
                )):
                    # ✅ FIX: Convert cls to int properly
                    class_id = int(cls)
                    
                    # ✅ FIX: Get class name from fruit_classes dictionary
                    class_name = self.fruit_classes.get(class_id, f"class_{class_id}")
                    
                    # Debug log to see what's being detected
                    self.log_debug(f"Detected: class_id={class_id}, class_name={class_name}, confidence={float(conf)}")
                    
                    # Create detected fruit entry
                    detected_fruit = DetectedFruit(
                        fruit_name=class_name,
                        confidence=float(conf),
                        bounding_box=[float(x) for x in box.tolist()],
                        fruit_id=f"{self.agent_id}_{i}_{class_name}",
                        class_id=class_id,
                        additional_metadata={
                            "bbox_width": float(box[2] - box[0]),
                            "bbox_height": float(box[3] - box[1]),
                            "area": float((box[2] - box[0]) * (box[3] - box[1]))
                        }
                    )
                    detected_fruits.append(detected_fruit)
            
            # Sort by confidence descending
            detected_fruits.sort(key=lambda x: x.confidence, reverse=True)
            
            return DetectionResult(
                detected_fruits=detected_fruits,
                total_detections=len(detected_fruits),
                inference_time_ms=inference_time,
                model_name=str(self.model_path),
                image_shape=list(image.shape) if image.shape else None
            )
            
        except Exception as e:
            self.log_error(f"Detection inference failed: {e}", exc_info=True)
            # Return empty detection result on error
            return DetectionResult(
                detected_fruits=[],
                total_detections=0,
                inference_time_ms=0,
                model_name=str(self.model_path),
                image_shape=list(image.shape) if image.shape else None
            )
    
    def _load_image(self, input_data: Dict[str, Any]) -> Optional[np.ndarray]:
        """
        Load image from various input formats.
        
        Args:
            input_data: Dictionary containing image data
            
        Returns:
            Optional[np.ndarray]: Loaded image or None if failed
        """
        try:
            # Check different input formats
            if "image_path" in input_data:
                image_path = Path(input_data["image_path"])
                if image_path.exists():
                    image = cv2.imread(str(image_path))
                    if image is None:
                        self.log_error(f"Failed to read image from {image_path}")
                        return None
                    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                else:
                    self.log_error(f"Image path not found: {image_path}")
                    return None
                    
            elif "image_bytes" in input_data:
                image_bytes = input_data["image_bytes"]
                image_array = np.frombuffer(image_bytes, dtype=np.uint8)
                image = cv2.imdecode(image_array, cv2.IMREAD_COLOR)
                if image is None:
                    self.log_error("Failed to decode image from bytes")
                    return None
                return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                
            elif "image_array" in input_data:
                image = input_data["image_array"]
                if isinstance(image, np.ndarray):
                    # Ensure RGB
                    if len(image.shape) == 2:
                        image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
                    elif image.shape[-1] == 4:
                        image = cv2.cvtColor(image, cv2.COLOR_RGBA2RGB)
                    return image
                else:
                    self.log_error("image_array must be a numpy array")
                    return None
                    
            elif "image" in input_data:
                # Direct image from ImageUtils
                image = input_data["image"]
                if isinstance(image, np.ndarray):
                    return image
                else:
                    self.log_error("image must be a numpy array")
                    return None
                    
            else:
                self.log_error("No valid image input found")
                return None
                
        except Exception as e:
            self.log_error(f"Failed to load image: {e}")
            return None
    
    def _generate_cache_key(self, input_data: Dict[str, Any]) -> str:
        """
        Generate a cache key from input data.
        
        Args:
            input_data: Input data dictionary
            
        Returns:
            str: Cache key
        """
        # Use image path or hash for caching
        if "image_path" in input_data:
            return f"detection_{Path(input_data['image_path']).name}"
        elif "image_bytes" in input_data:
            hash_obj = hashlib.md5(input_data["image_bytes"])
            return f"detection_{hash_obj.hexdigest()[:16]}"
        elif "image_array" in input_data:
            # Hash the array data
            array_bytes = input_data["image_array"].tobytes()
            hash_obj = hashlib.md5(array_bytes)
            return f"detection_{hash_obj.hexdigest()[:16]}"
        else:
            return "detection_default"
    
    def validate_input(self, input_data: Dict[str, Any]) -> bool:
        """
        Validate input data.
        
        Args:
            input_data: Dictionary containing input data
            
        Returns:
            bool: True if input is valid
        """
        # Check if at least one image input is present
        valid_inputs = ["image_path", "image_bytes", "image_array", "image"]
        has_input = any(key in input_data for key in valid_inputs)
        
        if not has_input:
            self.log_error("No valid image input provided")
            return False
        
        # If image_path is provided, check if it exists
        if "image_path" in input_data:
            path = Path(input_data["image_path"])
            if not path.exists():
                self.log_error(f"Image path does not exist: {path}")
                return False
        
        # Validate confidence threshold if provided
        if "confidence_threshold" in input_data:
            threshold = input_data["confidence_threshold"]
            if not isinstance(threshold, (int, float)) or not 0 <= threshold <= 1:
                self.log_error("confidence_threshold must be a float between 0 and 1")
                return False
        
        # Validate max_detections if provided
        if "max_detections" in input_data:
            max_det = input_data["max_detections"]
            if not isinstance(max_det, int) or max_det < 1:
                self.log_error("max_detections must be a positive integer")
                return False
        
        return True
    
    def get_required_inputs(self) -> set:
        """
        Get the set of required input keys.
        
        Returns:
            set: Set of required input keys
        """
        return {"image_path", "image_bytes", "image_array", "image"}
    
    def get_supported_fruits(self) -> List[str]:
        """
        Get list of fruits supported by the model.
        
        Returns:
            List[str]: List of fruit class names
        """
        if self.fruit_classes:
            return list(self.fruit_classes.values())
        return []
    
    def get_model_info(self) -> Dict[str, Any]:
        """
        Get information about the loaded model.
        
        Returns:
            Dict[str, Any]: Model information
        """
        return {
            "model_path": str(self.model_path),
            "device": self.device,
            "confidence_threshold": self.confidence_threshold,
            "iou_threshold": self.iou_threshold,
            "image_size": self.image_size,
            "max_detections": self.max_detections,
            "num_classes": len(self.fruit_classes),
            "classes": self.get_supported_fruits()[:10],
            "model_loaded": self._model_loaded,
        }
    
    def update_thresholds(
        self,
        confidence_threshold: Optional[float] = None,
        iou_threshold: Optional[float] = None,
    ) -> None:
        """
        Update detection thresholds.
        
        Args:
            confidence_threshold: New confidence threshold (0-1)
            iou_threshold: New IoU threshold (0-1)
        """
        if confidence_threshold is not None:
            if 0 <= confidence_threshold <= 1:
                self.confidence_threshold = confidence_threshold
                self.log_info(f"Updated confidence threshold to {confidence_threshold}")
            else:
                self.log_warning("Confidence threshold must be between 0 and 1")
        
        if iou_threshold is not None:
            if 0 <= iou_threshold <= 1:
                self.iou_threshold = iou_threshold
                self.log_info(f"Updated IoU threshold to {iou_threshold}")
            else:
                self.log_warning("IoU threshold must be between 0 and 1")
    
    def set_device(self, device: str) -> None:
        """
        Set the device for inference.
        
        Args:
            device: Device name ('cpu', 'cuda', 'mps')
        """
        if device in ['cpu', 'cuda', 'mps']:
            self.device = device
            self.log_info(f"Device set to {device}")
            # Re-initialize model with new device
            self._initialize_model()
        else:
            self.log_warning(f"Unsupported device: {device}. Use 'cpu', 'cuda', or 'mps'")