"""
FruitSense AI - YOLO Training Module

This module provides utilities for training YOLO models for fruit detection.
"""

from typing import Optional, Dict, Any, List, Union
from pathlib import Path
import yaml
import shutil
from datetime import datetime
from loguru import logger

try:
    from ultralytics import YOLO
    ULTRALYTICS_AVAILABLE = True
except ImportError:
    ULTRALYTICS_AVAILABLE = False
    logger.warning("ultralytics not available. Install with: pip install ultralytics")


class TrainingConfig:
    """
    Training configuration for YOLO models.
    """
    
    def __init__(
        self,
        data_yaml: Union[str, Path],
        model: str = "yolo11n.pt",
        epochs: int = 100,
        batch_size: int = 16,
        imgsz: int = 640,
        device: str = "cpu",
        workers: int = 4,
        patience: int = 50,
        save_period: int = 10,
        val_period: int = 1,
        seed: int = 42,
        exist_ok: bool = False,
        pretrained: bool = True,
        optimizer: str = "auto",
        lr0: float = 0.01,
        lrf: float = 0.01,
        momentum: float = 0.937,
        weight_decay: float = 0.0005,
        warmup_epochs: float = 3.0,
        warmup_momentum: float = 0.8,
        warmup_bias_lr: float = 0.1,
        box: float = 7.5,
        cls: float = 0.5,
        dfl: float = 1.5,
        hsv_h: float = 0.015,
        hsv_s: float = 0.7,
        hsv_v: float = 0.4,
        degrees: float = 0.0,
        translate: float = 0.1,
        scale: float = 0.5,
        shear: float = 0.0,
        perspective: float = 0.0,
        flipud: float = 0.0,
        fliplr: float = 0.5,
        mosaic: float = 1.0,
        mixup: float = 0.0,
        copy_paste: float = 0.0,
    ):
        """
        Initialize training configuration.
        
        Args:
            data_yaml: Path to data YAML file
            model: Model to train (yolo11n.pt, yolo11s.pt, etc.)
            epochs: Number of training epochs
            batch_size: Batch size
            imgsz: Image size
            device: Device to use (cpu, cuda, mps)
            workers: Number of workers
            patience: Patience for early stopping
            save_period: Save checkpoint every N epochs
            val_period: Validate every N epochs
            seed: Random seed
            exist_ok: Overwrite existing project
            pretrained: Use pretrained weights
            optimizer: Optimizer (auto, SGD, Adam, etc.)
            lr0: Initial learning rate
            lrf: Final learning rate factor
            momentum: Optimizer momentum
            weight_decay: Weight decay
            warmup_epochs: Warmup epochs
            warmup_momentum: Warmup momentum
            warmup_bias_lr: Warmup bias LR
            box: Box loss gain
            cls: Class loss gain
            dfl: DFL loss gain
            hsv_h: HSV augmentation - hue
            hsv_s: HSV augmentation - saturation
            hsv_v: HSV augmentation - value
            degrees: Rotation augmentation
            translate: Translation augmentation
            scale: Scaling augmentation
            shear: Shear augmentation
            perspective: Perspective augmentation
            flipud: Flip up-down probability
            fliplr: Flip left-right probability
            mosaic: Mosaic augmentation probability
            mixup: Mixup augmentation probability
            copy_paste: Copy-paste augmentation probability
        """
        self.data_yaml = Path(data_yaml)
        self.model = model
        self.epochs = epochs
        self.batch_size = batch_size
        self.imgsz = imgsz
        self.device = device
        self.workers = workers
        self.patience = patience
        self.save_period = save_period
        self.val_period = val_period
        self.seed = seed
        self.exist_ok = exist_ok
        self.pretrained = pretrained
        self.optimizer = optimizer
        self.lr0 = lr0
        self.lrf = lrf
        self.momentum = momentum
        self.weight_decay = weight_decay
        self.warmup_epochs = warmup_epochs
        self.warmup_momentum = warmup_momentum
        self.warmup_bias_lr = warmup_bias_lr
        self.box = box
        self.cls = cls
        self.dfl = dfl
        self.hsv_h = hsv_h
        self.hsv_s = hsv_s
        self.hsv_v = hsv_v
        self.degrees = degrees
        self.translate = translate
        self.scale = scale
        self.shear = shear
        self.perspective = perspective
        self.flipud = flipud
        self.fliplr = fliplr
        self.mosaic = mosaic
        self.mixup = mixup
        self.copy_paste = copy_paste
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {k: v for k, v in self.__dict__.items() if not k.startswith("_")}
    
    def validate(self) -> bool:
        """
        Validate configuration.
        
        Returns:
            bool: True if valid
            
        Raises:
            ValueError: If configuration is invalid
        """
        if not self.data_yaml.exists():
            raise ValueError(f"Data YAML file not found: {self.data_yaml}")
        
        if self.epochs <= 0:
            raise ValueError(f"Epochs must be positive: {self.epochs}")
        
        if self.batch_size <= 0:
            raise ValueError(f"Batch size must be positive: {self.batch_size}")
        
        return True


class YOLOTrainer:
    """
    YOLO trainer for fruit detection models.
    
    This class provides utilities for training YOLO models with custom
    datasets for fruit detection.
    """
    
    def __init__(
        self,
        config: TrainingConfig,
        output_dir: Optional[Union[str, Path]] = None,
    ):
        """
        Initialize the YOLO trainer.
        
        Args:
            config: Training configuration
            output_dir: Output directory for training results
            
        Raises:
            ImportError: If ultralytics is not installed
        """
        if not ULTRALYTICS_AVAILABLE:
            raise ImportError(
                "ultralytics is required for YOLO training. "
                "Install with: pip install ultralytics"
            )
        
        self.config = config
        self.config.validate()
        
        self.output_dir = Path(output_dir) if output_dir else Path("runs/detect")
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        self._model = None
        self._results = None
        
        logger.info(f"YOLOTrainer initialized with config: {config.to_dict()}")
    
    def train(self) -> Dict[str, Any]:
        """
        Train the YOLO model.
        
        Returns:
            Dict[str, Any]: Training results
            
        Raises:
            RuntimeError: If training fails
        """
        try:
            # Load model
            logger.info(f"Loading model: {self.config.model}")
            self._model = YOLO(self.config.model)
            
            # Start training
            logger.info("Starting training...")
            
            # Prepare training arguments
            args = {
                "data": str(self.config.data_yaml),
                "epochs": self.config.epochs,
                "batch": self.config.batch_size,
                "imgsz": self.config.imgsz,
                "device": self.config.device,
                "workers": self.config.workers,
                "patience": self.config.patience,
                "save_period": self.config.save_period,
                "val_period": self.config.val_period,
                "seed": self.config.seed,
                "exist_ok": self.config.exist_ok,
                "pretrained": self.config.pretrained,
                "optimizer": self.config.optimizer,
                "lr0": self.config.lr0,
                "lrf": self.config.lrf,
                "momentum": self.config.momentum,
                "weight_decay": self.config.weight_decay,
                "warmup_epochs": self.config.warmup_epochs,
                "warmup_momentum": self.config.warmup_momentum,
                "warmup_bias_lr": self.config.warmup_bias_lr,
                "box": self.config.box,
                "cls": self.config.cls,
                "dfl": self.config.dfl,
                "hsv_h": self.config.hsv_h,
                "hsv_s": self.config.hsv_s,
                "hsv_v": self.config.hsv_v,
                "degrees": self.config.degrees,
                "translate": self.config.translate,
                "scale": self.config.scale,
                "shear": self.config.shear,
                "perspective": self.config.perspective,
                "flipud": self.config.flipud,
                "fliplr": self.config.fliplr,
                "mosaic": self.config.mosaic,
                "mixup": self.config.mixup,
                "copy_paste": self.config.copy_paste,
                "project": str(self.output_dir),
                "name": f"train_{datetime.now().strftime('%Y%m%d_%H%M%S')}",
            }
            
            # Run training
            self._results = self._model.train(**args)
            
            # Extract results
            results = {
                "success": True,
                "model_path": str(self._results.save_dir / "weights" / "best.pt"),
                "last_model_path": str(self._results.save_dir / "weights" / "last.pt"),
                "epochs": self.config.epochs,
                "final_epoch": self._results.epoch,
                "metrics": {
                    "mAP50": self._results.results_dict.get("metrics/mAP50", 0),
                    "mAP50-95": self._results.results_dict.get("metrics/mAP50-95", 0),
                    "precision": self._results.results_dict.get("metrics/precision", 0),
                    "recall": self._results.results_dict.get("metrics/recall", 0),
                },
                "save_dir": str(self._results.save_dir),
            }
            
            logger.info(f"Training completed successfully!")
            logger.info(f"Best model saved to: {results['model_path']}")
            logger.info(f"mAP50: {results['metrics']['mAP50']:.4f}")
            logger.info(f"mAP50-95: {results['metrics']['mAP50-95']:.4f}")
            
            return results
            
        except Exception as e:
            logger.error(f"Training failed: {e}", exc_info=True)
            return {
                "success": False,
                "error": str(e),
            }
    
    def resume_training(self, checkpoint_path: Union[str, Path]) -> Dict[str, Any]:
        """
        Resume training from a checkpoint.
        
        Args:
            checkpoint_path: Path to checkpoint
            
        Returns:
            Dict[str, Any]: Training results
        """
        try:
            logger.info(f"Resuming training from: {checkpoint_path}")
            self._model = YOLO(str(checkpoint_path))
            
            # Continue training
            self._results = self._model.train(
                data=str(self.config.data_yaml),
                epochs=self.config.epochs,
                resume=True,
            )
            
            return {
                "success": True,
                "message": "Training resumed successfully",
                "save_dir": str(self._results.save_dir),
            }
            
        except Exception as e:
            logger.error(f"Resume training failed: {e}", exc_info=True)
            return {
                "success": False,
                "error": str(e),
            }
    
    def validate_model(self, model_path: Union[str, Path]) -> Dict[str, Any]:
        """
        Validate a trained model.
        
        Args:
            model_path: Path to model weights
            
        Returns:
            Dict[str, Any]: Validation results
        """
        try:
            logger.info(f"Validating model: {model_path}")
            model = YOLO(str(model_path))
            
            results = model.val(
                data=str(self.config.data_yaml),
                imgsz=self.config.imgsz,
                batch=self.config.batch_size,
                device=self.config.device,
            )
            
            return {
                "success": True,
                "metrics": {
                    "mAP50": results.box.map50,
                    "mAP50-95": results.box.map,
                    "precision": results.box.mp,
                    "recall": results.box.mr,
                    "f1": results.box.f1,
                },
                "confusion_matrix": results.confusion_matrix.matrix.tolist() if hasattr(results, "confusion_matrix") else None,
            }
            
        except Exception as e:
            logger.error(f"Validation failed: {e}", exc_info=True)
            return {
                "success": False,
                "error": str(e),
            }
    
    def export_model(
        self,
        model_path: Union[str, Path],
        format: str = "onnx",
    ) -> Dict[str, Any]:
        """
        Export model to different format.
        
        Args:
            model_path: Path to model weights
            format: Export format (onnx, torchscript, tflite, etc.)
            
        Returns:
            Dict[str, Any]: Export results
        """
        try:
            logger.info(f"Exporting model to {format}: {model_path}")
            model = YOLO(str(model_path))
            
            export_path = model.export(
                format=format,
                imgsz=self.config.imgsz,
                device=self.config.device,
            )
            
            return {
                "success": True,
                "export_path": str(export_path),
                "format": format,
            }
            
        except Exception as e:
            logger.error(f"Export failed: {e}", exc_info=True)
            return {
                "success": False,
                "error": str(e),
            }
    
    def create_data_yaml(
        self,
        train_path: Union[str, Path],
        val_path: Union[str, Path],
        class_names: List[str],
        test_path: Optional[Union[str, Path]] = None,
        nc: Optional[int] = None,
        output_path: Optional[Union[str, Path]] = None,
    ) -> Path:
        """
        Create a data YAML file for YOLO training.
        
        Args:
            train_path: Path to training images
            val_path: Path to validation images
            class_names: List of class names
            test_path: Path to test images (optional)
            nc: Number of classes (auto if not provided)
            output_path: Output YAML path
            
        Returns:
            Path: Path to created YAML file
        """
        if nc is None:
            nc = len(class_names)
        
        data = {
            "train": str(train_path),
            "val": str(val_path),
            "nc": nc,
            "names": class_names,
        }
        
        if test_path:
            data["test"] = str(test_path)
        
        if output_path is None:
            output_path = self.output_dir / "data.yaml"
        
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(output_path, 'w') as f:
            yaml.dump(data, f, default_flow_style=False)
        
        logger.info(f"Data YAML created: {output_path}")
        return output_path
    
    def get_training_summary(self) -> Dict[str, Any]:
        """
        Get training summary.
        
        Returns:
            Dict[str, Any]: Training summary
        """
        if self._results is None:
            return {"status": "No training results available"}
        
        return {
            "status": "completed",
            "epochs": self.config.epochs,
            "final_epoch": self._results.epoch if hasattr(self._results, "epoch") else None,
            "metrics": self._results.results_dict if hasattr(self._results, "results_dict") else {},
            "save_dir": str(self._results.save_dir) if hasattr(self._results, "save_dir") else None,
        }
    
    def __repr__(self) -> str:
        """String representation."""
        return (
            f"YOLOTrainer(model={self.config.model}, "
            f"epochs={self.config.epochs}, "
            f"batch={self.config.batch_size}, "
            f"device={self.config.device})"
        )



