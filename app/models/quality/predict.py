"""
FruitSense AI - Quality Prediction Module

This module provides computer vision-based quality assessment for fruits,
including freshness detection, defect detection, and quality grading.
"""

from typing import Optional, List, Dict, Any, Tuple, Union
from pathlib import Path
from enum import Enum
import numpy as np
import cv2
from datetime import datetime
from dataclasses import dataclass, field
from loguru import logger

from app.utils.image_utils import ImageUtils


class QualityGrade(str, Enum):
    """Quality grade levels."""
    EXCELLENT = "excellent"
    GOOD = "good"
    FAIR = "fair"
    POOR = "poor"
    ROTTEN = "rotten"
    UNKNOWN = "unknown"


class FreshnessLevel(str, Enum):
    """Freshness levels."""
    EXCELLENT = "excellent"
    FRESH = "fresh"
    PARTIALLY_FRESH = "partially_fresh"
    STALE = "stale"
    ROTTEN = "rotten"
    UNKNOWN = "unknown"


class DefectType(str, Enum):
    """Types of defects."""
    BRUISE = "bruise"
    SPOT = "spot"
    ROT = "rot"
    MOLD = "mold"
    FUNGUS = "fungus"
    BLEMISH = "blemish"
    SCAR = "scar"
    CRACK = "crack"
    SPLIT = "split"
    WRINKLE = "wrinkle"
    SHRIVELING = "shriveling"
    DECAY = "decay"
    SOFTENING = "softening"
    DISCOLORATION = "discoloration"
    UNKNOWN = "unknown"


@dataclass
class DefectDetection:
    """Defect detection result."""
    
    defect_type: DefectType
    severity: float  # 0-1
    area: float  # Area in pixels
    location: Tuple[int, int, int, int]  # x1, y1, x2, y2
    confidence: float  # 0-1
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class FreshnessScore:
    """Freshness score result."""
    
    score: float  # 0-1
    level: FreshnessLevel
    confidence: float  # 0-1
    factors: Dict[str, float] = field(default_factory=dict)


@dataclass
class QualityPrediction:
    """Complete quality prediction result."""
    
    fruit_name: Optional[str] = None
    quality_grade: QualityGrade = QualityGrade.UNKNOWN
    freshness: FreshnessScore = field(default_factory=lambda: FreshnessScore(0.0, FreshnessLevel.UNKNOWN, 0.0))
    defects: List[DefectDetection] = field(default_factory=list)
    overall_score: float = 0.0
    confidence: float = 0.0
    inference_time_ms: float = 0.0
    image_shape: Tuple[int, int] = (0, 0)
    timestamp: datetime = field(default_factory=datetime.now)
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "fruit_name": self.fruit_name,
            "quality_grade": self.quality_grade.value if self.quality_grade else None,
            "freshness": {
                "score": self.freshness.score,
                "level": self.freshness.level.value if self.freshness.level else None,
                "confidence": self.freshness.confidence,
                "factors": self.freshness.factors,
            },
            "defects": [
                {
                    "type": d.defect_type.value if d.defect_type else None,
                    "severity": d.severity,
                    "area": d.area,
                    "location": d.location,
                    "confidence": d.confidence,
                    "metadata": d.metadata,
                }
                for d in self.defects
            ],
            "overall_score": self.overall_score,
            "confidence": self.confidence,
            "inference_time_ms": self.inference_time_ms,
            "image_shape": {
                "height": self.image_shape[0],
                "width": self.image_shape[1],
            },
            "timestamp": self.timestamp.isoformat(),
            "metadata": self.metadata,
        }


class QualityPredictor:
    """
    Quality predictor for fruit quality assessment.
    
    This class provides computer vision-based quality assessment including
    freshness detection, defect detection, and quality grading.
    """
    
    def __init__(
        self,
        model_path: Optional[Union[str, Path]] = None,
        device: str = "cpu",
        defect_threshold: float = 0.1,
        freshness_thresholds: Optional[Dict[str, float]] = None,
    ):
        """
        Initialize the quality predictor.
        
        Args:
            model_path: Path to model weights (optional)
            device: Device to use (cpu, cuda)
            defect_threshold: Threshold for defect detection
            freshness_thresholds: Thresholds for freshness levels
        """
        self.model_path = Path(model_path) if model_path else None
        self.device = device
        self.defect_threshold = defect_threshold
        
        # Default freshness thresholds
        self.freshness_thresholds = freshness_thresholds or {
            "excellent": 0.8,
            "fresh": 0.6,
            "partially_fresh": 0.4,
            "stale": 0.2,
            "rotten": 0.0,
        }
        
        # Color ranges for defect detection (HSV)
        self.defect_color_ranges = {
            DefectType.BRUISE: ([0, 50, 50], [30, 255, 200]),
            DefectType.ROT: ([0, 0, 0], [180, 255, 50]),
            DefectType.MOLD: ([0, 0, 150], [180, 30, 255]),
            DefectType.SPOT: ([0, 0, 0], [180, 255, 100]),
            DefectType.DISCOLORATION: ([0, 0, 0], [180, 255, 150]),
        }
        
        self._initialized = False
        
        # Initialize model if provided
        if self.model_path and self.model_path.exists():
            self._load_model()
        else:
            logger.warning("No quality model provided, using heuristic-based assessment")
        
        logger.info(f"QualityPredictor initialized (model: {self.model_path})")
    
    def _load_model(self) -> None:
        """Load the quality model."""
        # This would load a trained neural network for quality assessment
        # For now, we use heuristic-based methods
        self._initialized = True
        logger.info("Quality model loaded")
    
    def predict(
        self,
        image: Union[np.ndarray, str, Path],
        fruit_name: Optional[str] = None,
        roi: Optional[Tuple[int, int, int, int]] = None,
    ) -> QualityPrediction:
        """
        Predict quality of a fruit image.
        
        Args:
            image: Input image (numpy array, path, or file path)
            fruit_name: Optional fruit name for context
            roi: Optional region of interest (x1, y1, x2, y2)
            
        Returns:
            QualityPrediction: Quality prediction results
        """
        start_time = datetime.now()
        
        # Load image if path provided
        if isinstance(image, (str, Path)):
            image = ImageUtils.load_image(str(image))
        
        # Extract ROI if provided
        if roi:
            x1, y1, x2, y2 = roi
            image = image[y1:y2, x1:x2]
        
        # Get image shape
        height, width = image.shape[:2]
        
        try:
            # Analyze image
            defects = self._detect_defects(image)
            freshness = self._assess_freshness(image)
            quality_grade = self._determine_quality_grade(freshness.score, defects)
            
            # Calculate overall score
            overall_score = self._calculate_overall_score(freshness.score, defects)
            
            # Calculate confidence
            confidence = self._calculate_confidence(freshness, defects)
            
            # Create prediction
            prediction = QualityPrediction(
                fruit_name=fruit_name,
                quality_grade=quality_grade,
                freshness=freshness,
                defects=defects,
                overall_score=overall_score,
                confidence=confidence,
                inference_time_ms=(datetime.now() - start_time).total_seconds() * 1000,
                image_shape=(height, width),
                timestamp=datetime.now(),
            )
            
            logger.debug(
                f"Quality prediction: grade={quality_grade.value}, "
                f"score={overall_score:.2f}, defects={len(defects)}"
            )
            
            return prediction
            
        except Exception as e:
            logger.error(f"Quality prediction failed: {e}", exc_info=True)
            
            # Return default prediction
            return QualityPrediction(
                fruit_name=fruit_name,
                quality_grade=QualityGrade.UNKNOWN,
                freshness=FreshnessScore(0.0, FreshnessLevel.UNKNOWN, 0.0),
                defects=[],
                overall_score=0.0,
                confidence=0.0,
                inference_time_ms=(datetime.now() - start_time).total_seconds() * 1000,
                image_shape=(height, width),
                metadata={"error": str(e)},
            )
    
    def _detect_defects(self, image: np.ndarray) -> List[DefectDetection]:
        """
        Detect defects in the image.
        
        Args:
            image: Input image (RGB)
            
        Returns:
            List[DefectDetection]: Detected defects
        """
        defects = []
        
        # Convert to HSV for color-based detection
        hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
        
        # Detect defects using color ranges
        for defect_type, (lower, upper) in self.defect_color_ranges.items():
            lower = np.array(lower)
            upper = np.array(upper)
            
            # Create mask
            mask = cv2.inRange(hsv, lower, upper)
            
            # Apply morphological operations
            kernel = np.ones((3, 3), np.uint8)
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
            
            # Find contours
            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            
            for contour in contours:
                area = cv2.contourArea(contour)
                
                if area > 50:  # Minimum defect size
                    # Get bounding box
                    x, y, w, h = cv2.boundingRect(contour)
                    
                    # Calculate severity based on area
                    severity = min(1.0, area / 1000)
                    
                    # Calculate confidence
                    confidence = min(1.0, severity + 0.1)
                    
                    defects.append(DefectDetection(
                        defect_type=defect_type,
                        severity=severity,
                        area=area,
                        location=(x, y, x + w, y + h),
                        confidence=confidence,
                    ))
        
        # Sort by severity descending
        defects.sort(key=lambda d: d.severity, reverse=True)
        
        return defects
    
    def _assess_freshness(self, image: np.ndarray) -> FreshnessScore:
        """
        Assess freshness of the fruit.
        
        Args:
            image: Input image (RGB)
            
        Returns:
            FreshnessScore: Freshness assessment
        """
        # Convert to different color spaces
        hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
        lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB)
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        
        # Extract color features
        color_score = self._analyze_color(hsv)
        
        # Extract texture features
        texture_score = self._analyze_texture(gray)
        
        # Extract surface features
        surface_score = self._analyze_surface(lab)
        
        # Combine scores
        factors = {
            "color": color_score,
            "texture": texture_score,
            "surface": surface_score,
        }
        
        # Weighted average
        weights = {"color": 0.5, "texture": 0.3, "surface": 0.2}
        score = sum(factors[k] * weights[k] for k in factors)
        
        # Determine freshness level
        level = self._determine_freshness_level(score)
        
        # Calculate confidence
        confidence = self._calculate_freshness_confidence(score, factors)
        
        return FreshnessScore(
            score=score,
            level=level,
            confidence=confidence,
            factors=factors,
        )
    
    def _analyze_color(self, hsv: np.ndarray) -> float:
        """
        Analyze color features for freshness.
        
        Args:
            hsv: HSV image
            
        Returns:
            float: Color score (0-1)
        """
        # Get color statistics
        h, s, v = cv2.split(hsv)
        
        # Calculate color variance
        hue_variance = np.var(h)
        sat_variance = np.var(s)
        
        # Calculate color distribution
        hist_h = cv2.calcHist([h], [0], None, [180], [0, 180])
        hist_h = hist_h / hist_h.sum()
        
        # Color dispersion
        dispersion = np.sum(hist_h * np.arange(180)) / 180
        
        # Combine metrics
        score = 1.0 - min(1.0, (hue_variance / 255 + sat_variance / 255) / 2)
        
        # Adjust for ideal color distribution
        if 0.4 < dispersion < 0.6:
            score = min(1.0, score * 1.1)
        
        return max(0.0, min(1.0, score))
    
    def _analyze_texture(self, gray: np.ndarray) -> float:
        """
        Analyze texture features for freshness.
        
        Args:
            gray: Grayscale image
            
        Returns:
            float: Texture score (0-1)
        """
        # Calculate GLCM features
        from skimage.feature import graycomatrix, graycoprops
        
        try:
            # Compute GLCM
            glcm = graycomatrix(gray, [1], [0], symmetric=True, normed=True)
            
            # Extract features
            contrast = graycoprops(glcm, 'contrast')[0, 0]
            dissimilarity = graycoprops(glcm, 'dissimilarity')[0, 0]
            homogeneity = graycoprops(glcm, 'homogeneity')[0, 0]
            energy = graycoprops(glcm, 'energy')[0, 0]
            correlation = graycoprops(glcm, 'correlation')[0, 0]
            
            # Normalize features
            contrast_norm = min(1.0, contrast / 1000)
            homogeneity_norm = homogeneity
            
            # Combine metrics
            score = (homogeneity_norm * 0.6 + (1 - contrast_norm) * 0.4)
            
        except Exception:
            # Fallback to simpler texture analysis
            # Calculate gradient magnitude
            grad_x = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
            grad_y = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
            grad_mag = np.sqrt(grad_x**2 + grad_y**2)
            
            # Normalize
            grad_mean = np.mean(grad_mag)
            grad_norm = min(1.0, grad_mean / 100)
            
            score = 1.0 - grad_norm
        
        return max(0.0, min(1.0, score))
    
    def _analyze_surface(self, lab: np.ndarray) -> float:
        """
        Analyze surface features for freshness.
        
        Args:
            lab: LAB image
            
        Returns:
            float: Surface score (0-1)
        """
        # Extract L channel
        l, a, b = cv2.split(lab)
        
        # Calculate surface smoothness
        l_blur = cv2.GaussianBlur(l, (5, 5), 0)
        l_diff = np.abs(l - l_blur)
        smoothness = 1.0 - min(1.0, np.mean(l_diff) / 50)
        
        # Calculate color uniformity
        a_std = np.std(a)
        b_std = np.std(b)
        uniformity = 1.0 - min(1.0, (a_std + b_std) / (255 * 2))
        
        # Combine metrics
        score = (smoothness * 0.6 + uniformity * 0.4)
        
        return max(0.0, min(1.0, score))
    
    def _determine_freshness_level(self, score: float) -> FreshnessLevel:
        """
        Determine freshness level from score.
        
        Args:
            score: Freshness score (0-1)
            
        Returns:
            FreshnessLevel: Freshness level
        """
        thresholds = self.freshness_thresholds
        
        if score >= thresholds["excellent"]:
            return FreshnessLevel.EXCELLENT
        elif score >= thresholds["fresh"]:
            return FreshnessLevel.FRESH
        elif score >= thresholds["partially_fresh"]:
            return FreshnessLevel.PARTIALLY_FRESH
        elif score >= thresholds["stale"]:
            return FreshnessLevel.STALE
        else:
            return FreshnessLevel.ROTTEN
    
    def _calculate_freshness_confidence(self, score: float, factors: Dict[str, float]) -> float:
        """
        Calculate confidence in freshness assessment.
        
        Args:
            score: Freshness score
            factors: Individual factor scores
            
        Returns:
            float: Confidence (0-1)
        """
        # Confidence is higher when factors agree
        factor_values = list(factors.values())
        factor_std = np.std(factor_values)
        
        # Base confidence on consistency
        consistency = 1.0 - min(1.0, factor_std * 2)
        
        # Adjust for score extremes
        if score > 0.9 or score < 0.1:
            confidence = consistency * 0.9
        else:
            confidence = consistency * 0.7 + 0.3
        
        return max(0.0, min(1.0, confidence))
    
    def _determine_quality_grade(self, freshness_score: float, defects: List[DefectDetection]) -> QualityGrade:
        """
        Determine quality grade from freshness and defects.
        
        Args:
            freshness_score: Freshness score (0-1)
            defects: List of detected defects
            
        Returns:
            QualityGrade: Quality grade
        """
        # Calculate defect penalty
        if not defects:
            defect_penalty = 0.0
        else:
            # Sum of defect severities
            total_severity = sum(d.severity for d in defects)
            defect_penalty = min(0.8, total_severity * 0.2)
        
        # Calculate overall score
        overall_score = freshness_score * (1.0 - defect_penalty)
        
        # Determine grade
        if overall_score >= 0.85:
            return QualityGrade.EXCELLENT
        elif overall_score >= 0.7:
            return QualityGrade.GOOD
        elif overall_score >= 0.5:
            return QualityGrade.FAIR
        elif overall_score >= 0.3:
            return QualityGrade.POOR
        else:
            return QualityGrade.ROTTEN
    
    def _calculate_overall_score(self, freshness_score: float, defects: List[DefectDetection]) -> float:
        """
        Calculate overall quality score.
        
        Args:
            freshness_score: Freshness score (0-1)
            defects: List of detected defects
            
        Returns:
            float: Overall score (0-1)
        """
        # Calculate defect penalty
        if not defects:
            defect_penalty = 0.0
        else:
            total_severity = sum(d.severity for d in defects)
            defect_penalty = min(0.8, total_severity * 0.2)
        
        # Calculate overall score
        overall_score = freshness_score * (1.0 - defect_penalty)
        
        return max(0.0, min(1.0, overall_score))
    
    def _calculate_confidence(self, freshness: FreshnessScore, defects: List[DefectDetection]) -> float:
        """
        Calculate overall confidence.
        
        Args:
            freshness: Freshness score
            defects: List of detected defects
            
        Returns:
            float: Confidence (0-1)
        """
        # Base confidence from freshness
        confidence = freshness.confidence * 0.7
        
        # Adjust for defect detection
        if defects:
            defect_confidences = [d.confidence for d in defects]
            avg_defect_conf = np.mean(defect_confidences) if defect_confidences else 0.0
            confidence = confidence * 0.5 + avg_defect_conf * 0.5
        
        return max(0.0, min(1.0, confidence))
    
    def predict_batch(
        self,
        images: List[Union[np.ndarray, str, Path]],
        fruit_names: Optional[List[str]] = None,
    ) -> List[QualityPrediction]:
        """
        Predict quality for multiple images.
        
        Args:
            images: List of input images
            fruit_names: Optional fruit names
            
        Returns:
            List[QualityPrediction]: Quality predictions for each image
        """
        results = []
        for i, image in enumerate(images):
            name = fruit_names[i] if fruit_names and i < len(fruit_names) else None
            try:
                result = self.predict(image, fruit_name=name)
                results.append(result)
            except Exception as e:
                logger.warning(f"Failed to process image {i}: {e}")
                results.append(QualityPrediction(
                    fruit_name=name,
                    quality_grade=QualityGrade.UNKNOWN,
                    metadata={"error": str(e)},
                ))
        
        return results
    
    def get_model_info(self) -> Dict[str, Any]:
        """
        Get model information.
        
        Returns:
            Dict[str, Any]: Model information
        """
        return {
            "model_path": str(self.model_path) if self.model_path else None,
            "device": self.device,
            "defect_threshold": self.defect_threshold,
            "freshness_thresholds": self.freshness_thresholds,
            "initialized": self._initialized,
        }
    
    def __repr__(self) -> str:
        """String representation."""
        return f"QualityPredictor(model={self.model_path}, device={self.device})"



