"""
FruitSense AI - Detection Routes

This module provides endpoints for fast fruit detection using YOLO models.
"""

from typing import Optional, List, Dict, Any
from fastapi import APIRouter, Request, File, UploadFile, Form, HTTPException, status
from fastapi.responses import JSONResponse
import tempfile
from pathlib import Path
import base64
import uuid
from datetime import datetime
from loguru import logger

from app.schemas.response import DetectionResponse
from app.schemas.request import AnalysisRequest
from app.utils.image_utils import ImageUtils
from app.utils.constants import HTTP_STATUS, ALLOWED_IMAGE_EXTENSIONS, MAX_IMAGE_SIZE_MB

router = APIRouter()


@router.post("/detect", response_model=DetectionResponse)
async def detect_fruit(
    request: Request,
    file: UploadFile = File(..., description="Image file"),
    confidence_threshold: Optional[float] = Form(None, description="Confidence threshold (0-1)"),
    max_detections: int = Form(10, description="Maximum detections", ge=1, le=100),
) -> JSONResponse:
    """
    Detect fruits in an image.
    
    Args:
        request: FastAPI request
        file: Image file
        confidence_threshold: Confidence threshold for detections
        max_detections: Maximum number of detections
        
    Returns:
        DetectionResponse: Detection results
    """
    request_id = request.headers.get("X-Request-ID", str(uuid.uuid4()))
    
    # Validate file
    if not file.filename:
        raise HTTPException(
            status_code=HTTP_STATUS["BAD_REQUEST"],
            detail="No file provided"
        )
    
    # Check file extension
    ext = Path(file.filename).suffix.lower()
    if ext not in ALLOWED_IMAGE_EXTENSIONS:
        raise HTTPException(
            status_code=HTTP_STATUS["BAD_REQUEST"],
            detail=f"Unsupported file format. Allowed: {', '.join(ALLOWED_IMAGE_EXTENSIONS)}"
        )
    
    # Check file size
    content = await file.read()
    if len(content) > MAX_IMAGE_SIZE_MB * 1024 * 1024:
        raise HTTPException(
            status_code=HTTP_STATUS["BAD_REQUEST"],
            detail=f"File too large. Max size: {MAX_IMAGE_SIZE_MB}MB"
        )
    
    temp_path = None
    try:
        # Save uploaded file
        with tempfile.NamedTemporaryFile(delete=False, suffix=ext) as temp_file:
            temp_file.write(content)
            temp_path = Path(temp_file.name)
        
        # Get orchestrator
        orchestrator = request.app.state.orchestrator
        
        # Get detection agent
        detection_agent = orchestrator.detection_agent
        
        if not detection_agent:
            raise HTTPException(
                status_code=HTTP_STATUS["INTERNAL_ERROR"],
                detail="Detection agent not available"
            )
        
        # Prepare input
        detection_input = {
            "image_path": str(temp_path),
            "confidence_threshold": confidence_threshold,
            "max_detections": max_detections,
        }
        
        # Run detection
        result = await detection_agent.process(detection_input)
        
        if not result.success:
            raise HTTPException(
                status_code=HTTP_STATUS["BAD_REQUEST"],
                detail=result.error or "Detection failed"
            )
        
        # Prepare response
        detection_data = result.data["detections"]

        return JSONResponse(
            status_code=HTTP_STATUS["OK"],
            content={
                "success": True,
                "request_id": request_id,
                "timestamp": datetime.now().isoformat(),
                "version": "1.0.0",
                "detections": [
            fruit.model_dump() for fruit in detection_data.detected_fruits
        ],
        "num_detections": detection_data.total_detections,
        "inference_time_ms": detection_data.inference_time_ms,
        "image_shape": detection_data.image_shape or [],
    }
)
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Detection failed: {e}", exc_info=True)
        raise HTTPException(
            status_code=HTTP_STATUS["INTERNAL_ERROR"],
            detail=f"Detection failed: {str(e)}",
        )
    finally:
        # Clean up
        if temp_path and temp_path.exists():
            try:
                temp_path.unlink()
            except Exception:
                pass


@router.post("/detect/base64", response_model=DetectionResponse)
async def detect_fruit_base64(
    request: Request,
    data: Dict[str, Any],
) -> JSONResponse:
    """
    Detect fruits from base64 encoded image.
    
    Args:
        request: FastAPI request
        data: Request data with image_base64 field
        
    Returns:
        DetectionResponse: Detection results
    """
    request_id = request.headers.get("X-Request-ID", str(uuid.uuid4()))
    
    try:
        # Get image
        image_base64 = data.get("image_base64")
        if not image_base64:
            raise HTTPException(
                status_code=HTTP_STATUS["BAD_REQUEST"],
                detail="No image_base64 provided"
            )
        
        # Decode base64
        if image_base64.startswith("data:image"):
            image_base64 = image_base64.split(",")[1]
        
        image_bytes = base64.b64decode(image_base64)
        
        # Save as temporary file
        with tempfile.NamedTemporaryFile(delete=False, suffix=".jpg") as temp_file:
            temp_file.write(image_bytes)
            temp_path = Path(temp_file.name)
        
        # Get orchestrator
        orchestrator = request.app.state.orchestrator
        detection_agent = orchestrator.detection_agent
        
        if not detection_agent:
            raise HTTPException(
                status_code=HTTP_STATUS["INTERNAL_ERROR"],
                detail="Detection agent not available"
            )
        
        # Run detection
        result = await detection_agent.process({
            "image_path": str(temp_path),
            "confidence_threshold": data.get("confidence_threshold"),
            "max_detections": data.get("max_detections", 10),
        })
        
        # Clean up
        temp_path.unlink()
        
        if not result.success:
            raise HTTPException(
                status_code=HTTP_STATUS["BAD_REQUEST"],
                detail=result.error or "Detection failed"
            )
        
        detections = result.data.get("detections", {}).get("detected_fruits", [])
        
        return JSONResponse(
            status_code=HTTP_STATUS["OK"],
            content={
                "success": True,
                "request_id": request_id,
                "timestamp": datetime.now().isoformat(),
                "version": "1.0.0",
                "detections": detections,
                "num_detections": len(detections),
                "inference_time_ms": result.data.get("detections", {}).get("inference_time", 0),
            }
        )
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Detection failed: {e}", exc_info=True)
        raise HTTPException(
            status_code=HTTP_STATUS["INTERNAL_ERROR"],
            detail=f"Detection failed: {str(e)}",
        )


@router.get("/detect/fruits")
async def get_detectable_fruits(
    request: Request,
) -> JSONResponse:
    """
    Get list of fruits that can be detected.
    
    Args:
        request: FastAPI request
        
    Returns:
        JSONResponse: List of detectable fruits
    """
    try:
        orchestrator = request.app.state.orchestrator
        detection_agent = orchestrator.detection_agent
        
        if detection_agent:
            fruits = detection_agent.get_supported_fruits()
        else:
            fruits = []
        
        return JSONResponse(
            status_code=HTTP_STATUS["OK"],
            content={
                "success": True,
                "fruits": fruits,
                "count": len(fruits),
                "timestamp": datetime.now().isoformat(),
            }
        )
        
    except Exception as e:
        logger.error(f"Failed to get detectable fruits: {e}")
        raise HTTPException(
            status_code=HTTP_STATUS["INTERNAL_ERROR"],
            detail=f"Failed to get detectable fruits: {str(e)}",
        )


@router.post("/detect/batch")
async def detect_fruit_batch(
    request: Request,
    files: List[UploadFile] = File(..., description="Image files"),
    confidence_threshold: Optional[float] = Form(None, description="Confidence threshold"),
) -> JSONResponse:
    """
    Detect fruits in multiple images.
    
    Args:
        request: FastAPI request
        files: List of image files
        confidence_threshold: Confidence threshold
        
    Returns:
        JSONResponse: Detection results for all images
    """
    request_id = request.headers.get("X-Request-ID", str(uuid.uuid4()))
    
    if len(files) > 10:
        raise HTTPException(
            status_code=HTTP_STATUS["BAD_REQUEST"],
            detail="Maximum 10 images per batch request"
        )
    
    results = []
    temp_paths = []
    
    try:
        orchestrator = request.app.state.orchestrator
        detection_agent = orchestrator.detection_agent
        
        if not detection_agent:
            raise HTTPException(
                status_code=HTTP_STATUS["INTERNAL_ERROR"],
                detail="Detection agent not available"
            )
        
        for file in files:
            # Validate file
            if not file.filename:
                continue
            
            ext = Path(file.filename).suffix.lower()
            if ext not in ALLOWED_IMAGE_EXTENSIONS:
                results.append({
                    "filename": file.filename,
                    "success": False,
                    "error": f"Unsupported file format: {ext}",
                })
                continue
            
            # Save file
            content = await file.read()
            with tempfile.NamedTemporaryFile(delete=False, suffix=ext) as temp_file:
                temp_file.write(content)
                temp_path = Path(temp_file.name)
                temp_paths.append(temp_path)
            
            # Run detection
            result = await detection_agent.process({
                "image_path": str(temp_path),
                "confidence_threshold": confidence_threshold,
            })
            
            if result.success:
                detections = result.data.get("detections", {}).get("detected_fruits", [])
                results.append({
                    "filename": file.filename,
                    "success": True,
                    "detections": detections,
                    "num_detections": len(detections),
                })
            else:
                results.append({
                    "filename": file.filename,
                    "success": False,
                    "error": result.error or "Detection failed",
                })
        
        return JSONResponse(
            status_code=HTTP_STATUS["OK"],
            content={
                "success": True,
                "request_id": request_id,
                "timestamp": datetime.now().isoformat(),
                "results": results,
                "total": len(results),
            }
        )
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Batch detection failed: {e}", exc_info=True)
        raise HTTPException(
            status_code=HTTP_STATUS["INTERNAL_ERROR"],
            detail=f"Batch detection failed: {str(e)}",
        )
    finally:
        # Clean up
        for path in temp_paths:
            if path.exists():
                try:
                    path.unlink()
                except Exception:
                    pass



