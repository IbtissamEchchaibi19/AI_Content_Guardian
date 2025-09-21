from fastapi import FastAPI, File, UploadFile, Form, HTTPException
from pydantic import BaseModel
import requests
import asyncio
import uvicorn
from typing import Optional, Dict, Any, List
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Initialize FastAPI app
app = FastAPI(title="AI Content Guardian Gateway", version="1.0.0")

# Service URLs (configure based on your deployment)
LLM_SERVICE_URL = "http://localhost:8001"
VISION_SERVICE_URL = "http://localhost:8002"
CLASSIFIER_SERVICE_URL = "http://localhost:8003"

class ModerationResult(BaseModel):
    # Text moderation results
    toxicity_score: float
    detected_issues: List[str]
    safe_rewrite: str
    
    # Image moderation results
    image_safe: bool
    image_labels: List[str]
    confidence_scores: Dict[str, float]
    
    # Final classification
    final_label: str
    reason: str
    confidence: float

async def call_text_moderation(text: str) -> Dict[str, Any]:
    """Call LLM moderation service"""
    try:
        response = requests.post(
            f"{LLM_SERVICE_URL}/moderate_text",
            json={"text": text, "max_length": 200},
            timeout=30
        )
        response.raise_for_status()
        return response.json()
    except Exception as e:
        logger.error(f"Error calling text moderation service: {e}")
        # Return default safe values
        return {
            "toxicity_score": 0.0,
            "detected_issues": ["service_error"],
            "safe_rewrite": text
        }

async def call_image_moderation(image_file) -> Dict[str, Any]:
    """Call Vision moderation service"""
    try:
        # Reset file pointer
        await image_file.seek(0)
        files = {"file": (image_file.filename, image_file.file, image_file.content_type)}
        response = requests.post(
            f"{VISION_SERVICE_URL}/moderate_image",
            files=files,
            timeout=30
        )
        response.raise_for_status()
        return response.json()
    except Exception as e:
        logger.error(f"Error calling image moderation service: {e}")
        # Return default safe values
        return {
            "image_safe": True,
            "image_labels": ["unknown"],
            "confidence_scores": {"unknown": 0.5}
        }

async def call_final_classifier(moderation_data: Dict[str, Any]) -> Dict[str, Any]:
    """Call Final Classifier service"""
    try:
        response = requests.post(
            f"{CLASSIFIER_SERVICE_URL}/classify",
            json=moderation_data,
            timeout=30
        )
        response.raise_for_status()
        return response.json()
    except Exception as e:
        logger.error(f"Error calling classifier service: {e}")
        # Return default safe classification
        return {
            "final_label": "allowed_with_warning",
            "reason": "Service error occurred during classification",
            "confidence": 0.5
        }

@app.post("/moderate", response_model=ModerationResult)
async def moderate_content(
    text: str = Form(...),
    image: Optional[UploadFile] = File(None)
):
    """
    Main moderation endpoint that processes both text and image
    
    Example request:
    - Form data with 'text' field: "This is some text to moderate"
    - Optional file upload for 'image'
    
    Example response:
    {
        "toxicity_score": 0.15,
        "detected_issues": ["clean"],
        "safe_rewrite": "This is some text to moderate",
        "image_safe": true,
        "image_labels": ["safe_content", "object"],
        "confidence_scores": {"safe_content": 0.85, "object": 0.12},
        "final_label": "allowed",
        "reason": "Content appears safe",
        "confidence": 0.95
    }
    """
    try:
        # Validate input
        if not text.strip():
            raise HTTPException(status_code=400, detail="Text cannot be empty")
        
        # Call services concurrently for better performance
        text_task = call_text_moderation(text)
        
        if image:
            # Validate image
            if not image.content_type or not image.content_type.startswith("image/"):
                raise HTTPException(status_code=400, detail="File must be an image")
                
            image_task = call_image_moderation(image)
            text_result, image_result = await asyncio.gather(text_task, image_task)
        else:
            text_result = await text_task
            # Default image results when no image provided
            image_result = {
                "image_safe": True,
                "image_labels": ["no_image"],
                "confidence_scores": {"no_image": 1.0}
            }
        
        # Prepare data for final classifier
        classifier_input = {
            "toxicity_score": text_result["toxicity_score"],
            "detected_issues": text_result["detected_issues"],
            "image_safe": image_result["image_safe"],
            "image_labels": image_result["image_labels"],
            "confidence_scores": image_result["confidence_scores"]
        }
        
        # Get final classification
        final_result = await call_final_classifier(classifier_input)
        
        # Combine all results
        return ModerationResult(
            # Text results
            toxicity_score=text_result["toxicity_score"],
            detected_issues=text_result["detected_issues"],
            safe_rewrite=text_result["safe_rewrite"],
            
            # Image results
            image_safe=image_result["image_safe"],
            image_labels=image_result["image_labels"],
            confidence_scores=image_result["confidence_scores"],
            
            # Final classification
            final_label=final_result["final_label"],
            reason=final_result["reason"],
            confidence=final_result["confidence"]
        )
        
    except Exception as e:
        logger.error(f"Error in gateway moderation: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/health")
async def health_check():
    """Check health of all services"""
    services_status = {}
    
    # Check each service
    services = {
        "llm": f"{LLM_SERVICE_URL}/health",
        "vision": f"{VISION_SERVICE_URL}/health", 
        "classifier": f"{CLASSIFIER_SERVICE_URL}/health"
    }
    
    for service_name, url in services.items():
        try:
            response = requests.get(url, timeout=5)
            services_status[service_name] = "healthy" if response.status_code == 200 else "unhealthy"
        except:
            services_status[service_name] = "unavailable"
    
    overall_status = "healthy" if all(status == "healthy" for status in services_status.values()) else "degraded"
    
    return {
        "status": overall_status,
        "services": services_status,
        "gateway": "healthy"
    }

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)