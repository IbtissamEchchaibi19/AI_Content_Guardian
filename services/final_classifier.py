# Code for final classification
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import Dict, List
import logging
import uvicorn

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Initialize FastAPI app
app = FastAPI(title="Final Classifier Service", version="1.0.0")

class ModerationInput(BaseModel):
    toxicity_score: float
    detected_issues: List[str]
    image_safe: bool
    image_labels: List[str]
    confidence_scores: Dict[str, float]

class FinalClassificationResponse(BaseModel):
    final_label: str  # allowed, allowed_with_warning, blocked
    reason: str
    confidence: float

def calculate_final_decision(data: ModerationInput) -> tuple:
    """Apply business rules to determine final moderation decision"""
    
    # Initialize
    label = "allowed"
    reason = "Content appears safe"
    confidence = 0.95
    
    # Text-based rules
    if data.toxicity_score > 0.85:
        label = "blocked"
        reason = "High toxicity detected in text content"
        confidence = min(0.95, data.toxicity_score)
    elif data.toxicity_score > 0.4:
        if label != "blocked":  # Don't downgrade if already blocked
            label = "allowed_with_warning"
            reason = "Moderate toxicity detected in text content"
            confidence = 0.75
    
    # Image-based rules
    if not data.image_safe:
        # Get highest confidence score for unsafe content
        max_confidence = max(data.confidence_scores.values()) if data.confidence_scores else 0.5
        if max_confidence > 0.7:
            label = "blocked"
            reason = "Unsafe image content detected with high confidence"
            confidence = max_confidence
        elif label == "allowed":  # Only upgrade if not already flagged
            label = "allowed_with_warning"
            reason = "Potentially unsafe image content detected"
            confidence = 0.6
    
    # Combined rules
    high_toxicity_issues = [issue for issue in data.detected_issues 
                           if issue in ["high_toxicity", "offensive_language"]]
    if high_toxicity_issues and not data.image_safe:
        label = "blocked"
        reason = "Both text and image content flagged as unsafe"
        confidence = 0.9
    
    return label, reason, confidence

@app.post("/classify", response_model=FinalClassificationResponse)
async def classify_content(data: ModerationInput):
    """
    Make final classification decision based on text and image moderation results
    
    Example request:
    {
        "toxicity_score": 0.75,
        "detected_issues": ["moderate_toxicity"],
        "image_safe": true,
        "image_labels": ["person", "safe_content"],
        "confidence_scores": {"person": 0.85, "safe_content": 0.12}
    }
    
    Example response:
    {
        "final_label": "allowed_with_warning",
        "reason": "Moderate toxicity detected in text content",
        "confidence": 0.75
    }
    """
    try:
        label, reason, confidence = calculate_final_decision(data)
        
        return FinalClassificationResponse(
            final_label=label,
            reason=reason,
            confidence=confidence
        )
        
    except Exception as e:
        logger.error(f"Error in final classification: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/health")
async def health_check():
    return {"status": "healthy", "service": "final_classifier"}

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8003)