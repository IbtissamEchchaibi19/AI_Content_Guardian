from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from transformers import pipeline
import torch
from typing import List
import re
import logging
import uvicorn

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Initialize FastAPI app
app = FastAPI(title="LLM Text Moderation Service", version="1.0.0")

# Models initialization (lazy loading for better performance)
toxicity_classifier = None
text_generator = None

def load_toxicity_model():
    """Load toxicity detection model"""
    global toxicity_classifier
    if toxicity_classifier is None:
        try:
            # Using a lightweight toxicity classifier
            toxicity_classifier = pipeline(
                "text-classification",
                model="unitary/toxic-bert",
                device=0 if torch.cuda.is_available() else -1
            )
            logger.info("Toxicity model loaded successfully")
        except Exception as e:
            logger.error(f"Error loading toxicity model: {e}")
            try:
                # Fallback to a simpler model
                toxicity_classifier = pipeline(
                    "text-classification",
                    model="martin-ha/toxic-comment-model",
                    device=0 if torch.cuda.is_available() else -1
                )
                logger.info("Fallback toxicity model loaded")
            except Exception as e2:
                logger.error(f"Error loading fallback model: {e2}")
                raise HTTPException(status_code=500, detail="Could not load toxicity detection model")

def load_text_generator():
    """Load text generation model for safe rewrites"""
    global text_generator
    if text_generator is None:
        try:
            text_generator = pipeline(
                "text-generation",
                model="distilgpt2",
                max_length=100,
                device=0 if torch.cuda.is_available() else -1
            )
            logger.info("Text generator loaded successfully")
        except Exception as e:
            logger.error(f"Error loading text generator: {e}")
            text_generator = None

class TextModerationRequest(BaseModel):
    text: str
    max_length: int = 200

class TextModerationResponse(BaseModel):
    toxicity_score: float
    detected_issues: List[str]
    safe_rewrite: str

def detect_issues(text: str, toxicity_score: float) -> List[str]:
    """Detect specific issues in text based on patterns and score"""
    issues = []
    
    # Pattern-based detection
    hate_patterns = [
        r'\b(hate|kill|die|stupid|idiot)\b',
        r'\b(f[*]ck|sh[*]t|damn)\b'
    ]
    
    for pattern in hate_patterns:
        if re.search(pattern, text.lower()):
            issues.append("offensive_language")
            break
    
    # Score-based detection
    if toxicity_score > 0.7:
        issues.append("high_toxicity")
    elif toxicity_score > 0.4:
        issues.append("moderate_toxicity")
    
    if not issues:
        issues.append("clean")
    
    return list(set(issues))

def generate_safe_rewrite(text: str) -> str:
    """Generate a safer version of the text"""
    if text_generator is None:
        # Simple rule-based rewrite as fallback
        safe_text = re.sub(r'\b(hate|kill|die)\b', 'dislike', text, flags=re.IGNORECASE)
        safe_text = re.sub(r'\b(stupid|idiot)\b', 'incorrect', safe_text, flags=re.IGNORECASE)
        safe_text = re.sub(r'\b(f[*]ck|sh[*]t|damn)\b', '[censored]', safe_text, flags=re.IGNORECASE)
        return safe_text
    
    try:
        prompt = f"Rewrite this text to be more positive and respectful: {text[:100]}"
        result = text_generator(prompt, max_length=len(prompt.split()) + 20, num_return_sequences=1)
        rewritten = result[0]['generated_text'][len(prompt):].strip()
        return rewritten if rewritten else text
    except Exception as e:
        logger.error(f"Error generating safe rewrite: {e}")
        return text

@app.post("/moderate_text", response_model=TextModerationResponse)
async def moderate_text(request: TextModerationRequest):
    """
    Moderate text for toxicity and generate safe rewrite
    
    Example request:
    {
        "text": "This is a stupid idea and I hate it",
        "max_length": 200
    }
    
    Example response:
    {
        "toxicity_score": 0.85,
        "detected_issues": ["offensive_language", "high_toxicity"],
        "safe_rewrite": "This idea needs improvement and I disagree with it"
    }
    """
    try:
        load_toxicity_model()
        load_text_generator()
        
        if len(request.text.strip()) == 0:
            raise HTTPException(status_code=400, detail="Text cannot be empty")
        
        # Get toxicity score
        result = toxicity_classifier(request.text[:512])  # Limit text length
        
        # Extract toxicity score (model dependent)
        toxicity_score = 0.0
        if isinstance(result, list) and len(result) > 0:
            if result[0]['label'].upper() in ['TOXIC', 'TOXICITY', '1']:
                toxicity_score = result[0]['score']
            else:
                toxicity_score = 1 - result[0]['score']  # If label is 'NOT_TOXIC'
        
        # Detect specific issues
        detected_issues = detect_issues(request.text, toxicity_score)
        
        # Generate safe rewrite
        safe_rewrite = generate_safe_rewrite(request.text)
        
        return TextModerationResponse(
            toxicity_score=toxicity_score,
            detected_issues=detected_issues,
            safe_rewrite=safe_rewrite
        )
        
    except Exception as e:
        logger.error(f"Error in text moderation: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/health")
async def health_check():
    return {"status": "healthy", "service": "llm_moderation"}

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8001)