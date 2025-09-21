from fastapi import FastAPI, File, UploadFile, HTTPException
from pydantic import BaseModel
from PIL import Image
import torch
import torchvision.transforms as transforms
import torchvision.models as models
from typing import Dict, List
import io
import logging
import uvicorn

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Initialize FastAPI app
app = FastAPI(title="Vision Moderation Service", version="1.0.0")

# Model initialization
image_classifier = None
class_names = None

def load_vision_model():
    """Load pre-trained ResNet50 for image classification"""
    global image_classifier, class_names
    if image_classifier is None:
        try:
            # Load pre-trained ResNet50
            image_classifier = models.resnet50(pretrained=True)
            image_classifier.eval()
            
            # ImageNet class names (simplified for demo - in production use proper NSFW classifier)
            class_names = [
                "safe_content", "person", "animal", "object", "nature", 
                "vehicle", "building", "food", "clothing", "electronics"
            ]
            
            logger.info("Vision model loaded successfully")
            
        except Exception as e:
            logger.error(f"Error loading vision model: {e}")
            raise HTTPException(status_code=500, detail="Could not load vision model")

def preprocess_image(image: Image.Image):
    """Preprocess image for ResNet50"""
    transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                           std=[0.229, 0.224, 0.225])
    ])
    return transform(image).unsqueeze(0)

def classify_image_safety(predictions: torch.Tensor) -> tuple:
    """Determine if image is safe based on predictions"""
    # Simple rule: assume most images are safe unless specific patterns detected
    # In production, you'd use a proper NSFW classifier like yahoo-open-nsfw
    
    probabilities = torch.nn.functional.softmax(predictions[0], dim=0)
    top_indices = torch.topk(probabilities, 5).indices.tolist()
    
    # Simplified safety check (in practice, use proper NSFW detection model)
    confidence_scores = {}
    labels = []
    
    for i, idx in enumerate(top_indices):
        label = class_names[min(idx % len(class_names), len(class_names)-1)]
        prob = probabilities[idx].item()
        confidence_scores[label] = prob
        labels.append(label)
    
    # Simple safety rule (customize based on your requirements)
    is_safe = True  # Default to safe for demo
    
    # Example: mark as unsafe if certain patterns detected
    # In production, replace with actual NSFW detection logic
    
    return is_safe, labels, confidence_scores

class VisionModerationResponse(BaseModel):
    image_safe: bool
    image_labels: List[str]
    confidence_scores: Dict[str, float]

@app.post("/moderate_image", response_model=VisionModerationResponse)
async def moderate_image(file: UploadFile = File(...)):
    """
    Moderate image content for safety
    
    Example request: POST with image file
    
    Example response:
    {
        "image_safe": true,
        "image_labels": ["person", "safe_content", "clothing"],
        "confidence_scores": {
            "person": 0.85,
            "safe_content": 0.12,
            "clothing": 0.03
        }
    }
    """
    try:
        load_vision_model()
        
        # Validate file
        if not file.content_type or not file.content_type.startswith("image/"):
            raise HTTPException(status_code=400, detail="File must be an image")
        
        # Read and process image
        image_data = await file.read()
        image = Image.open(io.BytesIO(image_data)).convert('RGB')
        
        # Preprocess and classify
        input_tensor = preprocess_image(image)
        
        with torch.no_grad():
            predictions = image_classifier(input_tensor)
        
        # Determine safety and extract labels
        is_safe, labels, confidence_scores = classify_image_safety(predictions)
        
        return VisionModerationResponse(
            image_safe=is_safe,
            image_labels=labels[:3],  # Return top 3 labels
            confidence_scores=confidence_scores
        )
        
    except Exception as e:
        logger.error(f"Error in image moderation: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/health")
async def health_check():
    return {"status": "healthy", "service": "vision_moderation"}

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8002)