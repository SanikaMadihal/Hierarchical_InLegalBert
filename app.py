import os
from typing import List
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from model import load_model, predict, explain_prediction

app = FastAPI(
    title="Legal Judgment Prediction API",
    description="API for classifying legal documents (ACCEPT/REJECT) using Hierarchical InLegalBERT.",
    version="1.0.0",
)

# --- Global state ---
MODEL_STATE = {
    "model": None,
    "tokenizer": None,
    "device": None,
}

# --- Request/Response Models ---
class PredictRequest(BaseModel):
    text: str

class PredictResponse(BaseModel):
    prediction: str
    confidence: float
    status: str
    inference_time_ms: float

class ExplainResponse(BaseModel):
    html_explanation: str

class PredictBatchRequest(BaseModel):
    texts: List[str]

class PredictBatchItem(BaseModel):
    prediction: str
    confidence: float
    status: str

class PredictBatchResponse(BaseModel):
    results: List[PredictBatchItem]

# --- Startup Event ---
@app.on_event("startup")
async def startup_event():
    """Load the model once when the server starts."""
    print("Initializing ML model. This might take a few moments...")
    weights_path = os.path.join(os.path.dirname(__file__), "best_model.pt")
    
    if not os.path.exists(weights_path):
        raise RuntimeError(f"Weights file not found at {weights_path}")
        
    model, tokenizer, device = load_model(weights_path)
    
    MODEL_STATE["model"] = model
    MODEL_STATE["tokenizer"] = tokenizer
    MODEL_STATE["device"] = device
    print("ML model loaded successfully.")

# --- API Endpoints ---
@app.get("/")
def read_root():
    return {"status": "ok", "message": "Legal Judgment Prediction API is running."}

@app.post("/predict", response_model=PredictResponse)
async def predict_endpoint(request: PredictRequest):
    """
    Predict judgment for a given legal document.
    """
    text = request.text.strip()
    
    if not text:
        raise HTTPException(
            status_code=400, 
            detail="The 'text' field cannot be empty."
        )
        
    if MODEL_STATE["model"] is None:
        raise HTTPException(
            status_code=503,
            detail="Model is not loaded yet. Please try again in a few moments."
        )

    # Run inference synchronously (model is CPU-bound or GPU-bound)
    # The predict function expects: text, model, tokenizer, device
    import time
    start_time = time.time()
    try:
        result = predict(
            text=text,
            model=MODEL_STATE["model"],
            tokenizer=MODEL_STATE["tokenizer"],
            device=MODEL_STATE["device"],
        )
        
        confidence = result["confidence"]
        status = "High Confidence" if confidence > 0.75 else "Needs Review"
        inference_time = round((time.time() - start_time) * 1000, 2)
        
        return PredictResponse(
            prediction=result["prediction"],
            confidence=confidence,
            status=status,
            inference_time_ms=inference_time
        )
    except Exception as e:
        print(f"Prediction Error: {e}")
        raise HTTPException(status_code=500, detail="Internal server error during prediction.")

@app.post("/explain", response_model=ExplainResponse)
async def explain_endpoint(request: PredictRequest):
    """
    Generate an HTML explanation of the model's prediction using LIME.
    """
    text = request.text.strip()
    
    if not text:
        raise HTTPException(status_code=400, detail="The 'text' field cannot be empty.")
        
    if MODEL_STATE["model"] is None:
        raise HTTPException(status_code=503, detail="Model is not loaded yet.")

    try:
        html_out = explain_prediction(
            text=text,
            model=MODEL_STATE["model"],
            tokenizer=MODEL_STATE["tokenizer"],
            device=MODEL_STATE["device"],
            num_features=10,
            num_samples=50 # Keeps it relatively fast for web UI
        )
        return ExplainResponse(html_explanation=html_out)
    except Exception as e:
        print(f"Explanation Error: {e}")
        raise HTTPException(status_code=500, detail="Internal server error during explanation.")

@app.post("/predict_batch", response_model=PredictBatchResponse)
async def predict_batch_endpoint(request: PredictBatchRequest):
    """
    Predict judgments for a batch of legal documents.
    """
    if MODEL_STATE["model"] is None:
        raise HTTPException(status_code=503, detail="Model is not loaded yet.")
    
    if not request.texts:
        raise HTTPException(status_code=400, detail="The 'texts' list cannot be empty.")
    
    results = []
    # Process synchronously in sequence for safety/stability with memory constraints
    # (Since this model is quite heavy, running batch concurrently on CPU might OOM)
    for txt in request.texts:
        if not txt or not txt.strip():
            results.append(PredictBatchItem(prediction="UNKNOWN", confidence=0.0, status="Empty Text"))
            continue
            
        try:
            res = predict(
                text=txt,
                model=MODEL_STATE["model"],
                tokenizer=MODEL_STATE["tokenizer"],
                device=MODEL_STATE["device"],
            )
            confidence = res["confidence"]
            status = "High Confidence" if confidence > 0.75 else "Needs Review"
            
            results.append(PredictBatchItem(
                prediction=res["prediction"],
                confidence=confidence,
                status=status
            ))
        except Exception as e:
            print(f"Batch Prediction Error on item: {e}")
            results.append(PredictBatchItem(prediction="ERROR", confidence=0.0, status="Failed Inference"))
            
    return PredictBatchResponse(results=results)
