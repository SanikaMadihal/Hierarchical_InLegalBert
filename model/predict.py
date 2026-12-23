"""
Inference entry-point for the Legal Judgment Prediction model.

Usage:
    from model import load_model, predict

    model, tokenizer, device = load_model("best_model.pt")
    result = predict("... legal document text ...", model, tokenizer, device)
    print(result)
    # {"prediction": "ACCEPT", "confidence": 0.92}
"""

import os
import torch
import torch.nn.functional as F
import numpy as np
from transformers import AutoModel
from lime.lime_text import LimeTextExplainer

from .model import HierarchicalInLegalBERT, MODEL_CONFIG
from .preprocess import get_tokenizer, chunk_text_dynamic

# Label mapping (matches training: 0 = Reject, 1 = Accept)
LABEL_MAP = {0: "REJECT", 1: "ACCEPT"}


def load_model(
    weights_path: str,
    device: str | None = None,
):
    """
    Reconstruct the HierarchicalInLegalBERT model and load trained weights.

    Args:
        weights_path: Path to best_model.pt (state_dict).
        device:       "cuda", "cpu", or None (auto-detect).

    Returns:
        (model, tokenizer, device)
    """
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device)

    print(f"[load_model] Device: {device}")
    print(f"[load_model] Loading base model: {MODEL_CONFIG['base_model_name']} ...")

    # 1. Load the base InLegalBERT encoder
    base_model = AutoModel.from_pretrained(MODEL_CONFIG["base_model_name"])

    # 2. Build the full hierarchical model (same architecture as training)
    model = HierarchicalInLegalBERT(
        base_model,
        num_labels=MODEL_CONFIG["num_labels"],
        dropout=MODEL_CONFIG["dropout"],
    )

    # 3. Load trained weights
    print(f"[load_model] Loading weights from: {weights_path}")
    state_dict = torch.load(weights_path, map_location=device, weights_only=True)
    
    # Validation step 1: check missing and unexpected keys Let's load with strict=False to intercept warnings
    load_status = model.load_state_dict(state_dict, strict=False)
    print("\n--- Model Loading Status ---")
    print(f"Missing keys: {load_status.missing_keys}")
    print(f"Unexpected keys: {load_status.unexpected_keys}")
    print("----------------------------\n")

    # 4. Set to eval mode and move to device
    model.to(device)
    model.eval()
    print(f"[load_model] Model ready  ✓")

    # 5. Load tokenizer
    tokenizer = get_tokenizer()

    return model, tokenizer, device


@torch.no_grad()
def predict(
    text: str,
    model: HierarchicalInLegalBERT,
    tokenizer,
    device: torch.device,
) -> dict:
    """
    Run inference on a single legal document.

    Args:
        text:      Raw legal document string.
        model:     Loaded HierarchicalInLegalBERT in eval mode.
        tokenizer: The InLegalBERT tokenizer.
        device:    torch device.

    Returns:
        {
            "prediction": "ACCEPT" or "REJECT",
            "confidence": float (0-1),
            "num_chunks": int,
        }
    """
    # 1. Preprocess: clean + chunk
    chunks = chunk_text_dynamic(
        text,
        tokenizer,
        chunk_size=512,
        overlap=MODEL_CONFIG.get("overlap", 50),
        max_chunks=MODEL_CONFIG["max_chunks"],
    )

    num_chunks = len(chunks)
    
    # 2. Build tensors — shape (1, num_chunks, 512)
    input_ids = torch.tensor(
        [c["input_ids"] for c in chunks], dtype=torch.long
    ).unsqueeze(0).to(device)

    attention_mask = torch.tensor(
        [c["attention_mask"] for c in chunks], dtype=torch.long
    ).unsqueeze(0).to(device)

    # 3. Forward pass
    logits = model(input_ids, attention_mask)       # (1, 2)
    probs = F.softmax(logits, dim=1).squeeze(0)     # (2,)

    # 4. Decode
    pred_idx = probs.argmax().item()
    confidence = probs[pred_idx].item()

    return {
        "prediction": LABEL_MAP[pred_idx],
        "confidence": round(confidence, 4),
        "num_chunks": num_chunks,
    }
import numpy as np
from lime.lime_text import LimeTextExplainer

def explain_prediction(
    text: str,
    model: HierarchicalInLegalBERT,
    tokenizer,
    device: torch.device,
    num_features: int = 10,
    num_samples: int = 50,
) -> str:
    """
    Generate an HTML explanation of the prediction using LIME.
    Warning: This is computationally expensive as it runs `num_samples` inferences.
    """
    explainer = LimeTextExplainer(class_names=['REJECT', 'ACCEPT'])
    
    def predict_wrapper(texts):
        model.eval()
        probs_list = []
        for t in texts:
            chunks = chunk_text_dynamic(
                t, tokenizer, 
                chunk_size=512, 
                overlap=MODEL_CONFIG.get("overlap", 50), 
                max_chunks=MODEL_CONFIG["max_chunks"]
            )
            input_ids = torch.tensor([c["input_ids"] for c in chunks], dtype=torch.long).unsqueeze(0).to(device)
            attention_mask = torch.tensor([c["attention_mask"] for c in chunks], dtype=torch.long).unsqueeze(0).to(device)
            
            with torch.no_grad():
                logits = model(input_ids, attention_mask)
                probs = F.softmax(logits, dim=1)
                probs_list.append(probs.cpu().numpy()[0])
        return np.array(probs_list)

    exp = explainer.explain_instance(
        text, 
        predict_wrapper, 
        num_features=num_features, 
        num_samples=num_samples
    )
    
    return exp.as_html()
