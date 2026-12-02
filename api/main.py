from typing import List
import asyncio
import time
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor

from fastapi import FastAPI
from pydantic import BaseModel
from classifier import Classifier

app = FastAPI(title="Parental Watch NLP Server")
classifier = Classifier()

# Server uptime tracking (dipakai endpoint /health)
_server_start_time = time.time()

class TextRequest(BaseModel):
    text: str

class TextResponse(BaseModel):
    label: str
    confidence: float
    is_offensive: bool
    uncertain: bool  # TASK 1: Added field for threshold support

@app.get("/")
def root():
    return {"status": "ok", "message": "Parental Watch NLP Server running"}

@app.post("/classify", response_model=TextResponse)
def classify(request: TextRequest):
    """
    Classify single text input.

    TASK 1: Updated to use dict return from predict() with threshold support
    TASK 3: Automatically uses LRU cache from classifier
    """
    result = classifier.predict(request.text, threshold=0.7)

    return TextResponse(
        label=result["label"],
        confidence=result["confidence"],
        is_offensive=result["is_offensive"],
        uncertain=result["uncertain"],
    )

class BatchRequest(BaseModel):
    texts: List[str]

class BatchResponse(BaseModel):
    results: List[TextResponse]

# ============================================================================
# TASK 2: Parallel Batch Processing
# ============================================================================
# Max concurrent: 5 (limit for Android client nodes)
# ThreadPoolExecutor safe: ONNX session.run() is read-only (thread-safe)
# Expected speedup: 3-4x vs sequential for batches of 10+ items
#                   (depends on CPU cores and I/O wait)
_executor = ThreadPoolExecutor(max_workers=5)

def _predict_single_with_fallback(text: str) -> TextResponse:
    """
    Helper function for batch processing with exception handling.
    TASK 2: Used by parallel executor
    """
    try:
        result = classifier.predict(text, threshold=0.7)

        return TextResponse(
            label=result["label"],
            confidence=result["confidence"],
            is_offensive=result["is_offensive"],
            uncertain=result["uncertain"],
        )
    except Exception as e:
        print(f"[ERROR] Prediction failed for text: {repr(text[:50])}... Error: {e}")
        # Fallback: return clean with 0 confidence
        return TextResponse(
            label="clean",
            confidence=0.0,
            is_offensive=False,
            uncertain=True,  # Mark as uncertain since it's a fallback
        )

@app.post("/classify-batch", response_model=BatchResponse)
async def classify_batch(request: BatchRequest):
    """
    Classify batch of texts with parallel processing.

    TASK 2: Parallel inference using ThreadPoolExecutor + asyncio.gather
    TASK 3: Each prediction uses LRU cache from classifier
    TASK 5: Logs total batch time for benchmarking

    Expected speedup vs sequential:
    - Batch size 5:  ~2-3x faster
    - Batch size 10: ~3-4x faster
    - Batch size 20: ~3.5-4.5x faster
    (speedup saturates due to max_workers=5 and CPU contention)
    """
    if not request.texts:
        return BatchResponse(results=[])

    batch_start = time.time()

    # TASK 2: Run predictions in parallel using ThreadPoolExecutor
    loop = asyncio.get_event_loop()
    tasks = [
        loop.run_in_executor(_executor, _predict_single_with_fallback, text)
        for text in request.texts
    ]
    results = await asyncio.gather(*tasks)

    batch_time = time.time() - batch_start
    print(f"[BATCH] Processed {len(request.texts)} texts in {batch_time:.3f}s "
          f"(avg: {batch_time/len(request.texts):.3f}s per text)")

    return BatchResponse(results=list(results))

# ============================================================================
# Health Check Endpoint
# ============================================================================

@app.get("/health")
def health_check():
    """
    Server health status endpoint.

    Returns:
        - status: "healthy" if model loaded, "degraded" otherwise
        - model_loaded: bool
        - uptime_seconds: float
        - uptime_formatted: str (human-readable)
    """
    uptime_seconds = time.time() - _server_start_time
    hours = int(uptime_seconds // 3600)
    minutes = int((uptime_seconds % 3600) // 60)
    seconds = int(uptime_seconds % 60)

    return {
        "status": "healthy" if classifier.session is not None else "degraded",
        "model_loaded": classifier.session is not None,
        "uptime_seconds": round(uptime_seconds, 2),
        "uptime_formatted": f"{hours}h {minutes}m {seconds}s",
        "timestamp": datetime.now().isoformat(),
    }

# Jalankan dengan:
# uvicorn main:app --host 0.0.0.0 --port 8000 --reload