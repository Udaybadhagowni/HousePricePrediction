# api.py
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
import uvicorn
from typing import Dict, Any, List
from predict import HousePricePredictor

# Initialize FastAPI
app = FastAPI(title="House Price Prediction API")

# Enable CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load predictor
print("📦 Loading predictor...")
predictor = HousePricePredictor()
print("✅ Predictor loaded successfully!")


@app.get("/")
def root():
    return {
        "message": "House Price Prediction API",
        "status": "ready"
    }


@app.get("/health")
def health():
    return {"status": "healthy"}


@app.post("/predict")
async def predict(request: Dict[str, Any]):  # Accept ANY dictionary
    try:
        # Get prediction directly
        price = predictor.predict(request)

        return {
            "price": price,
            "formatted_price": f"${price:,.2f}",
            "success": True
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/predict_batch")
async def predict_batch(request: List[Dict[str, Any]]):
    """Predict for multiple houses"""
    try:
        results = []
        for features in request:
            price = predictor.predict(features)
            results.append({
                "price": price,
                "formatted_price": f"${price:,.2f}"
            })
        return {"results": results, "success": True}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)