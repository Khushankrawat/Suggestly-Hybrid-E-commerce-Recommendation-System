"""FastAPI service for Suggestly recommendation system."""

import json
from pathlib import Path
from typing import Dict, List, Optional

import uvicorn
from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel, Field

from suggestly.recommend import HybridRecommendationSystem


# Pydantic models for API
class RecommendationResponse(BaseModel):
    """Response model for recommendations."""
    user_id: int
    recommendations: List[Dict[str, any]]
    method: str
    k: int


class SimilarItemsResponse(BaseModel):
    """Response model for similar items."""
    item_id: int
    similar_items: List[Dict[str, any]]
    method: str
    k: int


class ItemInfoResponse(BaseModel):
    """Response model for item information."""
    item_id: int
    title: str
    category: str
    tags: List[str]
    price: float
    rating: float


class SystemStatusResponse(BaseModel):
    """Response model for system status."""
    status: str
    n_products: int
    n_interactions: int
    alpha: float
    min_interactions: int


# Initialize FastAPI app
app = FastAPI(
    title="Suggestly Recommendation API",
    description="Hybrid e-commerce recommendation system",
    version="0.1.0"
)

# Global recommendation system
recommendation_system: Optional[HybridRecommendationSystem] = None


@app.on_event("startup")
async def startup_event():
    """Initialize the recommendation system on startup."""
    global recommendation_system
    
    try:
        # Load configuration
        import yaml
        with open("configs/config.yaml", "r") as f:
            config = yaml.safe_load(f)
        
        # Initialize system
        recommendation_system = HybridRecommendationSystem(config)
        
        # Load models
        model_dir = Path("models")
        if model_dir.exists():
            recommendation_system.load_models(model_dir)
            print("Models loaded successfully!")
        else:
            print("Warning: No trained models found. Please train models first.")
        
        # Load data
        data_dir = Path("data")
        if data_dir.exists():
            recommendation_system.load_data(data_dir)
            print("Data loaded successfully!")
        else:
            print("Warning: No data found. Please generate sample data first.")
            
    except Exception as e:
        print(f"Error initializing recommendation system: {e}")
        recommendation_system = None


@app.get("/", response_model=Dict[str, str])
async def root():
    """Root endpoint with API information."""
    return {
        "message": "Welcome to Suggestly Recommendation API",
        "version": "0.1.0",
        "docs": "/docs",
        "status": "/status"
    }


@app.get("/status", response_model=SystemStatusResponse)
async def get_status():
    """Get system status and statistics."""
    if recommendation_system is None:
        raise HTTPException(status_code=503, detail="Recommendation system not initialized")
    
    n_products = len(recommendation_system.products_df) if recommendation_system.products_df is not None else 0
    n_interactions = len(recommendation_system.interactions_df) if recommendation_system.interactions_df is not None else 0
    
    return SystemStatusResponse(
        status="ready",
        n_products=n_products,
        n_interactions=n_interactions,
        alpha=recommendation_system.alpha,
        min_interactions=recommendation_system.min_interactions
    )


@app.get("/recommend", response_model=RecommendationResponse)
async def get_recommendations(
    user_id: int = Query(..., description="User ID to get recommendations for"),
    k: int = Query(10, ge=1, le=50, description="Number of recommendations to return")
):
    """Get recommendations for a specific user."""
    if recommendation_system is None:
        raise HTTPException(status_code=503, detail="Recommendation system not initialized")
    
    try:
        # Get recommendations
        recommendations = recommendation_system.get_recommendations(user_id, k)
        
        # Format recommendations with item info
        formatted_recs = []
        for item_id, score, method in recommendations:
            item_info = recommendation_system.get_item_info(item_id)
            if item_info:
                formatted_recs.append({
                    "item_id": item_id,
                    "score": score,
                    "title": item_info["title"],
                    "category": item_info["category"],
                    "price": item_info["price"],
                    "rating": item_info["rating"]
                })
        
        return RecommendationResponse(
            user_id=user_id,
            recommendations=formatted_recs,
            method=recommendations[0][2] if recommendations else "none",
            k=k
        )
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error getting recommendations: {str(e)}")


@app.get("/similar", response_model=SimilarItemsResponse)
async def get_similar_items(
    item_id: int = Query(..., description="Item ID to find similar items for"),
    k: int = Query(10, ge=1, le=50, description="Number of similar items to return"),
    method: str = Query("content", description="Method to use: 'content' or 'cf'")
):
    """Get similar items for a specific item."""
    if recommendation_system is None:
        raise HTTPException(status_code=503, detail="Recommendation system not initialized")
    
    if method not in ["content", "cf"]:
        raise HTTPException(status_code=400, detail="Method must be 'content' or 'cf'")
    
    try:
        # Get similar items
        similar_items = recommendation_system.get_similar_items(item_id, k, method)
        
        # Format similar items with item info
        formatted_items = []
        for similar_item_id, score in similar_items:
            item_info = recommendation_system.get_item_info(similar_item_id)
            if item_info:
                formatted_items.append({
                    "item_id": similar_item_id,
                    "score": score,
                    "title": item_info["title"],
                    "category": item_info["category"],
                    "price": item_info["price"],
                    "rating": item_info["rating"]
                })
        
        return SimilarItemsResponse(
            item_id=item_id,
            similar_items=formatted_items,
            method=method,
            k=k
        )
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error getting similar items: {str(e)}")


@app.get("/item/{item_id}", response_model=ItemInfoResponse)
async def get_item_info(item_id: int):
    """Get information about a specific item."""
    if recommendation_system is None:
        raise HTTPException(status_code=503, detail="Recommendation system not initialized")
    
    try:
        item_info = recommendation_system.get_item_info(item_id)
        if item_info is None:
            raise HTTPException(status_code=404, detail=f"Item {item_id} not found")
        
        return ItemInfoResponse(**item_info)
        
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error getting item info: {str(e)}")


@app.get("/evaluate")
async def evaluate_model():
    """Evaluate the recommendation model."""
    if recommendation_system is None:
        raise HTTPException(status_code=503, detail="Recommendation system not initialized")
    
    try:
        metrics = recommendation_system.evaluate_model()
        return {
            "message": "Model evaluation completed",
            "metrics": metrics
        }
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error evaluating model: {str(e)}")


if __name__ == "__main__":
    import yaml
    
    # Load configuration
    with open("configs/config.yaml", "r") as f:
        config = yaml.safe_load(f)
    
    # Run the API server
    uvicorn.run(
        "serve_api:app",
        host=config["api"]["host"],
        port=config["api"]["port"],
        workers=config["api"]["workers"],
        reload=True
    )
