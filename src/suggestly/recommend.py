"""Hybrid recommendation system combining CF and content-based filtering."""

import json
from pathlib import Path
from typing import Dict, List, Tuple, Optional

import numpy as np
import pandas as pd

from suggestly.train_cf import CollaborativeFilteringModel
from suggestly.build_content import ContentBasedModel


class HybridRecommendationSystem:
    """Hybrid recommendation system combining collaborative and content-based filtering."""
    
    def __init__(self, config: Dict) -> None:
        """Initialize the hybrid recommendation system."""
        self.config = config
        self.cf_model: Optional[CollaborativeFilteringModel] = None
        self.content_model: Optional[ContentBasedModel] = None
        self.products_df: Optional[pd.DataFrame] = None
        self.interactions_df: Optional[pd.DataFrame] = None
        
        # Hybrid parameters
        self.alpha = config["model"]["hybrid"]["alpha"]
        self.min_interactions = config["model"]["hybrid"]["min_interactions"]
        
    def load_data(self, data_dir: Path) -> None:
        """Load products and interactions data."""
        from suggestly.data_prep import load_data
        
        self.products_df, self.interactions_df = load_data(data_dir)
        print(f"Loaded {len(self.products_df)} products and {len(self.interactions_df)} interactions")
    
    def load_models(self, model_dir: Path) -> None:
        """Load trained CF and content-based models."""
        # Load CF model
        self.cf_model = CollaborativeFilteringModel(self.config)
        self.cf_model.load_model(model_dir)
        
        # Load content model
        self.content_model = ContentBasedModel(self.config)
        self.content_model.load_model(model_dir)
        
        print("Models loaded successfully!")
    
    def train_models(self, data_dir: Path, model_dir: Path) -> Dict[str, float]:
        """Train both CF and content-based models."""
        # Load data
        self.load_data(data_dir)
        
        # Train CF model
        print("Training collaborative filtering model...")
        self.cf_model = CollaborativeFilteringModel(self.config)
        interaction_matrix = self.cf_model.prepare_data(self.interactions_df)
        cf_metrics = self.cf_model.train(interaction_matrix)
        
        # Train content model
        print("Training content-based model...")
        self.content_model = ContentBasedModel(self.config)
        self.content_model.prepare_content_features(self.products_df)
        self.content_model.build_similarity_index()
        
        # Save models
        model_dir.mkdir(parents=True, exist_ok=True)
        self.cf_model.save_model(model_dir)
        self.content_model.save_model(model_dir)
        
        return cf_metrics
    
    def get_user_interactions(self, user_id: int) -> List[int]:
        """Get list of items interacted by a user."""
        if self.interactions_df is None:
            return []
        
        user_interactions = self.interactions_df[
            self.interactions_df["user_id"] == user_id
        ]["item_id"].tolist()
        
        return user_interactions
    
    def get_recommendations(
        self, 
        user_id: int, 
        k: int = 10,
        exclude_seen: bool = True
    ) -> List[Tuple[int, float, str]]:
        """Get hybrid recommendations for a user."""
        if self.cf_model is None or self.content_model is None:
            raise ValueError("Models not loaded. Call load_models() first.")
        
        # Get user interactions
        user_interactions = self.get_user_interactions(user_id)
        
        # Determine if user is cold start
        is_cold_start = len(user_interactions) < self.min_interactions
        
        if is_cold_start:
            # Use content-based recommendations for cold start users
            recommendations = self.content_model.get_content_recommendations(
                user_interactions, k
            )
            method = "content-based (cold start)"
        else:
            # Get CF recommendations
            cf_recs = self.cf_model.get_user_recommendations(user_id, k, exclude_seen)
            
            # Get content-based recommendations
            content_recs = self.content_model.get_content_recommendations(
                user_interactions, k
            )
            
            # Blend recommendations
            recommendations = self._blend_recommendations(cf_recs, content_recs, k)
            method = "hybrid"
        
        # Add method information to results
        result = [(item_id, score, method) for item_id, score in recommendations]
        
        return result
    
    def _blend_recommendations(
        self, 
        cf_recs: List[Tuple[int, float]], 
        content_recs: List[Tuple[int, float]], 
        k: int
    ) -> List[Tuple[int, float]]:
        """Blend CF and content-based recommendations."""
        # Convert to dictionaries for easier manipulation
        cf_scores = dict(cf_recs)
        content_scores = dict(content_recs)
        
        # Get all unique items
        all_items = set(cf_scores.keys()) | set(content_scores.keys())
        
        # Normalize scores to [0, 1] range
        cf_max = max(cf_scores.values()) if cf_scores else 1
        content_max = max(content_scores.values()) if content_scores else 1
        
        # Blend scores
        blended_scores = {}
        for item_id in all_items:
            cf_score = cf_scores.get(item_id, 0) / cf_max
            content_score = content_scores.get(item_id, 0) / content_max
            
            blended_score = self.alpha * cf_score + (1 - self.alpha) * content_score
            blended_scores[item_id] = blended_score
        
        # Sort by blended score and return top-k
        sorted_items = sorted(blended_scores.items(), key=lambda x: x[1], reverse=True)
        
        return sorted_items[:k]
    
    def get_similar_items(
        self, 
        item_id: int, 
        k: int = 10,
        method: str = "content"
    ) -> List[Tuple[int, float]]:
        """Get similar items using specified method."""
        if self.cf_model is None or self.content_model is None:
            raise ValueError("Models not loaded. Call load_models() first.")
        
        if method == "content":
            return self.content_model.get_item_similarity(item_id, k)
        elif method == "cf":
            return self.cf_model.get_item_similarity(item_id, k)
        else:
            raise ValueError(f"Unknown method: {method}. Use 'content' or 'cf'.")
    
    def evaluate_model(self, test_split: float = 0.2) -> Dict[str, float]:
        """Evaluate the hybrid model using train/test split."""
        if self.interactions_df is None:
            raise ValueError("No interaction data loaded.")
        
        # Simple evaluation - split users into train/test
        unique_users = self.interactions_df["user_id"].unique()
        n_test_users = int(len(unique_users) * test_split)
        test_users = np.random.choice(unique_users, n_test_users, replace=False)
        
        # For each test user, hide some interactions and evaluate
        metrics = {
            "precision@5": [],
            "precision@10": [],
            "recall@5": [],
            "recall@10": [],
            "coverage": []
        }
        
        for user_id in test_users:
            user_interactions = self.get_user_interactions(user_id)
            if len(user_interactions) < 5:  # Skip users with too few interactions
                continue
            
            # Hide 20% of interactions for testing
            n_hide = max(1, len(user_interactions) // 5)
            hidden_items = np.random.choice(user_interactions, n_hide, replace=False)
            
            # Get recommendations
            recommendations = self.get_recommendations(user_id, k=10)
            rec_items = [item_id for item_id, _, _ in recommendations]
            
            # Calculate metrics
            precision_5 = len(set(rec_items[:5]) & set(hidden_items)) / 5
            precision_10 = len(set(rec_items) & set(hidden_items)) / 10
            recall_5 = len(set(rec_items[:5]) & set(hidden_items)) / len(hidden_items)
            recall_10 = len(set(rec_items) & set(hidden_items)) / len(hidden_items)
            
            metrics["precision@5"].append(precision_5)
            metrics["precision@10"].append(precision_10)
            metrics["recall@5"].append(recall_5)
            metrics["recall@10"].append(recall_10)
        
        # Calculate average metrics
        avg_metrics = {}
        for metric, values in metrics.items():
            avg_metrics[metric] = np.mean(values) if values else 0
        
        # Calculate coverage
        all_recommended_items = set()
        for user_id in test_users:
            recommendations = self.get_recommendations(user_id, k=10)
            all_recommended_items.update([item_id for item_id, _, _ in recommendations])
        
        total_items = len(self.products_df) if self.products_df is not None else 0
        avg_metrics["coverage"] = len(all_recommended_items) / total_items if total_items > 0 else 0
        
        return avg_metrics
    
    def get_item_info(self, item_id: int) -> Optional[Dict]:
        """Get information about a specific item."""
        if self.products_df is None:
            return None
        
        item_info = self.products_df[self.products_df["item_id"] == item_id]
        if item_info.empty:
            return None
        
        item_row = item_info.iloc[0]
        return {
            "item_id": item_id,
            "title": item_row["title"],
            "category": item_row["category"],
            "tags": item_row["tags"].split("|"),
            "price": item_row["price"],
            "rating": item_row["rating"]
        }
    
    def save_system_state(self, model_dir: Path) -> None:
        """Save the complete system state."""
        model_dir.mkdir(parents=True, exist_ok=True)
        
        # Save configuration
        with open(model_dir / "system_config.json", "w") as f:
            json.dump(self.config, f, indent=2)
        
        # Save data info
        data_info = {
            "n_products": len(self.products_df) if self.products_df is not None else 0,
            "n_interactions": len(self.interactions_df) if self.interactions_df is not None else 0,
            "alpha": self.alpha,
            "min_interactions": self.min_interactions
        }
        
        with open(model_dir / "system_info.json", "w") as f:
            json.dump(data_info, f, indent=2)
        
        print(f"System state saved to {model_dir}")


if __name__ == "__main__":
    import yaml
    from pathlib import Path
    
    # Load config
    with open("configs/config.yaml", "r") as f:
        config = yaml.safe_load(f)
    
    # Initialize and train hybrid system
    hybrid_system = HybridRecommendationSystem(config)
    
    data_dir = Path("data")
    model_dir = Path("models")
    
    # Train models
    metrics = hybrid_system.train_models(data_dir, model_dir)
    
    # Evaluate
    eval_metrics = hybrid_system.evaluate_model()
    
    print("Hybrid recommendation system training completed!")
    print(f"Training metrics: {metrics}")
    print(f"Evaluation metrics: {eval_metrics}")
    
    # Save system state
    hybrid_system.save_system_state(model_dir)
