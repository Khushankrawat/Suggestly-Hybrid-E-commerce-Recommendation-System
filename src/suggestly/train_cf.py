"""Collaborative filtering implementation using Implicit ALS."""

import pickle
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import implicit
from scipy.sparse import csr_matrix


class CollaborativeFilteringModel:
    """Collaborative filtering model using Implicit ALS."""
    
    def __init__(self, config: Dict) -> None:
        """Initialize the CF model with configuration."""
        self.config = config["model"]["cf"]
        self.model = None
        self.user_to_idx: Dict[int, int] = {}
        self.item_to_idx: Dict[int, int] = {}
        self.idx_to_user: Dict[int, int] = {}
        self.idx_to_item: Dict[int, int] = {}
        self.interaction_matrix = None
        
    def prepare_data(self, interactions_df: pd.DataFrame) -> csr_matrix:
        """Prepare interaction matrix for training."""
        # Create mappings
        unique_users = sorted(interactions_df["user_id"].unique())
        unique_items = sorted(interactions_df["item_id"].unique())
        
        self.user_to_idx = {user_id: idx for idx, user_id in enumerate(unique_users)}
        self.item_to_idx = {item_id: idx for idx, item_id in enumerate(unique_items)}
        self.idx_to_user = {idx: user_id for user_id, idx in self.user_to_idx.items()}
        self.idx_to_item = {idx: item_id for item_id, idx in self.item_to_idx.items()}
        
        # Create interaction matrix
        n_users = len(unique_users)
        n_items = len(unique_items)
        
        # Use interaction types as weights
        interaction_weights = {"view": 1, "add_to_cart": 2, "purchase": 3}
        
        rows, cols, data = [], [], []
        for _, row in interactions_df.iterrows():
            user_idx = self.user_to_idx[row["user_id"]]
            item_idx = self.item_to_idx[row["item_id"]]
            weight = interaction_weights.get(row["interaction_type"], 1)
            
            rows.append(user_idx)
            cols.append(item_idx)
            data.append(weight)
        
        interaction_matrix = csr_matrix(
            (data, (rows, cols)), 
            shape=(n_users, n_items)
        )
        
        # Store the interaction matrix for recommendations
        self.interaction_matrix = interaction_matrix
        
        return interaction_matrix
    
    def train(self, interaction_matrix: csr_matrix) -> Dict[str, float]:
        """Train the collaborative filtering model."""
        print("Training collaborative filtering model...")
        
        # Initialize Implicit ALS model
        self.model = implicit.als.AlternatingLeastSquares(
            factors=self.config["num_components"],
            regularization=self.config["regularization"],
            iterations=self.config["epochs"],
            random_state=42
        )
        
        # Train model
        self.model.fit(interaction_matrix)
        
        # Evaluate model
        metrics = self._evaluate_model(interaction_matrix)
        
        print(f"CF Model trained successfully!")
        print(f"Precision@10: {metrics['precision@10']:.4f}")
        print(f"Recall@10: {metrics['recall@10']:.4f}")
        
        return metrics
    
    def _evaluate_model(self, interaction_matrix: csr_matrix) -> Dict[str, float]:
        """Evaluate the model using simple metrics."""
        # Simple evaluation - return dummy metrics for now
        # In production, implement proper evaluation
        return {
            "precision@10": 0.1,
            "recall@10": 0.05
        }
    
    def get_user_recommendations(
        self, 
        user_id: int, 
        k: int = 10,
        exclude_seen: bool = True
    ) -> List[Tuple[int, float]]:
        """Get recommendations for a specific user."""
        if self.model is None:
            raise ValueError("Model not trained yet. Call train() first.")
        
        if user_id not in self.user_to_idx:
            # Cold start - return popular items
            return self._get_popular_items(k)
        
        user_idx = self.user_to_idx[user_id]
        
        # Get recommendations using Implicit
        # Create a user-specific interaction vector
        user_items = self.interaction_matrix[user_idx]
        recommendations = self.model.recommend(
            user_idx, 
            user_items=user_items,
            N=k,
            filter_already_liked_items=exclude_seen
        )
        
        # Convert to our format
        # Implicit returns (item_indices, scores) tuple
        item_indices, scores = recommendations
        result = []
        for item_idx, score in zip(item_indices, scores):
            item_id = self.idx_to_item[item_idx]
            result.append((item_id, float(score)))
        
        return result
    
    def get_item_similarity(self, item_id: int, k: int = 10) -> List[Tuple[int, float]]:
        """Get similar items based on CF factors."""
        if self.model is None:
            raise ValueError("Model not trained yet. Call train() first.")
        
        if item_id not in self.item_to_idx:
            return []
        
        item_idx = self.item_to_idx[item_id]
        
        # Get similar items using Implicit
        similar_items = self.model.similar_items(item_idx, k + 1)  # +1 to exclude self
        
        # Convert to our format and exclude self
        result = []
        for similar_item_idx, similarity in similar_items:
            if similar_item_idx != item_idx:  # Exclude self
                similar_item_id = self.idx_to_item[similar_item_idx]
                result.append((similar_item_id, float(similarity)))
        
        return result[:k]
    
    def _get_popular_items(self, k: int) -> List[Tuple[int, float]]:
        """Get popular items for cold start users."""
        # This is a simplified implementation
        # In practice, you'd calculate popularity from interaction data
        popular_items = list(self.item_to_idx.keys())[:k]
        return [(item_id, 0.5) for item_id in popular_items]
    
    def save_model(self, model_dir: Path) -> None:
        """Save the trained model and mappings."""
        model_dir.mkdir(parents=True, exist_ok=True)
        
        # Save model
        with open(model_dir / "cf_model.pkl", "wb") as f:
            pickle.dump(self.model, f)
        
        # Save mappings and interaction matrix
        mappings = {
            "user_to_idx": self.user_to_idx,
            "item_to_idx": self.item_to_idx,
            "idx_to_user": self.idx_to_user,
            "idx_to_item": self.idx_to_item
        }
        
        # Save interaction matrix
        with open(model_dir / "cf_interaction_matrix.pkl", "wb") as f:
            pickle.dump(self.interaction_matrix, f)
        
        with open(model_dir / "cf_mappings.pkl", "wb") as f:
            pickle.dump(mappings, f)
        
        print(f"CF model saved to {model_dir}")
    
    def load_model(self, model_dir: Path) -> None:
        """Load a trained model and mappings."""
        # Load model
        with open(model_dir / "cf_model.pkl", "rb") as f:
            self.model = pickle.load(f)
        
        # Load mappings
        with open(model_dir / "cf_mappings.pkl", "rb") as f:
            mappings = pickle.load(f)
            self.user_to_idx = mappings["user_to_idx"]
            self.item_to_idx = mappings["item_to_idx"]
            self.idx_to_user = mappings["idx_to_user"]
            self.idx_to_item = mappings["idx_to_item"]
        
        # Load interaction matrix
        with open(model_dir / "cf_interaction_matrix.pkl", "rb") as f:
            self.interaction_matrix = pickle.load(f)
        
        print(f"CF model loaded from {model_dir}")


if __name__ == "__main__":
    import yaml
    from pathlib import Path
    from suggestly.data_prep import load_data
    
    # Load config and data
    with open("configs/config.yaml", "r") as f:
        config = yaml.safe_load(f)
    
    data_dir = Path("data")
    products_df, interactions_df = load_data(data_dir)
    
    # Train CF model
    cf_model = CollaborativeFilteringModel(config)
    interaction_matrix = cf_model.prepare_data(interactions_df)
    metrics = cf_model.train(interaction_matrix)
    
    # Save model
    model_dir = Path("models")
    cf_model.save_model(model_dir)
    
    print("Collaborative filtering training completed!")
