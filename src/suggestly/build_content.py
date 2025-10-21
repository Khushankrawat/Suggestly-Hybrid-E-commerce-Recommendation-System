"""Content-based filtering implementation using TF-IDF."""

import pickle
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.neighbors import NearestNeighbors


class ContentBasedModel:
    """Content-based filtering model using TF-IDF and cosine similarity."""
    
    def __init__(self, config: Dict) -> None:
        """Initialize the content-based model with configuration."""
        self.config = config["model"]["content"]
        self.vectorizer = None
        self.tfidf_matrix = None
        self.item_to_idx: Dict[int, int] = {}
        self.idx_to_item: Dict[int, int] = {}
        self.nearest_neighbors = None
        
    def prepare_content_features(self, products_df: pd.DataFrame) -> None:
        """Prepare TF-IDF features from product titles and tags."""
        print("Preparing content features...")
        
        # Combine title and tags for each product
        content_texts = []
        for _, row in products_df.iterrows():
            title = row["title"]
            tags = row["tags"].replace("|", " ")
            content = f"{title} {tags}"
            content_texts.append(content)
        
        # Create TF-IDF vectorizer
        self.vectorizer = TfidfVectorizer(
            max_features=self.config["max_features"],
            min_df=self.config["min_df"],
            max_df=self.config["max_df"],
            ngram_range=tuple(self.config["ngram_range"]),
            stop_words=self.config["stop_words"]
        )
        
        # Fit and transform
        self.tfidf_matrix = self.vectorizer.fit_transform(content_texts)
        
        # Create mappings
        self.item_to_idx = {item_id: idx for idx, item_id in enumerate(products_df["item_id"])}
        self.idx_to_item = {idx: item_id for item_id, idx in self.item_to_idx.items()}
        
        print(f"Created TF-IDF matrix with shape: {self.tfidf_matrix.shape}")
        print(f"Vocabulary size: {len(self.vectorizer.vocabulary_)}")
    
    def build_similarity_index(self) -> None:
        """Build NearestNeighbors index for fast similarity search."""
        print("Building similarity index...")
        
        # Convert to dense matrix
        tfidf_dense = self.tfidf_matrix.toarray()
        
        # Create NearestNeighbors index for cosine similarity
        self.nearest_neighbors = NearestNeighbors(
            n_neighbors=min(50, len(tfidf_dense)),  # Max neighbors
            metric='cosine',
            algorithm='brute'  # Use brute force for cosine similarity
        )
        
        # Fit the index
        self.nearest_neighbors.fit(tfidf_dense)
        
        print(f"Similarity index built with {len(tfidf_dense)} vectors")
    
    def get_item_similarity(self, item_id: int, k: int = 10) -> List[Tuple[int, float]]:
        """Get similar items based on content similarity."""
        if self.nearest_neighbors is None:
            raise ValueError("Similarity index not built. Call build_similarity_index() first.")
        
        if item_id not in self.item_to_idx:
            return []
        
        item_idx = self.item_to_idx[item_id]
        
        # Get item vector
        item_vector = self.tfidf_matrix[item_idx].toarray()
        
        # Search for similar items
        distances, indices = self.nearest_neighbors.kneighbors(item_vector, n_neighbors=k + 1)
        
        similar_items = []
        for i, (distance, idx) in enumerate(zip(distances[0], indices[0])):
            if idx != item_idx:  # Exclude self
                similar_item_id = self.idx_to_item[idx]
                similarity = 1 - distance  # Convert distance to similarity
                similar_items.append((similar_item_id, float(similarity)))
        
        return similar_items[:k]
    
    def get_content_recommendations(
        self, 
        user_interactions: List[int], 
        k: int = 10
    ) -> List[Tuple[int, float]]:
        """Get content-based recommendations for a user based on their interaction history."""
        if self.nearest_neighbors is None:
            raise ValueError("Similarity index not built. Call build_similarity_index() first.")
        
        if not user_interactions:
            return self._get_popular_content_items(k)
        
        # Create user profile by averaging interacted items
        user_profile = np.zeros(self.tfidf_matrix.shape[1])
        
        for item_id in user_interactions:
            if item_id in self.item_to_idx:
                item_idx = self.item_to_idx[item_id]
                user_profile += self.tfidf_matrix[item_idx].toarray().flatten()
        
        # Normalize user profile
        user_profile = user_profile / len(user_interactions)
        user_profile = user_profile.reshape(1, -1)
        
        # Search for similar items
        distances, indices = self.nearest_neighbors.kneighbors(user_profile, n_neighbors=k)
        
        recommendations = []
        for distance, idx in zip(distances[0], indices[0]):
            item_id = self.idx_to_item[idx]
            score = 1 - distance  # Convert distance to similarity
            recommendations.append((item_id, float(score)))
        
        return recommendations
    
    def _get_popular_content_items(self, k: int) -> List[Tuple[int, float]]:
        """Get popular items based on content features."""
        # Simple implementation - return items with highest TF-IDF norms
        item_norms = np.array(self.tfidf_matrix.power(2).sum(axis=1)).flatten()
        top_indices = np.argsort(item_norms)[::-1][:k]
        
        popular_items = []
        for idx in top_indices:
            item_id = self.idx_to_item[idx]
            score = item_norms[idx]
            popular_items.append((item_id, float(score)))
        
        return popular_items
    
    def get_item_features(self, item_id: int) -> Dict[str, float]:
        """Get TF-IDF features for a specific item."""
        if item_id not in self.item_to_idx:
            return {}
        
        item_idx = self.item_to_idx[item_id]
        item_vector = self.tfidf_matrix[item_idx].toarray().flatten()
        
        # Get feature names
        feature_names = self.vectorizer.get_feature_names_out()
        
        # Create feature dictionary
        features = {}
        for i, feature_name in enumerate(feature_names):
            if item_vector[i] > 0:
                features[feature_name] = float(item_vector[i])
        
        return features
    
    def save_model(self, model_dir: Path) -> None:
        """Save the content-based model and index."""
        model_dir.mkdir(parents=True, exist_ok=True)
        
        # Save vectorizer
        with open(model_dir / "content_vectorizer.pkl", "wb") as f:
            pickle.dump(self.vectorizer, f)
        
        # Save TF-IDF matrix
        with open(model_dir / "content_tfidf_matrix.pkl", "wb") as f:
            pickle.dump(self.tfidf_matrix, f)
        
        # Save NearestNeighbors index
        with open(model_dir / "content_nearest_neighbors.pkl", "wb") as f:
            pickle.dump(self.nearest_neighbors, f)
        
        # Save mappings
        mappings = {
            "item_to_idx": self.item_to_idx,
            "idx_to_item": self.idx_to_item
        }
        
        with open(model_dir / "content_mappings.pkl", "wb") as f:
            pickle.dump(mappings, f)
        
        print(f"Content-based model saved to {model_dir}")
    
    def load_model(self, model_dir: Path) -> None:
        """Load a trained content-based model and index."""
        # Load vectorizer
        with open(model_dir / "content_vectorizer.pkl", "rb") as f:
            self.vectorizer = pickle.load(f)
        
        # Load TF-IDF matrix
        with open(model_dir / "content_tfidf_matrix.pkl", "rb") as f:
            self.tfidf_matrix = pickle.load(f)
        
        # Load NearestNeighbors index
        with open(model_dir / "content_nearest_neighbors.pkl", "rb") as f:
            self.nearest_neighbors = pickle.load(f)
        
        # Load mappings
        with open(model_dir / "content_mappings.pkl", "rb") as f:
            mappings = pickle.load(f)
            self.item_to_idx = mappings["item_to_idx"]
            self.idx_to_item = mappings["idx_to_item"]
        
        print(f"Content-based model loaded from {model_dir}")


if __name__ == "__main__":
    import yaml
    from pathlib import Path
    from suggestly.data_prep import load_data
    
    # Load config and data
    with open("configs/config.yaml", "r") as f:
        config = yaml.safe_load(f)
    
    data_dir = Path("data")
    products_df, interactions_df = load_data(data_dir)
    
    # Train content-based model
    content_model = ContentBasedModel(config)
    content_model.prepare_content_features(products_df)
    content_model.build_similarity_index()
    
    # Save model
    model_dir = Path("models")
    content_model.save_model(model_dir)
    
    print("Content-based filtering training completed!")
