"""Evaluation metrics and reporting for Suggestly."""

import json
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split


class RecommendationEvaluator:
    """Evaluation metrics for recommendation systems."""
    
    def __init__(self, interactions_df: pd.DataFrame, products_df: pd.DataFrame):
        """Initialize evaluator with interaction and product data."""
        self.interactions_df = interactions_df
        self.products_df = products_df
        
        # Create user-item interaction matrix
        self.interaction_matrix = self._create_interaction_matrix()
        
    def _create_interaction_matrix(self) -> pd.DataFrame:
        """Create user-item interaction matrix."""
        # Create binary interaction matrix
        interaction_matrix = self.interactions_df.pivot_table(
            index="user_id",
            columns="item_id",
            values="interaction_type",
            aggfunc="count",
            fill_value=0
        )
        
        # Convert to binary (1 if interacted, 0 otherwise)
        interaction_matrix = (interaction_matrix > 0).astype(int)
        
        return interaction_matrix
    
    def precision_at_k(self, recommendations: List[int], actual_items: List[int], k: int) -> float:
        """Calculate Precision@K."""
        if k == 0:
            return 0.0
        
        recommended_k = set(recommendations[:k])
        actual_set = set(actual_items)
        
        intersection = recommended_k & actual_set
        return len(intersection) / k
    
    def recall_at_k(self, recommendations: List[int], actual_items: List[int], k: int) -> float:
        """Calculate Recall@K."""
        if len(actual_items) == 0:
            return 0.0
        
        recommended_k = set(recommendations[:k])
        actual_set = set(actual_items)
        
        intersection = recommended_k & actual_set
        return len(intersection) / len(actual_set)
    
    def coverage(self, all_recommendations: List[List[int]]) -> float:
        """Calculate catalog coverage."""
        all_recommended_items = set()
        for recommendations in all_recommendations:
            all_recommended_items.update(recommendations)
        
        total_items = len(self.products_df)
        return len(all_recommended_items) / total_items if total_items > 0 else 0.0
    
    def diversity(self, recommendations: List[int]) -> float:
        """Calculate intra-list diversity using category diversity."""
        if len(recommendations) <= 1:
            return 0.0
        
        # Get categories for recommended items
        recommended_items = self.products_df[self.products_df["item_id"].isin(recommendations)]
        categories = recommended_items["category"].tolist()
        
        # Calculate category diversity
        unique_categories = len(set(categories))
        total_items = len(categories)
        
        return unique_categories / total_items if total_items > 0 else 0.0
    
    def novelty(self, recommendations: List[int]) -> float:
        """Calculate novelty based on item popularity."""
        if not recommendations:
            return 0.0
        
        # Calculate item popularity (number of interactions)
        item_popularity = self.interactions_df["item_id"].value_counts()
        
        # Get popularity scores for recommended items
        popularity_scores = []
        for item_id in recommendations:
            popularity = item_popularity.get(item_id, 0)
            popularity_scores.append(popularity)
        
        # Novelty is inverse of average popularity
        avg_popularity = np.mean(popularity_scores)
        max_popularity = item_popularity.max()
        
        return 1 - (avg_popularity / max_popularity) if max_popularity > 0 else 0.0
    
    def evaluate_user(
        self, 
        user_id: int, 
        recommendations: List[int], 
        test_items: List[int],
        k_values: List[int] = [5, 10, 20]
    ) -> Dict[str, float]:
        """Evaluate recommendations for a single user."""
        metrics = {}
        
        for k in k_values:
            metrics[f"precision@{k}"] = self.precision_at_k(recommendations, test_items, k)
            metrics[f"recall@{k}"] = self.recall_at_k(recommendations, test_items, k)
        
        metrics["diversity"] = self.diversity(recommendations)
        metrics["novelty"] = self.novelty(recommendations)
        
        return metrics
    
    def evaluate_model(
        self, 
        recommendation_function,
        test_split: float = 0.2,
        k_values: List[int] = [5, 10, 20],
        n_test_users: int = 100
    ) -> Dict[str, float]:
        """Evaluate the recommendation model using train/test split."""
        # Get users with sufficient interactions
        user_interaction_counts = self.interactions_df.groupby("user_id").size()
        valid_users = user_interaction_counts[user_interaction_counts >= 5].index.tolist()
        
        if len(valid_users) > n_test_users:
            test_users = np.random.choice(valid_users, n_test_users, replace=False)
        else:
            test_users = valid_users
        
        all_metrics = []
        all_recommendations = []
        
        for user_id in test_users:
            # Split user interactions into train/test
            user_interactions = self.interactions_df[self.interactions_df["user_id"] == user_id]
            
            if len(user_interactions) < 5:
                continue
            
            # Split interactions
            train_interactions, test_interactions = train_test_split(
                user_interactions, 
                test_size=test_split, 
                random_state=42
            )
            
            train_items = train_interactions["item_id"].tolist()
            test_items = test_interactions["item_id"].tolist()
            
            # Get recommendations (this would need to be adapted based on your model)
            try:
                recommendations = recommendation_function(user_id, k=max(k_values))
                rec_items = [item_id for item_id, _, _ in recommendations]
                
                # Evaluate
                user_metrics = self.evaluate_user(user_id, rec_items, test_items, k_values)
                all_metrics.append(user_metrics)
                all_recommendations.append(rec_items)
                
            except Exception as e:
                print(f"Error evaluating user {user_id}: {e}")
                continue
        
        # Calculate average metrics
        if not all_metrics:
            return {}
        
        avg_metrics = {}
        for metric in all_metrics[0].keys():
            values = [m[metric] for m in all_metrics]
            avg_metrics[metric] = np.mean(values)
        
        # Calculate coverage
        avg_metrics["coverage"] = self.coverage(all_recommendations)
        
        return avg_metrics
    
    def generate_report(
        self, 
        metrics: Dict[str, float], 
        output_path: Path
    ) -> None:
        """Generate evaluation report."""
        report = {
            "evaluation_summary": {
                "timestamp": pd.Timestamp.now().isoformat(),
                "n_users_evaluated": len(metrics),
                "metrics": metrics
            },
            "data_summary": {
                "n_users": self.interactions_df["user_id"].nunique(),
                "n_items": self.interactions_df["item_id"].nunique(),
                "n_interactions": len(self.interactions_df),
                "sparsity": 1 - (len(self.interactions_df) / (self.interactions_df["user_id"].nunique() * self.interactions_df["item_id"].nunique()))
            }
        }
        
        # Save report
        with open(output_path, "w") as f:
            json.dump(report, f, indent=2)
        
        print(f"Evaluation report saved to {output_path}")
    
    def print_metrics(self, metrics: Dict[str, float]) -> None:
        """Print evaluation metrics in a formatted way."""
        print("\n" + "="*50)
        print("RECOMMENDATION SYSTEM EVALUATION")
        print("="*50)
        
        print(f"\nPrecision Metrics:")
        for metric, value in metrics.items():
            if metric.startswith("precision"):
                print(f"  {metric}: {value:.4f}")
        
        print(f"\nRecall Metrics:")
        for metric, value in metrics.items():
            if metric.startswith("recall"):
                print(f"  {metric}: {value:.4f}")
        
        print(f"\nOther Metrics:")
        for metric, value in metrics.items():
            if not metric.startswith(("precision", "recall")):
                print(f"  {metric}: {value:.4f}")
        
        print("="*50)


def evaluate_recommendation_system(
    hybrid_system,
    interactions_df: pd.DataFrame,
    products_df: pd.DataFrame,
    output_dir: Path
) -> Dict[str, float]:
    """Convenience function to evaluate a hybrid recommendation system."""
    evaluator = RecommendationEvaluator(interactions_df, products_df)
    
    def recommendation_function(user_id: int, k: int):
        return hybrid_system.get_recommendations(user_id, k)
    
    # Evaluate model
    metrics = evaluator.evaluate_model(recommendation_function)
    
    # Print metrics
    evaluator.print_metrics(metrics)
    
    # Generate report
    report_path = output_dir / "evaluation_report.json"
    evaluator.generate_report(metrics, report_path)
    
    return metrics


if __name__ == "__main__":
    from pathlib import Path
    from suggestly.data_prep import load_data
    
    # Load data
    data_dir = Path("data")
    products_df, interactions_df = load_data(data_dir)
    
    # Create evaluator
    evaluator = RecommendationEvaluator(interactions_df, products_df)
    
    # Example evaluation
    print("Evaluation module loaded successfully!")
    print(f"Data summary:")
    print(f"  Users: {interactions_df['user_id'].nunique()}")
    print(f"  Items: {interactions_df['item_id'].nunique()}")
    print(f"  Interactions: {len(interactions_df)}")
