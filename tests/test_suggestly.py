"""Test suite for Suggestly recommendation system."""

import json
import tempfile
from pathlib import Path
from typing import Dict, List

import pytest
import pandas as pd
import numpy as np

from suggestly.data_prep import DataGenerator, load_data, prepare_interaction_matrix
from suggestly.train_cf import CollaborativeFilteringModel
from suggestly.build_content import ContentBasedModel
from suggestly.recommend import HybridRecommendationSystem
from suggestly.evaluation import RecommendationEvaluator


class TestDataGenerator:
    """Test data generation functionality."""
    
    def test_data_generator_init(self):
        """Test DataGenerator initialization."""
        config = {
            "data": {
                "sample_size": 100,
                "items_per_user": 10,
                "categories": 5,
                "tags_per_item": 3
            }
        }
        
        generator = DataGenerator(config)
        assert generator.config == config
        assert len(generator.categories) == 10
        assert "Electronics" in generator.categories
    
    def test_generate_products(self):
        """Test product generation."""
        config = {
            "data": {
                "sample_size": 100,
                "items_per_user": 10,
                "categories": 5,
                "tags_per_item": 3
            }
        }
        
        generator = DataGenerator(config)
        products_df = generator.generate_products(50)
        
        assert len(products_df) == 50
        assert "item_id" in products_df.columns
        assert "title" in products_df.columns
        assert "category" in products_df.columns
        assert "tags" in products_df.columns
        assert products_df["item_id"].nunique() == 50
    
    def test_generate_interactions(self):
        """Test interaction generation."""
        config = {
            "data": {
                "sample_size": 100,
                "items_per_user": 10,
                "categories": 5,
                "tags_per_item": 3
            }
        }
        
        generator = DataGenerator(config)
        products_df = generator.generate_products(20)
        interactions_df = generator.generate_interactions(products_df, 10)
        
        assert len(interactions_df) > 0
        assert "user_id" in interactions_df.columns
        assert "item_id" in interactions_df.columns
        assert "interaction_type" in interactions_df.columns
        assert interactions_df["user_id"].nunique() == 10


class TestCollaborativeFiltering:
    """Test collaborative filtering functionality."""
    
    def test_cf_model_init(self):
        """Test CF model initialization."""
        config = {
            "model": {
                "cf": {
                    "algorithm": "lightfm",
                    "epochs": 10,
                    "learning_rate": 0.05,
                    "loss": "warp",
                    "num_components": 10,
                    "regularization": 0.01
                }
            }
        }
        
        cf_model = CollaborativeFilteringModel(config)
        assert cf_model.config == config["model"]["cf"]
        assert cf_model.model is None
        assert cf_model.user_to_idx == {}
    
    def test_prepare_data(self):
        """Test data preparation for CF."""
        config = {
            "model": {
                "cf": {
                    "algorithm": "lightfm",
                    "epochs": 10,
                    "learning_rate": 0.05,
                    "loss": "warp",
                    "num_components": 10,
                    "regularization": 0.01
                }
            }
        }
        
        # Create sample interactions
        interactions_df = pd.DataFrame({
            "user_id": [0, 0, 1, 1, 2],
            "item_id": [0, 1, 0, 2, 1],
            "interaction_type": ["view", "purchase", "view", "view", "purchase"]
        })
        
        cf_model = CollaborativeFilteringModel(config)
        interaction_matrix = cf_model.prepare_data(interactions_df)
        
        assert interaction_matrix.shape == (3, 3)  # 3 users, 3 items
        assert len(cf_model.user_to_idx) == 3
        assert len(cf_model.item_to_idx) == 3
        assert 0 in cf_model.user_to_idx
        assert 0 in cf_model.item_to_idx


class TestContentBasedModel:
    """Test content-based filtering functionality."""
    
    def test_content_model_init(self):
        """Test content model initialization."""
        config = {
            "model": {
                "content": {
                    "max_features": 100,
                    "min_df": 1,
                    "max_df": 0.8,
                    "ngram_range": [1, 2],
                    "stop_words": "english"
                }
            }
        }
        
        content_model = ContentBasedModel(config)
        assert content_model.config == config["model"]["content"]
        assert content_model.vectorizer is None
        assert content_model.tfidf_matrix is None
    
    def test_prepare_content_features(self):
        """Test content feature preparation."""
        config = {
            "model": {
                "content": {
                    "max_features": 100,
                    "min_df": 1,
                    "max_df": 0.8,
                    "ngram_range": [1, 2],
                    "stop_words": "english"
                }
            }
        }
        
        # Create sample products
        products_df = pd.DataFrame({
            "item_id": [0, 1, 2],
            "title": ["Smartphone Pro", "Laptop Deluxe", "Headphones Wireless"],
            "category": ["Electronics", "Electronics", "Electronics"],
            "tags": ["smart|tech|mobile", "computer|laptop|work", "audio|wireless|music"],
            "price": [299.99, 999.99, 149.99],
            "rating": [4.5, 4.8, 4.2]
        })
        
        content_model = ContentBasedModel(config)
        content_model.prepare_content_features(products_df)
        
        assert content_model.vectorizer is not None
        assert content_model.tfidf_matrix is not None
        assert content_model.tfidf_matrix.shape[0] == 3  # 3 products
        assert len(content_model.item_to_idx) == 3


class TestHybridSystem:
    """Test hybrid recommendation system."""
    
    def test_hybrid_system_init(self):
        """Test hybrid system initialization."""
        config = {
            "model": {
                "hybrid": {
                    "alpha": 0.7,
                    "min_interactions": 5
                },
                "cf": {
                    "algorithm": "lightfm",
                    "epochs": 10,
                    "learning_rate": 0.05,
                    "loss": "warp",
                    "num_components": 10,
                    "regularization": 0.01
                },
                "content": {
                    "max_features": 100,
                    "min_df": 1,
                    "max_df": 0.8,
                    "ngram_range": [1, 2],
                    "stop_words": "english"
                }
            }
        }
        
        hybrid_system = HybridRecommendationSystem(config)
        assert hybrid_system.alpha == 0.7
        assert hybrid_system.min_interactions == 5
        assert hybrid_system.cf_model is None
        assert hybrid_system.content_model is None
    
    def test_get_user_interactions(self):
        """Test getting user interactions."""
        config = {
            "model": {
                "hybrid": {
                    "alpha": 0.7,
                    "min_interactions": 5
                },
                "cf": {
                    "algorithm": "lightfm",
                    "epochs": 10,
                    "learning_rate": 0.05,
                    "loss": "warp",
                    "num_components": 10,
                    "regularization": 0.01
                },
                "content": {
                    "max_features": 100,
                    "min_df": 1,
                    "max_df": 0.8,
                    "ngram_range": [1, 2],
                    "stop_words": "english"
                }
            }
        }
        
        # Create sample interactions
        interactions_df = pd.DataFrame({
            "user_id": [0, 0, 0, 1, 1],
            "item_id": [0, 1, 2, 0, 3],
            "interaction_type": ["view", "purchase", "view", "view", "purchase"]
        })
        
        hybrid_system = HybridRecommendationSystem(config)
        hybrid_system.interactions_df = interactions_df
        
        user_interactions = hybrid_system.get_user_interactions(0)
        assert len(user_interactions) == 3
        assert 0 in user_interactions
        assert 1 in user_interactions
        assert 2 in user_interactions
        
        user_interactions = hybrid_system.get_user_interactions(1)
        assert len(user_interactions) == 2
        assert 0 in user_interactions
        assert 3 in user_interactions


class TestEvaluation:
    """Test evaluation functionality."""
    
    def test_evaluator_init(self):
        """Test evaluator initialization."""
        # Create sample data
        interactions_df = pd.DataFrame({
            "user_id": [0, 0, 1, 1, 2],
            "item_id": [0, 1, 0, 2, 1],
            "interaction_type": ["view", "purchase", "view", "view", "purchase"]
        })
        
        products_df = pd.DataFrame({
            "item_id": [0, 1, 2],
            "title": ["Item 0", "Item 1", "Item 2"],
            "category": ["A", "B", "A"],
            "tags": ["tag1", "tag2", "tag3"],
            "price": [10.0, 20.0, 30.0],
            "rating": [4.0, 4.5, 3.5]
        })
        
        evaluator = RecommendationEvaluator(interactions_df, products_df)
        assert evaluator.interactions_df is not None
        assert evaluator.products_df is not None
        assert evaluator.interaction_matrix is not None
    
    def test_precision_at_k(self):
        """Test precision@k calculation."""
        interactions_df = pd.DataFrame({
            "user_id": [0, 0, 1, 1],
            "item_id": [0, 1, 0, 2],
            "interaction_type": ["view", "purchase", "view", "view"]
        })
        
        products_df = pd.DataFrame({
            "item_id": [0, 1, 2],
            "title": ["Item 0", "Item 1", "Item 2"],
            "category": ["A", "B", "A"],
            "tags": ["tag1", "tag2", "tag3"],
            "price": [10.0, 20.0, 30.0],
            "rating": [4.0, 4.5, 3.5]
        })
        
        evaluator = RecommendationEvaluator(interactions_df, products_df)
        
        recommendations = [0, 1, 2]
        actual_items = [0, 1]
        
        precision_2 = evaluator.precision_at_k(recommendations, actual_items, 2)
        assert precision_2 == 1.0  # Both recommended items are in actual
        
        precision_3 = evaluator.precision_at_k(recommendations, actual_items, 3)
        assert precision_3 == 2/3  # 2 out of 3 recommended items are in actual
    
    def test_recall_at_k(self):
        """Test recall@k calculation."""
        interactions_df = pd.DataFrame({
            "user_id": [0, 0, 1, 1],
            "item_id": [0, 1, 0, 2],
            "interaction_type": ["view", "purchase", "view", "view"]
        })
        
        products_df = pd.DataFrame({
            "item_id": [0, 1, 2],
            "title": ["Item 0", "Item 1", "Item 2"],
            "category": ["A", "B", "A"],
            "tags": ["tag1", "tag2", "tag3"],
            "price": [10.0, 20.0, 30.0],
            "rating": [4.0, 4.5, 3.5]
        })
        
        evaluator = RecommendationEvaluator(interactions_df, products_df)
        
        recommendations = [0, 1]
        actual_items = [0, 1, 2]
        
        recall_2 = evaluator.recall_at_k(recommendations, actual_items, 2)
        assert recall_2 == 2/3  # 2 out of 3 actual items are recommended


class TestIntegration:
    """Integration tests."""
    
    def test_end_to_end_data_generation(self):
        """Test end-to-end data generation."""
        with tempfile.TemporaryDirectory() as temp_dir:
            config = {
                "data": {
                    "sample_size": 50,
                    "items_per_user": 5,
                    "categories": 3,
                    "tags_per_item": 2
                }
            }
            
            generator = DataGenerator(config)
            data_dir = Path(temp_dir)
            
            products_df, interactions_df = generator.generate_sample_data(data_dir)
            
            # Verify files were created
            assert (data_dir / "products.csv").exists()
            assert (data_dir / "interactions.csv").exists()
            assert (data_dir / "metadata.json").exists()
            
            # Verify data can be loaded
            loaded_products, loaded_interactions = load_data(data_dir)
            assert len(loaded_products) == len(products_df)
            assert len(loaded_interactions) == len(interactions_df)
    
    def test_model_save_load(self):
        """Test model saving and loading."""
        with tempfile.TemporaryDirectory() as temp_dir:
            config = {
                "model": {
                    "cf": {
                        "algorithm": "lightfm",
                        "epochs": 5,
                        "learning_rate": 0.05,
                        "loss": "warp",
                        "num_components": 5,
                        "regularization": 0.01
                    },
                    "content": {
                        "max_features": 50,
                        "min_df": 1,
                        "max_df": 0.8,
                        "ngram_range": [1, 2],
                        "stop_words": "english"
                    }
                }
            }
            
            # Create sample data
            products_df = pd.DataFrame({
                "item_id": list(range(10)),
                "title": [f"Item {i}" for i in range(10)],
                "category": ["Electronics"] * 10,
                "tags": ["tech|smart"] * 10,
                "price": [10.0] * 10,
                "rating": [4.0] * 10
            })
            
            interactions_df = pd.DataFrame({
                "user_id": [0, 0, 1, 1, 2, 2],
                "item_id": [0, 1, 0, 2, 1, 3],
                "interaction_type": ["view", "purchase", "view", "view", "purchase", "view"]
            })
            
            # Test CF model save/load
            cf_model = CollaborativeFilteringModel(config)
            interaction_matrix = cf_model.prepare_data(interactions_df)
            cf_model.train(interaction_matrix)
            
            model_dir = Path(temp_dir)
            cf_model.save_model(model_dir)
            
            # Load and verify
            new_cf_model = CollaborativeFilteringModel(config)
            new_cf_model.load_model(model_dir)
            
            assert new_cf_model.model is not None
            assert new_cf_model.user_to_idx == cf_model.user_to_idx
            assert new_cf_model.item_to_idx == cf_model.item_to_idx


if __name__ == "__main__":
    pytest.main([__file__])
