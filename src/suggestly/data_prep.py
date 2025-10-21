"""Data preparation and sample data generation for Suggestly."""

import json
import random
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from tqdm import tqdm


class DataGenerator:
    """Generate synthetic e-commerce data for testing and development."""
    
    def __init__(self, config: Dict) -> None:
        """Initialize data generator with configuration."""
        self.config = config
        self.data_config = config["data"]
        
        # Product categories and their characteristics
        self.categories = [
            "Electronics", "Clothing", "Books", "Home & Garden", "Sports",
            "Beauty", "Toys", "Automotive", "Health", "Food & Beverage"
        ]
        
        # Sample product titles and tags by category
        self.category_templates = {
            "Electronics": {
                "titles": ["Smartphone", "Laptop", "Headphones", "Camera", "Tablet"],
                "tags": ["wireless", "bluetooth", "smart", "digital", "tech"]
            },
            "Clothing": {
                "titles": ["T-Shirt", "Jeans", "Dress", "Jacket", "Sneakers"],
                "tags": ["casual", "comfortable", "stylish", "fashion", "cotton"]
            },
            "Books": {
                "titles": ["Novel", "Biography", "Cookbook", "Textbook", "Comic"],
                "tags": ["fiction", "educational", "inspirational", "classic", "bestseller"]
            },
            "Home & Garden": {
                "titles": ["Furniture", "Decor", "Tool", "Plant", "Kitchen"],
                "tags": ["modern", "durable", "eco-friendly", "handmade", "vintage"]
            },
            "Sports": {
                "titles": ["Equipment", "Gear", "Apparel", "Accessory", "Training"],
                "tags": ["professional", "outdoor", "fitness", "athletic", "performance"]
            }
        }
    
    def generate_products(self, n_items: int) -> pd.DataFrame:
        """Generate synthetic product catalog."""
        products = []
        
        for item_id in tqdm(range(n_items), desc="Generating products"):
            category = random.choice(self.categories)
            template = self.category_templates.get(category, {
                "titles": ["Product"],
                "tags": ["quality", "popular"]
            })
            
            # Generate title with variations
            base_title = random.choice(template["titles"])
            title_variations = [
                f"{base_title} Pro",
                f"Premium {base_title}",
                f"{base_title} Deluxe",
                f"Advanced {base_title}",
                f"{base_title} Edition"
            ]
            title = random.choice(title_variations)
            
            # Generate tags
            n_tags = random.randint(2, self.data_config["tags_per_item"])
            tags = random.sample(template["tags"], min(n_tags, len(template["tags"])))
            
            # Add some random tags
            all_tags = ["new", "sale", "limited", "exclusive", "trending", "popular"]
            additional_tags = random.sample(all_tags, random.randint(0, 2))
            tags.extend(additional_tags)
            
            products.append({
                "item_id": item_id,
                "title": title,
                "category": category,
                "tags": "|".join(tags),
                "price": round(random.uniform(10, 500), 2),
                "rating": round(random.uniform(3.0, 5.0), 1)
            })
        
        return pd.DataFrame(products)
    
    def generate_interactions(self, products: pd.DataFrame, n_users: int) -> pd.DataFrame:
        """Generate synthetic user-item interactions."""
        interactions = []
        n_items = len(products)
        
        for user_id in tqdm(range(n_users), desc="Generating interactions"):
            # Each user interacts with a random number of items
            n_interactions = random.randint(5, self.data_config["items_per_user"] * 2)
            
            # Sample items with some bias towards popular items
            item_weights = np.random.power(0.5, n_items)  # Power law distribution
            item_weights = item_weights / item_weights.sum()
            
            selected_items = np.random.choice(
                n_items, 
                size=min(n_interactions, n_items), 
                replace=False,
                p=item_weights
            )
            
            for item_id in selected_items:
                # Generate interaction type (view, add_to_cart, purchase)
                interaction_types = ["view", "add_to_cart", "purchase"]
                weights = [0.6, 0.3, 0.1]  # Most interactions are views
                interaction_type = np.random.choice(interaction_types, p=weights)
                
                # Generate timestamp (last 90 days)
                days_ago = random.randint(0, 90)
                timestamp = pd.Timestamp.now() - pd.Timedelta(days=days_ago)
                
                interactions.append({
                    "user_id": user_id,
                    "item_id": item_id,
                    "interaction_type": interaction_type,
                    "timestamp": timestamp,
                    "rating": random.randint(1, 5) if interaction_type == "purchase" else None
                })
        
        return pd.DataFrame(interactions)
    
    def generate_sample_data(self, output_dir: Path) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """Generate complete sample dataset."""
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # Calculate number of items based on users
        n_users = self.data_config["sample_size"]
        n_items = n_users * 2  # More items than users for variety
        
        print(f"Generating data for {n_users} users and {n_items} items...")
        
        # Generate products
        products_df = self.generate_products(n_items)
        products_df.to_csv(output_dir / "products.csv", index=False)
        
        # Generate interactions
        interactions_df = self.generate_interactions(products_df, n_users)
        interactions_df.to_csv(output_dir / "interactions.csv", index=False)
        
        # Save metadata
        metadata = {
            "n_users": n_users,
            "n_items": n_items,
            "n_interactions": len(interactions_df),
            "categories": self.categories,
            "generated_at": pd.Timestamp.now().isoformat()
        }
        
        with open(output_dir / "metadata.json", "w") as f:
            json.dump(metadata, f, indent=2)
        
        print(f"Generated {len(products_df)} products and {len(interactions_df)} interactions")
        return products_df, interactions_df


def load_data(data_dir: Path) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Load the generated sample data."""
    products_df = pd.read_csv(data_dir / "products.csv")
    interactions_df = pd.read_csv(data_dir / "interactions.csv")
    
    # Convert timestamp column
    interactions_df["timestamp"] = pd.to_datetime(interactions_df["timestamp"])
    
    return products_df, interactions_df


def prepare_interaction_matrix(interactions_df: pd.DataFrame) -> Tuple[np.ndarray, Dict, Dict]:
    """Prepare interaction matrix for collaborative filtering."""
    # Create user and item mappings
    unique_users = sorted(interactions_df["user_id"].unique())
    unique_items = sorted(interactions_df["item_id"].unique())
    
    user_to_idx = {user_id: idx for idx, user_id in enumerate(unique_users)}
    item_to_idx = {item_id: idx for idx, item_id in enumerate(unique_items)}
    
    # Create interaction matrix (binary for now)
    n_users = len(unique_users)
    n_items = len(unique_items)
    interaction_matrix = np.zeros((n_users, n_items))
    
    for _, row in interactions_df.iterrows():
        user_idx = user_to_idx[row["user_id"]]
        item_idx = item_to_idx[row["item_id"]]
        interaction_matrix[user_idx, item_idx] = 1
    
    return interaction_matrix, user_to_idx, item_to_idx


if __name__ == "__main__":
    import yaml
    
    # Load config
    with open("configs/config.yaml", "r") as f:
        config = yaml.safe_load(f)
    
    # Generate sample data
    data_dir = Path("data")
    generator = DataGenerator(config)
    products_df, interactions_df = generator.generate_sample_data(data_dir)
    
    print("Sample data generation completed!")
