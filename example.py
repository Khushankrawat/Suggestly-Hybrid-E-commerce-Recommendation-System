#!/usr/bin/env python3
"""Example usage of Suggestly recommendation system."""

import sys
from pathlib import Path

# Add src to path for development
sys.path.append(str(Path(__file__).parent / "src"))

import yaml
from suggestly.recommend import HybridRecommendationSystem


def main():
    """Demonstrate Suggestly recommendation system."""
    print("🎯 Suggestly Recommendation System Demo")
    print("=" * 50)
    
    # Load configuration
    config_path = Path("configs/config.yaml")
    if not config_path.exists():
        print("❌ Configuration file not found. Please run setup first.")
        return
    
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)
    
    # Initialize system
    system = HybridRecommendationSystem(config)
    
    # Check if data and models exist
    data_dir = Path("data")
    model_dir = Path("models")
    
    if not data_dir.exists():
        print("❌ Data directory not found. Please run 'make data' first.")
        return
    
    if not model_dir.exists():
        print("❌ Models directory not found. Please run 'make train' first.")
        return
    
    # Load models and data
    print("📊 Loading models and data...")
    system.load_models(model_dir)
    system.load_data(data_dir)
    
    print("✅ System loaded successfully!")
    print(f"   Products: {len(system.products_df)}")
    print(f"   Interactions: {len(system.interactions_df)}")
    print(f"   Alpha (CF weight): {system.alpha}")
    
    # Demo recommendations
    print("\n🔍 Getting recommendations for user 0...")
    recommendations = system.get_recommendations(user_id=0, k=5)
    
    if recommendations:
        print(f"   Method: {recommendations[0][2]}")
        print("   Top recommendations:")
        for i, (item_id, score, method) in enumerate(recommendations, 1):
            item_info = system.get_item_info(item_id)
            if item_info:
                print(f"   {i}. {item_info['title']} (ID: {item_id}, Score: {score:.4f})")
    else:
        print("   No recommendations found.")
    
    # Demo similar items
    print("\n🔗 Finding similar items for item 0...")
    similar_items = system.get_similar_items(item_id=0, k=3, method="content")
    
    if similar_items:
        item_info = system.get_item_info(0)
        if item_info:
            print(f"   Similar to: {item_info['title']}")
            print("   Similar items:")
            for i, (similar_item_id, score) in enumerate(similar_items, 1):
                similar_info = system.get_item_info(similar_item_id)
                if similar_info:
                    print(f"   {i}. {similar_info['title']} (ID: {similar_item_id}, Similarity: {score:.4f})")
    else:
        print("   No similar items found.")
    
    # Demo evaluation
    print("\n📈 Running quick evaluation...")
    try:
        metrics = system.evaluate_model(test_split=0.1)
        print("   Evaluation metrics:")
        for metric, value in metrics.items():
            print(f"   {metric}: {value:.4f}")
    except Exception as e:
        print(f"   Evaluation failed: {e}")
    
    print("\n✅ Demo completed!")
    print("\nNext steps:")
    print("   • Run 'make serve' to start the API server")
    print("   • Use CLI: poetry run python -m suggestly.cli recommend 0")
    print("   • Check notebooks: jupyter notebook notebooks/")


if __name__ == "__main__":
    main()
