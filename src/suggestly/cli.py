"""CLI interface for Suggestly recommendation system."""

import json
from pathlib import Path
from typing import Optional

import click
import yaml
from suggestly.recommend import HybridRecommendationSystem


@click.group()
@click.version_option(version="0.1.0")
def cli():
    """Suggestly - Hybrid E-commerce Recommendation System CLI."""
    pass


@cli.command()
@click.option("--config", "-c", default="configs/config.yaml", help="Configuration file path")
@click.option("--output", "-o", default="data", help="Output directory for generated data")
def generate_data(config: str, output: str):
    """Generate sample data for testing."""
    click.echo("Generating sample data...")
    
    # Load config
    with open(config, "r") as f:
        config_dict = yaml.safe_load(f)
    
    # Generate data
    from suggestly.data_prep import DataGenerator
    
    data_dir = Path(output)
    generator = DataGenerator(config_dict)
    products_df, interactions_df = generator.generate_sample_data(data_dir)
    
    click.echo(f"✅ Generated {len(products_df)} products and {len(interactions_df)} interactions")
    click.echo(f"📁 Data saved to: {data_dir}")


@cli.command()
@click.option("--config", "-c", default="configs/config.yaml", help="Configuration file path")
@click.option("--data", "-d", default="data", help="Data directory")
@click.option("--models", "-m", default="models", help="Models output directory")
def train(config: str, data: str, models: str):
    """Train the hybrid recommendation models."""
    click.echo("Training hybrid recommendation models...")
    
    # Load config
    with open(config, "r") as f:
        config_dict = yaml.safe_load(f)
    
    # Initialize and train system
    data_dir = Path(data)
    model_dir = Path(models)
    
    hybrid_system = HybridRecommendationSystem(config_dict)
    
    # Train models
    click.echo("Training collaborative filtering model...")
    click.echo("Training content-based model...")
    
    metrics = hybrid_system.train_models(data_dir, model_dir)
    
    # Evaluate
    click.echo("Evaluating model...")
    eval_metrics = hybrid_system.evaluate_model()
    
    # Save system state
    hybrid_system.save_system_state(model_dir)
    
    click.echo("✅ Training completed!")
    click.echo(f"📊 Training metrics: {json.dumps(metrics, indent=2)}")
    click.echo(f"📈 Evaluation metrics: {json.dumps(eval_metrics, indent=2)}")
    click.echo(f"💾 Models saved to: {model_dir}")


@cli.command()
@click.option("--config", "-c", default="configs/config.yaml", help="Configuration file path")
@click.option("--models", "-m", default="models", help="Models directory")
@click.option("--data", "-d", default="data", help="Data directory")
@click.argument("user_id", type=int)
@click.option("--k", default=10, help="Number of recommendations")
def recommend(config: str, models: str, data: str, user_id: int, k: int):
    """Get recommendations for a user."""
    click.echo(f"Getting recommendations for user {user_id}...")
    
    # Load config
    with open(config, "r") as f:
        config_dict = yaml.safe_load(f)
    
    # Initialize system
    hybrid_system = HybridRecommendationSystem(config_dict)
    
    # Load models and data
    model_dir = Path(models)
    data_dir = Path(data)
    
    if not model_dir.exists():
        click.echo("❌ Models not found. Please run 'train' command first.")
        return
    
    if not data_dir.exists():
        click.echo("❌ Data not found. Please run 'generate-data' command first.")
        return
    
    hybrid_system.load_models(model_dir)
    hybrid_system.load_data(data_dir)
    
    # Get recommendations
    recommendations = hybrid_system.get_recommendations(user_id, k)
    
    if not recommendations:
        click.echo("❌ No recommendations found for this user.")
        return
    
    # Display recommendations
    click.echo(f"🎯 Recommendations for user {user_id} (method: {recommendations[0][2]}):")
    click.echo("=" * 60)
    
    for i, (item_id, score, method) in enumerate(recommendations, 1):
        item_info = hybrid_system.get_item_info(item_id)
        if item_info:
            click.echo(f"{i:2d}. {item_info['title']}")
            click.echo(f"    ID: {item_id} | Score: {score:.4f} | Category: {item_info['category']}")
            click.echo(f"    Price: ${item_info['price']} | Rating: {item_info['rating']}")
            click.echo()


@cli.command()
@click.option("--config", "-c", default="configs/config.yaml", help="Configuration file path")
@click.option("--models", "-m", default="models", help="Models directory")
@click.option("--data", "-d", default="data", help="Data directory")
@click.argument("item_id", type=int)
@click.option("--k", default=10, help="Number of similar items")
@click.option("--method", default="content", type=click.Choice(["content", "cf"]), help="Similarity method")
def similar(config: str, models: str, data: str, item_id: int, k: int, method: str):
    """Get similar items for an item."""
    click.echo(f"Getting similar items for item {item_id} using {method} method...")
    
    # Load config
    with open(config, "r") as f:
        config_dict = yaml.safe_load(f)
    
    # Initialize system
    hybrid_system = HybridRecommendationSystem(config_dict)
    
    # Load models and data
    model_dir = Path(models)
    data_dir = Path(data)
    
    if not model_dir.exists():
        click.echo("❌ Models not found. Please run 'train' command first.")
        return
    
    if not data_dir.exists():
        click.echo("❌ Data not found. Please run 'generate-data' command first.")
        return
    
    hybrid_system.load_models(model_dir)
    hybrid_system.load_data(data_dir)
    
    # Get item info
    item_info = hybrid_system.get_item_info(item_id)
    if not item_info:
        click.echo(f"❌ Item {item_id} not found.")
        return
    
    # Get similar items
    similar_items = hybrid_system.get_similar_items(item_id, k, method)
    
    if not similar_items:
        click.echo("❌ No similar items found.")
        return
    
    # Display similar items
    click.echo(f"🔍 Items similar to '{item_info['title']}' (method: {method}):")
    click.echo("=" * 60)
    
    for i, (similar_item_id, score) in enumerate(similar_items, 1):
        similar_item_info = hybrid_system.get_item_info(similar_item_id)
        if similar_item_info:
            click.echo(f"{i:2d}. {similar_item_info['title']}")
            click.echo(f"    ID: {similar_item_id} | Similarity: {score:.4f} | Category: {similar_item_info['category']}")
            click.echo(f"    Price: ${similar_item_info['price']} | Rating: {similar_item_info['rating']}")
            click.echo()


@cli.command()
@click.option("--config", "-c", default="configs/config.yaml", help="Configuration file path")
@click.option("--host", default="0.0.0.0", help="Host to bind to")
@click.option("--port", default=8000, help="Port to bind to")
@click.option("--workers", default=1, help="Number of workers")
def serve(config: str, host: str, port: int, workers: int):
    """Start the FastAPI server."""
    click.echo(f"Starting Suggestly API server on {host}:{port}")
    
    # Update config with CLI options
    with open(config, "r") as f:
        config_dict = yaml.safe_load(f)
    
    config_dict["api"]["host"] = host
    config_dict["api"]["port"] = port
    config_dict["api"]["workers"] = workers
    
    # Save updated config
    with open(config, "w") as f:
        yaml.dump(config_dict, f, default_flow_style=False)
    
    # Start server
    import uvicorn
    uvicorn.run(
        "suggestly.serve_api:app",
        host=host,
        port=port,
        workers=workers,
        reload=False
    )


@cli.command()
@click.option("--config", "-c", default="configs/config.yaml", help="Configuration file path")
@click.option("--models", "-m", default="models", help="Models directory")
@click.option("--data", "-d", default="data", help="Data directory")
def evaluate(config: str, models: str, data: str):
    """Evaluate the recommendation model."""
    click.echo("Evaluating recommendation model...")
    
    # Load config
    with open(config, "r") as f:
        config_dict = yaml.safe_load(f)
    
    # Initialize system
    hybrid_system = HybridRecommendationSystem(config_dict)
    
    # Load models and data
    model_dir = Path(models)
    data_dir = Path(data)
    
    if not model_dir.exists():
        click.echo("❌ Models not found. Please run 'train' command first.")
        return
    
    if not data_dir.exists():
        click.echo("❌ Data not found. Please run 'generate-data' command first.")
        return
    
    hybrid_system.load_models(model_dir)
    hybrid_system.load_data(data_dir)
    
    # Evaluate
    metrics = hybrid_system.evaluate_model()
    
    click.echo("✅ Evaluation completed!")
    click.echo("📊 Evaluation Results:")
    click.echo("=" * 40)
    
    for metric, value in metrics.items():
        click.echo(f"{metric}: {value:.4f}")
    
    click.echo()


@cli.command()
@click.option("--config", "-c", default="configs/config.yaml", help="Configuration file path")
def info(config: str):
    """Show system information and configuration."""
    click.echo("Suggestly System Information")
    click.echo("=" * 40)
    
    # Load and display config
    with open(config, "r") as f:
        config_dict = yaml.safe_load(f)
    
    click.echo(f"CF Algorithm: {config_dict['model']['cf']['algorithm']}")
    click.echo(f"CF Loss: {config_dict['model']['cf']['loss']}")
    click.echo(f"Hybrid Alpha: {config_dict['model']['hybrid']['alpha']}")
    click.echo(f"Min Interactions: {config_dict['model']['hybrid']['min_interactions']}")
    click.echo(f"API Host: {config_dict['api']['host']}")
    click.echo(f"API Port: {config_dict['api']['port']}")
    
    # Check if data and models exist
    data_dir = Path("data")
    model_dir = Path("models")
    
    click.echo("\nData Status:")
    click.echo(f"  Data directory: {'✅' if data_dir.exists() else '❌'}")
    click.echo(f"  Models directory: {'✅' if model_dir.exists() else '❌'}")
    
    if data_dir.exists():
        products_file = data_dir / "products.csv"
        interactions_file = data_dir / "interactions.csv"
        click.echo(f"  Products file: {'✅' if products_file.exists() else '❌'}")
        click.echo(f"  Interactions file: {'✅' if interactions_file.exists() else '❌'}")


if __name__ == "__main__":
    cli()
