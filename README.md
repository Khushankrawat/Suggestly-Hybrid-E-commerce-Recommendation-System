# Suggestly - Hybrid E-commerce Recommendation System

A lightweight, hybrid recommendation system combining collaborative filtering, content-based filtering, and item-to-item similarity for e-commerce applications.

## Features

- **Hybrid Recommendations**: Combines collaborative filtering (LightFM) with content-based filtering (TF-IDF)
- **Cold Start Handling**: Graceful fallback for new users with insufficient interaction history
- **Multiple Interfaces**: CLI, FastAPI REST API, and programmatic Python API
- **Comprehensive Evaluation**: Precision@K, Recall@K, Coverage, Diversity, and Novelty metrics
- **Reproducible**: Well-documented, configurable, and testable implementation
- **Lightweight**: No heavy deep learning dependencies, optimized for speed and simplicity

## Architecture

### Recommendation Components

1. **Collaborative Filtering (CF)**
   - Uses LightFM with WARP loss for implicit feedback
   - Learns user and item embeddings
   - Handles user-item interaction patterns

2. **Content-Based Filtering**
   - TF-IDF vectorization of product titles and tags
   - FAISS index for fast similarity search
   - Cosine similarity for item recommendations

3. **Hybrid Blending**
   - Weighted combination: `final = α*CF + (1-α)*Content`
   - Configurable alpha parameter (default: 0.7)
   - Cold start fallback to content-based recommendations

4. **Item-to-Item Similarity**
   - Based on content features or CF embeddings
   - Fast nearest neighbor search

## How It Works

This section provides a detailed explanation of how the Suggestly recommendation system operates, from data generation to recommendation delivery.

### Data Generation and Preparation

The system starts by generating synthetic e-commerce data that mimics real-world patterns:

1. **Product Catalog Generation** (`data_prep.py`):
   - Creates products across 10 categories (Electronics, Clothing, Books, etc.)
   - Each product has a title, category, tags, price, and rating
   - Uses realistic templates and variations (e.g., "Smartphone Pro", "Premium Laptop")
   - Generates 2x more items than users for variety

2. **User Interaction Simulation**:
   - Creates user-item interactions with realistic patterns
   - Uses power law distribution for item popularity (some items are more popular)
   - Includes different interaction types: view (60%), add_to_cart (30%), purchase (10%)
   - Each user interacts with 5-40 items over the last 90 days

3. **Data Structure**:
   - **Products**: `item_id`, `title`, `category`, `tags`, `price`, `rating`
   - **Interactions**: `user_id`, `item_id`, `interaction_type`, `timestamp`, `rating`

### Model Training Pipeline

The system trains two complementary models in parallel:

#### Collaborative Filtering Model (`train_cf.py`)

1. **Data Preparation**:
   - Creates user-item interaction matrix using scipy sparse matrices
   - Maps user/item IDs to matrix indices for efficient computation
   - Assigns weights to interaction types: view=1, add_to_cart=2, purchase=3

2. **Model Training**:
   - Uses Implicit ALS (Alternating Least Squares) algorithm
   - Learns user and item embeddings in a shared latent space
   - Configurable parameters: factors (50), regularization (0.01), iterations (100)

3. **Model Output**:
   - User embeddings: represent user preferences in latent space
   - Item embeddings: represent item characteristics in latent space
   - Interaction matrix: sparse matrix for fast recommendation lookup

#### Content-Based Model (`build_content.py`)

1. **Feature Extraction**:
   - Combines product titles and tags into text content
   - Uses TF-IDF vectorization with configurable parameters
   - Creates vocabulary from all product text (max 1000 features)
   - Handles n-grams (1-2 words) and removes English stop words

2. **Similarity Index**:
   - Builds NearestNeighbors index using cosine similarity
   - Enables fast similarity search across all products
   - Uses brute force algorithm optimized for cosine similarity

3. **Model Output**:
   - TF-IDF matrix: sparse matrix of product features
   - Vectorizer: transforms text to numerical features
   - Similarity index: enables fast nearest neighbor search

### Hybrid Recommendation Engine (`recommend.py`)

The core recommendation logic combines both models intelligently:

#### Cold Start Handling

1. **User Cold Start Detection**:
   - Checks if user has fewer than 5 interactions (configurable)
   - Cold start users get content-based recommendations only
   - Uses user's interaction history to build content profile

2. **Content Profile Creation**:
   - Averages TF-IDF vectors of user's interacted items
   - Creates normalized user preference vector
   - Finds most similar items using cosine similarity

#### Hybrid Blending

For users with sufficient interaction history:

1. **Collaborative Filtering Recommendations**:
   - Uses trained ALS model to predict user preferences
   - Leverages user-item interaction patterns
   - Excludes already-seen items by default

2. **Content-Based Recommendations**:
   - Creates user content profile from interaction history
   - Finds items similar to user's preferences
   - Provides diversity and handles niche preferences

3. **Score Blending**:
   - Normalizes both recommendation scores to [0,1] range
   - Applies weighted combination: `final_score = α × CF_score + (1-α) × Content_score`
   - Default α = 0.7 (70% CF, 30% Content)
   - Ranks items by blended scores and returns top-K

#### Item-to-Item Similarity

Provides two methods for finding similar items:

1. **Content-Based Similarity**:
   - Uses TF-IDF features and cosine similarity
   - Fast nearest neighbor search
   - Good for finding items with similar descriptions/tags

2. **Collaborative Filtering Similarity**:
   - Uses learned item embeddings from ALS model
   - Based on co-occurrence patterns in user interactions
   - Good for finding items that users interact with similarly

### API and Interface Layer

The system provides multiple interfaces for different use cases:

#### FastAPI REST API (`serve_api.py`)

1. **Recommendation Endpoint** (`/recommend`):
   - Takes user_id and optional k parameter
   - Returns ranked list of recommended items with scores
   - Handles both cold start and regular users automatically

2. **Similarity Endpoint** (`/similar`):
   - Takes item_id, k, and method (content/cf)
   - Returns similar items using specified method
   - Useful for "customers who viewed this also viewed" features

3. **Item Information** (`/item/{item_id}`):
   - Returns detailed product information
   - Includes title, category, tags, price, rating

4. **System Status** (`/status`):
   - Returns system health and statistics
   - Shows number of users, items, interactions

5. **Evaluation** (`/evaluate`):
   - Runs model evaluation metrics
   - Returns precision, recall, coverage, diversity scores

#### Command Line Interface (`cli.py`)

Provides convenient commands for:
- Data generation: `generate-data`
- Model training: `train`
- Getting recommendations: `recommend <user_id>`
- Finding similar items: `similar <item_id>`
- Starting API server: `serve`

#### Python API

Direct programmatic access for integration:
```python
system = HybridRecommendationSystem(config)
system.load_models(model_dir)
system.load_data(data_dir)
recommendations = system.get_recommendations(user_id=123, k=10)
```

### Evaluation and Metrics (`evaluation.py`)

The system provides comprehensive evaluation beyond basic accuracy:

1. **Precision@K**: Fraction of recommended items that are relevant
2. **Recall@K**: Fraction of relevant items that are recommended  
3. **Coverage**: Fraction of catalog items that can be recommended
4. **Diversity**: Intra-list diversity based on categories
5. **Novelty**: Tendency to recommend less popular items

### Performance Optimizations

1. **Sparse Matrices**: Uses scipy sparse matrices for memory efficiency
2. **FAISS Integration**: Fast similarity search for large-scale deployment
3. **Caching**: Model loading and data structures cached in memory
4. **Batch Processing**: Efficient batch operations for training and inference
5. **Configurable Parameters**: Easy tuning for different dataset sizes

### Scalability Considerations

- **Memory Usage**: Optimized for 10K-100K users and items
- **Training Time**: CF model trains in minutes, content model in seconds
- **Inference Speed**: Sub-millisecond recommendation generation
- **Horizontal Scaling**: Stateless API design enables load balancing

This architecture provides a robust, production-ready recommendation system that combines the strengths of collaborative and content-based filtering while handling real-world challenges like cold start problems and scalability requirements.

## Installation

### Prerequisites

- Python 3.11+
- Poetry (for dependency management)

### Setup

```bash
# Clone the repository
git clone <repository-url>
cd product_recommendation_system

# Install dependencies
make install
# or
poetry install

# Generate sample data
make data

# Train models
make train

# Start API server
make serve
```

## Quick Start

### Using Make Commands

```bash
# Complete pipeline
make pipeline

# Individual steps
make data        # Generate sample data
make train       # Train models
make serve       # Start API server
make test        # Run tests
```

### Using CLI

```bash
# Generate sample data
poetry run python -m suggestly.cli generate-data

# Train models
poetry run python -m suggestly.cli train

# Get recommendations for a user
poetry run python -m suggestly.cli recommend 123 --k 10

# Find similar items
poetry run python -m suggestly.cli similar 456 --k 5 --method content

# Start API server
poetry run python -m suggestly.cli serve
```

### Using Python API

```python
import yaml
from suggestly.recommend import HybridRecommendationSystem

# Load configuration
with open("configs/config.yaml", "r") as f:
    config = yaml.safe_load(f)

# Initialize system
system = HybridRecommendationSystem(config)

# Load models and data
system.load_models(Path("models"))
system.load_data(Path("data"))

# Get recommendations
recommendations = system.get_recommendations(user_id=123, k=10)
for item_id, score, method in recommendations:
    print(f"Item {item_id}: {score:.4f} ({method})")
```

## API Endpoints

The FastAPI server provides the following endpoints:

### GET `/recommend`
Get recommendations for a user.

**Parameters:**
- `user_id` (int): User ID to get recommendations for
- `k` (int, optional): Number of recommendations (default: 10, max: 50)

**Example:**
```bash
curl "http://localhost:8000/recommend?user_id=123&k=10"
```

### GET `/similar`
Get similar items for an item.

**Parameters:**
- `item_id` (int): Item ID to find similar items for
- `k` (int, optional): Number of similar items (default: 10, max: 50)
- `method` (str, optional): Method to use - "content" or "cf" (default: "content")

**Example:**
```bash
curl "http://localhost:8000/similar?item_id=456&k=5&method=content"
```

### GET `/item/{item_id}`
Get information about a specific item.

**Example:**
```bash
curl "http://localhost:8000/item/456"
```

### GET `/status`
Get system status and statistics.

**Example:**
```bash
curl "http://localhost:8000/status"
```

### GET `/evaluate`
Evaluate the recommendation model.

**Example:**
```bash
curl "http://localhost:8000/evaluate"
```

## Configuration

The system is configured via `configs/config.yaml`:

```yaml
# Model Configuration
model:
  cf:
    algorithm: "lightfm"
    epochs: 100
    learning_rate: 0.05
    loss: "warp"
    num_components: 50
    regularization: 0.01
  
  content:
    max_features: 1000
    min_df: 2
    max_df: 0.8
    ngram_range: [1, 2]
    stop_words: "english"
  
  hybrid:
    alpha: 0.7  # Weight for CF (1-alpha for content)
    min_interactions: 5  # Minimum user interactions for CF
  
  item_similarity:
    method: "content"
    n_neighbors: 20

# Data Configuration
data:
  sample_size: 10000
  items_per_user: 20
  categories: 10
  tags_per_item: 5

# API Configuration
api:
  host: "0.0.0.0"
  port: 8000
  workers: 1
```

## Evaluation Metrics

The system provides comprehensive evaluation metrics:

- **Precision@K**: Fraction of recommended items that are relevant
- **Recall@K**: Fraction of relevant items that are recommended
- **Coverage**: Fraction of catalog items that can be recommended
- **Diversity**: Intra-list diversity based on categories
- **Novelty**: Tendency to recommend less popular items

### Running Evaluation

```bash
# Using CLI
poetry run python -m suggestly.cli evaluate

# Using Python
from suggestly.evaluation import evaluate_recommendation_system
metrics = evaluate_recommendation_system(system, interactions_df, products_df, Path("artifacts"))
```

## Testing

Run the comprehensive test suite:

```bash
# Run all tests
make test

# Run specific test file
poetry run pytest tests/test_suggestly.py -v

# Run with coverage
poetry run pytest tests/ --cov=src --cov-report=html
```

## Jupyter Notebooks

Explore the system using the provided notebooks:

```bash
# Start Jupyter
poetry run jupyter notebook notebooks/

# Or use specific notebooks
poetry run jupyter notebook notebooks/01_eda.ipynb
poetry run jupyter notebook notebooks/02_evaluation.ipynb
```

## Development

### Code Quality

```bash
# Format code
make format

# Lint code
make lint

# Type checking
make type-check

# All quality checks
make format && make lint && make type-check
```

### Project Structure

```
suggestly/
├── src/suggestly/           # Main source code
│   ├── data_prep.py         # Data generation and preparation
│   ├── train_cf.py          # Collaborative filtering model
│   ├── build_content.py     # Content-based filtering model
│   ├── recommend.py         # Hybrid recommendation system
│   ├── serve_api.py         # FastAPI server
│   ├── cli.py               # Command-line interface
│   └── evaluation.py        # Evaluation metrics
├── configs/                 # Configuration files
├── tests/                   # Test suite
├── notebooks/               # Jupyter notebooks
├── data/                    # Generated sample data
├── models/                  # Trained models
└── artifacts/               # Evaluation reports
```

## Model Selection Rationale

### Why LightFM over Implicit ALS?

**LightFM** was chosen over Implicit ALS for the following reasons:

1. **Hybrid Capabilities**: LightFM natively supports both collaborative and content-based features
2. **WARP Loss**: Better suited for implicit feedback scenarios common in e-commerce
3. **Flexibility**: Easier to extend with additional features in the future
4. **Performance**: Competitive performance with better interpretability
5. **Documentation**: More comprehensive documentation and examples

### Why TF-IDF over Word Embeddings?

**TF-IDF** was chosen over word embeddings (Word2Vec, GloVe) because:

1. **Simplicity**: No need for pre-trained models or additional training
2. **Interpretability**: Easy to understand and debug
3. **Speed**: Faster inference and lower memory requirements
4. **Domain Independence**: Works well across different product categories
5. **Transparency**: Clear feature importance for recommendations

## Differences from Referenced Repository

This implementation differs from typical recommendation system repositories in several key ways:

1. **Hybrid Architecture**: Combines multiple recommendation approaches rather than focusing on a single method
2. **Lightweight Design**: Avoids heavy deep learning frameworks, focusing on interpretable models
3. **Production Ready**: Includes comprehensive testing, API, CLI, and evaluation frameworks
4. **Configurable**: YAML-based configuration for easy experimentation
5. **Documentation**: Extensive documentation and examples for educational purposes
6. **Evaluation Focus**: Comprehensive evaluation metrics beyond basic accuracy measures

## Performance Considerations

- **Memory Usage**: Optimized for datasets with 10K-100K users and items
- **Training Time**: CF model trains in minutes, content model in seconds
- **Inference Speed**: Sub-millisecond recommendation generation
- **Scalability**: FAISS index enables fast similarity search at scale

## Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request


## Acknowledgments

- LightFM team for the excellent recommendation framework
- FAISS team for fast similarity search capabilities
- FastAPI team for the modern web framework
- The open-source community for inspiration and tools

---

**Suggestly** - Making recommendations simple, fast, and effective!
