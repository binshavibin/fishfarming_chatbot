import os
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# API Configuration
GROQ_API_KEY = os.getenv("GROQ_API_KEY")

# Document Configuration
DOCUMENTS_DIR = "data"
VECTOR_DB_DIR = "db"
IMAGES_DIR = "images"
IMAGE_INDEX_FILE = "images/index.json"
MIN_IMAGE_WIDTH = 120
MIN_IMAGE_HEIGHT = 120
MAX_IMAGES_PER_ANSWER = 4

# Chunking Configuration
CHUNK_SIZE = 1000  # Number of characters per chunk
CHUNK_OVERLAP = 200  # Overlap between chunks

# Retrieval Configuration
NUM_RETRIEVED_DOCS = 5  # Number of document chunks to retrieve

# LLM Configuration
TEMPERATURE = 0.3  # Slightly higher = more descriptive answers
MODEL_NAME = "llama-3.3-70b-versatile"

# Embedding model (local; Groq has no embeddings API)
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
