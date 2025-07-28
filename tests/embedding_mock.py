"""
Mock embedding processor for testing

This processor provides a mock implementation for testing purposes
without requiring actual model downloads or GPU resources.
"""

import numpy as np
from pathlib import Path
from typing import List, Dict, Any

from ..oriane_extraction_sdk.config import SDKConfig
from ..oriane_extraction_sdk.utils import get_logger

logger = get_logger(__name__)


class MockEmbeddingProcessor:
    """Mock processor for embedding inference (for testing)"""
    
    def __init__(self, config: SDKConfig):
        self.config = config
        self.model = "mock_model"
        self.processor = "mock_processor"
        self.device = "mock_device"
        self.embedding_dim = config.embedding_dim

        logger.info(f"🧪 [embed] Mock embedding processor initialized with dimension {self.embedding_dim}")
    
    def encode_frames(self, frame_paths: List[Path]) -> List[List[float]]:
        """Generate mock embeddings for frames"""
        if not frame_paths:
            return []
        
        logger.info(f"🧪 [embed] Generating mock embeddings for {len(frame_paths)} frames")
        
        embeddings = []
        for frame_path in frame_paths:
            if frame_path.exists():
                # Generate deterministic mock embedding based on filename
                np.random.seed(hash(frame_path.name) % 2**32)
                if self.config.embedding_dim == 1024:
                    logger.warning("Using 1024-dimensional embeddings as required by model")
                embedding = np.random.randn(self.embedding_dim).tolist()
                embeddings.append(embedding)
        
        logger.info(f"✅ [embed] Generated {len(embeddings)} mock embeddings")
        return embeddings
    
    def encode_text(self, texts: List[str]) -> List[List[float]]:
        """Generate mock embeddings for text"""
        if not texts:
            return []
        
        embeddings = []
        for text in texts:
            # Generate deterministic mock embedding based on text hash
            np.random.seed(hash(text) % 2**32)
            if self.config.embedding_dim == 1024:
                logger.warning("Using 1024-dimensional embeddings as required by model")
            embedding = np.random.randn(self.embedding_dim).tolist()
            embeddings.append(embedding)
        
        return embeddings
    
    def compute_similarity(self, embedding1: List[float], embedding2: List[float]) -> float:
        """Compute mock similarity between embeddings"""
        try:
            emb1 = np.array(embedding1)
            emb2 = np.array(embedding2)
            similarity = np.dot(emb1, emb2) / (np.linalg.norm(emb1) * np.linalg.norm(emb2))
            return float(similarity)
        except Exception:
            return 0.0
    
    def search_similar_frames(
        self, 
        query_embedding: List[float], 
        frame_embeddings: List[List[float]], 
        top_k: int = 5
    ) -> List[tuple]:
        """Search for similar frames (mock implementation)"""
        similarities = []
        
        for idx, frame_embedding in enumerate(frame_embeddings):
            if frame_embedding is None:
                continue
            
            similarity = self.compute_similarity(query_embedding, frame_embedding)
            similarities.append((idx, similarity))
        
        similarities.sort(key=lambda x: x[1], reverse=True)
        return similarities[:top_k]
    
    def is_gpu_available(self) -> bool:
        """Mock GPU availability"""
        return True
    
    def get_model_info(self) -> Dict[str, Any]:
        """Get mock model info"""
        return {
            "model_name": "mock_model",
            "device": "mock_device",
            "device_type": "mock",
            "model_loaded": True,
            "mock": True
        }
    
    def get_embedding_dimension(self) -> int:
        """Get mock embedding dimension"""
        return self.embedding_dim
    
    def clear_cache(self) -> None:
        """Mock cache clearing"""
        logger.info("🧹 [embed] Mock cache cleared")
    
    def __del__(self):
        """Mock cleanup"""
        pass
