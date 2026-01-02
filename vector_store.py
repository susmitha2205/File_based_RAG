"""
Vector store module using FAISS
Handles embeddings and vector search
"""

import os
import pickle
from pathlib import Path
from typing import List, Dict, Any, Optional
import logging

import numpy as np
import faiss
from sentence_transformers import SentenceTransformer

from utils import setup_logger

logger = setup_logger(__name__)


class VectorStore:
    """Vector store using FAISS for similarity search"""
    
    def __init__(self, 
                 index_dir: str = "./index",
                 model_name: str = "all-MiniLM-L6-v2"):
        """
        Initialize vector store
        
        Args:
            index_dir: Directory to store index
            model_name: Sentence transformer model name
        """
        self.index_dir = Path(index_dir)
        self.index_dir.mkdir(parents=True, exist_ok=True)
        
        self.model_name = model_name
        logger.info(f"Loading embedding model: {model_name}")
        self.embedder = SentenceTransformer(model_name)
        
        self.chunks = []
        self.embeddings = None
        self.index = None
        
        logger.info("VectorStore initialized")
    
    def index_chunks(self, chunks: List[Dict[str, Any]]):
        """
        Index chunks for vector search
        
        Args:
            chunks: List of chunk dictionaries
        """
        if not chunks:
            logger.warning("No chunks to index")
            return
        
        logger.info(f"Indexing {len(chunks)} chunks...")
        
        self.chunks = chunks
        
        # Extract text for embedding
        texts = [chunk["text"] for chunk in chunks]
        
        # Generate embeddings
        logger.info("Generating embeddings...")
        self.embeddings = self.embedder.encode(
            texts,
            show_progress_bar=True,
            convert_to_numpy=True,
            batch_size=32
        )
        
        # Build FAISS index
        logger.info("Building FAISS index...")
        dimension = self.embeddings.shape[1]
        
        # Use Inner Product for cosine similarity
        self.index = faiss.IndexFlatIP(dimension)
        
        # Normalize embeddings for cosine similarity
        faiss.normalize_L2(self.embeddings)
        
        # Add to index
        self.index.add(self.embeddings)
        
        logger.info("[OK] Indexed {len(chunks)} chunks")
        
        # Save index
        self.save_index()
    
    def search(self, 
               query: str, 
               top_k: int = 5) -> List[Dict[str, Any]]:
        """
        Search for similar chunks
        
        Args:
            query: Search query
            top_k: Number of results to return
            
        Returns:
            List of chunks with scores
        """
        if not self.index or not self.chunks:
            logger.warning("Index not loaded")
            return []
        
        # Generate query embedding
        query_embedding = self.embedder.encode(
            [query],
            convert_to_numpy=True
        )
        
        # Normalize for cosine similarity
        faiss.normalize_L2(query_embedding)
        
        # Search
        k = min(top_k, len(self.chunks))
        scores, indices = self.index.search(query_embedding, k)
        
        # Prepare results
        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < len(self.chunks):
                chunk = self.chunks[idx].copy()
                chunk["score"] = float(score)
                results.append(chunk)
        
        logger.debug(f"Vector search returned {len(results)} results")
        
        return results
    
    def save_index(self):
        """Save index to disk"""
        logger.info(f"Saving index to {self.index_dir}")
        
        try:
            # Save FAISS index
            if self.index is not None:
                faiss.write_index(
                    self.index,
                    str(self.index_dir / "faiss.index")
                )
            
            # Save chunks and embeddings
            data = {
                "chunks": self.chunks,
                "embeddings": self.embeddings,
                "model_name": self.model_name
            }
            
            with open(self.index_dir / "data.pkl", "wb") as f:
                pickle.dump(data, f)
            
            logger.info("✓ Index saved successfully")
            
        except Exception as e:
            logger.error(f"Failed to save index: {str(e)}")
    
    def load_index(self) -> bool:
        """
        Load index from disk
        
        Returns:
            True if successful, False otherwise
        """
        try:
            logger.info(f"Loading index from {self.index_dir}")
            
            # Load FAISS index
            index_path = self.index_dir / "faiss.index"
            if index_path.exists():
                self.index = faiss.read_index(str(index_path))
            else:
                logger.warning("FAISS index file not found")
                return False
            
            # Load chunks and embeddings
            data_path = self.index_dir / "data.pkl"
            if data_path.exists():
                with open(data_path, "rb") as f:
                    data = pickle.load(f)
                
                self.chunks = data["chunks"]
                self.embeddings = data["embeddings"]
                
                # Verify model match
                if data.get("model_name") != self.model_name:
                    logger.warning(
                        f"Model mismatch: saved={data.get('model_name')}, "
                        f"current={self.model_name}"
                    )
                
                logger.info(f"✓ Loaded {len(self.chunks)} chunks")
                return True
            else:
                logger.warning("Data file not found")
                return False
                
        except Exception as e:
            logger.error(f"Failed to load index: {str(e)}")
            return False
    
    def index_exists(self) -> bool:
        """Check if index exists on disk"""
        index_path = self.index_dir / "faiss.index"
        data_path = self.index_dir / "data.pkl"
        return index_path.exists() and data_path.exists()
    
    def get_stats(self) -> Dict[str, Any]:
        """Get statistics about the index"""
        return {
            "total_chunks": len(self.chunks),
            "embedding_dimension": self.embeddings.shape[1] if self.embeddings is not None else 0,
            "model_name": self.model_name,
            "index_exists": self.index is not None
        }