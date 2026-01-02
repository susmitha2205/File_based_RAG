"""
Text chunking module
Implements intelligent chunking with overlap
"""

import re
import hashlib
from pathlib import Path
from typing import List, Dict, Any
import logging

from utils import setup_logger

logger = setup_logger(__name__)


class TextChunker:
    """Chunk text intelligently with overlap"""
    
    def __init__(self, chunk_size: int = 1000, chunk_overlap: int = 200):
        """
        Initialize chunker
        
        Args:
            chunk_size: Target size for chunks (characters)
            chunk_overlap: Overlap between chunks (characters)
        """
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        
        logger.info(f"TextChunker initialized: size={chunk_size}, overlap={chunk_overlap}")
    
    def chunk_text(self, text: str, source_file: str) -> List[Dict[str, Any]]:
        """
        Chunk text with intelligent splitting
        
        Args:
            text: Text to chunk
            source_file: Source file path
            
        Returns:
            List of chunk dictionaries
        """
        if not text or not text.strip():
            logger.warning(f"Empty text provided from {source_file}")
            return []
        
        # Clean text first
        text = self._clean_text(text)
        
        if len(text) <= self.chunk_size:
            # Text is small enough, return as single chunk
            return [{
                "chunk_id": self._generate_chunk_id(text, source_file, 0),
                "text": text,
                "source": Path(source_file).name,
                "source_path": source_file,
                "chunk_index": 0,
                "total_chunks": 1,
                "char_count": len(text)
            }]
        
        # Split into chunks
        chunks = []
        start = 0
        chunk_index = 0
        
        while start < len(text):
            # Calculate end position
            end = start + self.chunk_size
            
            # If not at the end, try to break at sentence or paragraph
            if end < len(text):
                # Look for paragraph break
                para_break = text.rfind('\n\n', start, end)
                if para_break > start + self.chunk_size // 2:
                    end = para_break + 2
                else:
                    # Look for sentence break
                    sentence_breaks = ['. ', '! ', '? ', '.\n', '!\n', '?\n']
                    for delimiter in sentence_breaks:
                        pos = text.rfind(delimiter, start, end)
                        if pos > start + self.chunk_size // 2:
                            end = pos + len(delimiter)
                            break
            
            # Extract chunk
            chunk_text = text[start:end].strip()
            
            if chunk_text:
                chunks.append({
                    "chunk_id": self._generate_chunk_id(chunk_text, source_file, chunk_index),
                    "text": chunk_text,
                    "source": Path(source_file).name,
                    "source_path": source_file,
                    "chunk_index": chunk_index,
                    "total_chunks": -1,  # Will update after
                    "char_count": len(chunk_text)
                })
                chunk_index += 1
            
            # Move start position with overlap
            start = end - self.chunk_overlap
            
            # Avoid infinite loop
            if start >= len(text) - self.chunk_overlap:
                break
        
        # Update total chunks count
        for chunk in chunks:
            chunk["total_chunks"] = len(chunks)
        
        logger.debug(f"Created {len(chunks)} chunks from {Path(source_file).name}")
        
        return chunks
    
    def _clean_text(self, text: str) -> str:
        """Clean and normalize text"""
        # Remove excessive whitespace
        text = re.sub(r' +', ' ', text)
        
        # Normalize line breaks (keep paragraph structure)
        text = re.sub(r'\n{3,}', '\n\n', text)
        
        # Remove non-printable characters except newlines and tabs
        text = ''.join(
            char for char in text 
            if char.isprintable() or char in '\n\t'
        )
        
        return text.strip()
    
    def _generate_chunk_id(self, text: str, source_file: str, index: int) -> str:
        """Generate unique ID for chunk"""
        content = f"{Path(source_file).name}_{index}_{text[:100]}"
        return hashlib.md5(content.encode()).hexdigest()[:16]
    
    def get_chunk_stats(self, chunks: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Get statistics about chunks"""
        if not chunks:
            return {"total": 0}
        
        char_counts = [c["char_count"] for c in chunks]
        
        return {
            "total": len(chunks),
            "avg_size": sum(char_counts) / len(char_counts),
            "min_size": min(char_counts),
            "max_size": max(char_counts),
            "total_chars": sum(char_counts)
        }