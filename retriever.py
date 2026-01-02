"""
Retrieval module with hybrid search and guardrails
Combines vector search with BM25 keyword search
"""

import re
from typing import List, Dict, Any, Set
import logging

from rank_bm25 import BM25Okapi
import nltk
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords

from vector_store import VectorStore
from utils import setup_logger

logger = setup_logger(__name__)

# Download required NLTK data
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt', quiet=True)

try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords', quiet=True)


class HybridRetriever:
    """Hybrid retriever with vector and keyword search plus guardrails"""
    
    def __init__(self, vector_store: VectorStore):
        """
        Initialize retriever
        
        Args:
            vector_store: VectorStore instance
        """
        self.vector_store = vector_store
        self.bm25 = None
        self.tokenized_corpus = []
        self.stop_words = set(stopwords.words('english'))
        
        # Prompt injection patterns
        self.injection_patterns = [
            r"ignore (previous|all) (instructions|prompts)",
            r"disregard (previous|all) (instructions|prompts)",
            r"forget (everything|all instructions)",
            r"you are now",
            r"new (instructions|role|system)",
            r"system:?\s*you",
            r"override (previous|system)",
        ]
        self.compiled_patterns = [
            re.compile(p, re.IGNORECASE) 
            for p in self.injection_patterns
        ]
        
        logger.info("HybridRetriever initialized")
    
    def _build_bm25_index(self):
        """Build BM25 index from chunks"""
        if not self.vector_store.chunks:
            logger.warning("No chunks available for BM25 index")
            return
        
        logger.debug("Building BM25 index...")
        
        # Tokenize corpus
        self.tokenized_corpus = []
        for chunk in self.vector_store.chunks:
            tokens = [
                word.lower() 
                for word in word_tokenize(chunk["text"])
                if word.lower() not in self.stop_words and word.isalnum()
            ]
            self.tokenized_corpus.append(tokens)
        
        # Build BM25
        self.bm25 = BM25Okapi(self.tokenized_corpus)
        logger.debug("BM25 index built")
    
    def retrieve(self,
                 query: str,
                 top_k: int = 5,
                 min_score: float = 0.3,
                 vector_weight: float = 0.7) -> List[Dict[str, Any]]:
        """
        Retrieve relevant chunks using hybrid search
        
        Args:
            query: Search query
            top_k: Number of results
            min_score: Minimum relevance score
            vector_weight: Weight for vector search (0-1)
            
        Returns:
            List of relevant chunks with scores
        """
        # Safety check on query
        if not self._is_safe_query(query):
            logger.warning("Potentially unsafe query detected")
            return []
        
        # Build BM25 index if needed
        if self.bm25 is None:
            self._build_bm25_index()
        
        # Vector search
        vector_results = self.vector_store.search(query, top_k=top_k * 2)
        
        # BM25 search
        query_tokens = [
            word.lower()
            for word in word_tokenize(query)
            if word.lower() not in self.stop_words and word.isalnum()
        ]
        
        bm25_scores = self.bm25.get_scores(query_tokens)
        
        # Normalize BM25 scores
        if len(bm25_scores) > 0 and max(bm25_scores) > 0:
            bm25_scores = bm25_scores / max(bm25_scores)
        
        # Combine scores
        combined_scores = {}
        
        # Add vector scores
        for result in vector_results:
            chunk_idx = result["chunk_index"]
            # Find the actual index in chunks list
            for idx, chunk in enumerate(self.vector_store.chunks):
                if chunk["chunk_id"] == result["chunk_id"]:
                    combined_scores[idx] = vector_weight * result["score"]
                    break
        
        # Add BM25 scores
        for idx, bm25_score in enumerate(bm25_scores):
            if idx in combined_scores:
                combined_scores[idx] += (1 - vector_weight) * bm25_score
            else:
                combined_scores[idx] = (1 - vector_weight) * bm25_score
        
        # Sort by combined score
        sorted_indices = sorted(
            combined_scores.items(),
            key=lambda x: x[1],
            reverse=True
        )
        
        # Prepare results
        results = []
        seen_texts = set()
        
        for idx, score in sorted_indices[:top_k]:
            if score < min_score:
                continue
            
            chunk = self.vector_store.chunks[idx].copy()
            
            # Deduplicate
            chunk_preview = chunk["text"][:100]
            if chunk_preview in seen_texts:
                continue
            seen_texts.add(chunk_preview)
            
            chunk["score"] = float(score)
            chunk["retrieval_method"] = "hybrid"
            results.append(chunk)
        
        logger.info(
            f"Retrieved {len(results)} chunks "
            f"(avg score: {sum(r['score'] for r in results) / len(results):.3f})"
            if results else "No chunks retrieved"
        )
        
        return results
    
    def _is_safe_query(self, query: str) -> bool:
        """
        Check if query is safe (no prompt injection)
        
        Args:
            query: Query to check
            
        Returns:
            True if safe, False otherwise
        """
        # Check for prompt injection patterns
        for pattern in self.compiled_patterns:
            if pattern.search(query):
                logger.warning(f"Prompt injection detected: {pattern.pattern}")
                return False
        
        # Check query length
        if len(query) > 5000:
            logger.warning("Query too long")
            return False
        
        # Check for excessive repeated characters
        if self._has_repeated_chars(query, threshold=50):
            logger.warning("Query has excessive repeated characters")
            return False
        
        return True
    
    def _has_repeated_chars(self, text: str, threshold: int = 50) -> bool:
        """Check for excessive repeated characters"""
        max_repeat = 0
        current_char = None
        current_count = 0
        
        for char in text:
            if char == current_char:
                current_count += 1
                max_repeat = max(max_repeat, current_count)
            else:
                current_char = char
                current_count = 1
        
        return max_repeat > threshold
    
    def validate_output(self,
                       test_cases: List[Dict[str, Any]],
                       context_chunks: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        Validate that generated output is grounded in context
        
        Args:
            test_cases: Generated test cases
            context_chunks: Retrieved context
            
        Returns:
            Validation result
        """
        if not test_cases or not context_chunks:
            return {
                "grounded": True,
                "confidence": 1.0,
                "warnings": []
            }
        
        # Extract all text from context
        context_text = " ".join([c.get("text", "") for c in context_chunks]).lower()
        context_terms = self._extract_key_terms(context_text)
        
        # Check each test case
        ungrounded_count = 0
        total_checks = 0
        
        for tc in test_cases:
            # Convert test case to text
            import json
            tc_text = json.dumps(tc).lower()
            tc_terms = self._extract_key_terms(tc_text)
            
            if tc_terms:
                overlap = len(tc_terms & context_terms) / len(tc_terms)
                total_checks += 1
                
                if overlap < 0.3:  # Less than 30% overlap
                    ungrounded_count += 1
        
        if total_checks > 0:
            grounding_score = 1.0 - (ungrounded_count / total_checks)
        else:
            grounding_score = 1.0
        
        result = {
            "grounded": grounding_score >= 0.7,
            "confidence": grounding_score,
            "warnings": []
        }
        
        if grounding_score < 0.7:
            result["warnings"].append(
                "Test cases may contain information not in retrieved context"
            )
        
        return result
    
    def _extract_key_terms(self, text: str) -> Set[str]:
        """Extract key terms from text"""
        words = re.findall(r'\b[a-z]{4,}\b', text.lower())
        
        # Additional stopwords
        common_words = {
            'this', 'that', 'with', 'from', 'have', 'will',
            'would', 'should', 'could', 'their', 'there',
            'these', 'those', 'then', 'than', 'when', 'where'
        }
        
        return set(
            word for word in words 
            if word not in self.stop_words and word not in common_words
        )