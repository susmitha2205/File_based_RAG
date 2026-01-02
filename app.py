"""
Main application entry point for Groq-based RAG system
"""

import os
import sys
import json
import argparse
from pathlib import Path
from typing import Dict, Any, List
import logging

from dotenv import load_dotenv

from ingestion import DocumentIngestion
from chunking import TextChunker
from vector_store import VectorStore
from retriever import HybridRetriever
from generator import GroqGenerator
from utils import setup_logger, save_results

# Load environment variables
load_dotenv()

# Setup logging
logger = setup_logger(__name__)


class RAGApplication:
    """Main RAG application orchestrator"""
    
    def __init__(self, data_dir: str = "./sample_data", index_dir: str = "./index"):
        """
        Initialize RAG application
        
        Args:
            data_dir: Directory containing input documents
            index_dir: Directory for storing vector index
        """
        self.data_dir = Path(data_dir)
        self.index_dir = Path(index_dir)
        self.index_dir.mkdir(parents=True, exist_ok=True)
        
        # Initialize components
        logger.info("Initializing RAG components...")
        self.ingestion = DocumentIngestion()
        self.chunker = TextChunker(chunk_size=1000, chunk_overlap=200)
        self.vector_store = VectorStore(index_dir=str(self.index_dir))
        self.retriever = HybridRetriever(vector_store=self.vector_store)
        self.generator = GroqGenerator()
        
        self.indexed = False
        
    def ingest_documents(self, force_reindex: bool = False) -> Dict[str, Any]:
        """
        Ingest and index all documents from data directory
        
        Args:
            force_reindex: Force re-indexing even if index exists
            
        Returns:
            Dictionary with ingestion statistics
        """
        logger.info("="*60)
        logger.info("STARTING DOCUMENT INGESTION")
        logger.info("="*60)
        
        # Check if index exists
        if not force_reindex and self.vector_store.index_exists():
            logger.info("Loading existing index...")
            self.vector_store.load_index()
            self.indexed = True
            return {
                "status": "loaded_existing",
                "total_chunks": len(self.vector_store.chunks),
                "message": "Loaded existing index"
            }
        
        if not self.data_dir.exists():
            logger.error(f"Data directory not found: {self.data_dir}")
            return {"status": "error", "message": "Data directory not found"}
        
        # Find all files
        all_files = []
        for ext in ['.txt', '.md', '.pdf', '.docx', '.png', '.jpg', '.jpeg']:
            all_files.extend(self.data_dir.rglob(f'*{ext}'))
        
        if not all_files:
            logger.warning(f"No supported files found in {self.data_dir}")
            return {"status": "error", "message": "No files found"}
        
        logger.info(f"Found {len(all_files)} files to process")
        
        # Process each file
        all_chunks = []
        stats = {
            "total_files": len(all_files),
            "processed_files": 0,
            "failed_files": 0,
            "total_chunks": 0,
            "file_types": {}
        }
        
        for file_path in all_files:
            try:
                logger.info(f"Processing: {file_path.name}")
                
                # Extract text
                text_content = self.ingestion.extract_text(str(file_path))
                
                if not text_content or not text_content.strip():
                    logger.warning(f"  No content extracted from {file_path.name}")
                    stats["failed_files"] += 1
                    continue
                
                # Chunk text
                chunks = self.chunker.chunk_text(text_content, str(file_path))
                
                if chunks:
                    all_chunks.extend(chunks)
                    stats["processed_files"] += 1
                    
                    ext = file_path.suffix.lower()
                    stats["file_types"][ext] = stats["file_types"].get(ext, 0) + 1
                    
                    logger.info(f"  [OK] Extracted {len(chunks)} chunks")
                else:
                    logger.warning(f"  No chunks created from {file_path.name}")
                    stats["failed_files"] += 1
                    
            except Exception as e:
                logger.error(f"  ✗ Error processing {file_path.name}: {str(e)}")
                stats["failed_files"] += 1
        
        # Index chunks
        if all_chunks:
            logger.info(f"\nIndexing {len(all_chunks)} chunks...")
            self.vector_store.index_chunks(all_chunks)
            stats["total_chunks"] = len(all_chunks)
            self.indexed = True
            logger.info("[OK] Indexing complete!")
        else:
            logger.error("No chunks to index!")
            return {"status": "error", "message": "No chunks created"}
        
        logger.info("="*60)
        logger.info("INGESTION COMPLETE")
        logger.info("="*60)
        logger.info(f"Processed: {stats['processed_files']}/{stats['total_files']} files")
        logger.info(f"Total chunks: {stats['total_chunks']}")
        
        return stats
    
    def query(self, 
              query_text: str,
              top_k: int = 5,
              min_confidence: float = 0.3,
              debug: bool = False) -> Dict[str, Any]:
        """
        Process a query and generate test cases
        
        Args:
            query_text: User query
            top_k: Number of chunks to retrieve
            min_confidence: Minimum confidence threshold
            debug: Enable debug mode
            
        Returns:
            Dictionary with results
        """
        if not self.indexed:
            return {
                "error": "System not indexed. Please run ingestion first.",
                "test_cases": []
            }
        
        logger.info("="*60)
        logger.info(f"PROCESSING QUERY: {query_text}")
        logger.info("="*60)
        
        # Retrieve relevant chunks
        logger.info(f"Retrieving top {top_k} chunks...")
        retrieved_chunks = self.retriever.retrieve(
            query=query_text,
            top_k=top_k,
            min_score=min_confidence
        )
        
        if not retrieved_chunks:
            logger.warning("No relevant chunks found")
            return {
                "error": "No relevant information found",
                "suggestion": "Please add relevant documents or try a different query",
                "test_cases": [],
                "clarifying_questions": [
                    "What specific feature should be tested?",
                    "Are there any requirements documents available?",
                    "What are the key user flows?"
                ]
            }
        
        logger.info(f"Retrieved {len(retrieved_chunks)} chunks")
        avg_confidence = sum(c["score"] for c in retrieved_chunks) / len(retrieved_chunks)
        logger.info(f"Average confidence: {avg_confidence:.3f}")
        
        # Check confidence
        if avg_confidence < min_confidence:
            logger.warning(f"Low confidence retrieval: {avg_confidence:.3f}")
            return {
                "warning": f"Low confidence ({avg_confidence:.3f})",
                "suggestion": "Results may not be accurate. Add more relevant documents.",
                "test_cases": [],
                "retrieved_chunks": retrieved_chunks if debug else None
            }
        
        # Generate test cases
        logger.info("Generating test cases with Groq...")
        generation_result = self.generator.generate_test_cases(
            query=query_text,
            context_chunks=retrieved_chunks
        )
        
        # Prepare result
        result = {
            "query": query_text,
            "test_cases": generation_result.get("test_cases", []),
            "metadata": {
                "chunks_retrieved": len(retrieved_chunks),
                "avg_confidence": round(avg_confidence, 3),
                "model": generation_result.get("model", "groq"),
                "assumptions": generation_result.get("assumptions", []),
                "missing_info": generation_result.get("missing_information", [])
            }
        }
        
        if debug:
            result["debug"] = {
                "retrieved_chunks": retrieved_chunks
            }
        
        logger.info(f"Generated {len(result['test_cases'])} test cases")
        logger.info("="*60)
        
        return result


def main():
    """Main CLI entry point"""
    parser = argparse.ArgumentParser(
        description="Groq-powered RAG for Test Case Generation"
    )
    parser.add_argument(
        "--data-dir",
        default="./sample_data",
        help="Directory with input documents"
    )
    parser.add_argument(
        "--index-dir",
        default="./index",
        help="Directory for vector index"
    )
    parser.add_argument(
        "--reindex",
        action="store_true",
        help="Force re-indexing"
    )
    parser.add_argument(
        "--query",
        type=str,
        help="Query to process"
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=5,
        help="Number of chunks to retrieve"
    )
    parser.add_argument(
        "--min-confidence",
        type=float,
        default=0.25,
        help="Minimum confidence threshold"
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Enable debug mode"
    )
    parser.add_argument(
        "--output",
        type=str,
        help="Output file for results (JSON)"
    )
    
    args = parser.parse_args()
    
    # Check Groq API key
    if not os.getenv("GROQ_API_KEY"):
        logger.error("GROQ_API_KEY not found in environment!")
        logger.error("Please set it in .env file or export it")
        sys.exit(1)
    
    # Initialize application
    app = RAGApplication(
        data_dir=args.data_dir,
        index_dir=args.index_dir
    )
    
    # Ingest documents
    print("\n" + "="*60)
    print("DOCUMENT INGESTION")
    print("="*60)
    stats = app.ingest_documents(force_reindex=args.reindex)
    print(json.dumps(stats, indent=2))
    
    # Process query if provided
    if args.query:
        print("\n" + "="*60)
        print("QUERY PROCESSING")
        print("="*60)
        
        result = app.query(
            query_text=args.query,
            top_k=args.top_k,
            min_confidence=args.min_confidence,
            debug=args.debug
        )
        
        print(json.dumps(result, indent=2))
        
        # Save to file if specified
        if args.output:
            save_results(result, args.output)
            print(f"\n✓ Results saved to {args.output}")
    else:
        print("\nNo query provided. Use --query to process a query.")
        print("Example: python app.py --query 'Create use cases for user signup'")


if __name__ == "__main__":
    main()