"""
Utility functions for the RAG system
"""

import json
import logging
import sys
from pathlib import Path
from datetime import datetime
from typing import Dict, Any


def setup_logger(name: str, level: int = logging.INFO) -> logging.Logger:
    """
    Setup logger with console and file handlers
    
    Args:
        name: Logger name
        level: Logging level
        
    Returns:
        Configured logger
    """
    # Create logs directory
    log_dir = Path("./logs")
    log_dir.mkdir(parents=True, exist_ok=True)
    
    # Create logger
    logger = logging.getLogger(name)
    logger.setLevel(level)
    
    # Avoid duplicate handlers
    if logger.handlers:
        return logger
    
    # Console handler with UTF-8 encoding for Windows
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(level)
    
    # Set UTF-8 encoding for Windows console
    if sys.platform == 'win32':
        import io
        sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
    
    console_format = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        datefmt='%H:%M:%S'
    )
    console_handler.setFormatter(console_format)
    logger.addHandler(console_handler)
    
    # File handler
    log_file = log_dir / f"rag_{datetime.now().strftime('%Y%m%d')}.log"
    file_handler = logging.FileHandler(log_file)
    file_handler.setLevel(level)
    file_format = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )
    file_handler.setFormatter(file_format)
    logger.addHandler(file_handler)
    
    return logger


def save_results(results: Dict[str, Any], output_path: str):
    """
    Save results to JSON file
    
    Args:
        results: Results dictionary
        output_path: Path to output file
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)


def load_json(file_path: str) -> Dict[str, Any]:
    """
    Load JSON file
    
    Args:
        file_path: Path to JSON file
        
    Returns:
        Loaded data
    """
    with open(file_path, 'r', encoding='utf-8') as f:
        return json.load(f)


def format_test_cases(test_cases: list) -> str:
    """
    Format test cases for display
    
    Args:
        test_cases: List of test case dictionaries
        
    Returns:
        Formatted string
    """
    if not test_cases:
        return "No test cases generated"
    
    output = []
    output.append(f"\n{'='*60}")
    output.append(f"GENERATED TEST CASES ({len(test_cases)})")
    output.append(f"{'='*60}\n")
    
    for i, tc in enumerate(test_cases, 1):
        output.append(f"Test Case #{i}: {tc.get('id', 'N/A')}")
        output.append(f"Title: {tc.get('title', 'N/A')}")
        output.append(f"Type: {tc.get('test_type', 'N/A')}")
        output.append(f"Priority: {tc.get('priority', 'N/A')}")
        
        if tc.get('goal'):
            output.append(f"Goal: {tc['goal']}")
        
        if tc.get('preconditions'):
            output.append("Preconditions:")
            for pre in tc['preconditions']:
                output.append(f"  - {pre}")
        
        if tc.get('steps'):
            output.append("Steps:")
            for j, step in enumerate(tc['steps'], 1):
                output.append(f"  {j}. {step}")
        
        if tc.get('expected_results'):
            output.append("Expected Results:")
            for result in tc['expected_results']:
                output.append(f"  ✓ {result}")
        
        output.append("-" * 60 + "\n")
    
    return "\n".join(output)


def print_stats(stats: Dict[str, Any]):
    """
    Print statistics in a formatted way
    
    Args:
        stats: Statistics dictionary
    """
    print("\n" + "="*60)
    print("STATISTICS")
    print("="*60)
    
    for key, value in stats.items():
        if isinstance(value, dict):
            print(f"{key}:")
            for k, v in value.items():
                print(f"  {k}: {v}")
        else:
            print(f"{key}: {value}")
    
    print("="*60)


def validate_environment():
    """
    Validate that required environment variables are set
    
    Raises:
        ValueError if required variables are missing
    """
    import os
    
    required_vars = ["GROQ_API_KEY"]
    missing_vars = []
    
    for var in required_vars:
        if not os.getenv(var):
            missing_vars.append(var)
    
    if missing_vars:
        raise ValueError(
            f"Missing required environment variables: {', '.join(missing_vars)}\n"
            f"Please set them in .env file or export them"
        )


def get_file_info(file_path: str) -> Dict[str, Any]:
    """
    Get information about a file
    
    Args:
        file_path: Path to file
        
    Returns:
        File information dictionary
    """
    path = Path(file_path)
    
    if not path.exists():
        return {"error": "File not found"}
    
    return {
        "name": path.name,
        "size": path.stat().st_size,
        "size_mb": round(path.stat().st_size / (1024 * 1024), 2),
        "extension": path.suffix,
        "modified": datetime.fromtimestamp(path.stat().st_mtime).isoformat()
    }