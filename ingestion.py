"""
Document ingestion module
Handles PDF, text, images with OCR
"""

import os
from pathlib import Path
from typing import Optional
import logging

# Document processing
import pypdf
from docx import Document
from PIL import Image
import pytesseract

from utils import setup_logger

logger = setup_logger(__name__)


class DocumentIngestion:
    """Handle document extraction from multiple formats"""
    
    def __init__(self):
        """Initialize document ingestion"""
        self.supported_extensions = {
            '.txt': self._extract_text_file,
            '.md': self._extract_text_file,
            '.pdf': self._extract_pdf,
            '.docx': self._extract_docx,
            '.png': self._extract_image,
            '.jpg': self._extract_image,
            '.jpeg': self._extract_image
        }
    
    def extract_text(self, file_path: str) -> Optional[str]:
        """
        Extract text from file based on extension
        
        Args:
            file_path: Path to file
            
        Returns:
            Extracted text or None
        """
        file_path = Path(file_path)
        
        if not file_path.exists():
            logger.error(f"File not found: {file_path}")
            return None
        
        ext = file_path.suffix.lower()
        
        if ext not in self.supported_extensions:
            logger.warning(f"Unsupported file type: {ext}")
            return None
        
        try:
            extractor = self.supported_extensions[ext]
            text = extractor(file_path)
            
            if text and text.strip():
                logger.debug(f"Extracted {len(text)} characters from {file_path.name}")
                return text
            else:
                logger.warning(f"No text extracted from {file_path.name}")
                return None
                
        except Exception as e:
            logger.error(f"Error extracting from {file_path.name}: {str(e)}")
            return None
    
    def _extract_text_file(self, file_path: Path) -> str:
        """Extract text from plain text or markdown file"""
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                return f.read()
        except UnicodeDecodeError:
            # Try with different encoding
            try:
                with open(file_path, 'r', encoding='latin-1') as f:
                    return f.read()
            except Exception as e:
                logger.error(f"Failed to read text file: {str(e)}")
                return ""
    
    def _extract_pdf(self, file_path: Path) -> str:
        """Extract text from PDF"""
        text_parts = []
        
        try:
            with open(file_path, 'rb') as f:
                pdf_reader = pypdf.PdfReader(f)
                
                for page_num, page in enumerate(pdf_reader.pages):
                    try:
                        text = page.extract_text()
                        if text.strip():
                            text_parts.append(f"[Page {page_num + 1}]\n{text}")
                    except Exception as e:
                        logger.warning(f"Error extracting page {page_num + 1}: {str(e)}")
                        continue
            
            return "\n\n".join(text_parts)
            
        except Exception as e:
            logger.error(f"PDF extraction failed: {str(e)}")
            return ""
    
    def _extract_docx(self, file_path: Path) -> str:
        """Extract text from DOCX"""
        try:
            doc = Document(file_path)
            text_parts = []
            
            # Extract paragraphs
            for para in doc.paragraphs:
                if para.text.strip():
                    text_parts.append(para.text)
            
            # Extract tables
            for table in doc.tables:
                for row in table.rows:
                    row_text = " | ".join(cell.text.strip() for cell in row.cells)
                    if row_text.strip():
                        text_parts.append(row_text)
            
            return "\n\n".join(text_parts)
            
        except Exception as e:
            logger.error(f"DOCX extraction failed: {str(e)}")
            return ""
    
    def _extract_image(self, file_path: Path) -> str:
        """Extract text from image using OCR"""
        try:
            image = Image.open(file_path)
            
            # Perform OCR
            text = pytesseract.image_to_string(image)
            
            # Add metadata
            result = f"[Image: {file_path.name}]\n"
            result += f"[Size: {image.size[0]}x{image.size[1]}]\n\n"
            result += text
            
            return result
            
        except pytesseract.TesseractNotFoundError:
            logger.error("Tesseract OCR not found. Please install it:")
            logger.error("  Ubuntu/Debian: sudo apt-get install tesseract-ocr")
            logger.error("  macOS: brew install tesseract")
            logger.error("  Windows: https://github.com/UB-Mannheim/tesseract/wiki")
            return f"[Image: {file_path.name}] (OCR not available)"
        except Exception as e:
            logger.error(f"Image OCR failed: {str(e)}")
            return f"[Image: {file_path.name}] (OCR failed)"
    
    def is_supported(self, file_path: str) -> bool:
        """Check if file type is supported"""
        ext = Path(file_path).suffix.lower()
        return ext in self.supported_extensions