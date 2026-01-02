"""
Test case generation using Groq LLM - FIXED VERSION
Generates test cases based on DOCUMENT CONTENT, not file operations
"""

import os
import json
import re
from typing import List, Dict, Any
import logging

from groq import Groq

from utils import setup_logger

logger = setup_logger(__name__)


class GroqGenerator:
    """Generate test cases using Groq LLM"""
    
    def __init__(self, 
                 api_key: str = None,
                 model: str = "llama-3.3-70b-versatile"):
        """
        Initialize Groq generator
        
        Args:
            api_key: Groq API key (will use env var if not provided)
            model: Model to use
        """
        self.api_key = api_key or os.getenv("GROQ_API_KEY")
        
        if not self.api_key:
            raise ValueError("GROQ_API_KEY not found in environment")
        
        self.model = model
        self.client = Groq(api_key=self.api_key)
        
        logger.info(f"GroqGenerator initialized with model: {model}")
    
    def generate_test_cases(self,
                           query: str,
                           context_chunks: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        Generate test cases based on query and context
        
        Args:
            query: User query
            context_chunks: Retrieved context chunks
            
        Returns:
            Dictionary with test cases and metadata
        """
        logger.info("Generating test cases with Groq...")
        
        # Build context
        context = self._build_context(context_chunks)
        
        # Build prompt
        prompt = self._build_prompt(query, context)
        
        # Call Groq API
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {
                        "role": "system",
                        "content": """You are an expert test case generator for software projects and applications. 
Your role is to analyze project documentation, requirements, specifications, and system descriptions 
to generate comprehensive test cases for the FEATURES and FUNCTIONALITIES described in those documents.

CRITICAL: Generate test cases for the APPLICATION/PROJECT described in the documents, 
NOT for file upload/download or document management features unless those are the actual features of the project.

Always respond with valid JSON."""
                    },
                    {
                        "role": "user",
                        "content": prompt
                    }
                ],
                temperature=0.3,
                max_tokens=4000,
            )
            
            content = response.choices[0].message.content
            
            logger.info("[OK] Groq response received")
            
            # Parse response
            result = self._parse_response(content)
            result["model"] = self.model
            
            return result
            
        except Exception as e:
            logger.error(f"Groq API error: {str(e)}")
            return {
                "error": str(e),
                "test_cases": [],
                "assumptions": [],
                "missing_information": [],
                "model": self.model
            }
    
    def _build_context(self, chunks: List[Dict[str, Any]]) -> str:
        """Build context string from chunks"""
        context_parts = []
        
        for i, chunk in enumerate(chunks, 1):
            source = chunk.get("source", "Unknown")
            text = chunk.get("text", "")
            score = chunk.get("score", 0)
            
            context_parts.append(
                f"[Source {i}: {source} (relevance: {score:.2f})]\n{text}\n"
            )
        
        return "\n---\n".join(context_parts)
    
    def _build_prompt(self, query: str, context: str) -> str:
        """Build generation prompt - FIXED VERSION"""
        prompt = f"""You are analyzing PROJECT DOCUMENTATION to generate test cases for the APPLICATION/SYSTEM described in the documents.

USER REQUEST:
{query}

PROJECT DOCUMENTATION (Retrieved Context):
{context}

CRITICAL INSTRUCTIONS:
1. READ the documentation carefully to understand what APPLICATION/SYSTEM/PROJECT is being described
2. Generate test cases for the FEATURES and FUNCTIONALITIES of that application
3. DO NOT generate test cases for:
   - File upload/download features (unless that's the actual project feature)
   - Document management (unless that's the actual project)
   - Generic CRUD operations (unless specified in the project)
4. Focus on the ACTUAL functionality described in the documentation
5. If the document describes a voice assistant, generate test cases for voice commands
6. If the document describes an e-commerce system, generate test cases for shopping features
7. If the document describes a booking system, generate test cases for booking features

EXAMPLES:
- If doc is about "LANA Voice Assistant" → Generate test cases for voice commands, speech recognition, accessibility features
- If doc is about "Hotel Booking System" → Generate test cases for search, booking, payment, cancellation
- If doc is about "E-commerce Platform" → Generate test cases for product search, cart, checkout, orders

Generate comprehensive test cases in the following JSON structure:
{{
  "test_cases": [
    {{
      "id": "TC001",
      "title": "Clear, descriptive title about the PROJECT FEATURE being tested",
      "goal": "What this test verifies about the APPLICATION",
      "preconditions": ["Precondition 1", "Precondition 2"],
      "test_data": {{"key": "value"}},
      "steps": [
        "Step 1 - related to the project functionality",
        "Step 2 - related to the project functionality",
        "Step 3 - related to the project functionality"
      ],
      "expected_results": [
        "Expected result 1 - about project behavior",
        "Expected result 2 - about project behavior"
      ],
      "test_type": "positive|negative|boundary",
      "priority": "high|medium|low"
    }}
  ],
  "assumptions": ["Assumption 1 about the PROJECT", "Assumption 2 about the PROJECT"],
  "missing_information": ["What additional PROJECT info would help"]
}}

IMPORTANT: 
- Test case titles should reflect the PROJECT features (e.g., "Voice Command Recognition for Opening Applications")
- Test steps should describe user interactions with the ACTUAL APPLICATION
- Expected results should describe the APPLICATION behavior
- If you don't find relevant project information, state that in missing_information

Respond ONLY with valid JSON. No explanation outside the JSON structure."""

        return prompt
    
    def _parse_response(self, response: str) -> Dict[str, Any]:
        """Parse LLM response into structured format"""
        try:
            # Try to extract JSON from response
            # Sometimes LLMs wrap JSON in markdown code blocks
            json_match = re.search(r'```json\s*(\{.*?\})\s*```', response, re.DOTALL)
            if json_match:
                response = json_match.group(1)
            else:
                # Try to find JSON object
                json_match = re.search(r'\{.*\}', response, re.DOTALL)
                if json_match:
                    response = json_match.group(0)
            
            # Clean up common JSON issues
            response = response.replace('\n', ' ')  # Remove newlines
            response = re.sub(r',\s*}', '}', response)  # Remove trailing commas
            response = re.sub(r',\s*]', ']', response)  # Remove trailing commas in arrays
            
            result = json.loads(response)
            
            # Validate structure
            if "test_cases" not in result:
                result["test_cases"] = []
            
            if "assumptions" not in result:
                result["assumptions"] = []
            
            if "missing_information" not in result:
                result["missing_information"] = []
            
            logger.info(f"Parsed {len(result['test_cases'])} test cases successfully")
            
            return result
            
        except json.JSONDecodeError as e:
            logger.error(f"Failed to parse JSON: {str(e)}")
            logger.debug(f"Response preview: {response[:500]}")
            
            # Save problematic response for debugging
            try:
                with open("debug_response.txt", "w", encoding="utf-8") as f:
                    f.write(response)
                logger.info("Saved problematic response to debug_response.txt")
            except:
                pass
            
            return {
                "error": f"Failed to parse response as JSON: {str(e)}",
                "raw_response": response[:1000],
                "test_cases": [],
                "assumptions": [],
                "missing_information": []
            }
    
    def validate_test_case_structure(self, test_case: Dict[str, Any]) -> bool:
        """
        Validate test case has required fields
        
        Args:
            test_case: Test case dictionary
            
        Returns:
            True if valid, False otherwise
        """
        required_fields = ["title", "steps", "expected_results"]
        
        for field in required_fields:
            if field not in test_case:
                logger.warning(f"Test case missing required field: {field}")
                return False
        
        return True