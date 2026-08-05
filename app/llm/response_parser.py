"""
FruitSense AI - LLM Response Parser Module

This module provides parsing and validation capabilities for LLM responses,
supporting structured data extraction, validation, and error recovery.
"""

import re
import json
from typing import Any, Dict, List, Optional, Union, Type, TypeVar
from datetime import datetime
from enum import Enum
import ast
from loguru import logger
from pydantic import BaseModel, ValidationError

from app.schemas.quality import QualityGrade, FreshnessLevel
from app.schemas.shelf_life import ShelfLifeResult
from app.schemas.recommendation import StorageRecommendation, SellingRecommendation


T = TypeVar('T', bound=BaseModel)


class ParseError(Exception):
    """Exception raised when parsing fails."""
    pass


class ResponseParser:
    """
    Parser for LLM responses with support for multiple formats and validation.
    
    This class handles parsing of LLM responses, extracting structured data,
    validating against schemas, and recovering from parsing errors.
    """
    
    def __init__(self, config: Optional[Dict[str, Any]] = None) -> None:
        """
        Initialize the response parser.
        
        Args:
            config: Optional configuration dictionary
        """
        self.config = config or {}
        self.strict_mode = self.config.get("strict_mode", False)
        self.fallback_enabled = self.config.get("fallback_enabled", True)
        self.max_retries = self.config.get("max_retries", 3)
        
        logger.info("ResponseParser initialized")
    
    def parse_json(self, response: str) -> Dict[str, Any]:
        """
        Parse JSON from a response string.
        
        Args:
            response: The response string
            
        Returns:
            Dict[str, Any]: Parsed JSON data
            
        Raises:
            ParseError: If parsing fails
        """
        try:
            # Try to extract JSON from the response
            json_str = self._extract_json(response)
            return json.loads(json_str)
        except json.JSONDecodeError as e:
            logger.error(f"Failed to parse JSON: {e}")
            logger.debug(f"Response: {response[:500]}...")
            
            if self.fallback_enabled:
                # Try fallback parsing
                return self._fallback_parse_json(response)
            else:
                raise ParseError(f"JSON parsing failed: {e}")
    
    def parse_structured(self, response: str, model_class: Type[T]) -> T:
        """
        Parse a response into a structured Pydantic model.
        
        Args:
            response: The response string
            model_class: The Pydantic model class
            
        Returns:
            T: The parsed model instance
            
        Raises:
            ParseError: If parsing fails
        """
        try:
            # Try to parse as JSON first
            data = self.parse_json(response)
            return model_class(**data)
        except (ParseError, ValidationError) as e:
            logger.warning(f"Structured parsing failed: {e}")
            
            if self.fallback_enabled:
                # Try fallback parsing
                return self._fallback_parse_structured(response, model_class)
            else:
                raise ParseError(f"Structured parsing failed: {e}")
    
    def parse_quality_grade(self, response: str) -> QualityGrade:
        """
        Parse a quality grade from a response.
        
        Args:
            response: The response string
            
        Returns:
            QualityGrade: The parsed quality grade
        """
        # Normalize the response
        text = response.lower().strip()
        
        # Look for quality grade keywords
        if "excellent" in text or "superior" in text or "perfect" in text:
            return QualityGrade.EXCELLENT
        elif "good" in text or "fine" in text or "acceptable" in text:
            return QualityGrade.GOOD
        elif "fair" in text or "average" in text or "moderate" in text:
            return QualityGrade.FAIR
        elif "poor" in text or "bad" in text or "inferior" in text:
            return QualityGrade.POOR
        elif "rotten" in text or "spoiled" in text or "decayed" in text:
            return QualityGrade.ROTTEN
        else:
            logger.warning(f"Could not parse quality grade from: {response[:100]}")
            return QualityGrade.UNKNOWN
    
    def parse_freshness_level(self, response: str) -> FreshnessLevel:
        """
        Parse a freshness level from a response.
        
        Args:
            response: The response string
            
        Returns:
            FreshnessLevel: The parsed freshness level
        """
        # Normalize the response
        text = response.lower().strip()
        
        # Look for freshness level keywords
        if "excellent" in text or "perfect" in text or "pristine" in text:
            return FreshnessLevel.EXCELLENT
        elif "fresh" in text or "good" in text or "crisp" in text:
            return FreshnessLevel.FRESH
        elif "partially" in text and "fresh" in text:
            return FreshnessLevel.PARTIALLY_FRESH
        elif "stale" in text or "old" in text or "tired" in text:
            return FreshnessLevel.STALE
        elif "rotten" in text or "spoiled" in text or "decayed" in text:
            return FreshnessLevel.ROTTEN
        else:
            logger.warning(f"Could not parse freshness level from: {response[:100]}")
            return FreshnessLevel.UNKNOWN
    
    def parse_shelf_life(self, response: str) -> Dict[str, Any]:
        """
        Parse shelf life information from a response.
        
        Args:
            response: The response string
            
        Returns:
            Dict[str, Any]: Parsed shelf life data
        """
        result = {
            "estimated_days": None,
            "min_days": None,
            "max_days": None,
            "confidence": None,
            "storage_recommendation": "",
        }
        
        # Look for days pattern
        days_patterns = [
            r"(\d+\.?\d*)\s*(?:-|to)?\s*(\d+\.?\d*)?\s*(?:day|d|day)",
            r"(?:approximately|about|around)\s*(\d+\.?\d*)\s*(?:day|d|day)",
            r"(\d+\.?\d*)\s*(?:day|d|day)",
        ]
        
        for pattern in days_patterns:
            matches = re.findall(pattern, response.lower())
            if matches:
                match = matches[0]
                if isinstance(match, tuple):
                    if len(match) >= 2 and match[1]:
                        result["min_days"] = float(match[0])
                        result["max_days"] = float(match[1])
                        result["estimated_days"] = (float(match[0]) + float(match[1])) / 2
                    else:
                        result["estimated_days"] = float(match[0])
                else:
                    result["estimated_days"] = float(match)
                break
        
        # Look for confidence
        confidence_pattern = r"(?:confidence|sure|certain)\s*(?::|is)\s*(\d+\.?\d*)%?"
        confidence_match = re.search(confidence_pattern, response.lower())
        if confidence_match:
            result["confidence"] = float(confidence_match.group(1)) / 100
        
        # Look for storage recommendation
        storage_sections = re.split(r"storage|recommendation|suggestion", response.lower())
        if len(storage_sections) > 1:
            result["storage_recommendation"] = storage_sections[1].strip()
        
        # Apply default values if missing
        if result["estimated_days"] is None:
            result["estimated_days"] = 7.0  # Default
        
        if result["confidence"] is None:
            result["confidence"] = 0.5  # Default
        
        return result
    
    def parse_recommendations(self, response: str) -> List[str]:
        """
        Parse a list of recommendations from a response.
        
        Args:
            response: The response string
            
        Returns:
            List[str]: List of recommendations
        """
        recommendations = []
        
        # Split by common list markers
        lines = response.split('\n')
        
        for line in lines:
            line = line.strip()
            if not line:
                continue
            
            # Check if it's a list item
            if re.match(r'^[\*\-\•\d+\.]\s*', line):
                # Remove the list marker
                clean_line = re.sub(r'^[\*\-\•\d+\.]\s*', '', line)
                if clean_line:
                    recommendations.append(clean_line)
            elif line.startswith('•') or line.startswith('*') or line.startswith('-'):
                clean_line = re.sub(r'^[\*\-\•]\s*', '', line)
                if clean_line:
                    recommendations.append(clean_line)
        
        # If no list items found, try to split by periods
        if not recommendations and '.' in response:
            sentences = response.split('.')
            for sentence in sentences:
                sentence = sentence.strip()
                if sentence and len(sentence) > 20:  # Only meaningful sentences
                    recommendations.append(sentence + '.')
        
        return recommendations[:10]  # Limit to top 10
    
    def parse_key_factors(self, response: str) -> List[str]:
        """
        Parse key factors from a response.
        
        Args:
            response: The response string
            
        Returns:
            List[str]: List of key factors
        """
        factors = []
        
        # Look for sections about factors, indicators, or analysis
        sections = re.split(r"factor|indicator|analysis|assessment", response.lower())
        
        for section in sections:
            section = section.strip()
            if section:
                # Look for bullet points or key phrases
                if ':' in section:
                    for part in section.split(':'):
                        part = part.strip()
                        if part and len(part) > 10:
                            factors.append(part)
        
        return factors[:5]  # Limit to top 5
    
    def parse_metrics(self, response: str) -> Dict[str, Any]:
        """
        Parse metrics from a response.
        
        Args:
            response: The response string
            
        Returns:
            Dict[str, Any]: Parsed metrics
        """
        metrics = {}
        
        # Look for score patterns
        score_patterns = {
            "quality_score": r"quality\s*(?:score|rating)\s*(?::|is)\s*(\d+\.?\d*)",
            "freshness_score": r"freshness\s*(?:score|rating)\s*(?::|is)\s*(\d+\.?\d*)",
            "defect_score": r"defect\s*(?:score|rating|level)\s*(?::|is)\s*(\d+\.?\d*)",
        }
        
        for key, pattern in score_patterns.items():
            match = re.search(pattern, response.lower())
            if match:
                metrics[key] = float(match.group(1))
        
        return metrics
    
    def _extract_json(self, response: str) -> str:
        """
        Extract JSON from a response string.
        
        Args:
            response: The response string
            
        Returns:
            str: Extracted JSON string
        """
        # Try to find JSON in code blocks
        code_block_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", response, re.DOTALL)
        if code_block_match:
            return code_block_match.group(1)
        
        # Try to find JSON in braces
        brace_match = re.search(r"(\{.*\})", response, re.DOTALL)
        if brace_match:
            return brace_match.group(1)
        
        # Try to find JSON in brackets
        bracket_match = re.search(r"(\[.*\])", response, re.DOTALL)
        if bracket_match:
            return bracket_match.group(1)
        
        # Return as-is if it looks like JSON
        if response.strip().startswith('{') and response.strip().endswith('}'):
            return response.strip()
        
        raise ParseError("No valid JSON found in response")
    
    def _fallback_parse_json(self, response: str) -> Dict[str, Any]:
        """
        Fallback method for parsing JSON when standard parsing fails.
        
        Args:
            response: The response string
            
        Returns:
            Dict[str, Any]: Parsed JSON data
        """
        logger.warning("Using fallback JSON parsing")
        
        try:
            # Try to use ast.literal_eval
            return ast.literal_eval(response)
        except (SyntaxError, ValueError):
            pass
        
        # Try to extract key-value pairs manually
        result = {}
        
        # Look for key-value patterns
        pattern = r'["\']?([\w_]+)["\']?\s*[:=]\s*["\']?([^"\'}\]]+)["\']?'
        matches = re.findall(pattern, response)
        
        for key, value in matches:
            key = key.strip()
            value = value.strip()
            
            # Try to parse value
            if value.lower() == 'true':
                result[key] = True
            elif value.lower() == 'false':
                result[key] = False
            elif value.lower() == 'null':
                result[key] = None
            elif value.replace('.', '').isdigit():
                if '.' in value:
                    result[key] = float(value)
                else:
                    result[key] = int(value)
            else:
                result[key] = value
        
        if result:
            return result
        else:
            # Return a basic dict with the raw response
            return {
                "raw_response": response,
                "error": "Failed to parse structured data"
            }
    
    def _fallback_parse_structured(self, response: str, model_class: Type[T]) -> T:
        """
        Fallback method for parsing structured data.
        
        Args:
            response: The response string
            model_class: The Pydantic model class
            
        Returns:
            T: The parsed model instance
        """
        logger.warning(f"Using fallback structured parsing for {model_class.__name__}")
        
        # Try to extract data based on the model's fields
        data = {}
        model_fields = model_class.__fields__
        
        for field_name, field_info in model_fields.items():
            field_type = field_info.type_
            
            # Try to find the field in the response
            pattern = rf'["\']?{field_name}["\']?\s*[:=]\s*["\']?([^"\'}}\]]+)["\']?'
            match = re.search(pattern, response, re.IGNORECASE)
            
            if match:
                value = match.group(1).strip()
                
                # Try to parse based on field type
                if field_type in [int, float]:
                    try:
                        data[field_name] = float(value)
                    except ValueError:
                        pass
                elif field_type == bool:
                    data[field_name] = value.lower() == 'true'
                elif field_type == str:
                    data[field_name] = value
                elif hasattr(field_type, '__origin__') and field_type.__origin__ == list:
                    # Parse as list
                    items = value.split(',')
                    data[field_name] = [item.strip() for item in items if item.strip()]
        
        # If still no data, try to create with defaults
        if not data:
            try:
                # Try to create an instance with default values
                return model_class()
            except Exception:
                # Last resort: create with minimal data
                for field_name in model_fields:
                    if field_name in ["id", "timestamp", "created_at"]:
                        data[field_name] = datetime.now().isoformat()
                    elif field_name in ["success", "active", "enabled"]:
                        data[field_name] = True
                    elif field_name in ["confidence", "score", "rating"]:
                        data[field_name] = 0.5
                    else:
                        data[field_name] = "unknown"
        
        try:
            return model_class(**data)
        except Exception as e:
            logger.error(f"Fallback structured parsing failed: {e}")
            raise ParseError(f"Failed to parse structured data: {e}")
    
    def extract_entities(self, response: str) -> Dict[str, List[str]]:
        """
        Extract entities from a response.
        
        Args:
            response: The response string
            
        Returns:
            Dict[str, List[str]]: Extracted entities
        """
        entities = {
            "fruits": [],
            "quality_terms": [],
            "defects": [],
            "actions": [],
            "conditions": [],
        }
        
        # Fruit names
        fruit_pattern = r'\b(apple|banana|orange|grape|strawberry|blueberry|raspberry|blackberry|peach|plum|cherry|apricot|mango|pineapple|watermelon|cantaloupe|honeydew|lemon|lime|grapefruit|pear|kiwi|papaya|avocado|tomato|cucumber|pepper)\b'
        entities["fruits"] = re.findall(fruit_pattern, response, re.IGNORECASE)
        
        # Quality terms
        quality_terms = ['excellent', 'good', 'fair', 'poor', 'rotten', 'fresh', 'stale', 'crisp', 'ripe', 'unripe', 'overripe', 'perfect', 'superior', 'inferior']
        for term in quality_terms:
            if term in response.lower():
                entities["quality_terms"].append(term)
        
        # Defects
        defect_terms = ['bruise', 'spot', 'rot', 'mold', 'fungus', 'blemish', 'scar', 'crack', 'split', 'wrinkle', 'shriveling', 'decay', 'softening', 'discoloration']
        for term in defect_terms:
            if term in response.lower():
                entities["defects"].append(term)
        
        # Actions
        action_terms = ['store', 'refrigerate', 'cool', 'warm', 'eat', 'consume', 'sell', 'discard', 'wash', 'dry', 'package', 'handle', 'monitor', 'check', 'inspect']
        for term in action_terms:
            if term in response.lower():
                entities["actions"].append(term)
        
        # Conditions
        condition_terms = ['temperature', 'humidity', 'ventilation', 'light', 'air', 'moisture', 'dry', 'cool', 'warm', 'cold', 'freeze', 'thaw']
        for term in condition_terms:
            if term in response.lower():
                entities["conditions"].append(term)
        
        return entities
    
    def extract_sentiment(self, response: str) -> Dict[str, Any]:
        """
        Extract sentiment from a response.
        
        Args:
            response: The response string
            
        Returns:
            Dict[str, Any]: Sentiment analysis
        """
        positive_words = ['excellent', 'good', 'great', 'perfect', 'fresh', 'ripe', 'crisp', 'superior', 'best']
        negative_words = ['poor', 'bad', 'rotten', 'spoiled', 'stale', 'inferior', 'worst', 'damaged', 'defective']
        
        words = response.lower().split()
        positive_count = sum(1 for w in words if w in positive_words)
        negative_count = sum(1 for w in words if w in negative_words)
        
        total = positive_count + negative_count
        sentiment_score = (positive_count - negative_count) / total if total > 0 else 0
        
        if sentiment_score > 0.3:
            sentiment = "positive"
        elif sentiment_score < -0.3:
            sentiment = "negative"
        else:
            sentiment = "neutral"
        
        return {
            "sentiment": sentiment,
            "score": sentiment_score,
            "positive_words": positive_count,
            "negative_words": negative_count,
            "total_words": len(words),
        }
    
    def validate_response(self, response: str, expected_type: str = "json") -> bool:
        """
        Validate a response for basic quality.
        
        Args:
            response: The response string
            expected_type: Expected response type
            
        Returns:
            bool: True if valid
        """
        if not response or not response.strip():
            logger.warning("Empty response")
            return False
        
        if expected_type == "json":
            try:
                self._extract_json(response)
                return True
            except ParseError:
                return False
        
        elif expected_type == "structured":
            # Check if it has some structure
            if '{' in response or '[' in response or ':' in response:
                return True
            return False
        
        elif expected_type == "text":
            # Any non-empty text is valid
            return len(response.strip()) > 10
        
        return True
    
    def repair_response(self, response: str) -> str:
        """
        Attempt to repair a malformed response.
        
        Args:
            response: The malformed response
            
        Returns:
            str: Repaired response
        """
        # Remove common issues
        response = response.replace('```json', '').replace('```', '')
        response = response.replace('\\n', ' ').replace('\\"', '"')
        response = response.replace('\"', '"')
        
        # Fix common JSON issues
        response = re.sub(r',\s*}', '}', response)
        response = re.sub(r',\s*]', ']', response)
        
        # Fix unclosed brackets
        open_braces = response.count('{')
        close_braces = response.count('}')
        open_brackets = response.count('[')
        close_brackets = response.count(']')
        
        if open_braces > close_braces:
            response += '}' * (open_braces - close_braces)
        if open_brackets > close_brackets:
            response += ']' * (open_brackets - close_brackets)
        
        # Fix unquoted keys
        def fix_key(match):
            return f'"{match.group(1)}":'
        response = re.sub(r'([a-zA-Z_][a-zA-Z0-9_]*)\s*:', fix_key, response)
        
        return response.strip()
    
    def batch_parse(self, responses: List[str], parser_func: callable) -> List[Any]:
        """
        Parse multiple responses in batch.
        
        Args:
            responses: List of response strings
            parser_func: Function to apply to each response
            
        Returns:
            List[Any]: Parsed results
        """
        results = []
        for response in responses:
            try:
                results.append(parser_func(response))
            except Exception as e:
                logger.error(f"Batch parsing failed: {e}")
                results.append(None)
        return results
    
    def get_parser_stats(self) -> Dict[str, Any]:
        """
        Get parser statistics.
        
        Returns:
            Dict[str, Any]: Parser statistics
        """
        return {
            "strict_mode": self.strict_mode,
            "fallback_enabled": self.fallback_enabled,
            "max_retries": self.max_retries,
        }


# Convenience functions for common parsing tasks

def parse_quality_response(response: str) -> Dict[str, Any]:
    """
    Parse a quality assessment response.
    
    Args:
        response: The response string
        
    Returns:
        Dict[str, Any]: Parsed quality data
    """
    parser = ResponseParser()
    
    result = {
        "quality_grade": parser.parse_quality_grade(response),
        "freshness_level": parser.parse_freshness_level(response),
        "metrics": parser.parse_metrics(response),
        "factors": parser.parse_key_factors(response),
        "recommendations": parser.parse_recommendations(response),
        "sentiment": parser.extract_sentiment(response),
    }
    
    return result


def parse_shelf_life_response(response: str) -> Dict[str, Any]:
    """
    Parse a shelf life response.
    
    Args:
        response: The response string
        
    Returns:
        Dict[str, Any]: Parsed shelf life data
    """
    parser = ResponseParser()
    return parser.parse_shelf_life(response)


def parse_recommendation_response(response: str) -> Dict[str, Any]:
    """
    Parse a recommendation response.
    
    Args:
        response: The response string
        
    Returns:
        Dict[str, Any]: Parsed recommendation data
    """
    parser = ResponseParser()
    
    result = {
        "recommendations": parser.parse_recommendations(response),
        "key_factors": parser.parse_key_factors(response),
        "entities": parser.extract_entities(response),
        "sentiment": parser.extract_sentiment(response),
    }
    
    return result


def parse_structured_response(response: str, model_class: Type[T]) -> T:
    """
    Parse a response into a structured model.
    
    Args:
        response: The response string
        model_class: The Pydantic model class
        
    Returns:
        T: The parsed model
    """
    parser = ResponseParser()
    return parser.parse_structured(response, model_class)


def extract_json_from_response(response: str) -> Dict[str, Any]:
    """
    Extract JSON from a response.
    
    Args:
        response: The response string
        
    Returns:
        Dict[str, Any]: Extracted JSON data
    """
    parser = ResponseParser()
    return parser.parse_json(response)


def validate_llm_response(response: str, expected_type: str = "json") -> bool:
    """
    Validate an LLM response.
    
    Args:
        response: The response string
        expected_type: Expected response type
        
    Returns:
        bool: True if valid
    """
    parser = ResponseParser()
    return parser.validate_response(response, expected_type)


def repair_llm_response(response: str) -> str:
    """
    Repair a malformed LLM response.
    
    Args:
        response: The malformed response
        
    Returns:
        str: Repaired response
    """
    parser = ResponseParser()
    return parser.repair_response(response)



