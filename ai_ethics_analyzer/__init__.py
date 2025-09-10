"""
AI Ethics Concept Analysis Package

A comprehensive tool for analyzing AI ethics concepts in academic literature
using automated concept induction and temporal analysis.
"""

from .analyzer import AIEthicsAnalyzer
from .visualizer import ConceptVisualizer
from .utils import DataProcessor, ConceptAnalyzer

__version__ = "1.0.0"
__author__ = "Artin Majd"
__email__ = "your.email@example.com"

__all__ = [
    "AIEthicsAnalyzer",
    "ConceptVisualizer", 
    "DataProcessor",
    "ConceptAnalyzer"
]
