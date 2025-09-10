"""
Utility functions for AI Ethics Concept Analysis.

This module provides helper functions for data processing, analysis,
and common operations used throughout the package.
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Tuple, Any, Union
from collections import Counter, defaultdict
import re
from pathlib import Path


class DataProcessor:
    """Utility class for data processing operations."""
    
    @staticmethod
    def clean_text(text: str) -> str:
        """
        Clean and preprocess text data.
        
        Args:
            text: Input text to clean
            
        Returns:
            Cleaned text
        """
        if pd.isna(text) or text is None:
            return ""
        
        # Convert to string and strip whitespace
        text = str(text).strip()
        
        # Remove extra whitespace
        text = re.sub(r'\s+', ' ', text)
        
        return text
    
    @staticmethod
    def validate_dataset(df: pd.DataFrame, 
                        required_columns: List[str],
                        text_column: str = "Abst") -> Tuple[bool, List[str]]:
        """
        Validate dataset structure and content.
        
        Args:
            df: DataFrame to validate
            required_columns: List of required column names
            text_column: Name of the text column
            
        Returns:
            Tuple of (is_valid, error_messages)
        """
        errors = []
        
        # Check required columns
        missing_columns = set(required_columns) - set(df.columns)
        if missing_columns:
            errors.append(f"Missing required columns: {missing_columns}")
        
        # Check for empty dataset
        if len(df) == 0:
            errors.append("Dataset is empty")
        
        # Check text column
        if text_column in df.columns:
            empty_text = df[text_column].isna().sum()
            if empty_text > 0:
                errors.append(f"{empty_text} rows have empty text in '{text_column}' column")
        
        return len(errors) == 0, errors
    
    @staticmethod
    def prepare_dataset(df: pd.DataFrame, 
                       text_column: str = "Abstract",
                       id_column: str = "Ind",
                       date_column: str = "Date_of_Publish") -> pd.DataFrame:
        """
        Prepare dataset for analysis by standardizing column names and cleaning data.
        
        Args:
            df: Input DataFrame
            text_column: Name of the text column
            id_column: Name of the ID column
            date_column: Name of the date column
            
        Returns:
            Prepared DataFrame
        """
        df_clean = df.copy()
        
        # Standardize column names
        column_mapping = {
            text_column: "Abst",
            id_column: "Ind", 
            date_column: "Date_of_Publish"
        }
        
        for old_name, new_name in column_mapping.items():
            if old_name in df_clean.columns and old_name != new_name:
                df_clean = df_clean.rename(columns={old_name: new_name})
        
        # Clean text data
        if "Abst" in df_clean.columns:
            df_clean["Abst"] = df_clean["Abst"].apply(DataProcessor.clean_text)
        
        # Ensure ID column is string
        if "Ind" in df_clean.columns:
            df_clean["Ind"] = df_clean["Ind"].astype(str)
        
        # Ensure date column is numeric
        if "Date_of_Publish" in df_clean.columns:
            df_clean["Date_of_Publish"] = pd.to_numeric(df_clean["Date_of_Publish"], errors='coerce')
        
        return df_clean


class ConceptAnalyzer:
    """Utility class for concept analysis operations."""
    
    @staticmethod
    def calculate_concept_statistics(concept_to_dates: Dict[str, List[int]]) -> Dict[str, Dict[str, Any]]:
        """
        Calculate comprehensive statistics for each concept.
        
        Args:
            concept_to_dates: Dictionary mapping concepts to lists of publication dates
            
        Returns:
            Dictionary with statistics for each concept
        """
        stats = {}
        
        for concept, dates in concept_to_dates.items():
            if not dates:
                stats[concept] = {
                    'total_papers': 0,
                    'year_span': 0,
                    'first_year': None,
                    'last_year': None,
                    'peak_year': None,
                    'peak_count': 0,
                    'avg_per_year': 0,
                    'growth_rate': 0
                }
                continue
            
            # Basic counts
            total_papers = len(dates)
            year_counts = Counter(dates)
            years = sorted(year_counts.keys())
            
            # Time span
            year_span = years[-1] - years[0] + 1 if years else 0
            first_year = years[0] if years else None
            last_year = years[-1] if years else None
            
            # Peak analysis
            peak_year = max(year_counts, key=year_counts.get) if year_counts else None
            peak_count = year_counts[peak_year] if peak_year else 0
            
            # Average per year
            avg_per_year = total_papers / year_span if year_span > 0 else 0
            
            # Growth rate (simple linear trend)
            growth_rate = 0
            if len(years) > 1:
                x = np.array(years)
                y = np.array([year_counts[year] for year in years])
                if len(x) > 1:
                    growth_rate = np.polyfit(x, y, 1)[0]  # Linear slope
            
            stats[concept] = {
                'total_papers': total_papers,
                'year_span': year_span,
                'first_year': first_year,
                'last_year': last_year,
                'peak_year': peak_year,
                'peak_count': peak_count,
                'avg_per_year': avg_per_year,
                'growth_rate': growth_rate
            }
        
        return stats
    
    @staticmethod
    def find_concept_correlations(concept_to_dates: Dict[str, Dict[int, int]], 
                                min_correlation: float = 0.3) -> Dict[Tuple[str, str], float]:
        """
        Find correlations between concepts based on temporal patterns.
        
        Args:
            concept_to_dates: Dictionary mapping concepts to year-frequency data
            min_correlation: Minimum correlation threshold to report
            
        Returns:
            Dictionary of concept pairs and their correlations
        """
        correlations = {}
        concepts = list(concept_to_dates.keys())
        
        # Get all years present in the data
        all_years = set()
        for year_data in concept_to_dates.values():
            all_years.update(year_data.keys())
        all_years = sorted(list(all_years))
        
        # Create vectors for each concept
        concept_vectors = {}
        for concept in concepts:
            vector = []
            for year in all_years:
                vector.append(concept_to_dates[concept].get(year, 0))
            concept_vectors[concept] = np.array(vector)
        
        # Calculate correlations
        for i, concept1 in enumerate(concepts):
            for j, concept2 in enumerate(concepts[i+1:], i+1):
                corr = np.corrcoef(concept_vectors[concept1], concept_vectors[concept2])[0, 1]
                if not np.isnan(corr) and abs(corr) >= min_correlation:
                    correlations[(concept1, concept2)] = corr
        
        return correlations
    
    @staticmethod
    def identify_emerging_concepts(concept_to_dates: Dict[str, Dict[int, int]], 
                                 recent_years: int = 5,
                                 threshold: float = 0.5) -> List[str]:
        """
        Identify concepts that have emerged recently.
        
        Args:
            concept_to_dates: Dictionary mapping concepts to year-frequency data
            recent_years: Number of recent years to consider
            threshold: Minimum proportion of papers in recent years
            
        Returns:
            List of emerging concept names
        """
        current_year = max(max(dates.keys()) for dates in concept_to_dates.values() if dates)
        recent_cutoff = current_year - recent_years + 1
        
        emerging_concepts = []
        
        for concept, year_data in concept_to_dates.items():
            if not year_data:
                continue
            
            total_papers = sum(year_data.values())
            recent_papers = sum(count for year, count in year_data.items() if year >= recent_cutoff)
            
            if total_papers > 0:
                recent_proportion = recent_papers / total_papers
                if recent_proportion >= threshold:
                    emerging_concepts.append(concept)
        
        return emerging_concepts
    
    @staticmethod
    def identify_declining_concepts(concept_to_dates: Dict[str, Dict[int, int]], 
                                  recent_years: int = 5,
                                  threshold: float = 0.3) -> List[str]:
        """
        Identify concepts that have declined recently.
        
        Args:
            concept_to_dates: Dictionary mapping concepts to year-frequency data
            recent_years: Number of recent years to consider
            threshold: Maximum proportion of papers in recent years
            
        Returns:
            List of declining concept names
        """
        current_year = max(max(dates.keys()) for dates in concept_to_dates.values() if dates)
        recent_cutoff = current_year - recent_years + 1
        
        declining_concepts = []
        
        for concept, year_data in concept_to_dates.items():
            if not year_data:
                continue
            
            total_papers = sum(year_data.values())
            recent_papers = sum(count for year, count in year_data.items() if year >= recent_cutoff)
            
            if total_papers > 0:
                recent_proportion = recent_papers / total_papers
                if recent_proportion <= threshold:
                    declining_concepts.append(concept)
        
        return declining_concepts


class ReportGenerator:
    """Utility class for generating analysis reports."""
    
    @staticmethod
    def generate_summary_report(analyzer, output_path: str) -> None:
        """
        Generate a comprehensive summary report.
        
        Args:
            analyzer: AIEthicsAnalyzer instance
            output_path: Path to save the report
        """
        report_lines = []
        report_lines.append("# AI Ethics Concept Analysis Report")
        report_lines.append("=" * 50)
        report_lines.append("")
        
        # Dataset summary
        report_lines.append("## Dataset Summary")
        report_lines.append(f"- Total papers: {len(analyzer.df)}")
        report_lines.append(f"- Date range: {analyzer.df['Date_of_Publish'].min()} - {analyzer.df['Date_of_Publish'].max()}")
        report_lines.append(f"- Concepts identified: {len(analyzer.concepts)}")
        report_lines.append("")
        
        # Concept statistics
        if analyzer.concept_to_dates:
            stats = ConceptAnalyzer.calculate_concept_statistics(analyzer.concept_to_dates)
            
            report_lines.append("## Concept Statistics")
            report_lines.append("")
            
            for concept, stat in stats.items():
                report_lines.append(f"### {concept}")
                report_lines.append(f"- Total papers: {stat['total_papers']}")
                report_lines.append(f"- Year span: {stat['year_span']} years")
                report_lines.append(f"- First appearance: {stat['first_year']}")
                report_lines.append(f"- Peak year: {stat['peak_year']} ({stat['peak_count']} papers)")
                report_lines.append(f"- Average per year: {stat['avg_per_year']:.1f}")
                report_lines.append(f"- Growth rate: {stat['growth_rate']:.2f}")
                report_lines.append("")
        
        # Emerging and declining concepts
        if analyzer.concept_to_dates:
            emerging = ConceptAnalyzer.identify_emerging_concepts(analyzer.concept_to_dates)
            declining = ConceptAnalyzer.identify_declining_concepts(analyzer.concept_to_dates)
            
            report_lines.append("## Trend Analysis")
            report_lines.append("")
            report_lines.append(f"### Emerging Concepts (last 5 years): {', '.join(emerging)}")
            report_lines.append(f"### Declining Concepts (last 5 years): {', '.join(declining)}")
            report_lines.append("")
        
        # Save report
        with open(output_path, 'w') as f:
            f.write('\n'.join(report_lines))
        
        print(f"Summary report saved to {output_path}")


def load_sample_data() -> pd.DataFrame:
    """
    Load sample data for testing and demonstration.
    
    Returns:
        Sample DataFrame with AI ethics papers
    """
    sample_data = {
        'Ind': ['1', '2', '3', '4', '5'],
        'Abst': [
            'This paper discusses bias and fairness in machine learning algorithms.',
            'We examine privacy concerns in AI systems and propose solutions.',
            'Ethical considerations in healthcare AI applications are explored.',
            'The societal impact of artificial intelligence is critically analyzed.',
            'Teaching AI ethics in computer science curricula is essential.'
        ],
        'Date_of_Publish': [2020, 2021, 2022, 2023, 2023],
        'Title': [
            'Bias in ML Algorithms',
            'Privacy in AI Systems', 
            'Healthcare AI Ethics',
            'AI Societal Impact',
            'Teaching AI Ethics'
        ]
    }
    
    return pd.DataFrame(sample_data)
