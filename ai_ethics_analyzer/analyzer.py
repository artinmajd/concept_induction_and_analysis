"""
Main analyzer class for AI Ethics Concept Analysis.

This module contains the AIEthicsAnalyzer class which orchestrates the entire
concept induction and analysis pipeline.
"""

import os
import pandas as pd
import numpy as np
import asyncio
from typing import Dict, List, Optional, Tuple, Any
import pickle
from pathlib import Path

try:
    import text_lloom.workbench as wb
except ImportError as e:
    print(f"text_lloom not installed. Please install with: pip install text-lloom")
    print(f"Error: {e}")
    wb = None


class AIEthicsAnalyzer:
    """
    Main class for AI Ethics concept analysis using text_lloom.
    
    This class provides a high-level interface for:
    - Loading and preprocessing research paper datasets
    - Generating AI ethics concepts using LLM-powered analysis
    - Scoring documents against identified concepts
    - Performing temporal analysis of concept trends
    - Exporting results and visualizations
    """
    
    def __init__(self, 
                 dataset_path: str,
                 text_column: str = "Abst",
                 id_column: str = "Ind",
                 date_column: str = "Date_of_Publish",
                 openai_api_key: Optional[str] = None):
        """
        Initialize the AI Ethics Analyzer.
        
        Args:
            dataset_path: Path to the CSV dataset
            text_column: Name of the column containing abstract text
            id_column: Name of the column containing unique identifiers
            date_column: Name of the column containing publication dates
            openai_api_key: OpenAI API key (if not set in environment)
        """
        self.dataset_path = dataset_path
        self.text_column = text_column
        self.id_column = id_column
        self.date_column = date_column
        
        # Set up OpenAI API key
        if openai_api_key:
            os.environ["OPENAI_API_KEY"] = openai_api_key
        elif not os.environ.get("OPENAI_API_KEY"):
            raise ValueError("OpenAI API key not provided. Set OPENAI_API_KEY environment variable or pass openai_api_key parameter.")
        
        # Initialize components
        self.df = None
        self.lloom_instance = None
        self.concepts = {}
        self.score_df = None
        self.concept_to_dates = {}
        self.year_to_concepts = {}
        
        # Load data
        self._load_data()
        self._setup_lloom()
    
    def _load_data(self) -> None:
        """Load and preprocess the dataset."""
        print("Loading dataset...")
        self.df = pd.read_csv(self.dataset_path)
        
        # Rename abstract column if needed
        if 'Abstract' in self.df.columns and self.text_column == 'Abst':
            self.df = self.df.rename(columns={'Abstract': 'Abst'})
        
        # Check for missing values
        missing_abstract = self.df[self.df[self.text_column].isna()]
        missing_dates = self.df[self.df[self.date_column].isna()]
        
        if not missing_abstract.empty:
            print(f"Warning: {len(missing_abstract)} rows with missing abstracts")
        if not missing_dates.empty:
            print(f"Warning: {len(missing_dates)} rows with missing dates")
        
        print(f"Loaded {len(self.df)} papers")
    
    def _setup_lloom(self) -> None:
        """Set up the LLooM instance."""
        if wb is None:
            raise ImportError("text_lloom is required but not installed")
        
        print("Setting up LLooM instance...")
        self.lloom_instance = wb.lloom(
            df=self.df,
            text_col=self.text_column,
            id_col=self.id_column
        )
    
    async def generate_concepts(self, 
                              seed: str = "AI Ethics",
                              n_synth: int = 1,
                              auto_confirm: bool = False) -> Dict[str, Any]:
        """
        Generate AI ethics concepts using LLooM.
        
        Args:
            seed: Seed concept for generation
            n_synth: Number of synthesis rounds
            auto_confirm: Whether to auto-confirm generation (for batch processing)
            
        Returns:
            Dictionary containing generation results
        """
        print(f"Generating concepts with seed: '{seed}'")
        
        if auto_confirm:
            # For automated processing, we'll need to handle the interactive prompt
            # This is a simplified version - in practice, you might need more sophisticated handling
            pass
        
        result = await self.lloom_instance.gen(seed=seed, n_synth=n_synth)
        
        # Store concepts
        self.concepts = self.lloom_instance.concepts
        
        print(f"Generated {len(self.concepts)} concepts")
        return result
    
    async def add_custom_concept(self, name: str, prompt: str) -> None:
        """
        Add a custom concept to the analysis.
        
        Args:
            name: Name of the concept
            prompt: Prompt for concept identification
        """
        print(f"Adding custom concept: {name}")
        await self.lloom_instance.add(name=name, prompt=prompt)
        self.concepts = self.lloom_instance.concepts
    
    async def score_concepts(self, auto_confirm: bool = False) -> pd.DataFrame:
        """
        Score all documents against identified concepts.
        
        Args:
            auto_confirm: Whether to auto-confirm scoring (for batch processing)
            
        Returns:
            DataFrame with concept scores
        """
        print("Scoring documents against concepts...")
        
        if auto_confirm:
            # Handle auto-confirmation for batch processing
            pass
        
        self.score_df = await self.lloom_instance.score()
        self.score_df = self.lloom_instance.get_score_df()
        
        print(f"Scored {len(self.score_df)} document-concept pairs")
        return self.score_df
    
    def get_concept_summary(self) -> Dict[str, int]:
        """
        Get summary statistics for each concept.
        
        Returns:
            Dictionary mapping concept names to document counts
        """
        if self.score_df is None:
            raise ValueError("Concepts not scored yet. Run score_concepts() first.")
        
        # Filter for high-confidence matches (score == 1.0)
        high_confidence = self.score_df[self.score_df['score'] == 1.0]
        concept_counts = high_confidence.groupby('concept_name').size().to_dict()
        
        return concept_counts
    
    def analyze_temporal_trends(self) -> Dict[str, Dict[int, int]]:
        """
        Analyze temporal trends of concepts over time.
        
        Returns:
            Dictionary mapping concepts to year-frequency dictionaries
        """
        if self.score_df is None:
            raise ValueError("Concepts not scored yet. Run score_concepts() first.")
        
        # Get high-confidence matches
        high_confidence = self.score_df[self.score_df['score'] == 1.0]
        
        # Group by concept and get document IDs
        grouped = high_confidence.groupby('concept_name')[self.id_column].apply(list)
        concept_to_ids = grouped.to_dict()
        
        # Create mapping from ID to publication date
        id_to_date = pd.Series(self.df[self.date_column].values, index=self.df[self.id_column]).to_dict()
        
        # Build concept-to-dates mapping
        self.concept_to_dates = {}
        for concept, ids in concept_to_ids.items():
            publish_dates = [id_to_date[int(i)] for i in ids if int(i) in id_to_date]
            self.concept_to_dates[concept] = sorted(publish_dates)
        
        # Count frequencies by year
        from collections import Counter
        for concept in self.concept_to_dates:
            date_counts = Counter(self.concept_to_dates[concept])
            self.concept_to_dates[concept] = dict(date_counts)
        
        return self.concept_to_dates
    
    def get_yearly_analysis(self, start_year: int = 1985, end_year: int = 2024) -> Dict[int, Dict[str, Any]]:
        """
        Get comprehensive yearly analysis including proportions.
        
        Args:
            start_year: Starting year for analysis
            end_year: Ending year for analysis
            
        Returns:
            Dictionary with yearly concept analysis
        """
        if not self.concept_to_dates:
            self.analyze_temporal_trends()
        
        from collections import defaultdict
        
        years_span = list(range(start_year, end_year))
        self.year_to_concepts = defaultdict(dict)
        
        # Initialize all years with zero counts
        for year in years_span:
            for concept in self.concept_to_dates.keys():
                self.year_to_concepts[year][concept] = 0
        
        # Fill in actual counts
        for concept, dates in self.concept_to_dates.items():
            for year, count in dates.items():
                if int(year) in years_span:
                    self.year_to_concepts[int(year)][concept] = count
        
        # Calculate totals and proportions
        for year, info in self.year_to_concepts.items():
            total = sum(count for concept, count in info.items() if concept != 'total articles')
            info['total articles'] = total
            
            # Calculate proportions
            for concept, count in info.items():
                if concept != 'total articles':
                    info[f'{concept}_proportion'] = (count / total * 100) if total > 0 else 0
        
        return dict(self.year_to_concepts)
    
    def export_results(self, output_path: str) -> None:
        """
        Export analysis results to CSV files.
        
        Args:
            output_path: Directory to save results
        """
        output_dir = Path(output_path)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # Export concept scores
        if self.score_df is not None:
            self.score_df.to_csv(output_dir / "concept_scores.csv", index=False)
        
        # Export temporal analysis
        if self.concept_to_dates:
            temporal_df = pd.DataFrame(self.concept_to_dates).fillna(0)
            temporal_df.to_csv(output_dir / "temporal_analysis.csv")
        
        # Export yearly analysis
        if self.year_to_concepts:
            yearly_df = pd.DataFrame(self.year_to_concepts).T
            yearly_df.to_csv(output_dir / "yearly_analysis.csv")
        
        print(f"Results exported to {output_dir}")
    
    def save_session(self, filepath: str) -> None:
        """
        Save the current analysis session.
        
        Args:
            filepath: Path to save the session file
        """
        if self.lloom_instance:
            self.lloom_instance.save(folder=str(Path(filepath).parent), 
                                   file_name=Path(filepath).stem)
        print(f"Session saved to {filepath}")
    
    def load_session(self, filepath: str) -> None:
        """
        Load a previously saved analysis session.
        
        Args:
            filepath: Path to the session file
        """
        with open(filepath, "rb") as f:
            self.lloom_instance = pickle.load(f)
        
        # Update related attributes
        self.concepts = self.lloom_instance.concepts
        print(f"Session loaded from {filepath}")
    
    def get_summary(self) -> Dict[str, Any]:
        """
        Get a summary of the current analysis.
        
        Returns:
            Dictionary with analysis summary
        """
        summary = {
            "total_papers": len(self.df),
            "concepts_generated": len(self.concepts),
            "concepts_scored": len(self.score_df) if self.score_df is not None else 0,
            "temporal_analysis": len(self.concept_to_dates) > 0,
            "yearly_analysis": len(self.year_to_concepts) > 0
        }
        
        if self.lloom_instance:
            try:
                cost_time_summary = self.lloom_instance.summary()
                summary["lloom_summary"] = cost_time_summary
            except:
                pass
        
        return summary
