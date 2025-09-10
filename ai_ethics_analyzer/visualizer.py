"""
Visualization module for AI Ethics Concept Analysis.

This module provides comprehensive visualization capabilities for concept trends,
temporal analysis, and statistical summaries.
"""

import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Tuple, Any
from pathlib import Path
from collections import defaultdict
from matplotlib.colors import LinearSegmentedColormap

# Set default style
plt.style.use('default')
sns.set_palette("husl")


class ConceptVisualizer:
    """
    Visualization class for AI Ethics concept analysis.
    
    Provides methods for creating various types of visualizations including
    trend analysis, proportional analysis, heatmaps, and temporal patterns.
    """
    
    def __init__(self, 
                 concept_to_dates: Optional[Dict[str, Dict[int, int]]] = None,
                 year_to_concepts: Optional[Dict[int, Dict[str, Any]]] = None):
        """
        Initialize the visualizer.
        
        Args:
            concept_to_dates: Dictionary mapping concepts to year-frequency data
            year_to_concepts: Dictionary mapping years to concept data
        """
        self.concept_to_dates = concept_to_dates or {}
        self.year_to_concepts = year_to_concepts or {}
        
        # Set default parameters
        plt.rcParams.update({
            'font.size': 12,
            'figure.figsize': (12, 8),
            'axes.grid': True,
            'grid.alpha': 0.3
        })
    
    def plot_concept_trends(self, 
                           figsize: Tuple[int, int] = (15, 10),
                           save_path: Optional[str] = None) -> plt.Figure:
        """
        Plot trend lines for all concepts over time.
        
        Args:
            figsize: Figure size (width, height)
            save_path: Path to save the plot
            
        Returns:
            matplotlib Figure object
        """
        if not self.concept_to_dates:
            raise ValueError("No concept data available. Run analyze_temporal_trends() first.")
        
        fig, ax = plt.subplots(figsize=figsize)
        
        # Get unique colors for each concept
        concepts = list(self.concept_to_dates.keys())
        colors = plt.cm.viridis(np.linspace(0, 1, len(concepts)))
        
        # Plot each concept
        for concept, color in zip(concepts, colors):
            years = sorted(self.concept_to_dates[concept].keys())
            frequencies = [self.concept_to_dates[concept][year] for year in years]
            
            ax.plot(years, frequencies, 
                   marker='o', linestyle='-', 
                   color=color, label=concept, 
                   linewidth=2, markersize=4)
        
        ax.set_title('AI Ethics Concept Trends Over Time', fontsize=16, fontweight='bold')
        ax.set_xlabel('Year', fontsize=14)
        ax.set_ylabel('Number of Papers', fontsize=14)
        ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        return fig
    
    def plot_concept_proportions_stacked(self, 
                                       figsize: Tuple[int, int] = (15, 8),
                                       save_path: Optional[str] = None) -> plt.Figure:
        """
        Plot stacked bar chart showing concept proportions over time.
        
        Args:
            figsize: Figure size (width, height)
            save_path: Path to save the plot
            
        Returns:
            matplotlib Figure object
        """
        if not self.year_to_concepts:
            raise ValueError("No yearly data available. Run get_yearly_analysis() first.")
        
        fig, ax = plt.subplots(figsize=figsize)
        
        # Extract concepts (excluding total articles)
        concepts = set()
        for year_data in self.year_to_concepts.values():
            concepts.update(k for k in year_data.keys() if k != 'total articles')
        concepts = sorted(list(concepts))
        
        # Get years and prepare data
        years = sorted(self.year_to_concepts.keys())
        colors = plt.cm.viridis(np.linspace(0, 1, len(concepts)))
        
        # Calculate proportions
        bottom = np.zeros(len(years))
        
        for concept, color in zip(concepts, colors):
            proportions = []
            for year in years:
                year_data = self.year_to_concepts[year]
                total = year_data.get('total articles', 1)
                count = year_data.get(concept, 0)
                proportion = (count / total * 100) if total > 0 else 0
                proportions.append(proportion)
            
            ax.bar(years, proportions, bottom=bottom, 
                  label=concept, color=color, alpha=0.8)
            bottom += np.array(proportions)
        
        ax.set_title('Proportion of Papers per Concept Over Time', 
                    fontsize=16, fontweight='bold')
        ax.set_xlabel('Year', fontsize=14)
        ax.set_ylabel('Percentage of Total Papers', fontsize=14)
        ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        return fig
    
    def plot_concept_proportions_lines(self, 
                                     figsize: Tuple[int, int] = (15, 8),
                                     save_path: Optional[str] = None) -> plt.Figure:
        """
        Plot line chart showing concept proportions over time.
        
        Args:
            figsize: Figure size (width, height)
            save_path: Path to save the plot
            
        Returns:
            matplotlib Figure object
        """
        if not self.year_to_concepts:
            raise ValueError("No yearly data available. Run get_yearly_analysis() first.")
        
        fig, ax = plt.subplots(figsize=figsize)
        
        # Extract concepts
        concepts = set()
        for year_data in self.year_to_concepts.values():
            concepts.update(k for k in year_data.keys() if k != 'total articles')
        concepts = sorted(list(concepts))
        
        years = sorted(self.year_to_concepts.keys())
        colors = plt.cm.viridis(np.linspace(0, 1, len(concepts)))
        
        for concept, color in zip(concepts, colors):
            proportions = []
            for year in years:
                year_data = self.year_to_concepts[year]
                total = year_data.get('total articles', 1)
                count = year_data.get(concept, 0)
                proportion = (count / total * 100) if total > 0 else 0
                proportions.append(proportion)
            
            ax.plot(years, proportions, 
                   marker='o', linestyle='-', 
                   color=color, label=concept, 
                   linewidth=2, markersize=4)
        
        ax.set_title('Trend of Concept Proportions Over Time', 
                    fontsize=16, fontweight='bold')
        ax.set_xlabel('Year', fontsize=14)
        ax.set_ylabel('Percentage of Total Papers', fontsize=14)
        ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        return fig
    
    def plot_concept_heatmap(self, 
                           figsize: Tuple[int, int] = (20, 12),
                           save_path: Optional[str] = None) -> plt.Figure:
        """
        Plot heatmap showing concept proportions across years.
        
        Args:
            figsize: Figure size (width, height)
            save_path: Path to save the plot
            
        Returns:
            matplotlib Figure object
        """
        if not self.year_to_concepts:
            raise ValueError("No yearly data available. Run get_yearly_analysis() first.")
        
        # Prepare data for heatmap
        concepts = set()
        for year_data in self.year_to_concepts.values():
            concepts.update(k for k in year_data.keys() if k != 'total articles')
        concepts = sorted(list(concepts))
        
        years = sorted(self.year_to_concepts.keys())
        
        # Create DataFrame
        heatmap_data = []
        for year in years:
            year_data = self.year_to_concepts[year]
            total = year_data.get('total articles', 1)
            row = []
            for concept in concepts:
                count = year_data.get(concept, 0)
                proportion = (count / total * 100) if total > 0 else 0
                row.append(proportion)
            heatmap_data.append(row)
        
        df_heatmap = pd.DataFrame(heatmap_data, 
                                index=years, 
                                columns=concepts)
        
        # Create custom colormap
        cmap = LinearSegmentedColormap.from_list("custom", ["blue", "red"], N=256)
        
        fig, ax = plt.subplots(figsize=figsize)
        
        sns.heatmap(df_heatmap, 
                   annot=True, 
                   cmap=cmap, 
                   linewidths=0.5,
                   fmt=".1f",
                   annot_kws={'size': 8},
                   ax=ax)
        
        ax.set_title('Heatmap of Concept Proportions Over Years', 
                    fontsize=18, fontweight='bold')
        ax.set_xlabel('Concepts', fontsize=14)
        ax.set_ylabel('Year', fontsize=14)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        return fig
    
    def plot_concept_distribution(self, 
                                figsize: Tuple[int, int] = (12, 8),
                                save_path: Optional[str] = None) -> plt.Figure:
        """
        Plot bar chart showing total distribution of concepts.
        
        Args:
            figsize: Figure size (width, height)
            save_path: Path to save the plot
            
        Returns:
            matplotlib Figure object
        """
        if not self.concept_to_dates:
            raise ValueError("No concept data available. Run analyze_temporal_trends() first.")
        
        # Calculate total counts for each concept
        concept_totals = {}
        for concept, year_data in self.concept_to_dates.items():
            concept_totals[concept] = sum(year_data.values())
        
        # Sort by count
        sorted_concepts = sorted(concept_totals.items(), key=lambda x: x[1], reverse=True)
        concepts, counts = zip(*sorted_concepts)
        
        fig, ax = plt.subplots(figsize=figsize)
        
        bars = ax.bar(range(len(concepts)), counts, 
                     color=plt.cm.viridis(np.linspace(0, 1, len(concepts))))
        
        ax.set_title('Total Distribution of AI Ethics Concepts', 
                    fontsize=16, fontweight='bold')
        ax.set_xlabel('Concepts', fontsize=14)
        ax.set_ylabel('Total Number of Papers', fontsize=14)
        ax.set_xticks(range(len(concepts)))
        ax.set_xticklabels(concepts, rotation=45, ha='right')
        
        # Add value labels on bars
        for bar, count in zip(bars, counts):
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height + 0.5,
                   f'{count}', ha='center', va='bottom')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        return fig
    
    def plot_yearly_totals(self, 
                          figsize: Tuple[int, int] = (12, 6),
                          save_path: Optional[str] = None) -> plt.Figure:
        """
        Plot total number of papers per year.
        
        Args:
            figsize: Figure size (width, height)
            save_path: Path to save the plot
            
        Returns:
            matplotlib Figure object
        """
        if not self.year_to_concepts:
            raise ValueError("No yearly data available. Run get_yearly_analysis() first.")
        
        years = sorted(self.year_to_concepts.keys())
        totals = [self.year_to_concepts[year].get('total articles', 0) for year in years]
        
        fig, ax = plt.subplots(figsize=figsize)
        
        ax.plot(years, totals, marker='o', linewidth=2, markersize=6)
        ax.fill_between(years, totals, alpha=0.3)
        
        ax.set_title('Total Number of AI Ethics Papers per Year', 
                    fontsize=16, fontweight='bold')
        ax.set_xlabel('Year', fontsize=14)
        ax.set_ylabel('Number of Papers', fontsize=14)
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        return fig
    
    def create_all_visualizations(self, output_dir: str) -> None:
        """
        Create all available visualizations and save them.
        
        Args:
            output_dir: Directory to save all visualizations
        """
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        print(f"Creating visualizations in {output_dir}...")
        
        # Create all plots
        try:
            self.plot_concept_trends(save_path=str(output_path / "concept_trends.png"))
            print("✓ Concept trends plot created")
        except Exception as e:
            print(f"✗ Failed to create concept trends plot: {e}")
        
        try:
            self.plot_concept_proportions_stacked(save_path=str(output_path / "proportions_stacked.png"))
            print("✓ Stacked proportions plot created")
        except Exception as e:
            print(f"✗ Failed to create stacked proportions plot: {e}")
        
        try:
            self.plot_concept_proportions_lines(save_path=str(output_path / "proportions_lines.png"))
            print("✓ Line proportions plot created")
        except Exception as e:
            print(f"✗ Failed to create line proportions plot: {e}")
        
        try:
            self.plot_concept_heatmap(save_path=str(output_path / "concept_heatmap.png"))
            print("✓ Concept heatmap created")
        except Exception as e:
            print(f"✗ Failed to create concept heatmap: {e}")
        
        try:
            self.plot_concept_distribution(save_path=str(output_path / "concept_distribution.png"))
            print("✓ Concept distribution plot created")
        except Exception as e:
            print(f"✗ Failed to create concept distribution plot: {e}")
        
        try:
            self.plot_yearly_totals(save_path=str(output_path / "yearly_totals.png"))
            print("✓ Yearly totals plot created")
        except Exception as e:
            print(f"✗ Failed to create yearly totals plot: {e}")
        
        print(f"All visualizations saved to {output_dir}")
    
    def show_plots(self) -> None:
        """Display all plots (for interactive use)."""
        try:
            self.plot_concept_trends()
            plt.show()
        except Exception as e:
            print(f"Could not display concept trends: {e}")
        
        try:
            self.plot_concept_proportions_stacked()
            plt.show()
        except Exception as e:
            print(f"Could not display stacked proportions: {e}")
        
        try:
            self.plot_concept_heatmap()
            plt.show()
        except Exception as e:
            print(f"Could not display heatmap: {e}")
