#!/usr/bin/env python3
"""
Command-line interface for AI Ethics Concept Analysis.

This module provides a command-line interface for running concept analysis
from the terminal.
"""

import argparse
import asyncio
import os
import sys
from pathlib import Path

from .analyzer import AIEthicsAnalyzer
from .utils import ReportGenerator


def setup_args():
    """Set up command-line arguments."""
    parser = argparse.ArgumentParser(
        description="AI Ethics Concept Analysis Tool",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Basic analysis
  ai-ethics-analyze --dataset data/papers.csv --output results/
  
  # Analysis with custom concepts
  ai-ethics-analyze --dataset data/papers.csv --custom-concepts concepts.json
  
  # Analysis with specific time range
  ai-ethics-analyze --dataset data/papers.csv --start-year 2020 --end-year 2024
        """
    )
    
    # Required arguments
    parser.add_argument(
        "--dataset",
        required=True,
        help="Path to the CSV dataset file"
    )
    
    parser.add_argument(
        "--output",
        required=True,
        help="Output directory for results"
    )
    
    # Optional arguments
    parser.add_argument(
        "--api-key",
        help="OpenAI API key (or set OPENAI_API_KEY environment variable)"
    )
    
    parser.add_argument(
        "--text-column",
        default="Abst",
        help="Name of the text column (default: Abst)"
    )
    
    parser.add_argument(
        "--id-column",
        default="Ind",
        help="Name of the ID column (default: Ind)"
    )
    
    parser.add_argument(
        "--date-column",
        default="Date_of_Publish",
        help="Name of the date column (default: Date_of_Publish)"
    )
    
    parser.add_argument(
        "--seed",
        default="AI Ethics",
        help="Seed concept for generation (default: AI Ethics)"
    )
    
    parser.add_argument(
        "--n-synth",
        type=int,
        default=1,
        help="Number of synthesis rounds (default: 1)"
    )
    
    parser.add_argument(
        "--start-year",
        type=int,
        default=1985,
        help="Start year for analysis (default: 1985)"
    )
    
    parser.add_argument(
        "--end-year",
        type=int,
        default=2024,
        help="End year for analysis (default: 2024)"
    )
    
    parser.add_argument(
        "--custom-concepts",
        help="Path to JSON file with custom concepts"
    )
    
    parser.add_argument(
        "--auto-confirm",
        action="store_true",
        help="Auto-confirm all prompts (for batch processing)"
    )
    
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Enable verbose output"
    )
    
    return parser


def load_custom_concepts(filepath):
    """Load custom concepts from JSON file."""
    import json
    
    with open(filepath, 'r') as f:
        concepts = json.load(f)
    
    if not isinstance(concepts, list):
        raise ValueError("Custom concepts file must contain a list of concept objects")
    
    for concept in concepts:
        if not isinstance(concept, dict) or 'name' not in concept or 'prompt' not in concept:
            raise ValueError("Each concept must have 'name' and 'prompt' fields")
    
    return concepts


async def run_analysis(args):
    """Run the complete analysis pipeline."""
    
    # Set up API key
    if args.api_key:
        os.environ["OPENAI_API_KEY"] = args.api_key
    elif not os.environ.get("OPENAI_API_KEY"):
        print("Error: OpenAI API key not provided. Use --api-key or set OPENAI_API_KEY environment variable.")
        return 1
    
    # Validate dataset
    if not Path(args.dataset).exists():
        print(f"Error: Dataset file not found: {args.dataset}")
        return 1
    
    # Create output directory
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    try:
        # Initialize analyzer
        print("Initializing AI Ethics Analyzer...")
        analyzer = AIEthicsAnalyzer(
            dataset_path=args.dataset,
            text_column=args.text_column,
            id_column=args.id_column,
            date_column=args.date_column,
            openai_api_key=args.api_key
        )
        
        if args.verbose:
            print(f"Loaded {len(analyzer.df)} papers")
            print(f"Date range: {analyzer.df[args.date_column].min()} - {analyzer.df[args.date_column].max()}")
        
        # Generate concepts
        print("Generating concepts...")
        await analyzer.generate_concepts(
            seed=args.seed,
            n_synth=args.n_synth,
            auto_confirm=args.auto_confirm
        )
        
        if args.verbose:
            print(f"Generated {len(analyzer.concepts)} concepts")
            for concept_id, concept in analyzer.concepts.items():
                print(f"  - {concept.name}")
        
        # Add custom concepts
        if args.custom_concepts:
            print("Adding custom concepts...")
            custom_concepts = load_custom_concepts(args.custom_concepts)
            
            for concept in custom_concepts:
                if args.verbose:
                    print(f"  Adding: {concept['name']}")
                await analyzer.add_custom_concept(
                    name=concept["name"],
                    prompt=concept["prompt"]
                )
        
        # Score concepts
        print("Scoring concepts...")
        await analyzer.score_concepts(auto_confirm=args.auto_confirm)
        
        # Analyze temporal trends
        print("Analyzing temporal trends...")
        concept_to_dates = analyzer.analyze_temporal_trends()
        
        # Get yearly analysis
        print("Performing yearly analysis...")
        yearly_analysis = analyzer.get_yearly_analysis(
            start_year=args.start_year,
            end_year=args.end_year
        )
        
        # Create visualizations
        print("Creating visualizations...")
        from .visualizer import ConceptVisualizer
        visualizer = ConceptVisualizer(concept_to_dates, yearly_analysis)
        visualizer.create_all_visualizations(str(output_dir / "plots"))
        
        # Export results
        print("Exporting results...")
        analyzer.export_results(str(output_dir))
        
        # Generate report
        print("Generating summary report...")
        ReportGenerator.generate_summary_report(
            analyzer, 
            str(output_dir / "analysis_report.md")
        )
        
        # Print summary
        print("\n" + "="*50)
        print("ANALYSIS COMPLETE")
        print("="*50)
        
        summary = analyzer.get_summary()
        print(f"Total papers analyzed: {summary['total_papers']}")
        print(f"Concepts generated: {summary['concepts_generated']}")
        print(f"Documents scored: {summary['concepts_scored']}")
        
        concept_summary = analyzer.get_concept_summary()
        print(f"\nTop concepts by frequency:")
        for concept, count in sorted(concept_summary.items(), key=lambda x: x[1], reverse=True)[:5]:
            print(f"  {concept}: {count} papers")
        
        print(f"\nResults saved to: {output_dir.absolute()}")
        
        return 0
        
    except Exception as e:
        print(f"Error during analysis: {e}")
        if args.verbose:
            import traceback
            traceback.print_exc()
        return 1


def main():
    """Main entry point for the CLI."""
    parser = setup_args()
    args = parser.parse_args()
    
    # Run the analysis
    exit_code = asyncio.run(run_analysis(args))
    sys.exit(exit_code)


if __name__ == "__main__":
    main()
