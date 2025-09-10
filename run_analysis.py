#!/usr/bin/env python3
"""
Simple script to run AI Ethics Concept Analysis on your dataset.

Usage:
    python run_analysis.py --dataset your_dataset.csv --output results/
"""

import argparse
import asyncio
import os
import sys
from pathlib import Path

# Add current directory to path for imports
sys.path.append(str(Path(__file__).parent))

from ai_ethics_analyzer import AIEthicsAnalyzer, ConceptVisualizer
from ai_ethics_analyzer.utils import ReportGenerator
from load_config import load_config, validate_config, print_config


async def run_analysis(dataset_path, output_dir, api_key=None, start_year=1985, end_year=2024):
    """
    Run the complete AI Ethics concept analysis.
    
    Args:
        dataset_path: Path to your CSV dataset
        output_dir: Directory to save results
        api_key: OpenAI API key (optional if set in environment)
        start_year: Start year for analysis
        end_year: End year for analysis
    """
    
    # Set up API key
    if api_key:
        os.environ["OPENAI_API_KEY"] = api_key
    elif not os.environ.get("OPENAI_API_KEY"):
        print("❌ Error: OpenAI API key not provided!")
        print("   Set OPENAI_API_KEY environment variable or use --api-key")
        print("   Get your API key from: https://platform.openai.com/api-keys")
        return False
    
    # Check if dataset exists
    if not Path(dataset_path).exists():
        print(f"❌ Error: Dataset file not found: {dataset_path}")
        return False
    
    # Create output directory
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    try:
        print("🚀 Starting AI Ethics Concept Analysis...")
        print(f"📊 Dataset: {dataset_path}")
        print(f"📁 Output: {output_dir}")
        print()
        
        # Step 1: Initialize analyzer
        print("1️⃣ Initializing analyzer...")
        analyzer = AIEthicsAnalyzer(
            dataset_path=dataset_path,
            text_column="Abst",  # Will auto-rename from "Abstract" if needed
            id_column="Ind",
            date_column="Date_of_Publish"
        )
        print(f"   ✅ Loaded {len(analyzer.df)} papers")
        print(f"   📅 Date range: {analyzer.df['Date_of_Publish'].min()} - {analyzer.df['Date_of_Publish'].max()}")
        
        # Step 2: Generate concepts
        print("\n2️⃣ Generating AI ethics concepts...")
        await analyzer.generate_concepts(seed="AI Ethics", n_synth=1)
        print(f"   ✅ Generated {len(analyzer.concepts)} concepts")
        
        # Show generated concepts
        print("   📋 Generated concepts:")
        for concept_id, concept in analyzer.concepts.items():
            print(f"      • {concept.name}")
        
        # Step 3: Add custom concepts
        print("\n3️⃣ Adding custom domain-specific concepts...")
        custom_concepts = [
            {
                "name": "AI in Healthcare",
                "prompt": "Does the text discuss AI applications in healthcare, medical diagnosis, or health-related AI systems?"
            },
            {
                "name": "AI in Education", 
                "prompt": "Does the text address AI applications in educational settings, learning technologies, or educational AI systems?"
            },
            {
                "name": "AI in Finance",
                "prompt": "Does the text discuss AI applications in financial services, algorithmic trading, or fintech?"
            }
        ]
        
        for concept in custom_concepts:
            print(f"   ➕ Adding: {concept['name']}")
            await analyzer.add_custom_concept(
                name=concept["name"],
                prompt=concept["prompt"]
            )
        
        # Step 4: Score concepts
        print("\n4️⃣ Scoring documents against concepts...")
        await analyzer.score_concepts()
        print(f"   ✅ Scored {len(analyzer.score_df)} document-concept pairs")
        
        # Show concept summary
        concept_summary = analyzer.get_concept_summary()
        print("   📊 Top concepts by frequency:")
        for concept, count in sorted(concept_summary.items(), key=lambda x: x[1], reverse=True)[:5]:
            print(f"      • {concept}: {count} papers")
        
        # Step 5: Analyze temporal trends
        print("\n5️⃣ Analyzing temporal trends...")
        concept_to_dates = analyzer.analyze_temporal_trends()
        yearly_analysis = analyzer.get_yearly_analysis(start_year=start_year, end_year=end_year)
        print(f"   ✅ Analyzed trends for {len(concept_to_dates)} concepts")
        
        # Step 6: Create visualizations
        print("\n6️⃣ Creating visualizations...")
        visualizer = ConceptVisualizer(concept_to_dates, yearly_analysis)
        plots_dir = output_path / "plots"
        plots_dir.mkdir(exist_ok=True)
        visualizer.create_all_visualizations(str(plots_dir))
        print(f"   ✅ Visualizations saved to {plots_dir}")
        
        # Step 7: Export results
        print("\n7️⃣ Exporting results...")
        analyzer.export_results(str(output_path))
        print(f"   ✅ Results exported to {output_path}")
        
        # Step 8: Generate report
        print("\n8️⃣ Generating summary report...")
        ReportGenerator.generate_summary_report(analyzer, str(output_path / "analysis_report.md"))
        print(f"   ✅ Report saved to {output_path / 'analysis_report.md'}")
        
        # Final summary
        print("\n" + "="*60)
        print("🎉 ANALYSIS COMPLETE!")
        print("="*60)
        print(f"📊 Total papers analyzed: {len(analyzer.df)}")
        print(f"🔍 Concepts generated: {len(analyzer.concepts)}")
        print(f"📈 Documents scored: {len(analyzer.score_df)}")
        print(f"📁 Results saved to: {output_path.absolute()}")
        print()
        print("📋 What you'll find in the output folder:")
        print("   • plots/ - All visualization files (PNG)")
        print("   • concept_scores.csv - Document-concept scores")
        print("   • temporal_analysis.csv - Concept frequencies by year")
        print("   • yearly_analysis.csv - Comprehensive yearly data")
        print("   • analysis_report.md - Summary report")
        print()
        print("🚀 Happy analyzing!")
        
        return True
        
    except Exception as e:
        print(f"\n❌ Error during analysis: {e}")
        print("\n🔧 Troubleshooting tips:")
        print("   • Check your OpenAI API key is valid")
        print("   • Ensure your dataset has the required columns")
        print("   • Make sure you have internet connection")
        print("   • Check the error details above")
        return False


def main():
    """Main function with command-line argument parsing."""
    parser = argparse.ArgumentParser(
        description="Run AI Ethics Concept Analysis on your dataset",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Using .env file (recommended)
  python run_analysis.py
  
  # Override .env with command line arguments
  python run_analysis.py --dataset papers.csv --output results/
  
  # With custom API key and time range
  python run_analysis.py --dataset papers.csv --output results/ --api-key sk-... --start-year 2020 --end-year 2024
  
  # Using environment variables
  export OPENAI_API_KEY="sk-..."
  export DATASET_PATH="papers.csv"
  python run_analysis.py
        """
    )
    
    parser.add_argument(
        "--dataset",
        help="Path to your CSV dataset file (overrides .env file)"
    )
    
    parser.add_argument(
        "--output",
        help="Output directory for results (overrides .env file)"
    )
    
    parser.add_argument(
        "--api-key",
        help="OpenAI API key (overrides .env file)"
    )
    
    parser.add_argument(
        "--start-year",
        type=int,
        help="Start year for analysis (overrides .env file)"
    )
    
    parser.add_argument(
        "--end-year",
        type=int,
        help="End year for analysis (overrides .env file)"
    )
    
    parser.add_argument(
        "--config",
        action="store_true",
        help="Show current configuration and exit"
    )
    
    parser.add_argument(
        "--create-env",
        action="store_true",
        help="Create .env file from template and exit"
    )
    
    args = parser.parse_args()
    
    # Handle special commands
    if args.create_env:
        from load_config import create_env_file
        create_env_file()
        return
    
    # Load configuration from .env file
    config = load_config()
    
    # Override with command line arguments
    if args.dataset:
        config['dataset_path'] = args.dataset
    if args.output:
        config['output_dir'] = args.output
    if args.api_key:
        config['openai_api_key'] = args.api_key
    if args.start_year:
        config['start_year'] = args.start_year
    if args.end_year:
        config['end_year'] = args.end_year
    
    # Show configuration if requested
    if args.config:
        print_config(config)
        is_valid, errors = validate_config(config)
        if errors:
            print(f"\n❌ Configuration errors:")
            for error in errors:
                print(f"   • {error}")
        return
    
    # Validate configuration
    is_valid, errors = validate_config(config)
    if not is_valid:
        print("❌ Configuration errors found:")
        for error in errors:
            print(f"   • {error}")
        print("\n💡 Create a .env file with: python run_analysis.py --create-env")
        sys.exit(1)
    
    # Run the analysis
    success = asyncio.run(run_analysis(
        dataset_path=config['dataset_path'],
        output_dir=config['output_dir'],
        api_key=config['openai_api_key'],
        start_year=config['start_year'],
        end_year=config['end_year']
    ))
    
    sys.exit(0 if success else 1)


if __name__ == "__main__":
    main()
