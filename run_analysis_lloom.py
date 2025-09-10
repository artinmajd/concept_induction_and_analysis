#!/usr/bin/env python3
"""
Full AI Ethics Concept Analysis with text-lloom.

This version uses the real text-lloom library for LLM-powered concept analysis.
"""

import asyncio
import os
import sys
from pathlib import Path

# Add current directory to path for imports
sys.path.append(str(Path(__file__).parent))

# Fix SSL issues for NLTK
import ssl
ssl._create_default_https_context = ssl._create_unverified_context

from load_config import load_config, validate_config, print_config

# Mock display function for text-lloom
import builtins
original_display = getattr(builtins, 'display', None)
def mock_display(*args, **kwargs):
    if args:
        print("Display:", *args)
    return None
builtins.display = mock_display

async def run_lloom_analysis(dataset_path, output_dir, api_key=None, start_year=1985, end_year=2024):
    """
    Run the complete AI Ethics concept analysis with text-lloom.
    """
    
    # Set up API key
    if api_key:
        os.environ["OPENAI_API_KEY"] = api_key
    elif not os.environ.get("OPENAI_API_KEY"):
        print("❌ Error: OpenAI API key not provided!")
        print("   Set OPENAI_API_KEY environment variable or use --api-key")
        return False
    
    # Check if dataset exists
    if not Path(dataset_path).exists():
        print(f"❌ Error: Dataset file not found: {dataset_path}")
        return False
    
    # Create output directory
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    try:
        print("🚀 Starting Full AI Ethics Concept Analysis with text-lloom...")
        print(f"📊 Dataset: {dataset_path}")
        print(f"📁 Output: {output_dir}")
        print()
        
        # Import after SSL fix
        import pandas as pd
        import text_lloom.workbench as wb
        
        # Step 1: Load dataset
        print("1️⃣ Loading dataset...")
        df = pd.read_csv(dataset_path)
        
        # Rename columns if needed
        if 'Abstract' in df.columns and 'Abst' not in df.columns:
            df = df.rename(columns={'Abstract': 'Abst'})
        
        print(f"   ✅ Loaded {len(df)} papers")
        print(f"   📅 Date range: {df['Date_of_Publish'].min()} - {df['Date_of_Publish'].max()}")
        
        # Step 2: Initialize LLooM
        print("\n2️⃣ Initializing LLooM...")
        l = wb.lloom(
            df=df,
            text_col="Abst",
            id_col="Ind"
        )
        print("   ✅ LLooM initialized")
        
        # Step 3: Generate concepts
        print("\n3️⃣ Generating AI ethics concepts...")
        print("   🔍 This will use OpenAI API to generate concepts...")
        
        # Run concept generation
        result = await l.gen(seed="AI Ethics", n_synth=1)
        print("   ✅ Concept generation completed")
        
        # Show generated concepts
        concepts = l.concepts
        print(f"   📋 Generated {len(concepts)} concepts:")
        for concept_id, concept in concepts.items():
            print(f"      • {concept.name}")
        
        # Step 4: Add custom concepts
        print("\n4️⃣ Adding custom domain-specific concepts...")
        custom_concepts = [
            ("AI in Healthcare", "Does the text discuss AI applications in healthcare, medical diagnosis, or health-related AI systems?"),
            ("AI in Education", "Does the text address AI applications in educational settings, learning technologies, or educational AI systems?"),
            ("AI in Finance", "Does the text discuss AI applications in financial services, algorithmic trading, or fintech?"),
        ]
        
        for name, prompt in custom_concepts:
            print(f"   ➕ Adding: {name}")
            await l.add(name=name, prompt=prompt)
        
        # Step 5: Get concept scores
        print("\n5️⃣ Getting concept scores...")
        print("   📊 Retrieving scores for all concepts...")
        
        # Get the score dataframe (concepts were already scored individually)
        score_df = l.get_score_df()
        
        print(f"   ✅ Scored {len(score_df)} document-concept pairs")
        
        # Show concept summary
        high_confidence = score_df[score_df['score'] == 1.0]
        concept_counts = high_confidence.groupby('concept_name').size().to_dict()
        
        print("   📊 Top concepts by frequency:")
        for concept, count in sorted(concept_counts.items(), key=lambda x: x[1], reverse=True)[:5]:
            print(f"      • {concept}: {count} papers")
        
        # Step 6: Analyze temporal trends
        print("\n6️⃣ Analyzing temporal trends...")
        
        # Group by concept and get document IDs
        grouped = high_confidence.groupby('concept_name')['Ind'].apply(list)
        concept_to_ids = grouped.to_dict()
        
        # Create mapping from ID to publication date
        id_to_date = pd.Series(df['Date_of_Publish'].values, index=df['Ind']).to_dict()
        concept_to_dates = {}
        
        for concept, ids in concept_to_ids.items():
            publish_dates = [id_to_date[int(i)] for i in ids if int(i) in id_to_date]
            concept_to_dates[concept] = sorted(publish_dates)
        
        # Count frequencies by year
        from collections import Counter
        for concept in concept_to_dates:
            date_counts = Counter(concept_to_dates[concept])
            concept_to_dates[concept] = dict(date_counts)
        
        print(f"   ✅ Analyzed trends for {len(concept_to_dates)} concepts")
        
        # Step 7: Create visualizations
        print("\n7️⃣ Creating visualizations...")
        
        # Import visualization modules
        import matplotlib.pyplot as plt
        import seaborn as sns
        import numpy as np
        
        plots_dir = output_path / "plots"
        plots_dir.mkdir(exist_ok=True)
        
        # Create concept trends plot
        plt.figure(figsize=(15, 10))
        concepts = list(concept_to_dates.keys())
        colors = plt.cm.viridis(np.linspace(0, 1, len(concepts)))
        
        for concept, color in zip(concepts, colors):
            years = sorted(concept_to_dates[concept].keys())
            counts = [concept_to_dates[concept][year] for year in years]
            plt.plot(years, counts, marker='o', label=concept, linewidth=2, color=color)
        
        plt.title('AI Ethics Concept Trends Over Time (Full Analysis)', fontsize=16, fontweight='bold')
        plt.xlabel('Year')
        plt.ylabel('Number of Papers')
        plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(plots_dir / "concept_trends_lloom.png", dpi=300, bbox_inches='tight')
        plt.close()
        
        # Create concept distribution plot
        concept_totals = {concept: sum(dates.values()) for concept, dates in concept_to_dates.items()}
        concepts = list(concept_totals.keys())
        counts = list(concept_totals.values())
        
        plt.figure(figsize=(12, 8))
        bars = plt.bar(range(len(concepts)), counts, color=plt.cm.viridis(np.linspace(0, 1, len(concepts))))
        plt.title('Total Distribution of AI Ethics Concepts (Full Analysis)', fontsize=16, fontweight='bold')
        plt.xlabel('Concepts')
        plt.ylabel('Total Number of Papers')
        plt.xticks(range(len(concepts)), concepts, rotation=45, ha='right')
        
        # Add value labels on bars
        for bar, count in zip(bars, counts):
            height = bar.get_height()
            plt.text(bar.get_x() + bar.get_width()/2., height + 0.5,
                    f'{count}', ha='center', va='bottom')
        
        plt.tight_layout()
        plt.savefig(plots_dir / "concept_distribution_lloom.png", dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"   ✅ Visualizations saved to {plots_dir}")
        
        # Step 8: Export results
        print("\n8️⃣ Exporting results...")
        
        # Export concept scores
        score_df.to_csv(output_path / "concept_scores_lloom.csv", index=False)
        
        # Export temporal analysis
        temporal_df = pd.DataFrame(concept_to_dates).fillna(0)
        temporal_df.to_csv(output_path / "temporal_analysis_lloom.csv")
        
        # Generate summary report
        report_lines = [
            "# AI Ethics Concept Analysis Report (Full Analysis with text-lloom)",
            "=" * 60,
            "",
            "## Analysis Summary",
            f"- Total papers analyzed: {len(df)}",
            f"- Concepts identified: {len(concept_to_dates)}",
            f"- Document-concept pairs scored: {len(score_df)}",
            "",
            "## Concept Statistics",
            ""
        ]
        
        for concept, dates in concept_to_dates.items():
            total = sum(dates.values())
            years = len(dates)
            peak_year = max(dates, key=dates.get) if dates else "N/A"
            peak_count = dates[peak_year] if peak_year != "N/A" else 0
            
            report_lines.extend([
                f"### {concept}",
                f"- Total papers: {total}",
                f"- Years active: {years}",
                f"- Peak year: {peak_year} ({peak_count} papers)",
                ""
            ])
        
        with open(output_path / "analysis_report_lloom.md", 'w') as f:
            f.write('\n'.join(report_lines))
        
        print(f"   ✅ Results exported to {output_path}")
        
        # Step 9: Show cost summary
        print("\n9️⃣ Cost Summary...")
        try:
            summary = l.summary()
            print("   💰 Analysis cost summary:")
            print(f"      {summary}")
        except:
            print("   💰 Cost summary not available")
        
        # Final summary
        print("\n" + "="*60)
        print("🎉 FULL ANALYSIS COMPLETE!")
        print("="*60)
        print(f"📊 Total papers analyzed: {len(df)}")
        print(f"🔍 Concepts generated: {len(concepts)}")
        print(f"📈 Documents scored: {len(score_df)}")
        print(f"📁 Results saved to: {output_path.absolute()}")
        print()
        print("📋 What you'll find in the output folder:")
        print("   • plots/ - Visualization files (PNG)")
        print("   • concept_scores_lloom.csv - Document-concept scores")
        print("   • temporal_analysis_lloom.csv - Concept frequencies by year")
        print("   • analysis_report_lloom.md - Summary report")
        print()
        print("🚀 This was a full analysis using real LLM-powered concept generation!")
        
        return True
        
    except Exception as e:
        print(f"\n❌ Error during analysis: {e}")
        import traceback
        traceback.print_exc()
        return False

def main():
    """Main function with command-line argument parsing."""
    import argparse
    
    parser = argparse.ArgumentParser(
        description="Run Full AI Ethics Concept Analysis with text-lloom",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Using .env file
  python run_analysis_lloom.py
  
  # With command line arguments
  python run_analysis_lloom.py --dataset papers.csv --output results/
        """
    )
    
    parser.add_argument("--dataset", help="Path to your CSV dataset file")
    parser.add_argument("--output", help="Output directory for results")
    parser.add_argument("--api-key", help="OpenAI API key")
    parser.add_argument("--start-year", type=int, default=1985, help="Start year for analysis")
    parser.add_argument("--end-year", type=int, default=2024, help="End year for analysis")
    parser.add_argument("--config", action="store_true", help="Show current configuration")
    
    args = parser.parse_args()
    
    # Load configuration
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
        return
    
    # Validate configuration
    is_valid, errors = validate_config(config)
    if not is_valid:
        print("❌ Configuration errors found:")
        for error in errors:
            print(f"   • {error}")
        print("\n💡 Create a .env file with: python setup.py")
        sys.exit(1)
    
    # Run the analysis
    success = asyncio.run(run_lloom_analysis(
        dataset_path=config['dataset_path'],
        output_dir=config['output_dir'],
        api_key=config['openai_api_key'],
        start_year=config['start_year'],
        end_year=config['end_year']
    ))
    
    sys.exit(0 if success else 1)

if __name__ == "__main__":
    main()
