#!/usr/bin/env python3
"""
Configuration loader for AI Ethics Concept Analysis.

This module loads configuration from environment variables and .env files.
"""

import os
from pathlib import Path
from typing import Optional, Dict, Any

def load_env_file(env_path: str = ".env") -> Dict[str, str]:
    """
    Load environment variables from a .env file.
    
    Args:
        env_path: Path to the .env file
        
    Returns:
        Dictionary of environment variables
    """
    env_vars = {}
    
    if not Path(env_path).exists():
        return env_vars
    
    with open(env_path, 'r') as f:
        for line in f:
            line = line.strip()
            
            # Skip empty lines and comments
            if not line or line.startswith('#'):
                continue
            
            # Split on first '=' to handle values with '=' in them
            if '=' in line:
                key, value = line.split('=', 1)
                key = key.strip()
                value = value.strip()
                
                # Remove quotes if present
                if value.startswith('"') and value.endswith('"'):
                    value = value[1:-1]
                elif value.startswith("'") and value.endswith("'"):
                    value = value[1:-1]
                
                env_vars[key] = value
    
    return env_vars

def load_config(env_file: str = ".env") -> Dict[str, Any]:
    """
    Load configuration from environment variables and .env file.
    
    Args:
        env_file: Path to the .env file
        
    Returns:
        Dictionary with configuration values
    """
    # Load from .env file first
    env_vars = load_env_file(env_file)
    
    # Update os.environ with .env values
    for key, value in env_vars.items():
        if key not in os.environ:
            os.environ[key] = value
    
    # Build configuration dictionary
    config = {
        # Required
        'openai_api_key': os.getenv('OPENAI_API_KEY'),
        'dataset_path': os.getenv('DATASET_PATH'),
        
        # Optional with defaults
        'text_column': os.getenv('TEXT_COLUMN', 'Abst'),
        'id_column': os.getenv('ID_COLUMN', 'Ind'),
        'date_column': os.getenv('DATE_COLUMN', 'Date_of_Publish'),
        'seed_concept': os.getenv('SEED_CONCEPT', 'AI Ethics'),
        'n_synth': int(os.getenv('N_SYNTH', '1')),
        'start_year': int(os.getenv('START_YEAR', '1985')),
        'end_year': int(os.getenv('END_YEAR', '2024')),
        'output_dir': os.getenv('OUTPUT_DIR', 'results'),
        'custom_concepts_file': os.getenv('CUSTOM_CONCEPTS_FILE'),
        'verbose': os.getenv('VERBOSE', 'false').lower() == 'true',
        'auto_confirm': os.getenv('AUTO_CONFIRM', 'false').lower() == 'true',
    }
    
    return config

def validate_config(config: Dict[str, Any]) -> tuple[bool, list[str]]:
    """
    Validate the configuration.
    
    Args:
        config: Configuration dictionary
        
    Returns:
        Tuple of (is_valid, error_messages)
    """
    errors = []
    
    # Check required fields
    if not config['openai_api_key']:
        errors.append("OPENAI_API_KEY is required")
    elif not config['openai_api_key'].startswith('sk-'):
        errors.append("OPENAI_API_KEY doesn't look valid (should start with 'sk-')")
    
    if not config['dataset_path']:
        errors.append("DATASET_PATH is required")
    elif not Path(config['dataset_path']).exists():
        errors.append(f"DATASET_PATH file not found: {config['dataset_path']}")
    
    # Check year range
    if config['start_year'] >= config['end_year']:
        errors.append("START_YEAR must be less than END_YEAR")
    
    if config['start_year'] < 1900 or config['end_year'] > 2030:
        errors.append("Year range seems unreasonable (1900-2030)")
    
    # Check n_synth
    if config['n_synth'] < 1 or config['n_synth'] > 10:
        errors.append("N_SYNTH should be between 1 and 10")
    
    return len(errors) == 0, errors

def print_config(config: Dict[str, Any]) -> None:
    """
    Print the current configuration.
    
    Args:
        config: Configuration dictionary
    """
    print("🔧 Current Configuration:")
    print("=" * 40)
    
    # Required settings
    print("📋 Required Settings:")
    print(f"   OpenAI API Key: {'✅ Set' if config['openai_api_key'] else '❌ Not set'}")
    print(f"   Dataset Path: {config['dataset_path'] or '❌ Not set'}")
    
    # Optional settings
    print("\n⚙️  Optional Settings:")
    print(f"   Text Column: {config['text_column']}")
    print(f"   ID Column: {config['id_column']}")
    print(f"   Date Column: {config['date_column']}")
    print(f"   Seed Concept: {config['seed_concept']}")
    print(f"   Synthesis Rounds: {config['n_synth']}")
    print(f"   Year Range: {config['start_year']} - {config['end_year']}")
    print(f"   Output Directory: {config['output_dir']}")
    print(f"   Custom Concepts: {config['custom_concepts_file'] or 'None'}")
    print(f"   Verbose: {config['verbose']}")
    print(f"   Auto Confirm: {config['auto_confirm']}")

def create_env_file(env_path: str = ".env") -> None:
    """
    Create a .env file from the example template.
    
    Args:
        env_path: Path where to create the .env file
    """
    example_path = "env.example"
    
    if not Path(example_path).exists():
        print(f"❌ Example file not found: {example_path}")
        return
    
    if Path(env_path).exists():
        print(f"⚠️  .env file already exists: {env_path}")
        response = input("Overwrite? (y/N): ").strip().lower()
        if response != 'y':
            print("Cancelled.")
            return
    
    # Copy example to .env
    with open(example_path, 'r') as src, open(env_path, 'w') as dst:
        dst.write(src.read())
    
    print(f"✅ Created .env file: {env_path}")
    print("📝 Please edit the file and fill in your values:")
    print(f"   nano {env_path}")
    print(f"   # or")
    print(f"   code {env_path}")

if __name__ == "__main__":
    # Test the configuration loader
    print("🧪 Testing Configuration Loader")
    print("=" * 40)
    
    # Try to load config
    config = load_config()
    
    # Print current config
    print_config(config)
    
    # Validate config
    is_valid, errors = validate_config(config)
    
    print(f"\n✅ Configuration valid: {is_valid}")
    if errors:
        print("❌ Errors found:")
        for error in errors:
            print(f"   • {error}")
    
    # Offer to create .env file if it doesn't exist
    if not Path(".env").exists():
        print(f"\n💡 No .env file found. Create one?")
        response = input("Create .env file from template? (Y/n): ").strip().lower()
        if response != 'n':
            create_env_file()
