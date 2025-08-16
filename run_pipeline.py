#!/usr/bin/env python3
"""
FloodML Complete Pipeline Runner
This script runs the complete FloodML pipeline from data collection to model training.
"""

import os
import sys
import argparse
import logging
from pathlib import Path
from datetime import datetime
from typing import Optional

# Add current directory to Python path
sys.path.append(str(Path(__file__).parent.absolute()))

# Import our modules
try:
    from data_collector import FloodDataCollector
    from model_trainer import FloodModelTrainer
except ImportError as e:
    print(f"Error importing modules: {e}")
    print("Make sure all required files are in the same directory")
    sys.exit(1)

# Load environment variables
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    print("python-dotenv not installed. Loading environment variables from system.")

# Set up logging
def setup_logging(log_level: str = "INFO") -> logging.Logger:
    """Setup logging configuration."""
    log_format = '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    
    # Create logs directory
    log_dir = Path("logs")
    log_dir.mkdir(exist_ok=True)
    
    # Setup file handler
    log_file = log_dir / f"pipeline_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
    
    logging.basicConfig(
        level=getattr(logging, log_level.upper()),
        format=log_format,
        handlers=[
            logging.FileHandler(log_file),
            logging.StreamHandler(sys.stdout)
        ]
    )
    
    logger = logging.getLogger(__name__)
    logger.info(f"Logging initialized. Log file: {log_file}")
    
    return logger

def check_environment() -> bool:
    """Check if required environment variables and files are available."""
    required_vars = ['WEATHER_API_KEY']
    missing_vars = []
    
    for var in required_vars:
        if not os.environ.get(var):
            missing_vars.append(var)
    
    if missing_vars:
        print("ERROR: Missing required environment variables:")
        for var in missing_vars:
            print(f"  - {var}")
        print("\nPlease set these variables in your environment or .env file")
        return False
    
    # Check if Maharashtra cities file exists
    cities_file = Path("maharashtra_cities.csv")
    if not cities_file.exists():
        print("ERROR: maharashtra_cities.csv file not found")
        print("This file is required for city coordinates.")
        print("The file should contain: city,latitude,longitude")
        return False
    
    return True

def create_directory_structure():
    """Create necessary directory structure."""
    directories = [
        "data",
        "models",
        "logs",
        "processed_satellite_images",
        "static",
        "templates"
    ]
    
    for directory in directories:
        Path(directory).mkdir(exist_ok=True)

def run_data_collection(logger: logging.Logger, 
                       flood_pages: int = 10, 
                       non_flood_samples: int = 300) -> Optional[str]:
    """
    Run data collection pipeline.
    
    Args:
        logger: Logger instance
        flood_pages: Number of pages to scrape for flood data
        non_flood_samples: Number of non-flood samples to generate
        
    Returns:
        Path to training data file or None if failed
    """
    logger.info("=" * 50)
    logger.info("STARTING DATA COLLECTION PIPELINE")
    logger.info("=" * 50)
    
    try:
        collector = FloodDataCollector()
        
        # Collect all training data
        flood_file, non_flood_file = collector.collect_all_data(
            flood_pages=flood_pages,
            non_flood_samples=non_flood_samples
        )
        
        # Generate current forecast data for plotting
        forecast_file = collector.get_current_forecast_data()
        
        training_data_file = collector.data_dir / "training_data_final.csv"
        
        if training_data_file.exists():
            logger.info(f"Data collection completed successfully!")
            logger.info(f"Training data saved to: {training_data_file}")
            return str(training_data_file)
        else:
            logger.error("Training data file was not created")
            return None
            
    except Exception as e:
        logger.error(f"Error in data collection: {str(e)}")
        return None

def run_model_training(logger: logging.Logger, 
                      training_data_file: str,
                      tune_hyperparameters: bool = True) -> Optional[str]:
    """
    Run model training pipeline.
    
    Args:
        logger: Logger instance
        training_data_file: Path to training data file
        tune_hyperparameters: Whether to perform hyperparameter tuning
        
    Returns:
        Path to saved model file or None if failed
    """
    logger.info("=" * 50)
    logger.info("STARTING MODEL TRAINING PIPELINE")
    logger.info("=" * 50)
    
    try:
        trainer = FloodModelTrainer()
        
        # Run complete training pipeline
        model_path = trainer.train_complete_pipeline(
            data_file=Path(training_data_file).name,
            tune_hyperparameters=tune_hyperparameters
        )
        
        logger.info(f"Model training completed successfully!")
        logger.info(f"Best model: {trainer.best_model_name}")
        logger.info(f"Model saved to: {model_path}")
        
        return model_path
        
    except Exception as e:
        logger.error(f"Error in model training: {str(e)}")
        return None

def run_complete_pipeline(logger: logging.Logger, args) -> bool:
    """
    Run the complete FloodML pipeline.
    
    Args:
        logger: Logger instance
        args: Command line arguments
        
    Returns:
        True if successful, False otherwise
    """
    logger.info("=" * 60)
    logger.info("STARTING COMPLETE FLOODML PIPELINE")
    logger.info("=" * 60)
    
    success = True
    
    # Step 1: Data Collection
    if not args.skip_data_collection:
        training_data_file = run_data_collection(
            logger, 
            flood_pages=args.flood_pages,
            non_flood_samples=args.non_flood_samples
        )
        
        if not training_data_file:
            logger.error("Data collection failed. Aborting pipeline.")
            return False
    else:
        # Check if training data exists
        training_data_file = Path("data/training_data_final.csv")
        if not training_data_file.exists():
            logger.error("Training data file not found and data collection was skipped.")
            logger.error("Please run data collection first or provide existing training data.")
            return False
        training_data_file = str(training_data_file)
        logger.info(f"Skipping data collection. Using existing data: {training_data_file}")
    
    # Step 2: Model Training
    if not args.skip_model_training:
        model_path = run_model_training(
            logger, 
            training_data_file,
            tune_hyperparameters=args.tune_hyperparameters
        )
        
        if not model_path:
            logger.error("Model training failed.")
            success = False
        else:
            logger.info(f"Model training completed: {model_path}")
    else:
        logger.info("Skipping model training.")
    
    return success

def main():
    """Main function with command line interface."""
    parser = argparse.ArgumentParser(
        description="FloodML Complete Pipeline Runner",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  %(prog)s                          # Run complete pipeline
  %(prog)s --skip-data-collection   # Only train model with existing data
  %(prog)s --skip-model-training    # Only collect data
  %(prog)s --flood-pages 5          # Scrape 5 pages of flood data
  %(prog)s --no-tune                # Skip hyperparameter tuning
        """
    )
    
    # Pipeline control
    parser.add_argument(
        '--skip-data-collection', 
        action='store_true',
        help='Skip data collection and use existing training data'
    )
    
    parser.add_argument(
        '--skip-model-training', 
        action='store_true',
        help='Skip model training (only collect data)'
    )
    
    # Data collection parameters
    parser.add_argument(
        '--flood-pages', 
        type=int, 
        default=10,
        help='Number of pages to scrape for flood data (default: 10)'
    )
    
    parser.add_argument(
        '--non-flood-samples', 
        type=int, 
        default=300,
        help='Number of non-flood samples to generate (default: 300)'
    )
    
    # Model training parameters
    parser.add_argument(
        '--no-tune', 
        action='store_false', 
        dest='tune_hyperparameters',
        help='Skip hyperparameter tuning'
    )
    
    # Logging
    parser.add_argument(
        '--log-level', 
        choices=['DEBUG', 'INFO', 'WARNING', 'ERROR'], 
        default='INFO',
        help='Set logging level (default: INFO)'
    )
    
    parser.add_argument(
        '--dry-run', 
        action='store_true',
        help='Print what would be done without actually doing it'
    )
    
    args = parser.parse_args()
    
    # Setup logging
    logger = setup_logging(args.log_level)
    
    # Print header
    print("FloodML Pipeline Runner")
    print("=" * 50)
    print(f"Timestamp: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"Log level: {args.log_level}")
    print(f"Flood pages to scrape: {args.flood_pages}")
    print(f"Non-flood samples: {args.non_flood_samples}")
    print(f"Hyperparameter tuning: {args.tune_hyperparameters}")
    print(f"Skip data collection: {args.skip_data_collection}")
    print(f"Skip model training: {args.skip_model_training}")
    print("=" * 50)
    
    if args.dry_run:
        print("DRY RUN MODE - No actual operations will be performed")
        print("Pipeline configuration looks good!")
        return 0
    
    # Check environment
    if not check_environment():
        return 1
    
    # Create directory structure
    create_directory_structure()
    
    try:
        # Run the pipeline
        success = run_complete_pipeline(logger, args)
        
        if success:
            logger.info("=" * 60)
            logger.info("PIPELINE COMPLETED SUCCESSFULLY!")
            logger.info("=" * 60)
            logger.info("Next steps:")
            logger.info("1. Start the Flask application: python app.py")
            logger.info("2. Open your browser to http://localhost:5000")
            logger.info("3. Test flood predictions on the 'Predict' page")
            print("\n✅ Pipeline completed successfully!")
            return 0
        else:
            logger.error("=" * 60)
            logger.error("PIPELINE FAILED!")
            logger.error("=" * 60)
            logger.error("Check the logs above for error details")
            print("\n❌ Pipeline failed! Check the logs for details.")
            return 1
            
    except KeyboardInterrupt:
        logger.info("Pipeline interrupted by user")
        print("\n⏹️  Pipeline interrupted by user")
        return 130
    except Exception as e:
        logger.error(f"Unexpected error in pipeline: {str(e)}")
        print(f"\n💥 Unexpected error: {str(e)}")
        return 1

if __name__ == "__main__":
    sys.exit(main())