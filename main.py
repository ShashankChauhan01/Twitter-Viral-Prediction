"""
Main script to run the Twitter viral content prediction pipeline.
"""

import os
import argparse
import logging
import numpy as np
import pandas as pd
from datetime import datetime

# Import project modules
from src.data_processor import load_data, preprocess_data, save_processed_data
from src.feature_engineering import compute_all_features
from src.model import (prepare_data_for_modeling, train_model, evaluate_model, 
                     analyze_feature_importance, save_model)
from src.visualizations import generate_all_visualizations
from src.utils import create_directory, save_metrics, print_metrics, log_experiment_results

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

def parse_arguments():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description='Twitter Viral Content Prediction')
    
    parser.add_argument('--data', type=str, required=True,
                        help='Path to Twitter dataset CSV file')
    
    parser.add_argument('--output', type=str, default='./output',
                        help='Output directory for results')
    
    parser.add_argument('--model', type=str, default='gradient_boosting',
                        choices=['random_forest', 'gradient_boosting', 'logistic_regression'],
                        help='Model type to use')
    
    parser.add_argument('--features', type=int, default=5000,
                        help='Maximum number of text features to extract')
    
    parser.add_argument('--test-size', type=float, default=0.2,
                        help='Proportion of data to use for testing')
    
    parser.add_argument('--viral-percentile', type=float, default=90,
                        help='Percentile to define viral content (e.g., 90 for top 10%%)')
    
    parser.add_argument('--skip-visualization', action='store_true',
                        help='Skip generating visualizations')
    
    return parser.parse_args()

def main():
    """Main function to run the pipeline."""
    # Parse arguments
    args = parse_arguments()
    
    # Create output directory
    create_directory(args.output)
    create_directory(os.path.join(args.output, 'models'))
    create_directory(os.path.join(args.output, 'figures'))
    create_directory(os.path.join(args.output, 'data'))
    
    try:
        # Step 1: Load data
        logger.info("Step 1: Loading data")
        df = load_data(args.data)
        
        # Step 2: Preprocess data
        logger.info("Step 2: Preprocessing data")
        processed_df = preprocess_data(df)
        
        # Set viral threshold based on argument
        viral_threshold = processed_df['total_engagement'].quantile(args.viral_percentile / 100)
        processed_df['is_viral'] = (processed_df['total_engagement'] >= viral_threshold).astype(int)
        logger.info(f"Viral threshold set at {viral_threshold} engagements")
        logger.info(f"Number of viral tweets: {processed_df['is_viral'].sum()} ({processed_df['is_viral'].mean()*100:.2f}%)")
        
        # Save processed data
        processed_data_path = os.path.join(args.output, 'data', 'tweets_processed.csv')
        save_processed_data(processed_df, processed_data_path)
        
        # Step 3: Feature engineering
        logger.info("Step 3: Feature engineering")
        df_features = compute_all_features(processed_df)
        
        # Save features
        features_path = os.path.join(args.output, 'data', 'tweets_features.csv')
        df_features.to_csv(features_path, index=False)
        
        # Step 4: Prepare data for modeling
        logger.info("Step 4: Preparing data for modeling")
        X_train, X_test, y_train, y_test, text_train, text_test, feature_cols = prepare_data_for_modeling(
            df_features, 
            text_column='clean_text', 
            target_column='is_viral',
            test_size=args.test_size
        )
        
        # Step 5: Train model
        logger.info("Step 5: Training model")
        model, tfidf = train_model(
            X_train, 
            y_train, 
            text_train,
            model_type=args.model,
            max_features=args.features
        )
        
        # Step 6: Evaluate model
        logger.info("Step 6: Evaluating model")
        evaluation_metrics = evaluate_model(
            model, 
            X_test, 
            y_test, 
            text_test, 
            tfidf, 
            output_dir=os.path.join(args.output, 'figures')
        )
        
        # Print metrics
        print_metrics(evaluation_metrics)
        
        # Save metrics
        metrics_path = os.path.join(args.output, 'evaluation_metrics.json')
        save_metrics(evaluation_metrics, metrics_path)
        
        # Step 7: Analyze feature importance
        logger.info("Step 7: Analyzing feature importance")
        feature_importance = analyze_feature_importance(
            model, 
            X_train, 
            tfidf, 
            feature_cols,
            output_dir=os.path.join(args.output, 'figures')
        )
        
        # Step 8: Save model
        logger.info("Step 8: Saving model")
        model_path = os.path.join(args.output, 'models', 'viral_tweet_model.pkl')
        save_model(model, tfidf, feature_cols, model_path)
        
        # Step 9: Log experiment results
        logger.info("Step 9: Logging experiment results")
        log_experiment_results(
            f"twitter_viral_{args.model}",
            evaluation_metrics,
            vars(args),
            args.output
        )
        
        logger.info("Pipeline completed successfully")
        logger.info(f"Model saved to {model_path}")
        logger.info(f"To make predictions, use: python predict.py --model {model_path} --text 'Your tweet text'")
        
        return 0
    
    except Exception as e:
        logger.error(f"Error in pipeline: {str(e)}", exc_info=True)
        return 1

if __name__ == "__main__":
    exit(main())