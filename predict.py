"""
Script for making predictions using the trained model.
"""

import argparse
import logging
import sys
import pickle
import pandas as pd
import numpy as np
import re
import random
from datetime import datetime
from textblob import TextBlob

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

def load_model(model_path):
    """
    Load the trained model.
    
    Parameters:
    -----------
    model_path : str
        Path to the saved model
        
    Returns:
    --------
    dict
        Dictionary with model, tfidf, and feature_names
    """
    try:
        with open(model_path, 'rb') as f:
            model_package = pickle.load(f)
        
        # Debug - Print model info
        model = model_package['model']
        print(f"DEBUG - Model type: {type(model).__name__}")
        if hasattr(model, 'feature_names_in_'):
            print(f"DEBUG - Model has {len(model.feature_names_in_)} features")
            print(f"DEBUG - Sample feature names: {list(model.feature_names_in_)[:10]}")
            
            # Check for categorical features
            day_cols = [f for f in model.feature_names_in_ if 'day_name_' in f]
            time_cols = [f for f in model.feature_names_in_ if 'time_of_day_' in f]
            sentiment_cols = [f for f in model.feature_names_in_ if 'sentiment_category_' in f]
            
            if day_cols:
                print(f"DEBUG - Day features: {day_cols}")
            if time_cols:
                print(f"DEBUG - Time features: {time_cols}")
            if sentiment_cols:
                print(f"DEBUG - Sentiment features: {sentiment_cols}")
        
        logger.info(f"Model loaded from {model_path}")
        return model_package
    
    except Exception as e:
        logger.error(f"Error loading model: {str(e)}")
        raise

def predict_virality(tweet_text, model_package, simulate_engagement=None):
    """
    Predict the virality of a tweet.
    
    Parameters:
    -----------
    tweet_text : str
        Text of the tweet
    model_package : dict
        Dictionary with model, tfidf, and feature_names
    simulate_engagement : int or None
        Optional value to simulate engagement levels (for testing)
        
    Returns:
    --------
    dict
        Dictionary with prediction results
    """
    import pandas as pd
    import numpy as np
    import re
    import random
    from datetime import datetime
    from textblob import TextBlob
    
    # Extract components from model package
    model = model_package['model']
    tfidf = model_package['tfidf']
    feature_names = model_package['feature_names']
    
    # Create features dictionary
    features = {}
    
    # Set engagement features based on simulation parameter
    engagement_level = 0 if simulate_engagement is None else simulate_engagement
    features['retweets'] = engagement_level // 2  # Split engagement between retweets and likes
    features['likes'] = engagement_level // 2
    features['total_engagement'] = features['retweets'] + features['likes']
    
    # Text features
    features['text_length'] = len(tweet_text)
    features['word_count'] = len(tweet_text.split())
    
    # Count hashtags and mentions
    features['hashtag_count'] = len(re.findall(r'#\w+', tweet_text))
    features['mention_count'] = len(re.findall(r'@\w+', tweet_text))
    
    # Question and exclamation marks
    features['question_marks'] = tweet_text.count('?')
    features['exclamation_marks'] = tweet_text.count('!')
    
    # URL count
    features['url_count'] = len(re.findall(r'https?://\S+|www\.\S+', tweet_text))
    
    # Uppercase ratio
    uppercase_chars = sum(1 for c in tweet_text if c.isupper() and c.isalpha())
    total_chars = sum(1 for c in tweet_text if c.isalpha())
    features['uppercase_ratio'] = uppercase_chars / total_chars if total_chars > 0 else 0
    
    # Media presence
    features['has_media'] = 1 if 'pic.twitter.com' in tweet_text else 0
    
    # Sentiment analysis
    sentiment = TextBlob(tweet_text).sentiment
    features['sentiment_polarity'] = sentiment.polarity
    features['sentiment_subjectivity'] = sentiment.subjectivity
    
    # Create DataFrame from features
    df_features = pd.DataFrame([features])
    
    # Process text with TF-IDF vectorizer 
    text_features = tfidf.transform([tweet_text])
    text_df = pd.DataFrame(
        text_features.toarray(),
        columns=[f'tfidf_{name}' for name in tfidf.get_feature_names_out()]
    )
    
    # Handle categorical features
    # Create all required features with default value 0
    for col in feature_names:
        if col not in df_features.columns:
            df_features[col] = 0.0
    
    # Set appropriate categorical features based on current values
    # Day of week
    day_cols = [col for col in feature_names if col.startswith('day_name_')]
    if day_cols:
        current_day = datetime.now().strftime('%A')
        for col in day_cols:
            day = col.replace('day_name_', '')
            if day == current_day:
                df_features[col] = 1.0
    
    # Time of day
    time_cols = [col for col in feature_names if col.startswith('time_of_day_')]
    if time_cols:
        hour = datetime.now().hour
        if hour >= 5 and hour < 12:
            time_of_day = 'morning'
        elif hour >= 12 and hour < 17:
            time_of_day = 'afternoon'
        elif hour >= 17 and hour < 22:
            time_of_day = 'evening'
        else:
            time_of_day = 'night'
            
        for col in time_cols:
            tod = col.replace('time_of_day_', '')
            if tod == time_of_day:
                df_features[col] = 1.0
    
    # Sentiment category
    sentiment_cols = [col for col in feature_names if col.startswith('sentiment_category_')]
    if sentiment_cols:
        sentiment_cat = 'Neutral'
        if features['sentiment_polarity'] > 0.2:
            sentiment_cat = 'Positive'
        elif features['sentiment_polarity'] < -0.2:
            sentiment_cat = 'Negative'
            
        for col in sentiment_cols:
            sent = col.replace('sentiment_category_', '')
            if sent == sentiment_cat:
                df_features[col] = 1.0
    
    # Combine with text features
    combined_features = pd.concat([df_features, text_df], axis=1)
    
    # Ensure all needed columns are present and in the right order
    if hasattr(model, 'feature_names_in_'):
        for col in model.feature_names_in_:
            if col not in combined_features.columns:
                combined_features[col] = 0.0
        
        # Only keep columns the model knows about
        combined_features = combined_features[model.feature_names_in_]
    
    # Make prediction
    try:
        viral_prob = model.predict_proba(combined_features)[0, 1]
        is_viral = viral_prob >= 0.5
        
        result = {
            'text': tweet_text,
            'viral_probability': viral_prob,
            'is_viral': is_viral,
            'prediction': 'Likely to go viral' if is_viral else 'Not likely to go viral',
            'engagement_level': engagement_level
        }
        
        # Add content quality score based on text features only
        # This will help assess tweet quality independent of engagement
        if simulate_engagement is None:
            # Create a content quality score based on text features that might correlate with virality
            # This is a simplified heuristic and should be refined based on your data
            quality_score = 0.0
            
            # Longer content often has more substance (up to a point)
            if 10 <= features['word_count'] <= 30:
                quality_score += 0.2
            
            # Hashtags increase discoverability (1-3 is optimal)
            if 1 <= features['hashtag_count'] <= 3:
                quality_score += 0.15
            
            # Questions often engage users
            if features['question_marks'] > 0:
                quality_score += 0.1
                
            # Some emphasis can be good
            if 0 < features['exclamation_marks'] <= 2:
                quality_score += 0.05
                
            # Media typically increases engagement
            if features['has_media'] == 1:
                quality_score += 0.2
                
            # Strong sentiment (either positive or negative) can drive engagement
            sentiment_strength = abs(features['sentiment_polarity'])
            if sentiment_strength > 0.3:
                quality_score += 0.1 * sentiment_strength
            
            # Add some randomness to simulate other factors
            quality_score += random.random() * 0.2
            
            # Cap at 1.0
            quality_score = min(quality_score, 1.0)
            
            result['content_quality_score'] = quality_score
            result['quality_assessment'] = "This tweet has " + (
                "excellent" if quality_score > 0.8 else
                "good" if quality_score > 0.6 else
                "average" if quality_score > 0.4 else
                "below average" if quality_score > 0.2 else
                "poor"
            ) + " content quality."
            
            # Provide content improvement suggestions
            suggestions = []
            if features['hashtag_count'] == 0:
                suggestions.append("Add 1-3 relevant hashtags to increase discoverability.")
            elif features['hashtag_count'] > 3:
                suggestions.append("Consider using fewer hashtags (1-3 is optimal).")
                
            if features['word_count'] < 10:
                suggestions.append("Add more substance to your tweet.")
            elif features['word_count'] > 30:
                suggestions.append("Consider making your tweet more concise.")
                
            if features['has_media'] == 0:
                suggestions.append("Add an image or video to increase engagement.")
                
            if features['question_marks'] == 0 and features['exclamation_marks'] == 0:
                suggestions.append("Add a question or some emphasis to engage your audience.")
                
            if suggestions:
                result['improvement_suggestions'] = suggestions
                
            # Simulate different engagement levels to show potential
            engagement_levels = [100, 500, 1000]
            potential_results = []
            
            for level in engagement_levels:
                # Create copy of features with this engagement level
                sim_features = features.copy()
                sim_features['retweets'] = level//2
                sim_features['likes'] = level//2
                sim_features['total_engagement'] = level
                
                sim_df = pd.DataFrame([sim_features])
                
                # Add required categorical features
                for col in feature_names:
                    if col not in sim_df.columns:
                        sim_df[col] = df_features[col].values[0]
                
                # Combine with text features
                sim_combined = pd.concat([sim_df, text_df], axis=1)
                
                # Ensure columns match model expectations
                if hasattr(model, 'feature_names_in_'):
                    for col in model.feature_names_in_:
                        if col not in sim_combined.columns:
                            sim_combined[col] = 0.0
                    sim_combined = sim_combined[model.feature_names_in_]
                
                # Predict
                sim_prob = model.predict_proba(sim_combined)[0, 1]
                potential_results.append({
                    'engagement_level': level,
                    'viral_probability': float(sim_prob),
                    'prediction': 'Likely to go viral' if sim_prob >= 0.5 else 'Not likely to go viral'
                })
            
            result['potential_with_engagement'] = potential_results
        
        # Add top contributing features if available
        if hasattr(model, 'feature_importances_'):
            importances = model.feature_importances_
            feature_importance = list(zip(model.feature_names_in_, importances))
            sorted_importance = sorted(feature_importance, key=lambda x: x[1], reverse=True)
            
            result['top_features'] = [{'feature': f, 'importance': float(i)} for f, i in sorted_importance[:5]]
        
        return result
    except Exception as e:
        # Print detailed error for debugging
        logger.error(f"Error during prediction: {str(e)}")
        print(f"Error during prediction: {str(e)}")
        
        # Try to provide some useful information even if prediction fails
        return {
            'text': tweet_text,
            'error': str(e),
            'features_shape': combined_features.shape
        }

def predict_from_file(file_path, model_package, simulate_engagement=None):
    """
    Predict virality for multiple tweets from a file.
    
    Parameters:
    -----------
    file_path : str
        Path to file with tweets (one per line)
    model_package : dict
        Dictionary with model, tfidf, and feature_names
    simulate_engagement : int or None
        Optional value to simulate engagement levels (for testing)
        
    Returns:
    --------
    list
        List of prediction results
    """
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            tweets = [line.strip() for line in f if line.strip()]
        
        predictions = []
        for tweet in tweets:
            result = predict_virality(tweet, model_package, simulate_engagement)
            predictions.append(result)
        
        return predictions
    
    except Exception as e:
        logger.error(f"Error predicting from file: {str(e)}")
        raise

def main():
    """Main function for prediction script."""
    parser = argparse.ArgumentParser(description='Predict virality of tweets')
    
    parser.add_argument('--model', type=str, required=True,
                        help='Path to trained model file')
    
    prediction_group = parser.add_mutually_exclusive_group(required=True)
    prediction_group.add_argument('--text', type=str,
                               help='Tweet text to predict virality for')
    prediction_group.add_argument('--file', type=str,
                               help='File with tweets to predict (one per line)')
    
    parser.add_argument('--output', type=str,
                        help='Output file for predictions (JSON format)')
    
    parser.add_argument('--engagement', type=int, default=None,
                        help='Simulate a specific engagement level (for testing)')
    
    args = parser.parse_args()
    
    try:
        # Load model
        model_package = load_model(args.model)
        
        # Make predictions
        if args.text:
            # Single tweet prediction
            result = predict_virality(args.text, model_package, simulate_engagement=args.engagement)
            predictions = [result]
        else:
            # Multiple tweets from file
            predictions = predict_from_file(args.file, model_package, simulate_engagement=args.engagement)
        
        # Output results
        if args.output:
            import json
            
            # Convert predictions to JSON-serializable format
            for pred in predictions:
                for key, value in pred.items():
                    if isinstance(value, np.float64) or isinstance(value, np.float32):
                        pred[key] = float(value)
                    elif isinstance(value, np.int64) or isinstance(value, np.int32):
                        pred[key] = int(value)
            
            with open(args.output, 'w', encoding='utf-8') as f:
                json.dump(predictions, f, indent=2)
            
            logger.info(f"Predictions saved to {args.output}")
        
        # Print predictions to console
        for i, pred in enumerate(predictions):
            if len(predictions) > 1:
                print(f"\nPrediction {i+1}:")
            
            print(f"Text: {pred['text'][:100]}..." if len(pred['text']) > 100 else f"Text: {pred['text']}")
            
            if 'error' in pred:
                print(f"Error: {pred['error']}")
                continue
                
            print(f"Viral Probability: {pred['viral_probability']:.4f}")
            print(f"Prediction: {pred['prediction']}")
            
            if 'content_quality_score' in pred:
                print(f"Content Quality Score: {pred['content_quality_score']:.2f}")
                print(f"Quality Assessment: {pred['quality_assessment']}")
                
            if 'improvement_suggestions' in pred and pred['improvement_suggestions']:
                print("\nSuggestions for improvement:")
                for suggestion in pred['improvement_suggestions']:
                    print(f"- {suggestion}")
            
            if 'potential_with_engagement' in pred:
                print("\nPotential with different engagement levels:")
                for potential in pred['potential_with_engagement']:
                    print(f"  Engagement {potential['engagement_level']}: {potential['viral_probability']:.4f} - {potential['prediction']}")
            
            if 'top_features' in pred:
                print("\nTop Contributing Features:")
                for feat in pred['top_features']:
                    print(f"  - {feat['feature']}: {feat['importance']:.4f}")
        
        return 0
    
    except Exception as e:
        logger.error(f"Error in prediction: {str(e)}", exc_info=True)
        print(f"Error: {str(e)}")
        return 1

if __name__ == "__main__":
    sys.exit(main())