"""
Feature engineering for Twitter viral content prediction.
"""

import pandas as pd
import numpy as np
import re
from textblob import TextBlob
import logging
from datetime import datetime, time

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

def extract_text_features(df, text_column='text'):
    """
    Extract linguistic features from tweet text.
    
    Parameters:
    -----------
    df : pd.DataFrame
        DataFrame containing tweets
    text_column : str
        Column name containing tweet text
        
    Returns:
    --------
    pd.DataFrame
        DataFrame with additional text features
    """
    logger.info("Extracting text features")
    
    # Create a copy to avoid modifying the original
    df_features = df.copy()
    
    # Basic text statistics
    df_features['text_length'] = df_features[text_column].apply(lambda x: len(str(x)))
    df_features['word_count'] = df_features[text_column].apply(lambda x: len(str(x).split()))
    
    # Sentiment analysis using TextBlob
    sentiment_data = df_features[text_column].apply(lambda x: TextBlob(str(x)).sentiment)
    df_features['sentiment_polarity'] = sentiment_data.apply(lambda x: x.polarity)
    df_features['sentiment_subjectivity'] = sentiment_data.apply(lambda x: x.subjectivity)
    
    # Question and exclamation marks
    df_features['question_marks'] = df_features[text_column].apply(lambda x: str(x).count('?'))
    df_features['exclamation_marks'] = df_features[text_column].apply(lambda x: str(x).count('!'))
    
    # Hashtags and mentions
    df_features['hashtag_count'] = df_features[text_column].apply(lambda x: len(re.findall(r'#\w+', str(x))))
    df_features['mention_count'] = df_features[text_column].apply(lambda x: len(re.findall(r'@\w+', str(x))))
    
    # URLs
    df_features['url_count'] = df_features[text_column].apply(lambda x: len(re.findall(r'https?://\S+|www\.\S+', str(x))))
    
    # Uppercase ratio (shouting)
    df_features['uppercase_ratio'] = df_features[text_column].apply(
        lambda x: sum(1 for c in str(x) if c.isupper()) / len(str(x)) if len(str(x)) > 0 else 0
    )
    
    # Media indicators
    df_features['has_media'] = df_features[text_column].apply(lambda x: 1 if 'pic.twitter.com' in str(x) else 0)
    
    logger.info(f"Added {len(df_features.columns) - len(df.columns)} text features")
    
    return df_features

def extract_time_features(df, timestamp_column='timestamp'):
    """
    Extract time-based features from tweet timestamps.
    
    Parameters:
    -----------
    df : pd.DataFrame
        DataFrame containing tweets
    timestamp_column : str
        Column name containing timestamps
        
    Returns:
    --------
    pd.DataFrame
        DataFrame with additional time features
    """
    logger.info("Extracting time features")
    
    # Create a copy to avoid modifying the original
    df_features = df.copy()
    
    # Ensure timestamp column is datetime
    if not pd.api.types.is_datetime64_any_dtype(df_features[timestamp_column]):
        df_features[timestamp_column] = pd.to_datetime(df_features[timestamp_column], errors='coerce')
    
    # Extract time components
    df_features['hour'] = df_features[timestamp_column].dt.hour
    df_features['day_of_week'] = df_features[timestamp_column].dt.dayofweek  # 0=Monday, 6=Sunday
    df_features['month'] = df_features[timestamp_column].dt.month
    df_features['is_weekend'] = df_features['day_of_week'].apply(lambda x: 1 if x >= 5 else 0)
    
    # Time of day categories
    def categorize_time(hour):
        if 5 <= hour < 12:
            return 'morning'
        elif 12 <= hour < 17:
            return 'afternoon'
        elif 17 <= hour < 22:
            return 'evening'
        else:
            return 'night'
    
    df_features['time_of_day'] = df_features['hour'].apply(categorize_time)
    
    # Create one-hot encoding for time categories
    time_dummies = pd.get_dummies(df_features['time_of_day'], prefix='time')
    df_features = pd.concat([df_features, time_dummies], axis=1)
    
    # Business hours indicator (9 AM - 5 PM weekdays)
    def is_business_hours(row):
        return 1 if (9 <= row['hour'] < 17) and (row['day_of_week'] < 5) else 0
    
    df_features['is_business_hours'] = df_features.apply(is_business_hours, axis=1)
    
    logger.info(f"Added {len(df_features.columns) - len(df.columns)} time features")
    
    return df_features

def extract_hashtag_features(df, text_column='text'):
    """
    Extract hashtag-based features from tweets.
    
    Parameters:
    -----------
    df : pd.DataFrame
        DataFrame containing tweets
    text_column : str
        Column name containing tweet text
        
    Returns:
    --------
    pd.DataFrame
        DataFrame with additional hashtag features
    """
    logger.info("Extracting hashtag features")
    
    # Create a copy to avoid modifying the original
    df_features = df.copy()
    
    # Extract all hashtags
    all_hashtags = []
    hashtags_by_tweet = []
    
    for text in df_features[text_column]:
        tags = re.findall(r'#(\w+)', str(text).lower())
        hashtags_by_tweet.append(tags)
        all_hashtags.extend(tags)
    
    # Store hashtags for each tweet
    df_features['hashtags'] = hashtags_by_tweet
    
    # Count unique hashtags
    df_features['unique_hashtag_count'] = df_features['hashtags'].apply(lambda x: len(set(x)))
    
    # Most common hashtags (top 20)
    from collections import Counter
    top_hashtags = [tag for tag, count in Counter(all_hashtags).most_common(20)]
    
    # Add indicators for popular hashtags
    for tag in top_hashtags:
        df_features[f'hashtag_{tag}'] = df_features['hashtags'].apply(lambda x: 1 if tag in x else 0)
    
    logger.info(f"Added {len(df_features.columns) - len(df.columns)} hashtag features")
    
    return df_features

def extract_user_features(df, username_column='username'):
    """
    Extract user-based features from tweets.
    
    Parameters:
    -----------
    df : pd.DataFrame
        DataFrame containing tweets
    username_column : str
        Column name containing usernames
        
    Returns:
    --------
    pd.DataFrame
        DataFrame with additional user features
    """
    logger.info("Extracting user features")
    
    # Create a copy to avoid modifying the original
    df_features = df.copy()
    
    # Calculate user post frequency and average engagement
    user_stats = df_features.groupby(username_column).agg({
        'id': 'count',
        'retweets': 'mean',
        'likes': 'mean',
        'total_engagement': 'mean'
    }).reset_index()
    
    user_stats.columns = [
        username_column, 
        'user_post_count', 
        'user_avg_retweets', 
        'user_avg_likes',
        'user_avg_engagement'
    ]
    
    # Merge user stats back to the original dataframe
    df_features = pd.merge(df_features, user_stats, on=username_column, how='left')
    
    # Calculate user viral post ratio
    user_viral = df_features.groupby(username_column).agg({
        'is_viral': 'mean'
    }).reset_index()
    
    user_viral.columns = [username_column, 'user_viral_ratio']
    
    # Merge viral stats
    df_features = pd.merge(df_features, user_viral, on=username_column, how='left')
    
    logger.info(f"Added {len(df_features.columns) - len(df.columns)} user features")
    
    return df_features

def compute_all_features(df):
    """
    Compute all features for the dataset.
    
    Parameters:
    -----------
    df : pd.DataFrame
        Preprocessed DataFrame containing tweets
        
    Returns:
    --------
    pd.DataFrame
        DataFrame with all features added
    """
    logger.info("Computing all features")
    
    # Apply feature extraction functions
    df_features = extract_text_features(df)
    df_features = extract_time_features(df_features)
    df_features = extract_hashtag_features(df_features)
    df_features = extract_user_features(df_features)
    
    logger.info(f"Total features: {len(df_features.columns)}")
    
    return df_features

if __name__ == "__main__":
    # Example usage
    df = pd.read_csv("data/tweets_processed.csv")
    df_features = compute_all_features(df)
    df_features.to_csv("data/tweets_features.csv", index=False)