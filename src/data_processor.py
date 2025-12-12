"""
Data loading and preprocessing for Twitter dataset.
"""

import pandas as pd
import numpy as np
from datetime import datetime
import re
import logging

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

def load_data(file_path):
    """
    Load Twitter dataset.
    
    Parameters:
    -----------
    file_path : str
        Path to the Twitter CSV file
        
    Returns:
    --------
    pd.DataFrame
        Loaded Twitter dataframe
    """
    logger.info(f"Loading Twitter data from {file_path}")
    
    try:
        # Load the dataset
        df = pd.read_csv(file_path)
        
        # Check if required columns exist
        required_cols = ['Tweet_ID', 'Username', 'Text', 'Retweets', 'Likes', 'Timestamp']
        missing_cols = [col for col in required_cols if col not in df.columns]
        
        if missing_cols:
            logger.error(f"Missing required columns: {missing_cols}")
            raise ValueError(f"Twitter dataset missing columns: {missing_cols}")
            
        logger.info(f"Successfully loaded {len(df)} tweets")
        return df
    
    except Exception as e:
        logger.error(f"Error loading data: {str(e)}")
        raise

def preprocess_data(df):
    """
    Preprocess Twitter data.
    
    Parameters:
    -----------
    df : pd.DataFrame
        Raw Twitter dataframe
        
    Returns:
    --------
    pd.DataFrame
        Preprocessed Twitter dataframe
    """
    logger.info("Preprocessing Twitter data")
    
    # Create a copy to avoid modifying the original
    processed_df = df.copy()
    
    # Rename columns for consistency
    processed_df = processed_df.rename(columns={
        'Tweet_ID': 'id',
        'Username': 'username',
        'Text': 'text',
        'Retweets': 'retweets',
        'Likes': 'likes',
        'Timestamp': 'timestamp'
    })
    
    # Convert timestamp to datetime
    processed_df['timestamp'] = pd.to_datetime(processed_df['timestamp'], errors='coerce')
    
    # Drop rows with missing text or timestamp
    original_len = len(processed_df)
    processed_df = processed_df.dropna(subset=['text', 'timestamp'])
    logger.info(f"Dropped {original_len - len(processed_df)} rows with missing text or timestamp")
    
    # Add total engagement metric
    processed_df['total_engagement'] = processed_df['retweets'] + processed_df['likes']
    
    # Clean text
    processed_df['clean_text'] = processed_df['text'].apply(clean_text)
    
    # Define viral tweets (top N% by engagement)
    viral_threshold = processed_df['total_engagement'].quantile(0.9)  # top 10%
    processed_df['is_viral'] = (processed_df['total_engagement'] >= viral_threshold).astype(int)
    
    logger.info(f"Viral threshold set at {viral_threshold} engagements")
    logger.info(f"Number of viral tweets: {processed_df['is_viral'].sum()} ({processed_df['is_viral'].mean()*100:.2f}%)")
    
    return processed_df

def clean_text(text):
    """
    Clean and normalize tweet text.
    
    Parameters:
    -----------
    text : str
        Raw tweet text
        
    Returns:
    --------
    str
        Cleaned tweet text
    """
    if not isinstance(text, str):
        return ""
    
    # Convert to lowercase
    text = text.lower()
    
    # Remove URLs
    text = re.sub(r'https?://\S+|www\.\S+', '', text)
    
    # Remove user mentions
    text = re.sub(r'@\w+', '', text)
    
    # Remove extra whitespace
    text = re.sub(r'\s+', ' ', text).strip()
    
    return text

def extract_hashtags(text):
    """
    Extract hashtags from tweet text.
    
    Parameters:
    -----------
    text : str
        Tweet text
        
    Returns:
    --------
    list
        List of hashtags
    """
    if not isinstance(text, str):
        return []
    
    hashtags = re.findall(r'#(\w+)', text)
    return hashtags

def save_processed_data(df, output_path):
    """
    Save processed data to CSV.
    
    Parameters:
    -----------
    df : pd.DataFrame
        Processed dataframe
    output_path : str
        Path to save processed data
    """
    logger.info(f"Saving processed data to {output_path}")
    df.to_csv(output_path, index=False)
    logger.info(f"Saved {len(df)} processed tweets")

if __name__ == "__main__":
    # Example usage
    df = load_data("data/tweets.csv")
    processed_df = preprocess_data(df)
    save_processed_data(processed_df, "data/tweets_processed.csv")