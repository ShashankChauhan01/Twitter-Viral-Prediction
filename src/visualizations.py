"""
Visualization functions for Twitter viral content prediction.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from collections import Counter
import re
from wordcloud import WordCloud
import logging
import os

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

def setup_plotting_style():
    """Set up the plotting style for visualizations."""
    sns.set(style="whitegrid")
    plt.rcParams['figure.figsize'] = (12, 8)
    plt.rcParams['font.size'] = 12
    plt.rcParams['axes.labelsize'] = 14
    plt.rcParams['axes.titlesize'] = 16
    plt.rcParams['xtick.labelsize'] = 12
    plt.rcParams['ytick.labelsize'] = 12
    plt.rcParams['legend.fontsize'] = 12
    plt.rcParams['figure.titlesize'] = 20

def create_output_directory(output_dir):
    """
    Create output directory if it doesn't exist.
    
    Parameters:
    -----------
    output_dir : str
        Directory path
    """
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
        logger.info(f"Created directory: {output_dir}")

def plot_engagement_distribution(df, output_dir=None):
    """
    Plot distribution of engagement metrics.
    
    Parameters:
    -----------
    df : pd.DataFrame
        DataFrame containing tweets
    output_dir : str
        Directory to save figures (optional)
    """
    logger.info("Plotting engagement distribution")
    
    plt.figure(figsize=(16, 10))
    
    # Plot distribution of likes
    plt.subplot(2, 2, 1)
    sns.histplot(df['likes'], bins=50, kde=True)
    plt.title('Distribution of Likes')
    plt.xlabel('Likes')
    plt.ylabel('Frequency')
    plt.xscale('log')
    
    # Plot distribution of retweets
    plt.subplot(2, 2, 2)
    sns.histplot(df['retweets'], bins=50, kde=True)
    plt.title('Distribution of Retweets')
    plt.xlabel('Retweets')
    plt.ylabel('Frequency')
    plt.xscale('log')
    
    # Plot distribution of total engagement
    plt.subplot(2, 2, 3)
    sns.histplot(df['total_engagement'], bins=50, kde=True)
    plt.title('Distribution of Total Engagement')
    plt.xlabel('Total Engagement (Likes + Retweets)')
    plt.ylabel('Frequency')
    plt.xscale('log')
    
    # Plot likes vs retweets
    plt.subplot(2, 2, 4)
    sns.scatterplot(x='likes', y='retweets', data=df, alpha=0.5)
    plt.title('Likes vs Retweets')
    plt.xlabel('Likes')
    plt.ylabel('Retweets')
    plt.xscale('log')
    plt.yscale('log')
    
    plt.tight_layout()
    
    if output_dir:
        create_output_directory(output_dir)
        plt.savefig(f"{output_dir}/engagement_distribution.png")
        logger.info(f"Saved engagement distribution plot to {output_dir}/engagement_distribution.png")
    
    plt.close()

def plot_viral_vs_nonviral_comparison(df, output_dir=None):
    """
    Plot comparison between viral and non-viral tweets.
    
    Parameters:
    -----------
    df : pd.DataFrame
        DataFrame containing tweets with is_viral column
    output_dir : str
        Directory to save figures (optional)
    """
    logger.info("Plotting viral vs non-viral comparison")
    
    plt.figure(figsize=(16, 12))
    
    # Text length comparison
    plt.subplot(2, 2, 1)
    sns.boxplot(x='is_viral', y='text_length', data=df)
    plt.title('Text Length: Viral vs Non-Viral')
    plt.xlabel('Is Viral')
    plt.ylabel('Text Length')
    plt.xticks([0, 1], ['Non-Viral', 'Viral'])
    
    # Word count comparison
    plt.subplot(2, 2, 2)
    sns.boxplot(x='is_viral', y='word_count', data=df)
    plt.title('Word Count: Viral vs Non-Viral')
    plt.xlabel('Is Viral')
    plt.ylabel('Word Count')
    plt.xticks([0, 1], ['Non-Viral', 'Viral'])
    
    # Hashtag count comparison
    plt.subplot(2, 2, 3)
    sns.boxplot(x='is_viral', y='hashtag_count', data=df)
    plt.title('Hashtag Count: Viral vs Non-Viral')
    plt.xlabel('Is Viral')
    plt.ylabel('Hashtag Count')
    plt.xticks([0, 1], ['Non-Viral', 'Viral'])
    
    # Sentiment comparison
    plt.subplot(2, 2, 4)
    sns.boxplot(x='is_viral', y='sentiment_polarity', data=df)
    plt.title('Sentiment Polarity: Viral vs Non-Viral')
    plt.xlabel('Is Viral')
    plt.ylabel('Sentiment Polarity')
    plt.xticks([0, 1], ['Non-Viral', 'Viral'])
    
    plt.tight_layout()
    
    if output_dir:
        create_output_directory(output_dir)
        plt.savefig(f"{output_dir}/viral_nonviral_comparison.png")
        logger.info(f"Saved viral vs non-viral comparison plot to {output_dir}/viral_nonviral_comparison.png")
    
    plt.close()

def plot_time_of_day_analysis(df, output_dir=None):
    """
    Plot analysis of posting time vs virality.
    
    Parameters:
    -----------
    df : pd.DataFrame
        DataFrame containing tweets with timestamp and is_viral columns
    output_dir : str
        Directory to save figures (optional)
    """
    logger.info("Plotting time of day analysis")
    
    plt.figure(figsize=(16, 10))
    
    # Virality by hour of day
    plt.subplot(2, 2, 1)
    hour_data = df.groupby('hour')['is_viral'].mean().reset_index()
    sns.barplot(x='hour', y='is_viral', data=hour_data)
    plt.title('Virality Rate by Hour of Day')
    plt.xlabel('Hour (24-hour format)')
    plt.ylabel('Virality Rate')
    plt.xticks(range(0, 24, 2))
    
    # Virality by day of week
    plt.subplot(2, 2, 2)
    day_mapping = {0: 'Monday', 1: 'Tuesday', 2: 'Wednesday', 3: 'Thursday', 
                  4: 'Friday', 5: 'Saturday', 6: 'Sunday'}
    df['day_name'] = df['day_of_week'].map(day_mapping)
    day_order = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']
    
    day_data = df.groupby('day_name')['is_viral'].mean().reset_index()
    day_data['day_name'] = pd.Categorical(day_data['day_name'], categories=day_order, ordered=True)
    day_data = day_data.sort_values('day_name')
    
    sns.barplot(x='day_name', y='is_viral', data=day_data)
    plt.title('Virality Rate by Day of Week')
    plt.xlabel('Day of Week')
    plt.ylabel('Virality Rate')
    plt.xticks(rotation=45)
    
    # Virality by time of day category
    plt.subplot(2, 2, 3)
    time_data = df.groupby('time_of_day')['is_viral'].mean().reset_index()
    time_order = ['morning', 'afternoon', 'evening', 'night']
    time_data['time_of_day'] = pd.Categorical(time_data['time_of_day'], categories=time_order, ordered=True)
    time_data = time_data.sort_values('time_of_day')
    
    sns.barplot(x='time_of_day', y='is_viral', data=time_data)
    plt.title('Virality Rate by Time of Day')
    plt.xlabel('Time of Day')
    plt.ylabel('Virality Rate')
    
    # Average engagement by hour
    plt.subplot(2, 2, 4)
    hour_engagement = df.groupby('hour')['total_engagement'].mean().reset_index()
    sns.lineplot(x='hour', y='total_engagement', data=hour_engagement, marker='o')
    plt.title('Average Engagement by Hour of Day')
    plt.xlabel('Hour (24-hour format)')
    plt.ylabel('Average Engagement')
    plt.xticks(range(0, 24, 2))
    
    plt.tight_layout()
    
    if output_dir:
        create_output_directory(output_dir)
        plt.savefig(f"{output_dir}/time_analysis.png")
        logger.info(f"Saved time analysis plot to {output_dir}/time_analysis.png")
    
    plt.close()

def plot_hashtag_analysis(df, output_dir=None):
    """
    Plot analysis of hashtags and their impact on virality.
    
    Parameters:
    -----------
    df : pd.DataFrame
        DataFrame containing tweets with hashtags and is_viral columns
    output_dir : str
        Directory to save figures (optional)
    """
    logger.info("Plotting hashtag analysis")
    
    # Check if 'hashtags' column exists
    if 'hashtags' not in df.columns:
        logger.warning("'hashtags' column not found in DataFrame")
        return
    
    # Extract all hashtags
    all_hashtags = []
    for tags in df['hashtags']:
        if isinstance(tags, list):
            all_hashtags.extend(tags)
    
    # If no hashtags found, return early
    if not all_hashtags:
        logger.warning("No hashtags found in the data")
        return
        
    # Count hashtag frequency
    hashtag_counts = Counter(all_hashtags)
    
    # Select top hashtags
    top_hashtags = [tag for tag, count in hashtag_counts.most_common(15)]
    
    # Calculate virality rate for each top hashtag
    hashtag_virality = []
    for tag in top_hashtags:
        # Find tweets with this hashtag
        has_tag = df['hashtags'].apply(lambda x: tag in x if isinstance(x, list) else False)
        if has_tag.sum() > 0:  # Avoid division by zero
            virality_rate = df.loc[has_tag, 'is_viral'].mean()
            hashtag_virality.append({
                'hashtag': tag,
                'count': hashtag_counts[tag],
                'virality_rate': virality_rate
            })
    
    # Check if we have any data to plot
    if not hashtag_virality:
        logger.warning("No hashtag virality data to plot")
        return
        
    hashtag_df = pd.DataFrame(hashtag_virality)
    
    # Debug to see what's in our DataFrame
    logger.info(f"Hashtag DataFrame has {len(hashtag_df)} rows")
    logger.info(f"Hashtag DataFrame columns: {list(hashtag_df.columns)}")
    
    # Only try to plot if we have data
    if len(hashtag_df) > 0:
        plt.figure(figsize=(16, 10))
        
        # Hashtag frequency
        plt.subplot(2, 1, 1)
        sns.barplot(x='hashtag', y='count', data=hashtag_df)
        plt.title('Top 15 Hashtags by Frequency')
        plt.xlabel('Hashtag')
        plt.ylabel('Count')
        plt.xticks(rotation=45, ha='right')
        
        # Hashtag virality rate
        plt.subplot(2, 1, 2)
        sns.barplot(x='hashtag', y='virality_rate', data=hashtag_df)
        plt.title('Virality Rate by Hashtag')
        plt.xlabel('Hashtag')
        plt.ylabel('Virality Rate')
        plt.xticks(rotation=45, ha='right')
        
        plt.tight_layout()
        
        if output_dir:
            create_output_directory(output_dir)
            plt.savefig(f"{output_dir}/hashtag_analysis.png")
            logger.info(f"Saved hashtag analysis plot to {output_dir}/hashtag_analysis.png")
        
        plt.close()
    else:
        logger.warning("Cannot create hashtag plot: No data available")

    # Create word cloud of hashtags
    if len(all_hashtags) > 0:
        hashtag_text = ' '.join(all_hashtags)
        wordcloud = WordCloud(width=800, height=400, background_color='white', 
                            max_words=100, collocations=False).generate(hashtag_text)
        
        plt.figure(figsize=(12, 8))
        plt.imshow(wordcloud, interpolation='bilinear')
        plt.axis('off')
        plt.title('Hashtag Word Cloud')
        
        if output_dir:
            plt.savefig(f"{output_dir}/hashtag_wordcloud.png")
            logger.info(f"Saved hashtag word cloud to {output_dir}/hashtag_wordcloud.png")
        
        plt.close()

def plot_sentiment_analysis(df, output_dir=None):
    """
    Plot analysis of sentiment and its impact on virality.
    
    Parameters:
    -----------
    df : pd.DataFrame
        DataFrame containing tweets with sentiment_polarity and is_viral columns
    output_dir : str
        Directory to save figures (optional)
    """
    logger.info("Plotting sentiment analysis")
    
    plt.figure(figsize=(16, 10))
    
    # Sentiment distribution
    plt.subplot(2, 2, 1)
    sns.histplot(df['sentiment_polarity'], bins=50, kde=True)
    plt.title('Distribution of Sentiment Polarity')
    plt.xlabel('Sentiment Polarity (-1 to 1)')
    plt.ylabel('Frequency')
    
    # Sentiment vs engagement
    plt.subplot(2, 2, 2)
    sns.scatterplot(x='sentiment_polarity', y='total_engagement', data=df, alpha=0.5)
    plt.title('Sentiment vs Engagement')
    plt.xlabel('Sentiment Polarity')
    plt.ylabel('Total Engagement')
    plt.yscale('log')
    
    # Categorize sentiment
    df['sentiment_category'] = pd.cut(
        df['sentiment_polarity'], 
        bins=[-1.01, -0.3, 0.3, 1.01], 
        labels=['Negative', 'Neutral', 'Positive']
    )
    
    # Virality by sentiment category
    plt.subplot(2, 2, 3)
    sentiment_data = df.groupby('sentiment_category')['is_viral'].mean().reset_index()
    sns.barplot(x='sentiment_category', y='is_viral', data=sentiment_data)
    plt.title('Virality Rate by Sentiment Category')
    plt.xlabel('Sentiment Category')
    plt.ylabel('Virality Rate')
    
    # Sentiment and subjectivity
    plt.subplot(2, 2, 4)
    sns.scatterplot(
        x='sentiment_polarity', 
        y='sentiment_subjectivity', 
        hue='is_viral',
        data=df,
        alpha=0.5
    )
    plt.title('Sentiment vs Subjectivity')
    plt.xlabel('Sentiment Polarity')
    plt.ylabel('Subjectivity')
    plt.legend(title='Is Viral', labels=['No', 'Yes'])
    
    plt.tight_layout()
    
    if output_dir:
        create_output_directory(output_dir)
        plt.savefig(f"{output_dir}/sentiment_analysis.png")
        logger.info(f"Saved sentiment analysis plot to {output_dir}/sentiment_analysis.png")
    
    plt.close()

def plot_user_analysis(df, output_dir=None):
    """
    Plot analysis of user metrics and their impact on virality.
    
    Parameters:
    -----------
    df : pd.DataFrame
        DataFrame containing tweets with user metrics
    output_dir : str
        Directory to save figures (optional)
    """
    logger.info("Plotting user analysis")
    
    if 'user_post_count' not in df.columns or 'user_viral_ratio' not in df.columns:
        logger.warning("User metrics not found in dataframe. Skipping user analysis.")
        return
    
    plt.figure(figsize=(16, 10))
    
    # User post count vs average engagement
    plt.subplot(2, 2, 1)
    sns.scatterplot(x='user_post_count', y='user_avg_engagement', data=df.drop_duplicates('username'), alpha=0.5)
    plt.title('User Post Count vs Average Engagement')
    plt.xlabel('Number of Posts')
    plt.ylabel('Average Engagement')
    plt.xscale('log')
    plt.yscale('log')
    
    # User viral ratio distribution
    plt.subplot(2, 2, 2)
    sns.histplot(df['user_viral_ratio'].dropna(), bins=50, kde=True)
    plt.title('Distribution of User Viral Ratio')
    plt.xlabel('User Viral Ratio')
    plt.ylabel('Frequency')
    
    # Top users by viral ratio (with at least 5 posts)
    user_stats = df.groupby('username').agg({
        'id': 'count',
        'is_viral': 'mean'
    }).reset_index()
    user_stats.columns = ['username', 'post_count', 'viral_ratio']
    
    active_users = user_stats[user_stats['post_count'] >= 5].sort_values('viral_ratio', ascending=False).head(10)
    
    plt.subplot(2, 2, 3)
    sns.barplot(x='viral_ratio', y='username', data=active_users)
    plt.title('Top 10 Users by Viral Ratio (min 5 posts)')
    plt.xlabel('Viral Ratio')
    plt.ylabel('Username')
    
    # User post count vs viral ratio
    plt.subplot(2, 2, 4)
    sns.scatterplot(x='post_count', y='viral_ratio', data=user_stats, alpha=0.5)
    plt.title('User Post Count vs Viral Ratio')
    plt.xlabel('Number of Posts')
    plt.ylabel('Viral Ratio')
    plt.xscale('log')
    
    plt.tight_layout()
    
    if output_dir:
        create_output_directory(output_dir)
        plt.savefig(f"{output_dir}/user_analysis.png")
        logger.info(f"Saved user analysis plot to {output_dir}/user_analysis.png")
    
    plt.close()

def generate_all_visualizations(df, output_dir):
    """
    Generate all visualizations for the dataset.
    
    Parameters:
    -----------
    df : pd.DataFrame
        DataFrame containing processed tweets
    output_dir : str
        Directory to save figures
    """
    logger.info("Generating all visualizations")
    
    # Set up plotting style
    setup_plotting_style()
    
    # Create output directory
    create_output_directory(output_dir)
    
    # Generate visualizations
    plot_engagement_distribution(df, output_dir)
    plot_viral_vs_nonviral_comparison(df, output_dir)
    plot_time_of_day_analysis(df, output_dir)
    plot_hashtag_analysis(df, output_dir)
    plot_sentiment_analysis(df, output_dir)
    plot_user_analysis(df, output_dir)
    
    logger.info(f"All visualizations saved to {output_dir}")

if __name__ == "__main__":
    # Example usage
    df = pd.read_csv("data/tweets_features.csv")
    generate_all_visualizations(df, "results/figures")