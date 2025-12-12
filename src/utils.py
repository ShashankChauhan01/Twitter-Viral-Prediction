"""
Utility functions for Twitter viral content prediction.
"""

import os
import logging
import pandas as pd
import numpy as np
import re
import json
from datetime import datetime
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import roc_auc_score, precision_recall_fscore_support, accuracy_score
import json
import numpy as np
from json import JSONEncoder

class NumpyEncoder(JSONEncoder):
    def default(self, obj):
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, np.integer):
            return int(obj)
        if isinstance(obj, np.floating):
            return float(obj)
        return super(NumpyEncoder, self).default(obj)
    
# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

def create_directory(directory):
    """
    Create directory if it doesn't exist.
    
    Parameters:
    -----------
    directory : str
        Directory path
    """
    if not os.path.exists(directory):
        os.makedirs(directory)
        logger.info(f"Created directory: {directory}")

def save_metrics(metrics, output_path):
    """
    Save evaluation metrics to JSON file.
    
    Parameters:
    -----------
    metrics : dict
        Dictionary of evaluation metrics
    output_path : str
        Path to save metrics
    """
    # Convert numpy arrays to lists for JSON serialization
    serializable_metrics = {}
    for key, value in metrics.items():
        if isinstance(value, np.ndarray):
            serializable_metrics[key] = value.tolist()
        elif isinstance(value, np.float64) or isinstance(value, np.float32):
            serializable_metrics[key] = float(value)
        elif isinstance(value, np.int64) or isinstance(value, np.int32):
            serializable_metrics[key] = int(value)
        else:
            serializable_metrics[key] = value
    
    # Create directory if it doesn't exist
    output_dir = os.path.dirname(output_path)
    create_directory(output_dir)
    
    # Save to file
    with open(output_path, 'w') as f:
        json.dump(serializable_metrics, f, indent=4)
    
    logger.info(f"Saved metrics to {output_path}")

def calculate_metrics(y_true, y_pred, y_prob):
    """
    Calculate evaluation metrics.
    
    Parameters:
    -----------
    y_true : array-like
        True labels
    y_pred : array-like
        Predicted labels
    y_prob : array-like
        Predicted probabilities for the positive class
        
    Returns:
    --------
    dict
        Dictionary of evaluation metrics
    """
    precision, recall, f1, _ = precision_recall_fscore_support(y_true, y_pred, average='binary')
    accuracy = accuracy_score(y_true, y_pred)
    roc_auc = roc_auc_score(y_true, y_prob)
    
    metrics = {
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1_score': f1,
        'roc_auc': roc_auc
    }
    
    return metrics

def print_metrics(metrics):
    """
    Print evaluation metrics in a formatted way.
    
    Parameters:
    -----------
    metrics : dict
        Dictionary of evaluation metrics
    """
    print("\n=== Model Performance ===")
    print(f"Accuracy:  {metrics['accuracy']:.4f}")
    print(f"Precision: {metrics['precision']:.4f}")
    print(f"Recall:    {metrics['recall']:.4f}")
    print(f"F1 Score:  {metrics['f1_score']:.4f}")
    print(f"ROC AUC:   {metrics['roc_auc']:.4f}")
    print("========================\n")

def calculate_class_weights(y):
    """
    Calculate class weights for imbalanced datasets.
    
    Parameters:
    -----------
    y : array-like
        Target variable
        
    Returns:
    --------
    dict
        Dictionary of class weights
    """
    classes = np.unique(y)
    class_counts = [sum(y == c) for c in classes]
    total_samples = len(y)
    
    # Calculate 'balanced' weights
    weights = {c: total_samples / (len(classes) * count) for c, count in zip(classes, class_counts)}
    
    logger.info(f"Class distribution: {dict(zip(classes, class_counts))}")
    logger.info(f"Class weights: {weights}")
    
    return weights

def extract_emojis(text):
    """
    Extract emojis from text.
    
    Parameters:
    -----------
    text : str
        Text to extract emojis from
        
    Returns:
    --------
    list
        List of emojis found in the text
    """
    if not isinstance(text, str):
        return []
    
    # Simple emoji regex pattern (not comprehensive)
    emoji_pattern = re.compile(
        "["
        "\U0001F600-\U0001F64F"  # emoticons
        "\U0001F300-\U0001F5FF"  # symbols & pictographs
        "\U0001F680-\U0001F6FF"  # transport & map symbols
        "\U0001F700-\U0001F77F"  # alchemical symbols
        "\U0001F780-\U0001F7FF"  # geometric shapes
        "\U0001F800-\U0001F8FF"  # supplemental arrows
        "\U0001F900-\U0001F9FF"  # supplemental symbols & pictographs
        "\U0001FA00-\U0001FA6F"  # chess symbols
        "\U0001FA70-\U0001FAFF"  # symbols & pictographs extended-A
        "\U00002702-\U000027B0"  # dingbats
        "\U000024C2-\U0001F251" 
        "]+"
    )
    
    emojis = emoji_pattern.findall(text)
    return emojis

def preprocess_timestamp(timestamp_str):
    """
    Convert timestamp string to datetime.
    
    Parameters:
    -----------
    timestamp_str : str
        Timestamp string
        
    Returns:
    --------
    datetime
        Datetime object
    """
    try:
        # Try common formats
        formats = [
            '%Y-%m-%d %H:%M:%S',
            '%Y-%m-%dT%H:%M:%S.%fZ',
            '%Y-%m-%d %H:%M:%S%z',
            '%a %b %d %H:%M:%S %z %Y'  # Twitter format
        ]
        
        for fmt in formats:
            try:
                return datetime.strptime(timestamp_str, fmt)
            except ValueError:
                continue
        
        # If none of the formats match
        logger.warning(f"Could not parse timestamp: {timestamp_str}")
        return None
    
    except Exception as e:
        logger.error(f"Error processing timestamp {timestamp_str}: {str(e)}")
        return None

def summarize_dataframe(df):
    """
    Print a summary of a dataframe.
    
    Parameters:
    -----------
    df : pd.DataFrame
        DataFrame to summarize
    """
    print("\n=== DataFrame Summary ===")
    print(f"Dimensions: {df.shape[0]} rows × {df.shape[1]} columns")
    print("\nColumn information:")
    
    for col in df.columns:
        col_type = df[col].dtype
        missing = df[col].isna().sum()
        missing_pct = missing / len(df) * 100
        
        unique_vals = df[col].nunique()
        unique_pct = unique_vals / len(df) * 100
        
        print(f"- {col}: {col_type}")
        print(f"  Missing: {missing} ({missing_pct:.2f}%)")
        print(f"  Unique values: {unique_vals} ({unique_pct:.2f}%)")
        
        # For categorical columns with few unique values, show distribution
        if unique_vals <= 10 and unique_vals > 0:
            print("  Value distribution:")
            for val, count in df[col].value_counts().items():
                print(f"    {val}: {count} ({count/len(df)*100:.2f}%)")
        
        print()
    
    print("========================\n")

def plot_correlation_matrix(df, numeric_only=True, output_path=None):
    """
    Plot correlation matrix for dataframe features.
    
    Parameters:
    -----------
    df : pd.DataFrame
        DataFrame with features
    numeric_only : bool
        Whether to include only numeric columns
    output_path : str
        Path to save the plot (optional)
    """
    if numeric_only:
        corr_df = df.select_dtypes(include=[np.number])
    else:
        corr_df = df
    
    # Calculate correlation matrix
    corr_matrix = corr_df.corr()
    
    # Create mask for upper triangle
    mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
    
    # Set up figure
    plt.figure(figsize=(16, 14))
    
    # Generate heatmap
    sns.heatmap(
        corr_matrix,
        mask=mask,
        annot=False,
        cmap='coolwarm',
        vmin=-1,
        vmax=1,
        center=0,
        linewidths=.5
    )
    
    plt.title('Feature Correlation Matrix', fontsize=16)
    plt.tight_layout()
    
    if output_path:
        create_directory(os.path.dirname(output_path))
        plt.savefig(output_path)
        logger.info(f"Saved correlation matrix to {output_path}")
    else:
        plt.show()
    
    plt.close()
    
    # Return top correlated features with target (if 'is_viral' exists)
    if 'is_viral' in corr_matrix.columns:
        target_corr = corr_matrix['is_viral'].drop('is_viral').sort_values(ascending=False)
        return target_corr
    
    return None
def log_experiment_results(experiment_name, metrics, args, output_dir):
    """
    Log experiment results to a JSON file.
    
    Parameters:
    -----------
    experiment_name : str
        Name of the experiment
    metrics : dict
        Dictionary of performance metrics
    args : Namespace or dict
        Command-line arguments
    output_dir : str
        Directory to save results
    """
    # Create a dictionary to store experiment info
    experiment = {
        'experiment_name': experiment_name,
        'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
        'metrics': {}
    }
    
    # Handle args which could be Namespace or dict
    if hasattr(args, '__dict__'):
        experiment['params'] = vars(args)
    else:
        experiment['params'] = args
    
    # Convert any NumPy arrays to lists before serializing to JSON
    for key, value in metrics.items():
        if isinstance(value, np.ndarray):
            experiment['metrics'][key] = value.tolist()
        else:
            experiment['metrics'][key] = value
    
    # Ensure the output directory exists
    create_directory(output_dir)
    
    # Save to JSON file using custom encoder
    with open(f"{output_dir}/experiment_log.json", 'w') as f:
        json.dump(experiment, f, indent=4, cls=NumpyEncoder)
    
    logger.info(f"Saved experiment log to {output_dir}/experiment_log.json")