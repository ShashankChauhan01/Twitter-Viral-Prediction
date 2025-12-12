
"""
Model training and evaluation for Twitter viral content prediction.
"""

import re
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import pickle
import logging
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, roc_curve, auc, precision_recall_curve
from sklearn.inspection import permutation_importance

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

def prepare_data_for_modeling(df, text_column='clean_text', target_column='is_viral', test_size=0.2, random_state=42):
    """
    Prepare data for modeling by splitting features and target.
    
    Parameters:
    -----------
    df : pd.DataFrame
        DataFrame with features
    text_column : str
        Column name containing text data
    target_column : str
        Column name of the target variable
    test_size : float
        Proportion of data to use for testing
    random_state : int
        Random seed for reproducibility
        
    Returns:
    --------
    tuple
        X_train, X_test, y_train, y_test, feature_columns
    """
    logger.info("Preparing data for modeling")
    
    # Select features (exclude the target and raw text)
    excluded_cols = [target_column, 'id', 'username', 'text', 'timestamp', 'hashtags']
    
    # Keep text column for TF-IDF
    text_data = df[text_column]
    
    # Select numerical features
    feature_cols = [col for col in df.columns if col not in excluded_cols and col != text_column]
    X = df[feature_cols]
    y = df[target_column]
    
    # Split data
    X_train, X_test, y_train, y_test, text_train, text_test = train_test_split(
        X, y, text_data, test_size=test_size, random_state=random_state, stratify=y
    )
    
    logger.info(f"Training set size: {len(X_train)}, Test set size: {len(X_test)}")
    logger.info(f"Number of features: {len(feature_cols)}")
    
    return X_train, X_test, y_train, y_test, text_train, text_test, feature_cols

def build_model_pipeline(model_type='gradient_boosting', max_features=5000):
    """
    Build a model pipeline with preprocessing and feature extraction.
    
    Parameters:
    -----------
    model_type : str
        Type of model ('random_forest', 'gradient_boosting', or 'logistic_regression')
    max_features : int
        Maximum number of features to extract from text
        
    Returns:
    --------
    sklearn.pipeline.Pipeline
        Model pipeline with preprocessing and classifier
    """
    logger.info(f"Building {model_type} model pipeline")
    
    # Text feature extraction
    text_features = Pipeline([
        ('tfidf', TfidfVectorizer(
            max_features=max_features,
            min_df=5,
            max_df=0.7,
            stop_words='english'
        ))
    ])
    
    # Numerical feature preprocessing
    numeric_features = Pipeline([
        ('scaler', StandardScaler())
    ])
    
    # Feature union
    preprocessor = ColumnTransformer(
        transformers=[
            ('text', text_features, 'text_data'),
            ('numeric', numeric_features, 'numeric_data')
        ],
        remainder='drop'
    )
    
    # Select classifier
    if model_type == 'random_forest':
        classifier = RandomForestClassifier(
            n_estimators=100,
            max_depth=10,
            min_samples_split=5,
            min_samples_leaf=2,
            class_weight='balanced',
            random_state=42
        )
    elif model_type == 'gradient_boosting':
        classifier = GradientBoostingClassifier(
            n_estimators=100,
            learning_rate=0.1,
            max_depth=3,
            min_samples_split=5,
            min_samples_leaf=2,
            random_state=42
        )
    elif model_type == 'logistic_regression':
        classifier = LogisticRegression(
            C=1.0,
            max_iter=1000,
            class_weight='balanced',
            random_state=42
        )
    else:
        raise ValueError(f"Unsupported model type: {model_type}")
    
    return classifier

def train_model(X_train, y_train, text_train, model_type='gradient_boosting', max_features=5000):
    """
    Train a model on the training data.
    
    Parameters:
    -----------
    X_train : pd.DataFrame
        Training features
    y_train : pd.Series
        Training target
    text_train : pd.Series
        Training text data
    model_type : str
        Type of model to train
    max_features : int
        Maximum number of text features
        
    Returns:
    --------
    tuple
        (trained model, TF-IDF vectorizer)
    """
    logger.info(f"Training {model_type} model")
    
    # Process text features
    tfidf = TfidfVectorizer(
        max_features=max_features,
        min_df=5,
        max_df=0.7,
        stop_words='english'
    )
    
    text_features = tfidf.fit_transform(text_train)
    
    # Convert to DataFrame
    text_feature_names = tfidf.get_feature_names_out()
    text_df = pd.DataFrame(
        text_features.toarray(),
        columns=[f'tfidf_{name}' for name in text_feature_names]
    )
    
    # Handle categorical features in X_train
    # First, identify categorical columns
    categorical_cols = X_train.select_dtypes(include=['object', 'category']).columns.tolist()
    logger.info(f"Found {len(categorical_cols)} categorical columns: {categorical_cols[:5]}...")
    
    # Create one-hot encoded versions of categorical columns
    X_train_encoded = X_train.copy()
    for col in categorical_cols:
        # Use pandas get_dummies for one-hot encoding
        dummies = pd.get_dummies(X_train[col], prefix=col, drop_first=True)
        # Drop the original column and add the dummy variables
        X_train_encoded = pd.concat([X_train_encoded.drop(col, axis=1), dummies], axis=1)
    
    # Now all columns should be numeric
    logger.info(f"After encoding, X_train has {X_train_encoded.shape[1]} columns")
    
    # Combine with numerical features
    X_train_combined = pd.concat([X_train_encoded.reset_index(drop=True), text_df], axis=1)
    
    # Get model
    model = build_model_pipeline(model_type)
    
    # Train model
    model.fit(X_train_combined, y_train)
    
    logger.info(f"Model training completed with {X_train_combined.shape[1]} features")
    
    return model, tfidf

def evaluate_model(model, X_test, y_test, text_test, tfidf, output_dir=None):
    """
    Evaluate model performance.
    
    Parameters:
    -----------
    model : sklearn classifier
        Trained model
    X_test : pd.DataFrame
        Testing features
    y_test : pd.Series
        Testing target
    text_test : pd.Series
        Testing text data
    tfidf : TfidfVectorizer
        Fitted TF-IDF vectorizer
    output_dir : str
        Directory to save figures (optional)
        
    Returns:
    --------
    dict
        Dictionary of evaluation metrics
    """
    logger.info("Evaluating model")
    
    # Process test data
    text_features_test = tfidf.transform(text_test)
    text_df_test = pd.DataFrame(
        text_features_test.toarray(),
        columns=[f'tfidf_{name}' for name in tfidf.get_feature_names_out()]
    )
    
    # Handle categorical features in X_test the same way as in training
    categorical_cols = X_test.select_dtypes(include=['object', 'category']).columns.tolist()
    logger.info(f"Encoding categorical features for evaluation: {categorical_cols}")
    
    # Create one-hot encoded versions of categorical columns
    X_test_encoded = X_test.copy()
    for col in categorical_cols:
        # Use pandas get_dummies for one-hot encoding
        dummies = pd.get_dummies(X_test[col], prefix=col, drop_first=True)
        # Drop the original column and add the dummy variables
        X_test_encoded = pd.concat([X_test_encoded.drop(col, axis=1), dummies], axis=1)
    
    X_test_combined = pd.concat([X_test_encoded.reset_index(drop=True), text_df_test], axis=1)
    
    logger.info(f"Evaluation feature matrix shape: {X_test_combined.shape}")
    
    # Make predictions
    y_pred = model.predict(X_test_combined)
    y_prob = model.predict_proba(X_test_combined)[:, 1]
    
    # Classification report
    class_report = classification_report(y_test, y_pred, output_dict=True)
    logger.info(f"Classification Report:\n{classification_report(y_test, y_pred)}")
    
    # Confusion matrix
    cm = confusion_matrix(y_test, y_pred)
    
    # ROC curve
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    roc_auc = auc(fpr, tpr)
    logger.info(f"ROC-AUC Score: {roc_auc:.4f}")
    
    # Precision-Recall curve
    precision, recall, _ = precision_recall_curve(y_test, y_prob)
    pr_auc = auc(recall, precision)
    logger.info(f"PR-AUC Score: {pr_auc:.4f}")
    
    # Visualize results if output directory is provided
    if output_dir:
        # Confusion matrix
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                    xticklabels=['Not Viral', 'Viral'],
                    yticklabels=['Not Viral', 'Viral'])
        plt.title('Confusion Matrix')
        plt.ylabel('True Label')
        plt.xlabel('Predicted Label')
        plt.tight_layout()
        plt.savefig(f"{output_dir}/confusion_matrix.png")
        
        # ROC curve
        plt.figure(figsize=(8, 6))
        plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (area = {roc_auc:.2f})')
        plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title('Receiver Operating Characteristic')
        plt.legend(loc="lower right")
        plt.tight_layout()
        plt.savefig(f"{output_dir}/roc_curve.png")
        
        # Precision-Recall curve
        plt.figure(figsize=(8, 6))
        plt.plot(recall, precision, color='blue', lw=2, label=f'PR curve (area = {pr_auc:.2f})')
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('Recall')
        plt.ylabel('Precision')
        plt.title('Precision-Recall Curve')
        plt.legend(loc="lower left")
        plt.tight_layout()
        plt.savefig(f"{output_dir}/pr_curve.png")
    
    # Compile evaluation metrics
    evaluation_metrics = {
        'accuracy': class_report['accuracy'],
        'precision': class_report['1']['precision'],
        'recall': class_report['1']['recall'],
        'f1_score': class_report['1']['f1-score'],
        'roc_auc': roc_auc,
        'pr_auc': pr_auc,
        'confusion_matrix': cm
    }
    
    return evaluation_metrics

def analyze_feature_importance(model, X_train, tfidf, feature_names, n_top=20, output_dir=None):
    """
    Analyze and visualize feature importance.
    
    Parameters:
    -----------
    model : sklearn classifier
        Trained model
    X_train : pd.DataFrame
        Training features
    tfidf : TfidfVectorizer
        Fitted TF-IDF vectorizer
    feature_names : list
        List of feature names
    n_top : int
        Number of top features to show
    output_dir : str
        Directory to save figures (optional)
        
    Returns:
    --------
    pd.DataFrame
        DataFrame of feature importances
    """
    logger.info(f"Analyzing feature importance for top {n_top} features")
    
    # Get text feature names
    text_feature_names = [f'tfidf_{name}' for name in tfidf.get_feature_names_out()]
    
    # Combine all feature names
    all_feature_names = list(feature_names) + text_feature_names
    
    # Extract feature importance
    if hasattr(model, 'feature_importances_'):
        # For tree-based models
        importances = model.feature_importances_
    elif hasattr(model, 'coef_'):
        # For linear models
        importances = np.abs(model.coef_[0])
    else:
        logger.warning("Model doesn't have feature_importances_ or coef_ attribute")
        return None
    
    # Create a DataFrame for visualization
    if len(importances) == len(all_feature_names):
        feature_importance = pd.DataFrame({
            'Feature': all_feature_names,
            'Importance': importances
        })
    else:
        logger.warning(f"Feature length mismatch: {len(importances)} importances vs {len(all_feature_names)} features")
        return None
    
    # Sort by importance
    feature_importance = feature_importance.sort_values('Importance', ascending=False)
    
    # Show top features
    top_features = feature_importance.head(n_top)
    
    # Visualize if output directory is provided
    if output_dir:
        plt.figure(figsize=(12, 8))
        sns.barplot(x='Importance', y='Feature', data=top_features)
        plt.title(f'Top {n_top} Most Important Features')
        plt.tight_layout()
        plt.savefig(f"{output_dir}/feature_importance.png")
    
    logger.info(f"Top 5 important features: {', '.join(top_features['Feature'].head().tolist())}")
    
    return feature_importance

def save_model(model, tfidf, feature_names, output_path):
    """
    Save the trained model and related components.
    
    Parameters:
    -----------
    model : sklearn classifier
        Trained model
    tfidf : TfidfVectorizer
        Fitted TF-IDF vectorizer
    feature_names : list
        List of feature names
    output_path : str
        Path to save model
    """
    logger.info(f"Saving model to {output_path}")
    
    # Create model package
    model_package = {
        'model': model,
        'tfidf': tfidf,
        'feature_names': feature_names
    }
    
    # Save to file
    with open(output_path, 'wb') as f:
        pickle.dump(model_package, f)
    
    logger.info("Model saved successfully")

def load_model(model_path):
    """
    Load a trained model.
    
    Parameters:
    -----------
    model_path : str
        Path to saved model
        
    Returns:
    --------
    dict
        Dictionary with model, tfidf, and feature_names
    """
    logger.info(f"Loading model from {model_path}")
    
    try:
        with open(model_path, 'rb') as f:
            model_package = pickle.load(f)
        
        logger.info("Model loaded successfully")
        return model_package
    
    except Exception as e:
        logger.error(f"Error loading model: {str(e)}")
        raise

def predict_virality(tweet_text, model_package):
    """
    Predict the virality of a tweet.
    
    Parameters:
    -----------
    tweet_text : str
        Text of the tweet
    model_package : dict
        Dictionary with model, tfidf, and feature_names
        
    Returns:
    --------
    dict
        Dictionary with prediction results
    """
    logger.info("Predicting virality for new tweet")
    
    # Extract components from model package
    model = model_package['model']
    tfidf = model_package['tfidf']
    
    # Create a simple feature set with zeros (since we don't have actual metadata)
    # In a real application, you would extract the actual features
    dummy_features = pd.DataFrame([{
        'retweets': 0,
        'likes': 0,
        'total_engagement': 0,
        'text_length': len(tweet_text),
        'word_count': len(tweet_text.split()),
        'hashtag_count': len(re.findall(r'#\w+', tweet_text)),
        'mention_count': len(re.findall(r'@\w+', tweet_text)),
        'question_marks': tweet_text.count('?'),
        'exclamation_marks': tweet_text.count('!')
    }])
    
    # Select only features that the model knows about
    features_to_use = [f for f in dummy_features.columns if f in model_package['feature_names']]
    dummy_features = dummy_features[features_to_use]
    
    # Add missing features with zeros
    for feature in model_package['feature_names']:
        if feature not in dummy_features.columns:
            dummy_features[feature] = 0
    
    # Process text
    text_features = tfidf.transform([tweet_text])
    text_df = pd.DataFrame(
        text_features.toarray(),
        columns=[f'tfidf_{name}' for name in tfidf.get_feature_names_out()]
    )
    
    # Combine features
    combined_features = pd.concat([dummy_features, text_df], axis=1)
    
    # Make prediction
    viral_prob = model.predict_proba(combined_features)[0, 1]
    is_viral = viral_prob >= 0.5
    
    return {
        'text': tweet_text,
        'viral_probability': viral_prob,
        'is_viral': is_viral,
        'prediction': 'Likely to go viral' if is_viral else 'Not likely to go viral'
    }

if __name__ == "__main__":
    # Example usage
    df = pd.read_csv("data/tweets_features.csv")
    
    # Prepare data
    X_train, X_test, y_train, y_test, text_train, text_test, feature_cols = prepare_data_for_modeling(df)
    
    # Train model
    model, tfidf = train_model(X_train, y_train, text_train, model_type='gradient_boosting')
    
    # Evaluate model
    metrics = evaluate_model(model, X_test, y_test, text_test, tfidf, output_dir="results/figures")
    
    # Analyze feature importance
    importances = analyze_feature_importance(model, X_train, tfidf, feature_cols, output_dir="results/figures")
    
    # Save model
    save_model(model, tfidf, feature_cols, "models/viral_tweet_model.pkl")