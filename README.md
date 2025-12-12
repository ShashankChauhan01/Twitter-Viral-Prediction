Twitter Viral Content Prediction


Data Processing: Clean and normalize tweet text, handling URLs, mentions, and hashtags
Feature Engineering: Extract linguistic, temporal, and user-based features
Model Training: Train machine learning models (Gradient Boosting, Random Forest, or Logistic Regression)
Virality Prediction: Predict viral probability for new tweets
Content Quality Assessment: Evaluate tweet quality independent of engagement
Improvement Suggestions: Get actionable insights to improve tweet performance
Engagement Simulation: Test how engagement levels affect viral probability



Requirements

Python 3.6+
pandas
numpy
scikit-learn
TextBlob
matplotlib
seaborn


Install dependencies:
bashpip install pandas numpy scikit-learn textblob matplotlib seaborn


Project Structure
twitter_viral_prediction/
├── main.py                # Main script for training models
├── predict.py             # Script for making predictions
├── src/
│   ├── data_processor.py  # Data loading and preprocessing
│   ├── feature_engineering.py  # Feature extraction
│   ├── model.py           # Model training and evaluation
│   ├── utils.py           # Utility functions
│   └── visualizations.py  # Visualization functions
├── data/                  # Data directory
│   └── tweets.csv         # Twitter dataset
├── output/                # Output directory (created during execution)
│   ├── models/            # Saved models
│   ├── figures/           # Evaluation visualizations
│   └── data/              # Processed data
└── README.md              # This file



Dataset Format
The input CSV file should have at least the following columns:

Tweet_ID: Unique identifier for each tweet
Username: Username of the tweet author
Text: The text content of the tweet
Retweets: Number of retweets
Likes: Number of likes
Timestamp: Tweet creation timestamp


Usage
Training a Model
bashpython main.py --data data/tweets.csv --output ./output --model gradient_boosting
Parameters:

--data: Path to your Twitter dataset CSV (required)
--output: Directory to save results (default: './output')
--model: Model type: 'random_forest', 'gradient_boosting', or 'logistic_regression' (default: 'gradient_boosting')
--features: Maximum number of text features to extract (default: 5000)
--test-size: Proportion of data for testing (default: 0.2)
--viral-percentile: Percentile to define viral content (default: 90 for top 10%)
--skip-visualization: Skip generating visualizations (flag)



Making Predictions
For a Single Tweet
bashpython predict.py --model ./output/models/viral_tweet_model.pkl --text "Your tweet text here"
With a Specific Engagement Level
bashpython predict.py --model ./output/models/viral_tweet_model.pkl --text "Your tweet text here" --engagement 500
This simulates your tweet having 500 engagements and gives you the viral prediction based on that level.
For Multiple Tweets from a File
bashpython predict.py --model ./output/models/viral_tweet_model.pkl --file your_tweets.txt --output ./output/predictions.json



Parameters:

--model: Path to trained model file (required)
--text: Tweet text to predict virality for (mutually exclusive with --file)
--file: File with tweets to predict, one per line (mutually exclusive with --text)
--output: Output file for predictions in JSON format (optional)
--engagement: Simulate a specific engagement level (optional)


Interpretation of Results
The prediction results include:

Viral Probability: Likelihood of the tweet going viral (0.0 to 1.0)
Prediction: 'Likely to go viral' or 'Not likely to go viral'
Content Quality Score: Rating of content quality (0.0 to 1.0)
Quality Assessment: Description of content quality
Improvement Suggestions: Actionable tips to improve the tweet
Top Contributing Features: Most important features for the prediction

If an engagement level is not specified, the output also includes:

Potential with Different Engagement Levels: How the prediction changes with different engagement levels

Examples
Training Example
bashpython main.py --data data/tweets.csv --output ./output --model gradient_boosting --viral-percentile 95
This trains a Gradient Boosting model where the top 5% of tweets by engagement are considered viral.
Prediction Examples
bash# Basic prediction
python predict.py --model ./output/models/viral_tweet_model.pkl --text "Just learned about a new AI technique that can generate realistic images from text descriptions. Amazing! #AI #MachineLearning"

# With engagement simulation
python predict.py --model ./output/models/viral_tweet_model.pkl --text "Just learned about a new AI technique that can generate realistic images from text descriptions. Amazing! #AI #MachineLearning" --engagement 750

# From file with output to JSON
python predict.py --model ./output/models/viral_tweet_model.pkl --file test_tweets.txt --output ./output/predictions.json
Model Evaluation
After training, the system generates evaluation metrics and visualizations:

Classification report (accuracy, precision, recall, F1-score)
Confusion matrix
ROC curve
Precision-Recall curve
Feature importance analysis

These are saved in the output directory for analysis.
Customization
You can customize the prediction process by modifying:

feature_engineering.py: Add or modify features
model.py: Change model parameters or add new models
predict.py: Adjust prediction thresholds or quality assessment criteria

