# Spam-Detection-ML
📩 SMS Spam Detection System

This repository contains a Machine Learning project that classifies SMS messages as 'Spam' or 'Ham' (Not Spam) using Natural Language Processing (NLP).

 🚀 Project Overview
The goal was to build a complete pipeline—from raw text processing to a reusable model:
* Text Preprocessing: Cleaned data by removing punctuation, lowercasing, and applying stemming via NLTK's 'PorterStemmer'.
* Feature Engineering: Used 'CountVectorizer' to transform text into numerical vectors.
* Classification: Implemented the 'Multinomial Naive Bayes algorithm for high-accuracy predictions.
* Model Deployment: Saved the trained model and vectorizer as '.pkl' files using 'joblib' for instant testing on new messages.

🛠️ Tech Stack
* Language: Python
* Libraries: Pandas, Scikit-learn, NLTK, Joblib
* IDE: VS Code

📁 How to Run
1. Run 'main.py' to train the model and generate the '.pkl' files.
2. Run 'test_model.py' to enter a custom message and see the prediction result!
