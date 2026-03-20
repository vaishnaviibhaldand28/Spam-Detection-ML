import pandas as pd
import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
import joblib

# Step 1: Download necessary data
nltk.download('stopwords')

# Step 2: Load Data (Make sure spam.csv is in your folder!)
try:
    df = pd.read_csv('spam.csv', encoding='latin-1')
    df = df[['v1', 'v2']]
    df.columns = ['label', 'message']
    print("Dataset loaded successfully!")
except FileNotFoundError:
    print("Error: 'spam.csv' not found. Please put the file in the project folder.")

# Step 3: Preprocessing
stemmer = PorterStemmer()
corpus = []

for i in range(len(df)):
    # Cleaning the text
    review = re.sub('[^a-zA-Z]', ' ', df['message'][i])
    review = review.lower().split()
    review = [stemmer.stem(word) for word in review if not word in stopwords.words('english')]
    corpus.append(' '.join(review))

# Step 4: Vectorization
cv = CountVectorizer(max_features=2500)
X = cv.fit_transform(corpus).toarray()
y = pd.get_dummies(df['label'])['spam'] if 'spam' in pd.get_dummies(df['label']) else pd.get_dummies(df['label']).iloc[:, 1]

# Step 5: Training
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, random_state=0)
model = MultinomialNB().fit(X_train, y_train)

# Step 6: Save the files
joblib.dump(model, 'spam_detector_model.pkl')
joblib.dump(cv, 'vectorizer.pkl')
print("Model and Vectorizer saved! You can now run your test messages.")