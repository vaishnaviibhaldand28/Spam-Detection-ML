import joblib
import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer

# 1. Load the saved 'Brain' and 'Dictionary'
try:
    # These names must match the .pkl files in your sidebar exactly
    model = joblib.load('spam_detector_model.pkl')
    cv = joblib.load('vectorizer.pkl')
    print("✅ Model and Vectorizer loaded successfully!")
except FileNotFoundError:
    print("❌ ERROR: .pkl files not found. Run main.py first!")
    exit()

# 2. Setup tools
nltk.download('stopwords', quiet=True)
ps = PorterStemmer()

def predict_spam(message):
    # Preprocess the message
    review = re.sub('[^a-zA-Z]', ' ', message)
    review = review.lower().split()
    review = [ps.stem(word) for word in review if not word in set(stopwords.words('english'))]
    review = ' '.join(review)
    
    # Predict
    input_data = cv.transform([review]).toarray()
    prediction = model.predict(input_data)
    return "🚨 SPAM ALERT!" if prediction[0] == 1 else "✅ SAFE MESSAGE"

# 3. Test it
print("-" * 30)
user_input = input("Enter a message to check: ")
print(f"RESULT: {predict_spam(user_input)}")
print("-" * 30)