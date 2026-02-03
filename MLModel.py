
# Task 4 - Spam Detection ModeL

# Import required libraries
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# Step 1: Load Dataset

# Dataset should be in same folder as script
data = pd.read_csv("train.csv")

# Keep only needed columns
data = data[['sms', 'label']]
data.columns = ['message', 'label']

print("Dataset Preview:")
print(data.head())

# Step 2: Split Data

X_train, X_test, y_train, y_test = train_test_split(
    data['message'],
    data['label'],
    test_size=0.2,
    random_state=42
)

# Step 3: Convert Text to Numbers

vectorizer = TfidfVectorizer(stop_words='english')

X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)


# Step 4: Train Model

model = MultinomialNB()
model.fit(X_train_vec, y_train)

# Step 5: Predictions

y_pred = model.predict(X_test_vec)

# Step 6: Evaluation

accuracy = accuracy_score(y_test, y_pred)
print("\nModel Accuracy:", accuracy)

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# Step 7: Confusion Matrix

cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(5,4))
sns.heatmap(cm, annot=True, fmt='d', cmap="Blues")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Confusion Matrix")
plt.show()

# Step 8: Test with Custom Message

sample_msg = ["Congratulations! You won a free ticket."]
sample_vec = vectorizer.transform(sample_msg)

prediction = model.predict(sample_vec)

print("\nMessage:", sample_msg[0])
print("Prediction:", "Spam" if prediction[0] == 1 else "Not Spam")
