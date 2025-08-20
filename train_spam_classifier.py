import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

url = "https://raw.githubusercontent.com/justmarkham/pycon-2016-tutorial/master/data/sms.tsv"
df = pd.read_csv(url, sep='\t', header=None, names=['label', 'message'])

df['label'] = df['label'].map({'ham': 0, 'spam': 1})

X_train, X_test, y_train, y_test = train_test_split(df['message'], df['label'], test_size=0.2, random_state=42)

model = Pipeline([
    ('vectorizer', CountVectorizer()),
    ('classifier', MultinomialNB())
])

model.fit(X_train, y_train)

model.fit(X_train, y_train)

y_pred = model.predict(X_test)

print("Accuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))
print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred))

cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(6,4))
sns.heatmap(cm, annot=True, fmt='d', cmap=sns.light_palette("#A20A9B", as_cmap=True), xticklabels=['Ham', 'Spam'], yticklabels=['Ham', 'Spam'])
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.title('Confusion Matrix')
plt.show()

accuracy = accuracy_score(y_test, y_pred)

plt.plot(['Accuracy'], [accuracy], marker='o', color='#A20A9B', linewidth=2)
plt.ylim(0.7, 1.05)
plt.title('Model Accuracy', fontsize=14)
plt.ylabel('Score')
plt.grid(True, linestyle='--', alpha=0.6)
plt.text(0, accuracy + 0.01, f"{accuracy:.2%}", ha='center', fontsize=12, color='#444444')
plt.show()

report = classification_report(y_test, y_pred, output_dict=True)
precision = report['1']['precision']

plt.plot(['Precision (Spam)'], [precision], marker='o', color='#A20A9B', linewidth=2)
plt.ylim(0.7, 1.05)
plt.title('Precision for Spam Class', fontsize=14)
plt.ylabel('Score')
plt.grid(True, linestyle='--', alpha=0.6)
plt.text(0, precision + 0.01, f"{precision:.2%}", ha='center', fontsize=12, color='#444444')
plt.show()

joblib.dump(model, 'spam_classifier.pkl')
