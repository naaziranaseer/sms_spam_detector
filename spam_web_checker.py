from flask import Flask, render_template, request
import joblib

app = Flask(__name__)
model = joblib.load("spam_classifier.pkl") 

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/check', methods=['POST'])
def check():
    if request.method == 'POST':
        email = request.form['email']
        prediction = model.predict([email])[0]
        result = "Spam" if prediction == 1 else "Not Spam"
        return render_template('index.html', prediction=result, email=email)

if __name__ == '__main__':
    app.run(debug=True)
