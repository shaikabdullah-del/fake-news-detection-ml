from flask import Flask, render_template, request
import pickle

# Load model and vectorizer
model = pickle.load(open("model/model.pkl", "rb"))
vectorizer = pickle.load(open("model/vectorizer.pkl", "rb"))

app = Flask(__name__)

@app.route("/")
def home():
    return """
    <h2>Fake News Detection</h2>
    <form method="POST" action="/predict">
        <textarea name="news" rows="6" cols="60" placeholder="Enter news text here"></textarea><br><br>
        <button type="submit">Predict</button>
    </form>
    """

@app.route("/predict", methods=["POST"])
def predict():
    news = request.form["news"]
    vectorized = vectorizer.transform([news])
    prediction = model.predict(vectorized)

    if prediction[0] == 1:
        result = "Real News ✅"
    else:
        result = "Fake News ❌"

    return f"<h2>Result: {result}</h2><br><a href='/'>Go Back</a>"

if __name__ == "__main__":
    app.run(debug=True)