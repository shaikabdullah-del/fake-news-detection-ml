from flask import Flask, request
import pickle

# Load model and vectorizer
model = pickle.load(open("model/model.pkl", "rb"))
vectorizer = pickle.load(open("model/vectorizer.pkl", "rb"))

app = Flask(__name__)

@app.route("/")
def home():
    return """
    <!DOCTYPE html>
    <html>
    <head>
        <title>Fake News Detection</title>
        <link href="https://cdn.jsdelivr.net/npm/bootstrap@5.3.0/dist/css/bootstrap.min.css" rel="stylesheet">
    </head>
    <body class="bg-dark text-white">
        <div class="container mt-5">
            <div class="card p-4 shadow-lg bg-secondary">
                <h2 class="text-center mb-4">📰 Fake News Detection</h2>
                <form method="POST" action="/predict">
                    <div class="mb-3">
                        <textarea name="news" class="form-control" rows="6" placeholder="Enter news text here..." required></textarea>
                    </div>
                    <div class="text-center">
                        <button type="submit" class="btn btn-warning">Predict</button>
                    </div>
                </form>
            </div>
        </div>
    </body>
    </html>
    """

@app.route("/predict", methods=["POST"])
def predict():
    news = request.form["news"]
    vectorized = vectorizer.transform([news])
    prediction = model.predict(vectorized)

    if prediction[0] == 1:
        result = "Real News ✅"
        color = "success"
    else:
        result = "Fake News ❌"
        color = "danger"

    return f"""
    <!DOCTYPE html>
    <html>
    <head>
        <title>Prediction Result</title>
        <link href="https://cdn.jsdelivr.net/npm/bootstrap@5.3.0/dist/css/bootstrap.min.css" rel="stylesheet">
    </head>
    <body class="bg-dark text-white">
        <div class="container mt-5 text-center">
            <div class="card p-4 shadow-lg bg-secondary">
                <h2 class="mb-4">Prediction Result</h2>
                <h3 class="text-{color}">{result}</h3>
                <br>
                <a href="/" class="btn btn-light">Try Again</a>
            </div>
        </div>
    </body>
    </html>
    """

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)