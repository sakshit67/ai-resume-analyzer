# =========================
# app.py
# =========================

from flask import Flask, render_template, request
import os
from resume_parser import extract_text

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

app = Flask(__name__)

UPLOAD_FOLDER = "uploads"
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER

# Home Page
@app.route("/")
def home():
    return render_template("index.html")


# Analyze Resume
@app.route("/analyze", methods=["POST"])
def analyze():

    file = request.files["resume"]

    if file:

        filepath = os.path.join(app.config["UPLOAD_FOLDER"], file.filename)
        file.save(filepath)

        # Extract text from resume
        text = extract_text(filepath)

        # Skills list
        skills = [
            "python",
            "machine learning",
            "sql",
            "flask",
            "data analysis",
            "java",
            "html",
            "css",
            "javascript"
        ]

        # Resume Scoring
        score = 0

        for skill in skills:
            if skill.lower() in text.lower():
                score += 10

        # Job Description
        job_description = """
        Looking for a Python Developer with knowledge of
        Machine Learning, SQL, Flask, Data Analysis,
        HTML, CSS, and JavaScript.
        """

        # TF-IDF Similarity
        documents = [text, job_description]

        tfidf = TfidfVectorizer()

        matrix = tfidf.fit_transform(documents)

        similarity = cosine_similarity(matrix[0:1], matrix[1:2])

        match_score = round(similarity[0][0] * 100, 2)

        return render_template(
            "result.html",
            extracted_text=text,
            score=score,
            match_score=match_score
        )


if __name__ == "__main__":
    app.run(debug=True)