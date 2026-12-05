"""Flask web app for the AI tutor.

Project #58 - Manzi's 100 GitHub Projects Roadmap
"""
from __future__ import annotations

import os

from flask import Flask, jsonify, render_template, request

from tutor import answer_question, llm_answer

app = Flask(__name__)

SAMPLE_NOTES = (
    "Photosynthesis is the process plants use to convert light energy into chemical energy. "
    "Plants need sunlight, water and carbon dioxide for photosynthesis. "
    "The reaction produces glucose and releases oxygen.\n\n"
    "The water cycle moves water between the ocean, atmosphere and land. "
    "Evaporation turns liquid water into vapour, and condensation forms clouds. "
    "Precipitation returns water to the ground as rain or snow."
)


@app.get("/")
def index():
    return render_template("index.html", sample_notes=SAMPLE_NOTES)


@app.post("/api/ask")
def ask():
    data = request.get_json(silent=True) or {}
    try:
        result = answer_question(data.get("notes", ""), data.get("question", ""))
    except ValueError as error:
        return jsonify({"error": str(error)}), 400

    if data.get("use_ai") and result["sources"]:
        passages = [source["text"] for source in result["sources"]]
        improved = llm_answer(data.get("notes", ""), data.get("question", ""), passages)
        result["ai_available"] = bool(os.environ.get("OPENAI_API_KEY"))
        if improved:
            result["answer"] = improved
            result["method"] = "tf-idf+llm"
    return jsonify(result)


if __name__ == "__main__":
    app.run(debug=True, port=int(os.environ.get("PORT", "5000")))