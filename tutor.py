"""Offline retrieval and extractive answering over pasted notes.

Project #58 - Manzi's 100 GitHub Projects Roadmap
"""
from __future__ import annotations

import json
import math
import os
import re
import urllib.request
from collections import Counter

STOPWORDS = set(
    """a an and are as at be been but by can could did do does for from had has have
    how i if in into is it its just me more most my no not of on or our out over
    should so some than that the their them then there these they this to too up
    us was we were what when where which who why will with would you your""".split()
)

TOKEN_RE = re.compile(r"[a-z0-9']+")
SENTENCE_RE = re.compile(r"(?<=[.!?])\s+")


def tokenize(text):
    return [
        token
        for token in TOKEN_RE.findall(str(text).lower())
        if token not in STOPWORDS and len(token) > 1
    ]


def split_sentences(text):
    sentences = []
    for block in re.split(r"\n\s*\n|\n", str(text)):
        for sentence in SENTENCE_RE.split(block):
            cleaned = " ".join(sentence.split())
            if len(cleaned) > 3:
                sentences.append(cleaned)
    return sentences


def build_index(notes):
    """Build TF-IDF vectors for every sentence in the notes."""
    sentences = split_sentences(notes)
    if not sentences:
        raise ValueError("Notes are empty. Paste some notes first.")
    docs = [tokenize(sentence) for sentence in sentences]
    df = Counter()
    for doc in docs:
        for term in set(doc):
            df[term] += 1
    total = len(docs)
    vectors = []
    for doc in docs:
        counts = Counter(doc)
        length = max(1, len(doc))
        vector = {
            term: (count / length) * (math.log((total + 1) / (df[term] + 1)) + 1)
            for term, count in counts.items()
        }
        norm = math.sqrt(sum(value * value for value in vector.values()))
        vectors.append((vector, norm))
    return {"sentences": sentences, "vectors": vectors, "df": df, "total": total}


def _query_vector(tokens, index):
    counts = Counter(tokens)
    length = max(1, len(tokens))
    vector = {}
    for term, count in counts.items():
        if term not in index["df"]:
            continue
        idf = math.log((index["total"] + 1) / (index["df"][term] + 1)) + 1
        vector[term] = (count / length) * idf
    norm = math.sqrt(sum(value * value for value in vector.values()))
    return vector, norm


def _cosine(left, left_norm, right, right_norm):
    if not left_norm or not right_norm:
        return 0.0
    shared = set(left) & set(right)
    return sum(left[term] * right[term] for term in shared) / (left_norm * right_norm)


def answer_question(notes, question):
    """Return an extractive answer grounded in the notes."""
    question = str(question or "").strip()
    if len(question) < 3:
        raise ValueError("Ask a question with at least 3 characters.")
    index = build_index(notes)
    tokens = tokenize(question)
    if not tokens:
        return {
            "answer": "I could not find that in your notes. Try a more specific question.",
            "sources": [],
            "confidence": 0,
            "method": "tf-idf",
        }

    query, query_norm = _query_vector(tokens, index)
    scored = []
    for position, (vector, norm) in enumerate(index["vectors"]):
        score = _cosine(query, query_norm, vector, norm)
        if score > 0:
            scored.append((score, position))
    scored.sort(reverse=True)

    if not scored:
        return {
            "answer": "I could not find that in your notes. Try wording it with words from the notes.",
            "sources": [],
            "confidence": 0,
            "method": "tf-idf",
        }

    top_score = scored[0][0]
    chosen = [position for score, position in scored[:3] if score >= top_score * 0.35]
    chosen = sorted(chosen)
    answer = "Based on your notes: " + " ".join(index["sentences"][position] for position in chosen)

    sources = [
        {"text": index["sentences"][position], "score": round(score, 3)}
        for score, position in scored[:3]
    ]
    return {
        "answer": answer,
        "sources": sources,
        "confidence": min(99, max(1, round(top_score * 100))),
        "method": "tf-idf",
    }


def llm_answer(notes, question, passages):
    """Optional grounded rewrite with an OpenAI-compatible model."""
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        return None
    base = os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1").rstrip("/")
    model = os.environ.get("OPENAI_MODEL", "gpt-4o-mini")
    prompt = (
        "Answer the question using only the passages below. If the answer is not there, "
        "say so. Keep it under 120 words.\n\nQuestion: "
        + question
        + "\n\nPassages:\n"
        + "\n".join("- " + passage for passage in passages)
    )
    body = json.dumps(
        {"model": model, "messages": [{"role": "user", "content": prompt}], "temperature": 0.2}
    ).encode("utf-8")
    request = urllib.request.Request(
        base + "/chat/completions",
        data=body,
        headers={"Content-Type": "application/json", "Authorization": "Bearer " + api_key},
    )
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            payload = json.loads(response.read().decode("utf-8"))
        return payload["choices"][0]["message"]["content"].strip()
    except Exception:
        return None