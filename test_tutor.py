import os
import unittest
from unittest import mock

from app import app
from tutor import answer_question, build_index, split_sentences, tokenize

NOTES = (
    "Photosynthesis is the process plants use to convert light energy into chemical energy. "
    "Plants need sunlight, water and carbon dioxide for photosynthesis. "
    "The reaction produces glucose and releases oxygen.\n\n"
    "The water cycle moves water between the ocean, atmosphere and land. "
    "Evaporation turns liquid water into vapour, and condensation forms clouds."
)


class TutorTests(unittest.TestCase):
    def test_tokenize_drops_stopwords(self):
        tokens = tokenize("What do the plants need for photosynthesis?")
        self.assertIn("plants", tokens)
        self.assertIn("photosynthesis", tokens)
        self.assertNotIn("the", tokens)
        self.assertNotIn("what", tokens)

    def test_split_sentences(self):
        sentences = split_sentences(NOTES)
        self.assertGreaterEqual(len(sentences), 5)

    def test_build_index_requires_notes(self):
        with self.assertRaises(ValueError):
            build_index("   ")

    def test_photosynthesis_question(self):
        result = answer_question(NOTES, "What do plants need for photosynthesis?")
        self.assertIn("sunlight", result["answer"].lower())
        self.assertEqual(result["method"], "tf-idf")
        self.assertGreater(result["confidence"], 0)
        self.assertTrue(result["sources"])

    def test_water_cycle_question(self):
        result = answer_question(NOTES, "How do clouds form?")
        self.assertIn("condensation", result["answer"].lower())

    def test_unrelated_question_is_honest(self):
        result = answer_question(NOTES, "Who won the football match yesterday?")
        self.assertEqual(result["confidence"], 0)
        self.assertEqual(result["sources"], [])
        self.assertIn("could not find", result["answer"].lower())

    def test_short_question_rejected(self):
        with self.assertRaises(ValueError):
            answer_question(NOTES, "?")

    def test_source_scores_are_sorted(self):
        result = answer_question(NOTES, "water evaporation clouds")
        scores = [source["score"] for source in result["sources"]]
        self.assertEqual(scores, sorted(scores, reverse=True))


class TutorApiTests(unittest.TestCase):
    def setUp(self):
        self.client = app.test_client()

    def test_index_loads(self):
        response = self.client.get("/")
        self.assertEqual(response.status_code, 200)
        self.assertIn(b"AI Tutor", response.data)

    def test_ask_endpoint(self):
        response = self.client.post(
            "/api/ask",
            json={"notes": NOTES, "question": "What produces glucose?"},
        )
        self.assertEqual(response.status_code, 200)
        data = response.get_json()
        self.assertIn("glucose", data["answer"].lower())

    def test_empty_notes_rejected(self):
        response = self.client.post("/api/ask", json={"notes": "", "question": "What is this?"})
        self.assertEqual(response.status_code, 400)

    def test_short_question_rejected(self):
        response = self.client.post("/api/ask", json={"notes": NOTES, "question": "hi"})
        self.assertEqual(response.status_code, 400)

    def test_ai_request_falls_back_offline(self):
        with mock.patch.dict(os.environ, {}, clear=True):
            response = self.client.post(
                "/api/ask",
                json={"notes": NOTES, "question": "What do plants need?", "use_ai": True},
            )
        self.assertEqual(response.status_code, 200)
        data = response.get_json()
        self.assertEqual(data["method"], "tf-idf")
        self.assertFalse(data["ai_available"])


if __name__ == "__main__":
    unittest.main()