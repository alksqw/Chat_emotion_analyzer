import unittest
from pathlib import Path
import json
from Preprocessing import clean_messages
from Analytics import analyze_emotion, classify_messages

EXAMPLES = Path(__file__).parent.parent / "examples"


class PipelineTests(unittest.TestCase):
    def test_synthetic_preprocessing(self):
        data = json.loads((EXAMPLES / "synthetic_chat.json").read_text(encoding="utf-8"))
        clean = clean_messages(data)
        self.assertEqual(len(clean), 3)
        self.assertEqual([x["author"] for x in clean], ["participant-1", "participant-2", "participant-2"])
        self.assertEqual(clean[1]["text"], "Мне интересно.")

    def test_top_label_and_privacy(self):
        fake = lambda text, **kwargs: [[{"label": "no emotion", "score": .1}, {"label": "surprise", "score": .9}]]
        got = classify_messages({"messages": [{"text": "test", "author": "participant-1"}]}, fake)
        self.assertEqual(got, [{"author": "participant-1", "emotion": "удивление"}])
        self.assertEqual(analyze_emotion("x", lambda *args, **kw: [{"label": "no_emotion", "score": .9}]), "нейтральное")

    def test_failed_classifier_is_not_neutral(self):
        def failed(*args, **kwargs):
            raise OSError("fake failure")
        with self.assertRaises(RuntimeError):
            classify_messages({"messages": [{"author": "participant-1", "text": "x"}]}, failed)


if __name__ == "__main__":
    unittest.main()
