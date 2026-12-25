"""Classify Russian-language text with a local multilabel model."""
import argparse
from collections import Counter
import json
from pathlib import Path

MODEL_NAME = "cointegrated/rubert-tiny2-cedr-emotion-detection"
emotion_mapping = {
    "neutral": "нейтральное",
    "no emotion": "нейтральное",
    "sadness": "грусть",
    "fear": "страх",
    "anger": "злость",
    "joy": "радость",
    "surprise": "удивление",
}


def load_emotion_model(revision=None):
    from transformers import pipeline
    kwargs = {"revision": revision} if revision else {}
    return pipeline(
        "text-classification", model=MODEL_NAME, tokenizer=MODEL_NAME,
        top_k=None, function_to_apply="sigmoid", device=-1, **kwargs
    )


def analyze_emotion(text, classifier):
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Only nonempty message text can be classified.")
    results = classifier(text, truncation=True)
    if results and isinstance(results[0], list):
        results = results[0]
    if not results:
        raise ValueError("No model predictions were returned.")
    # CEDR is multilabel; argmax is a lossy display choice, not a diagnosis.
    top = max(results, key=lambda x: x["score"])
    label = top["label"].lower().replace("_", " ")
    if label not in emotion_mapping:
        raise ValueError("Unexpected model label; check the model revision and mapping.")
    return emotion_mapping[label]


def classify_messages(data, classifier):
    messages = data.get("messages")
    if not isinstance(messages, list):
        raise ValueError("Expected cleaned messages list.")
    result = []
    for message in messages:
        # Never silently translate model exceptions into a neutral prediction.
        try:
            label = analyze_emotion(message["text"], classifier)
        except Exception:
            raise RuntimeError(f"Classification failed for message {len(result) + 1}.") from None
        # The downstream charts need only a participant alias and a label, not raw text.
        result.append({"author": message["author"], "emotion": label})
    return result


def analyze_chat_emotions(input_file, output_file, revision=None):
    data = json.loads(Path(input_file).read_text(encoding="utf-8"))
    analyzed = classify_messages(data, load_emotion_model(revision))
    result = {
        "analysis_info": {
            "model": MODEL_NAME,
            "model_revision_requested": revision,
            "total_messages": len(analyzed),
            "label_rule": "argmax of multilabel sigmoid scores",
        },
        "messages": analyzed,
    }
    output_path = Path(output_file)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Classified {len(analyzed)} messages; label counts: {dict(Counter(x['emotion'] for x in analyzed))}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--revision", help="Optional pinned Hugging Face model revision or commit SHA")
    args = parser.parse_args(argv)
    if args.input.resolve() == args.output.resolve():
        parser.error("Use a separate output path to preserve the input.")
    analyze_chat_emotions(args.input, args.output, args.revision)


if __name__ == "__main__":
    main()
