# Chat Emotion Analyzer

![Workflow: Clean messages, then Apply ruBERT, then Plot results](docs/workflow.svg)

A local exploratory NLP tool that labels Russian-language text messages and visualizes label patterns by message order. It does **not** infer a person's emotional state, relationship quality, or mental health.

## Quick start (offline synthetic smoke test)

Python 3.12 is the CI target. The following commands do not download a model or read actual conversations:

```bash
python -m venv .venv
# Activate the environment for your platform.
python -m pip install -r requirements-visualization.txt
python Preprocessing.py --input examples/synthetic_chat.json --output results/synthetic/cleaned.json
python Visualization.py --input examples/synthetic_labels.json --output-dir results/synthetic
python -m unittest discover -s tests -v
```

The example contains entirely fictional messages and manually assigned labels, not results from an ML model. The tests use a mock classifier to verify label selection and privacy behavior.

## Run the model on an authorized local export

```bash
python -m pip install -r requirements.txt
python Preprocessing.py --input /path/to/chat.json --output results/local/cleaned.json
python Analytics.py --input results/local/cleaned.json --output results/local/emotions.json
python Visualization.py --input results/local/emotions.json --output-dir results/local
```

The first model run downloads [cointegrated/rubert-tiny2-cedr-emotion-detection](https://huggingface.co/cointegrated/rubert-tiny2-cedr-emotion-detection) from Hugging Face; inference is local on CPU. For reproducible experiments, record or specify the precise model revision with `--revision <commit>`. No chat text is sent to a hosted inference endpoint. The classified JSON omits raw text. Names are replaced with participant aliases by default, but the cleaned file still contains original message text. Keep all input/output files private, use only authorized conversation data, and do not commit actual chats, screenshots, or per-participant outputs.

The CEDR model predicts multiple emotion labels independently. This prototype displays the top-scoring label, losing information about multiple possible emotions; no clinical validity, calibrated uncertainty, or generalization to real private chats is claimed. Manual numeric labels for the timeline and mean summary are solely arbitrary visualization heuristics (surprise has no assigned score and is omitted from numeric summaries). The categorical distribution retains surprise. No such output is a psychological assessment or reliable measurement of anybody’s mood.

Model source and dataset citation: [CEDR model card](https://huggingface.co/cointegrated/rubert-tiny2-cedr-emotion-detection).
