# Chat Emotion Analyzer

![Workflow: Clean messages, then Apply ruBERT, then Plot results](docs/workflow.svg)

A local Python prototype that labels emotions in Russian-language chat messages and visualizes the model's output over time.

## Run locally

```bash
python -m pip install transformers torch matplotlib pandas numpy
python Preprocessing.py
python Analytics.py
python Visualization.py
```

[Preprocessing.py](Preprocessing.py) expects a chat export named `your_file.json` by default and creates `your_file_cleaned.json`. [Analytics.py](Analytics.py) classifies messages using `cointegrated/rubert-tiny2-cedr-emotion-detection` and writes an emotions JSON file. [Visualization.py](Visualization.py) creates a timeline, per-author label distributions, and a summary comparison as PNGs.

## Scope

The model labels text; it does not measure participants' mental state. The summary score is a visualization heuristic, not a validated psychological measure. Use only chat exports you have permission to process and keep them out of version control.
