"""Normalize a Telegram-style JSON export into a private, local file."""
import argparse
import json
from pathlib import Path


def clean_messages(data, anonymize=True):
    """Retain textual messages; replace author names with stable local aliases by default."""
    messages = data.get("messages")
    if not isinstance(messages, list):
        raise ValueError("Expected an object with a messages list.")
    cleaned = []
    aliases = {}
    for message in messages:
        if not isinstance(message, dict) or message.get("type") != "message":
            continue
        chunks = message.get("text", "")
        if isinstance(chunks, str):
            text = chunks.strip()
        elif isinstance(chunks, list):
            text = "".join(str(part.get("text", "")) if isinstance(part, dict)
                           else part if isinstance(part, str) else "" for part in chunks).strip()
        else:
            continue
        if not text:
            continue
        author = str(message.get("from") or "Unknown")
        if anonymize:
            author = aliases.setdefault(author, f"participant-{len(aliases) + 1}")
        cleaned.append({"author": author, "text": text})
    return cleaned


def clean_chat_data(file_path, anonymize=True):
    with open(file_path, encoding="utf-8") as file:
        return clean_messages(json.load(file), anonymize)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--keep-authors", action="store_true", help="Opt in to retaining original names")
    args = parser.parse_args(argv)
    if args.input.resolve() == args.output.resolve():
        parser.error("Use a separate output path to preserve the input.")
    cleaned = clean_chat_data(args.input, anonymize=not args.keep_authors)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({"messages": cleaned}, ensure_ascii=False, indent=2) + "\n",
                           encoding="utf-8")
    print(f"Retained {len(cleaned)} text messages. Cleaned output still contains raw private text.")


if __name__ == "__main__":
    main()
