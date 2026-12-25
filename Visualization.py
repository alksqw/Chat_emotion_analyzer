import argparse
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np

def load_emotion_data(file_path):
    with open(file_path, 'r', encoding='utf-8') as f:
        return json.load(f)

def emotion_to_mood_score(emotion):
    emotion_scores = {
        'радость': 9,
        'нейтральное': 5,
        'грусть': 3,
        'злость': 2,
        'страх': 1
    }
    return emotion_scores.get(emotion, np.nan)

def create_mood_timeline_sequential(data, output_path):
    df = pd.DataFrame(data['messages'])
    df['message_order'] = range(1, len(df) + 1)
    df['mood_score'] = df['emotion'].apply(emotion_to_mood_score)
    window_size = max(10, len(df) // 20)
    authors = df['author'].unique()
    print(f"Participants: {len(authors)}")
    fig, ax = plt.subplots(figsize=(15, 8))
    colors = ['#FF6B6B', '#4ECDC4', '#45B7D1']

    for i, author in enumerate(authors):
        author_data = df[df['author'] == author].copy()
        print(f"Participant '{author}': {len(author_data)} messages")
        author_data = author_data.sort_values('message_order')
        author_data['mood_smooth'] = author_data['mood_score'].rolling(
            window=window_size, center=True, min_periods=1).mean()
        ax.plot(author_data['message_order'], author_data['mood_smooth'],
               color=colors[i % len(colors)], linewidth=3, label=f'{author}', alpha=0.8)
        if len(author_data) < 500:
            ax.scatter(author_data['message_order'], author_data['mood_score'],
                      alpha=0.2, color=colors[i % len(colors)], s=10)
    ax.set_title('Heuristic label-score timeline (message order)',
                 fontsize=16, fontweight='bold', pad=20)
    ax.set_xlabel('Message order', fontsize=12)
    ax.set_ylabel('Heuristic label score', fontsize=12)
    mood_levels = ['1 — fear', '2 — anger', '3 — sadness', '5 — neutral', '9 — joy']
    mood_positions = [1, 2, 3, 5, 9]
    ax.set_yticks(mood_positions)
    ax.set_yticklabels(mood_levels)
    ax.set_ylim(0, 10)
    ax.legend(loc='upper left')
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(f'{output_path}_mood_timeline.png', dpi=300, bbox_inches='tight')
    plt.close(fig)
    return fig

def create_emotion_pie_charts(data, output_path):
    df = pd.DataFrame(data['messages'])
    authors = df['author'].unique()
    emotion_colors = {
        'радость': '#4CAF50',
        'нейтральное': '#9E9E9E',
        'грусть': '#FF9800',
        'злость': '#F44336',
        'страх': '#795548',
        'удивление': '#9575CD'
    }
    if len(authors) > 1:
        fig, axes = plt.subplots(1, len(authors), figsize=(6 * len(authors), 5))
    else:
        fig, ax = plt.subplots(figsize=(6, 5))
        axes = [ax]

    for i, author in enumerate(authors):
        author_data = df[df['author'] == author]
        emotion_counts = author_data['emotion'].value_counts()
        print(f"Participant '{author}': {dict(emotion_counts)}")
        current_colors = [emotion_colors.get(emotion, '#CCCCCC') for emotion in emotion_counts.index]
        wedges, texts, autotexts = axes[i].pie(
            emotion_counts.values,
            labels=emotion_counts.index,
            colors=current_colors,
            autopct=lambda pct: f'{pct:.1f}%' if pct >= 5 else '',
            startangle=90,
            textprops={'fontsize': 10}
        )
        for autotext in autotexts:
            autotext.set_color('white')
            autotext.set_fontweight('bold')
        for text in texts:
            text.set_fontsize(9)
        axes[i].set_title(f'Predicted labels: {author}', fontsize=14, fontweight='bold', pad=20)
    plt.tight_layout()
    plt.savefig(f'{output_path}_emotion_pie_charts.png', dpi=300, bbox_inches='tight')
    plt.close(fig)
    return fig

def create_mood_comparison_chart(data, output_path):
    df = pd.DataFrame(data['messages'])
    authors = df['author'].unique()
    print(f"Label-score summary for {len(authors)} participants")
    author_scores = []
    for author in authors:
        author_data = df[df['author'] == author]
        avg_score = author_data['emotion'].apply(emotion_to_mood_score).mean()
        author_scores.append(avg_score)
        print(f"Participant '{author}': mean label score = {avg_score:.2f}")
    fig, ax = plt.subplots(figsize=(10, 6))
    colors = ['#FF6B6B', '#4ECDC4', '#45B7D1']
    bars = ax.bar(authors, author_scores, color=[colors[i % len(colors)] for i in range(len(authors))], alpha=0.7)
    for bar, score in zip(bars, author_scores):
        height = bar.get_height()
        if np.isfinite(score):
            ax.text(bar.get_x() + bar.get_width()/2., height + 0.1,
                    f'{score:.2f}', ha='center', va='bottom', fontweight='bold')
    ax.set_title('Mean heuristic label score by participant', fontsize=16, fontweight='bold', pad=20)
    ax.set_ylabel('Mean label score (not a mental-state measure)', fontsize=12)
    ax.set_ylim(0, 10)
    for y in [2, 4, 6, 8]:
        ax.axhline(y=y, color='gray', linestyle='--', alpha=0.3)
    plt.tight_layout()
    plt.savefig(f'{output_path}_mood_comparison.png', dpi=300, bbox_inches='tight')
    plt.close(fig)
    return fig

def create_visualizations(input_path, output_dir):
    data = load_emotion_data(input_path)
    if not data.get("messages"):
        raise ValueError("No classified messages available; no charts can be produced.")
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    prefix = str(output_dir / "chat")
    create_mood_timeline_sequential(data, prefix)
    create_emotion_pie_charts(data, prefix)
    create_mood_comparison_chart(data, prefix)
    print(f"Charts written to {output_dir}. Scores are visualization-only heuristics.")


def main(argv=None):
    parser = argparse.ArgumentParser(description="Visualize a local classified-message JSON file.")
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    create_visualizations(args.input, args.output_dir)


if __name__ == "__main__":
    main()
