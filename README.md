# Current-Events Question Generator

A local GGUF pipeline that converts collected news articles into multiple-choice questions. This is an experimental study tool; generated answers require source review.

## Setup

Requires Python 3.10+, a compatible llama.cpp build, and a Phi-3-compatible GGUF model. Model weights are not bundled.

```sh
git clone https://github.com/TanishC4444/CEUIL_AI.git
cd CEUIL_AI
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

From the repository root, point the generator at your model and a working copy of an article corpus:

```sh
export MODEL_PATH="/absolute/path/to/phi-3-model.gguf"
export INPUT_FILE="/absolute/path/to/working-news-articles.txt"
python mcq_generator.py
```

On Windows use `.venv\Scripts\activate` and `$env:MODEL_PATH="..."` / `$env:INPUT_FILE="..."` in PowerShell. Both paths must exist; the source defaults reference an earlier machine layout.

The corpus uses `Link:` lines followed by article text. Generated questions append to `quiz.txt`; the input corpus is rewritten to retain unprocessed articles. Run on a deliberate working corpus. `news_scraper.py` collects live publisher content and is separate from model generation.

## Status and troubleshooting

Source and workflow configuration were inspected. Model loading, current publisher extraction, and question quality have not been verified end to end. Missing-model errors mean the model path or file format needs checking; installing Python dependencies does not download weights. llama.cpp installation may also require native compiler tools.

[Detailed project guide](docs/project-guide.md)
