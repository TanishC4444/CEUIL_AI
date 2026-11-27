# Current-Events Question Generator

A local-GGUF pipeline that turns collected news articles into multiple-choice questions.

## Setup

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

The source entry point is `mcq_generator.py`. Review its corpus paths and configuration before running; the generator additionally needs its configured GGUF model. These commands perform collection or generation, rather than an offline preview.

## Checked status

Source and workflow configuration were inspected and the missing root dependency list was added. Live collection, model loading, and generated-question quality were not retested during this cleanup. The desktop copy has differing question/corpus files; those have not been discarded or silently merged.

Keep generated data separate from a small, reproducible demonstration. [Detailed project guide](docs/project-guide.md)
