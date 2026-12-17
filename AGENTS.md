# AGENTS.md

Instructions for coding agents working in this repository. General contribution rules are in [CONTRIBUTING.md](CONTRIBUTING.md).

AMMICO is a Python package that analyses images and videos from social media: text extraction and translation, image and video summaries, visual question answering, colour analysis and multimodal search. Users are mostly researchers who work in Jupyter notebooks.

## Linting and formatting: always use pre-commit

Run this before you report a change as done, and before every commit:

```bash
uv run pre-commit run --all-files
```

- Never run `ruff` directly. The hooks pin their own ruff version, which can differ from the one in your environment; only the pre-commit result counts.
- The hooks fix files in place and then report a failure. Run the command again until everything passes.
- `nbstripout` removes the outputs from notebooks. Do not add them back.
- Do not bypass the hooks with `--no-verify`.

## Setup

The project uses [uv](https://docs.astral.sh/uv/) and needs Python 3.11 or newer. Video analysis also needs `ffmpeg` on the system.

```bash
uv sync --extra dev --extra api
uv run spacy download en_core_web_md
```

`uv sync` removes packages that are not in the lockfile, including the spaCy model, so repeat the second command after it.

## Tests

```bash
uv run pytest ammico/test -m "not gcv and not long"
```

This is the selection that CI runs. It downloads the `jina-clip-v2` weights on first use.

- `gcv` tests call Google Cloud Vision and cost money. `long` tests need a GPU or call the inference endpoint configured in `.env`. Ask the user before running either.
- If you leave tests out, say so when you report the result.
- Use the `mock_model` and `mock_audio_model` fixtures from `ammico/test/conftest.py` for new unit tests, so that they need no network or API key.
- Tests are named `test_<module>.py` and `test_<function>`.

## Code layout

| File | Content |
| --- | --- |
| `ammico/text.py` | `TextDetector` (Google Cloud Vision OCR, translation, spaCy), `TextAnalyzer` (text from CSV files) |
| `ammico/image_summary.py` | `ImageSummaryDetector`: image captions and questions |
| `ammico/video_summary.py` | `VideoSummaryDetector`: video summaries and questions, uses ffmpeg |
| `ammico/inference.py` | `InferenceModel`, `AudioTranscriptionModel`: clients for OpenAI-compatible endpoints |
| `ammico/prompt_builder.py` | Prompts for the video analysis |
| `ammico/model.py`, `ammico/multimodal_search.py` | Local `jina-clip-v2` embeddings and FAISS search |
| `ammico/colors.py` | `ColorDetector` |
| `ammico/display.py` | `AnalysisExplorer`, the Dash app |
| `ammico/utils.py` | `AnalysisMethod` base class, file search, dictionary and dataframe helpers |

- Detectors work on a nested dictionary, `{id: {"filename": path, ...}}`, and add their results to it. `get_dataframe` turns it into a table.
- Summary, question answering and transcription models are **not** run inside the package. They are reached through an OpenAI-compatible API. Only the embedding model runs locally.
- The public API is the `__all__` list in `ammico/__init__.py`. Notebooks and the documentation depend on it.
- One broken image or video must not stop a whole batch. Catching broad exceptions around external tools and reporting them with `warnings.warn` is intended; see the ruff settings in `pyproject.toml`.

## Dependencies

- After changing dependencies in `pyproject.toml`, run `uv lock` and commit `uv.lock`. CI runs `uv lock --check`.
- Keep `transformers<5`: the model code of `jina-clip-v2` does not work with transformers 5. The cap belongs together with the ignore rule in `.github/dependabot.yml`.
- `openai` is optional (extra `api`), so import it only where it is needed, not at the top of a module.
- The comments in `pyproject.toml` explain why some packages are listed or restricted. Read them before removing anything.
- The version comes from the git tag. Do not set it by hand.

## Documentation

The site https://ammico.io is built from `docs/` with MkDocs Material and deployed on every push to `main`. Pull requests do not build it, so check it locally:

```bash
uv run mkdocs build --strict
```

- New pages must be added to `nav` in `mkdocs.yml`.
- Docstrings use Google style and appear in the API reference.
- `docs/run_models.md` gets its main content from the README of `ssciwr/ammico-models` during the build. Change it there.
- Keep `docs/CNAME`; without it the custom domain stops working.
- `docs/CONTRIBUTING.md`, `docs/LICENSE` and `docs/CITATION.cff` are links to the files in the repository root. `FAQ.md` and `docs/faq.md` are separate copies, so update both.

## Privacy and credentials

- Settings such as `AMMICO_API_BASE_URL`, `AMMICO_API_KEY` and `AMMICO_MODEL_ID` can be stored in `.env`. Never commit that file or print the keys.
- AMMICO processes personal data from social media. Keep the privacy notices (`privacy_disclosure`, `AMMICO_PRIVACY_ACK`) working, and do not add code that sends data to a new external service without asking.
- Do not commit analysis results or images from a user's data.
