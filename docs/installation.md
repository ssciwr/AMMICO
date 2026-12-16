# Installation

AMMICO runs on Python. The development version needs Python 3.11 or newer.

=== "pip"

    ```bash
    pip install "ammico[api]"
    ```

=== "uv"

    ```bash
    uv pip install "ammico[api]"
    ```

=== "Development version"

    ```bash
    pip install "ammico[api] @ git+https://github.com/ssciwr/AMMICO.git"
    ```

    Currently recommended if you need the newest features.

=== "Docker"

    ```bash
    docker run --rm -p 127.0.0.1:8888:8888 ghcr.io/ssciwr/ammico:main
    ```

    This starts JupyterLab with AMMICO and the tutorial notebooks. Open the link shown in the terminal.

The `api` extra installs the client for the vision-language and audio models. You can leave it out if you only need text, color or multimodal search.

!!! tip "No GPU?"

    You can install a much smaller, CPU-only version of PyTorch. See [CPU-only installation](faq.md#cpu-only-installation-and-gpu-search).

## What do you want to analyze?

Some features use external services, which you set up once:

| Feature | What you need |
| --- | --- |
| Text in images | A [Google Cloud Vision API key](set_up_credentials.md) |
| Image and video summaries, questions, audio | A model server: [run your own](run_models.md), or use a [hosted service](tutorials/image_summary.md) |
| Colors, multimodal search | Nothing else |

## Next step

Run your [first analysis](tutorials/getting_started.md).
