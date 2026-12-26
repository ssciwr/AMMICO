---
title: AMMICO
description: AMMICO is an open-source Python package that extracts text, content and colors from images and videos for media and misinformation research.
hide:
  - navigation
  - toc
---

<div class="hero" markdown>

# Analyze images and videos at scale

AMMICO is an open-source Python package for media and misinformation research. It turns collections of images and videos, such as social media posts, into structured data that you can analyze further.

[Get started](installation.md){ .md-button .md-button--primary }
[View on GitHub](https://github.com/ssciwr/AMMICO){ .md-button }

</div>

## What you can extract

<div class="grid cards" markdown>

-   :material-text-recognition:{ .lg .middle } **Text in images**

    Read text from images, detect its language and translate it.

    [Text analysis](tutorials/text.md)

-   :material-image-search-outline:{ .lg .middle } **Image content**

    Summarize images and get answers to your own questions about them.

    [Image summary and VQA](tutorials/image_summary.md)

-   :material-video-outline:{ .lg .middle } **Video content**

    Summarize videos, ask questions about them and transcribe the audio.

    [Video summary and VQA](tutorials/video_summary.md)

-   :material-palette-outline:{ .lg .middle } **Colors**

    Measure which colors appear in an image and how much of it they cover.

    [Color analysis](tutorials/colors.md)

-   :material-image-multiple-outline:{ .lg .middle } **Similar images**

    Search an image collection with a text description or another image.

    [Multimodal analysis](tutorials/ammico_demo_multimodal_analysis.md)

-   :material-monitor-dashboard:{ .lg .middle } **Interactive exploration**

    Try out settings on single images in the browser before a full analysis.

    [Interactive display](tutorials/display.md)

</div>

## From a folder to a table

```python
import ammico

# Collect the images
image_dict = ammico.find_files(path="./my-images", limit=20)

# Summarize them with the vision-language model you have configured
model = ammico.InferenceModel()
detector = ammico.ImageSummaryDetector(summary_model=model, subdict=image_dict)
image_dict = detector.analyse_images_from_dict(analysis_type="summary")

# Save the results
ammico.get_dataframe(image_dict).to_csv("results.csv")
```

The [first analysis](tutorials/getting_started.md) tutorial explains each step, including how to configure the model.

## Go further

<div class="grid cards" markdown>

-   :material-server-outline:{ .lg .middle } **Run your own models**

    Host the image, video and audio models yourself with a single Docker container.

    [Set up ammico-models](run_models.md)

-   :material-school-outline:{ .lg .middle } **Take the workshop**

    Learn to write prompts and evaluate model answers, with slides and notebooks.

    [Open the workshop](workshop.md)

</div>

## Cite AMMICO

If you use AMMICO in your research, please cite [our paper in Computational Communication Research](https://doi.org/10.5117/CCR2025.1.3.DUMI). The full citation is in the [citation file](https://github.com/ssciwr/AMMICO/blob/main/CITATION.cff).

AMMICO is developed at the [Scientific Software Center](https://www.ssc.uni-heidelberg.de/) of Heidelberg University and released under the [MIT license](https://github.com/ssciwr/AMMICO/blob/main/LICENSE). [Contributions](CONTRIBUTING.md) and [issue reports](https://github.com/ssciwr/AMMICO/issues) are welcome.
