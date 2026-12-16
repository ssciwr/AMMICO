---
hide:
  - navigation
---

# Workshop: prompting and evaluating multimodal AI models

This half-day course shows how to analyze images with AMMICO, and how to tell whether the answers of a model are good enough for your research question. All materials are free to use.

[Open the slides](https://ssciwr.github.io/prompting-evaluating-VLM-course/ammico-course.pdf){ .md-button .md-button--primary }
[Open Jupyter4NFDI](https://hub.nfdi-jupyter.de/share/228uk637ne4){ .md-button }
[Course repository](https://github.com/ssciwr/prompting-evaluating-VLM-course){ .md-button }

## Work through it on your own

You don't have to attend a course to use this material. [Open AMMICO on Jupyter4NFDI](https://hub.nfdi-jupyter.de/share/228uk637ne4) to work through the notebooks in your browser, at your own pace and without installing anything. You can also use it to simply try out AMMICO.

You need an ORCID account to log in. See [how to log in to Jupyter4NFDI](tutorials/jupyter4nfdi.md).

## What you will learn

- Analyze image and multimodal datasets with AMMICO
- Turn research questions into prompts, using context, explicit tasks, output formats and examples
- Improve prompts step by step, based on the answers you get
- Compare different models on the same task
- Evaluate how consistent and suitable the answers are
- Document data, models and prompts so that others can reproduce your work

## What you need

Basic experience with structured data such as CSV files. Some familiarity with Python, Jupyter notebooks and generative AI helps, but is not required.

## Exercises

The exercises use three image datasets. Each one comes with labels made by hand and a list of prompts that ask for the same information in different ways.

| Dataset | Question | Images | Notebooks |
| --- | --- | --- | --- |
| Politicians | Is there a politician in the picture? | 255 | [One model](https://github.com/ssciwr/prompting-evaluating-VLM-course/blob/main/notebooks/workshop_single_model_112026_politicians.ipynb), [several models](https://github.com/ssciwr/prompting-evaluating-VLM-course/blob/main/notebooks/workshop_multi_model_112026_politicians.ipynb) |
| Emotions | Does the picture show positive or negative emotional content? | 300 | [One model](https://github.com/ssciwr/prompting-evaluating-VLM-course/blob/main/notebooks/workshop_single_model_112026_emotions.ipynb), [several models](https://github.com/ssciwr/prompting-evaluating-VLM-course/blob/main/notebooks/workshop_multi_model_112026_emotions.ipynb) |
| Symbols | Does the picture show a national or EU symbol? | 141 | [One model](https://github.com/ssciwr/prompting-evaluating-VLM-course/blob/main/notebooks/workshop_single_model_112026_symbols.ipynb), [several models](https://github.com/ssciwr/prompting-evaluating-VLM-course/blob/main/notebooks/workshop_multi_model_112026_symbols.ipynb) |

!!! note "Images are not included"

    The images are only provided during the course. To follow along on your own, use the notebooks with your own images and labels.

## How it works

1. **Generate the answers.** Ask a model all questions about every image of one dataset, and save the answers as a CSV file. Repeat this with other models to compare them.
2. **Evaluate the questions.** Compare the answers with the labels to see which prompt and which model work best.

## Past courses

| Date | Place | Instructors |
| --- | --- | --- |
| 20 November 2026 | Heidelberg University | Delia Dumitrescu, Inga Ulusoy, Dmitrii Kapitan |
