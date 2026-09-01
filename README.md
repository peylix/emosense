# EmoSense: AFRN-RAG Framework for FER-Based Facial Emotion Analysis and Mental Health Support

EmoSense is a research prototype that connects facial expression recognition with retrieval-grounded, support-oriented reporting. The framework contains two main components:

1. An **Adaptive Feature Recalibration Network (AFRN)** that uses adaptive channel recalibration and progressive feature fusion to recognise facial-expression categories.
2. A **Retrieval-Augmented Generation (RAG)** pipeline that summarises a time-stamped sequence of expression estimates, retrieves relevant passages from a collection of domain documents, and uses the retrieved material to support report generation.

The facial-expression estimates are observations produced by a model, not direct measurements of a person's mental-health status. EmoSense is intended for research and exploratory support only. It is not a diagnostic or therapeutic system and should not replace assessment by a qualified professional.

## Repository Contents

| File | Purpose |
| --- | --- |
| `afrn.py` | AFRN model definition, CK+ data preparation, training, evaluation, visualisation, and optional Gradio inference interface. |
| `ablation.py` | Ablation experiments for adaptive recalibration, global pooling pathways, and progressive feature fusion. |
| `rag_generate.py` | Document loading, vector-store construction, expression-history summarisation, retrieval, and report generation. |
| `pyproject.toml` | Python requirements and project dependencies. |
| `uv.lock` | Locked dependency versions used by `uv`. |

## Requirements

- Python 3.11
- [`uv`](https://docs.astral.sh/uv/) for environment and dependency management
- A local copy of the CK+ dataset for the facial-expression experiments
- A Google Gemini API key for the RAG pipeline
- PDF documents that form the local retrieval collection

The dataset, trained model weights, API credentials, and domain documents are not included in this repository.

## Installation

Clone the repository and install the locked dependencies:

```bash
git clone https://github.com/peylix/emosense.git
cd emosense
uv sync
```

Run the scripts through the managed environment with `uv run`.

## Facial Expression Recognition

### Prepare the dataset

`afrn.py` uses `tf.keras.utils.image_dataset_from_directory`, so the dataset root must contain one subdirectory for each expression category:

```text
CK+48/
|-- anger/
|-- contempt/
|-- disgust/
|-- fear/
|-- happy/
|-- sadness/
`-- surprise/
```

Set `DATASET_PATH` near the beginning of `afrn.py` to the local dataset directory. The script constructs training, validation, and test partitions, computes class weights, trains AFRN, evaluates the model, plots diagnostic outputs, and saves the trained model as `Emotions.h5`.

### Train and evaluate AFRN

```bash
uv run python afrn.py
```

The optional Gradio interface is defined in `launch_gradio_interface`. Uncomment its call at the end of `main()` after training or load a compatible trained model before launching it.

### Run the ablation study

Set `DATASET_PATH` in `ablation.py`, then run:

```bash
uv run python ablation.py
```

The script compares eight architectural configurations across multiple random seeds. It writes the tabulated results and summary plot to `figs/`.

## Retrieval-Grounded Reporting

### Configure the API key

Create a `.env` file in the repository root:

```dotenv
GOOGLE_API_KEY=your_api_key_here
```

The `.env` file is excluded from version control.

### Add the retrieval documents

Create a `docs/` directory and place the PDF documents used as the retrieval collection inside it:

```text
emosense/
`-- docs/
    |-- document_1.pdf
    `-- document_2.pdf
```

Only use documents that you are permitted to process. The script extracts their text, divides it into overlapping chunks, embeds the chunks with Google's `text-embedding-004` model, and stores them in an in-memory FAISS index.

### Prepare an expression-history file

The RAG pipeline expects a JSON list containing time-stamped expression estimates, for example:

```json
[
  {"timestamp": "00:00:02", "emotion": "happy"},
  {"timestamp": "00:00:05", "emotion": "neutral"},
  {"timestamp": "00:00:08", "emotion": "sadness"}
]
```

Set `target_file` in `rag_generate.py` to the path of this file without the `.json` extension. The script first summarises the sequence, retrieves related passages, and then supplies the summary and retrieved material to the report-generation model.

### Run the RAG pipeline

```bash
uv run python rag_generate.py
```

The generated report, initial summary, and retrieved document passages are written to a timestamped text file in the working directory.

## Research Scope

The implementation reflects the experimental pipeline reported in the accompanying paper. Recognition is evaluated on CK+, a laboratory-controlled facial-expression dataset, and the generated reports have not been clinically validated. Errors in facial-expression recognition can propagate into summarisation, retrieval, and generation. Any use beyond research requires independent validation, appropriate data governance, qualified human oversight, and a substantially broader safety evaluation.

## Citation

If this repository supports your work, please cite:

```bibtex
@inproceedings{miao2026emosense,
  title     = {EmoSense: AFRN-RAG Framework for FER-Based Facial Emotion Analysis and Mental Health Support},
  author    = {Miao, Peiang and Li, Sichen and Cai, Keru and Tian, Yuxin and Das, Riju and Nijhum, Ifran Rahman and Dev, Soumyabrata},
  booktitle = {33rd International Conference on Artificial Intelligence and Cognitive Science (AICS'25)},
  address   = {Dublin, Ireland},
  year      = {2026},
  doi       = {10.5281/zenodo.19141746}
}
```

Paper record: [https://doi.org/10.5281/zenodo.19141746](https://doi.org/10.5281/zenodo.19141746)
