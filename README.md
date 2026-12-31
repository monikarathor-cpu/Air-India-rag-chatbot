# Air India RAG Assistant

A document-grounded chatbot using Amazon Bedrock (Titan embeddings and Nova), Chroma, and Streamlit. It indexes PDF text, retrieves relevant chunks, and answers with source references.

## Setup

Use Python 3.10+ in a local or cloud environment. Install dependencies with `pip install -r requirements.txt`. Configure AWS credentials through the standard AWS SDK credential chain and ensure your account has access to the selected Bedrock models. AWS usage may incur charges.

Place PDFs you have permission to use in `data/`. The original documents and prebuilt vector database are intentionally not included. Set `AWS_REGION`, `EMBED_MODEL_ID`, and `CHAT_MODEL_ID` as environment variables if your region or model IDs differ from the defaults in `rag.py`.

```bash
python ingest.py
streamlit run app.py
```

Ingestion rebuilds the local index. Run it again after changing documents or the embedding model. Scanned PDFs may require OCR before ingestion.

## Evaluation

Copy `eval_questions.example.jsonl` to `eval_questions.jsonl`. The three examples are illustrative filename-based labels. Check them against your actual PDFs and expand the dataset with representative questions and the filenames of all relevant documents. Keep a held-out set for reporting.

```bash
python evaluate.py --dataset eval_questions.jsonl --k 3
python -m unittest test_metrics.py
```

The evaluator measures source-level retrieval. Each retrieved chunk occupies one rank, but each relevant source earns at most one hit. Precision@K is unique relevant sources retrieved divided by K. Recall@K divides those hits by the number of labeled relevant sources. F1@K is the harmonic mean of those two scores per question. The summary reports the mean of each metric across questions. Duplicate chunks from one file therefore reduce precision. These scores do not measure answer correctness or faithfulness.

Results are written to `results/summary.json` and `results/per_question.csv`. Report measured values with the dataset size and K after running evaluation. No benchmark scores are claimed here yet.

## Resume description

Built a document-grounded RAG chatbot using Amazon Bedrock, Chroma and Streamlit, with PDF ingestion, source citations and retrieval evaluation.
