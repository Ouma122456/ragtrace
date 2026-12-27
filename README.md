# RAGTrace

When a RAG system answers wrong, can we trace the error to the faulty data and fix it?

## Status
Step 1: chunking with provenance.

## Run
    python -m venv .venv
    source .venv/bin/activate      # Windows: .venv\Scripts\activate
    pip install pytest
    pip install -e .
    python -m ragtrace.chunk
    pytest
