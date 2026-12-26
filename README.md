# Payment Policy Q&A Assistant (RAG)

Answers questions about payment policies and shows the source text.

**How it works:** text files are split into overlapping chunks, embedded with all-MiniLM-L6-v2 and indexed in FAISS. The top 3 chunks are passed to FLAN-T5 to write the answer.

## Run
1. `pip install -r requirements.txt`
2. Save policy text as `.txt` files in `data/`
3. `streamlit run app.py`

## Evaluate
Add rows to `questions.csv`, then run `python evaluate.py`.

## Results
To be filled in after testing.

## Limitations
Small model, English only, and answers can be wrong. Check the source shown.
