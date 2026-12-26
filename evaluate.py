"""Measures hit@3: is the expected phrase in any of the 3 retrieved chunks?"""
import csv
from rag import PolicyQA

qa = PolicyQA()
with open("questions.csv", encoding="utf-8") as f:
    rows = list(csv.DictReader(f))
if not rows:
    raise SystemExit("Add test questions to questions.csv first.")

hits = 0
for row in rows:
    reply, found = qa.answer(row["question"])
    hit = any(row["expected_phrase"].lower() in c["text"].lower() for c in found)
    hits += hit
    print(f"Q: {row['question']}\nA: {reply}\nRetrieved: {hit}\n")
print(f"Retrieval hit@3: {hits}/{len(rows)} = {hits / len(rows):.0%}")
