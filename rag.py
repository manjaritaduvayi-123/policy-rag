"""Retrieval-augmented Q&A over .txt policy files in data/."""
from pathlib import Path
import faiss
from sentence_transformers import SentenceTransformer
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer


def load_chunks(folder="data", size=80, overlap=20):
    """Split each file into overlapping word chunks, keeping the file name."""
    chunks = []
    for path in sorted(Path(folder).glob("*.txt")):
        words = path.read_text(encoding="utf-8").split()
        for i in range(0, len(words), size - overlap):
            chunks.append({"source": path.name, "text": " ".join(words[i:i + size])})
    if not chunks:
        raise SystemExit("Add at least one .txt file to the data folder.")
    return chunks


class PolicyQA:
    def __init__(self):
        self.chunks = load_chunks()
        self.embedder = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
        vectors = self.embedder.encode([c["text"] for c in self.chunks], normalize_embeddings=True)
        # Inner product of normalised vectors = cosine similarity
        self.index = faiss.IndexFlatIP(vectors.shape[1])
        self.index.add(vectors)
        name = "google/flan-t5-base"
        self.tokenizer = AutoTokenizer.from_pretrained(name)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(name)

    def retrieve(self, question, k=3):
        query = self.embedder.encode([question], normalize_embeddings=True)
        _, ids = self.index.search(query, min(k, len(self.chunks)))
        return [self.chunks[i] for i in ids[0]]

    def answer(self, question):
        found = self.retrieve(question)
        context = "\n\n".join(c["text"] for c in found)
        prompt = ("Answer using only the context. If the answer is not there, say you don't know.\n"
                  f"Question: {question}\nContext: {context}\nAnswer:")
        inputs = self.tokenizer(prompt, return_tensors="pt", truncation=True, max_length=512)
        output = self.model.generate(**inputs, max_new_tokens=100)
        return self.tokenizer.decode(output[0], skip_special_tokens=True), found
