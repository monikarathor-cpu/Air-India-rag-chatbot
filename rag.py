import os
from pathlib import Path

import boto3
import chromadb
from pypdf import PdfReader

REGION = os.getenv("AWS_REGION", "eu-west-3")
EMBED_MODEL = os.getenv("EMBED_MODEL_ID", "amazon.titan-embed-text-v2:0")
CHAT_MODEL = os.getenv("CHAT_MODEL_ID", "eu.amazon.nova-pro-v1:0")


class RagChatbot:
    def __init__(self):
        self.aws = boto3.client("bedrock-runtime", region_name=REGION)
        self.db = chromadb.PersistentClient(path="./chroma_db")
        self.collection = self.db.get_or_create_collection("air_india_docs")

    def embed(self, text):
        import json
        response = self.aws.invoke_model(modelId=EMBED_MODEL, body=json.dumps({"inputText": text}))
        return json.loads(response["body"].read())["embedding"]

    def ingest(self, directory="data"):
        paths = sorted(Path(directory).glob("*.pdf"))
        if not paths:
            raise ValueError("Add PDF files to the data folder first.")
        # Rebuild the collection so removed or changed documents do not remain.
        self.db.delete_collection("air_india_docs")
        self.collection = self.db.get_or_create_collection("air_india_docs")
        count = 0
        for path in paths:
            for page_no, page in enumerate(PdfReader(str(path)).pages, 1):
                text = page.extract_text() or ""
                for start in range(0, len(text), 800):
                    chunk = text[start:start + 1000].strip()
                    if not chunk:
                        continue
                    self.collection.add(ids=[f"{path.name}:{page_no}:{start}"],
                        documents=[chunk], embeddings=[self.embed(chunk)],
                        metadatas=[{"source": path.name, "page": page_no}])
                    count += 1
        return count

    def retrieve(self, question, k=3):
        size = self.collection.count()
        if not size:
            raise ValueError("Run ingest.py before asking questions.")
        result = self.collection.query(query_embeddings=[self.embed(question)],
            n_results=min(k, size), include=["documents", "metadatas"])
        return list(zip(result["documents"][0], result["metadatas"][0]))

    def answer(self, question):
        hits = self.retrieve(question)
        context = "\n\n".join(f"[{m['source']} page {m['page']}] {text}" for text, m in hits)
        response = self.aws.converse(modelId=CHAT_MODEL,
            system=[{"text": "Answer using only the provided document excerpts. Cite source and page. If the excerpts do not answer the question, say so."}],
            messages=[{"role": "user", "content": [{"text": f"Excerpts:\n{context}\n\nQuestion: {question}"}]}],
            inferenceConfig={"maxTokens": 400, "temperature": 0})
        return "".join(x.get("text", "") for x in response["output"]["message"]["content"]), hits
