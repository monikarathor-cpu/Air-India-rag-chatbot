from rag import RagChatbot

if __name__ == "__main__":
    print(f"Indexed {RagChatbot().ingest()} chunks.")
