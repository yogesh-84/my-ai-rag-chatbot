"""Session-local OpenAI client; never set shared environment variables."""
import math

def validate_vector(vector):
    if not vector or not all(isinstance(v, (int, float)) and math.isfinite(v) for v in vector):
        raise ValueError("Invalid embedding vector.")
    if not any(vector):
        raise ValueError("Embedding vector has zero magnitude.")
    return [float(v) for v in vector]

class OpenAIEmbedder:
    def __init__(self, api_key: str, model: str):
        from openai import OpenAI
        if not api_key.strip():
            raise ValueError("Enter an API key first.")
        self.client = OpenAI(api_key=api_key, timeout=45.0, max_retries=1)
        self.model = model

    def embed(self, texts: list[str]) -> list[list[float]]:
        vectors = []
        for offset in range(0, len(texts), 64):
            batch = texts[offset:offset + 64]
            response = self.client.embeddings.create(model=self.model, input=batch)
            entries = sorted(response.data, key=lambda item: item.index)
            if len(entries) != len(batch) or [item.index for item in entries] != list(range(len(batch))):
                raise ValueError("Unexpected embedding response.")
            vectors.extend(validate_vector(item.embedding) for item in entries)
        return vectors
