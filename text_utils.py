import pandas as pd
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from typing import List
from sentence_transformers import SentenceTransformer

class TextEmbeddingUtils:
    def __init__(self, model: str = "all-MiniLM-L6-v2"):
        """
        Initialize with a FREE Sentence Transformer model.
        No API key needed!
        
        Popular free models:
        - 'all-MiniLM-L6-v2' (default) - Fast, good quality, 384 dimensions
        - 'all-mpnet-base-v2' - Higher quality, 768 dimensions
        - 'paraphrase-multilingual-MiniLM-L12-v2' - Multilingual support
        """
        print(f"Loading model '{model}'... (first time may take a minute)")
        self.model = SentenceTransformer(model)
        print("✓ Model loaded successfully!")

    def get_embedding(self, text: str) -> List[float]:
        """
        Generate embedding for a single text.
        Returns a list of floats (embedding vector).
        """
        embedding = self.model.encode(text, convert_to_numpy=True)
        return embedding.tolist()

    def get_embeddings_batch(self, texts: List[str]) -> List[List[float]]:
        """
        Generate embeddings for a list of texts.
        More efficient than calling get_embedding() multiple times.
        """
        embeddings = self.model.encode(texts, convert_to_numpy=True)
        return embeddings.tolist()

    def compute_similarity(self, emb1: List[float], emb2: List[float]) -> float:
        """
        Compute cosine similarity between two embeddings.
        Returns a value between -1 and 1 (higher = more similar).
        """
        return cosine_similarity([emb1], [emb2])[0][0]

    def embed_dataset(self, df: pd.DataFrame, text_column: str) -> pd.DataFrame:
        """
        Add a new 'embedding' column to the DataFrame.
        """
        df_copy = df.copy()
        texts = df_copy[text_column].astype(str).tolist()
        
        print(f"Generating embeddings for {len(texts)} texts...")
        embeddings = self.get_embeddings_batch(texts)
        df_copy["embedding"] = embeddings
        print("✓ Embeddings generated successfully!")
        
        return df_copy

    def semantic_search(self, query: str, df: pd.DataFrame, top_k: int = 5) -> pd.DataFrame:
        """
        Return top_k most similar rows to the query.
        """
        query_emb = self.get_embedding(query)
        embeddings = np.array(df["embedding"].tolist())
        sims = cosine_similarity([query_emb], embeddings)[0]
        top_idxs = sims.argsort()[::-1][:top_k]
        
        result = df.iloc[top_idxs].copy()
        result['similarity_score'] = sims[top_idxs]
        
        return result