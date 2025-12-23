import pandas as pd
from text_utils import TextEmbeddingUtils

def main():
    # Initialize embedding utility
    print("Initializing TextEmbeddingUtils...")
    emb_utils = TextEmbeddingUtils()
    
    print("\n" + "="*60)
    print("EXAMPLE 1: Single Text Embedding")
    print("="*60)
    text = "I love machine learning and AI."
    print(f"Input text: '{text}'")
    vec = emb_utils.get_embedding(text)
    print(f"Embedding length: {len(vec)}")
    print(f"First 5 values: {vec[:5]}")
    print(f"Last 5 values: {vec[-5:]}")
    
    print("\n" + "="*60)
    print("EXAMPLE 2: Batch Embedding")
    print("="*60)
    texts = [
        "The quick brown fox jumps over the lazy dog.",
        "A fast dark-brown fox leaps above a sleepy dog."
    ]
    print("Input texts:")
    for i, t in enumerate(texts, 1):
        print(f"  {i}. '{t}'")
    
    embeddings = emb_utils.get_embeddings_batch(texts)
    print(f"\nBatch embeddings generated: {len(embeddings)}")
    print(f"Each embedding has {len(embeddings[0])} dimensions")
    
    print("\n" + "="*60)
    print("EXAMPLE 3: Compute Similarity")
    print("="*60)
    sim = emb_utils.compute_similarity(embeddings[0], embeddings[1])
    print(f"Text 1: '{texts[0]}'")
    print(f"Text 2: '{texts[1]}'")
    print(f"Cosine similarity: {sim:.4f}")
    print(f"Similarity percentage: {sim * 100:.2f}%")
    
    print("\n" + "="*60)
    print("EXAMPLE 4: Embed Dataset")
    print("="*60)
    data = {
        "review_text": [
            "The product is excellent and works great.",
            "Very poor quality, broke after a week.",
            "Decent item, meets expectations."
        ]
    }
    df = pd.DataFrame(data)
    print("Original DataFrame:")
    print(df)
    
    print("\nGenerating embeddings for dataset...")
    df_embedded = emb_utils.embed_dataset(df, "review_text")
    print("\nDataFrame with embeddings:")
    print(df_embedded.head())
    print(f"\nEmbedding column added with {len(df_embedded['embedding'].iloc[0])} dimensions")
    
    print("\n" + "="*60)
    print("EXAMPLE 5: Semantic Search")
    print("="*60)
    query = "I want a high-quality product."
    print(f"Search query: '{query}'")
    print("\nSearching in dataset...")
    
    top_results = emb_utils.semantic_search(query, df_embedded, top_k=2)
    print(f"\nTop 2 most similar results:")
    for idx, row in top_results.iterrows():
        query_emb = emb_utils.get_embedding(query)
        similarity = emb_utils.compute_similarity(query_emb, row['embedding'])
        print(f"\n  Result {idx + 1}:")
        print(f"    Text: '{row['review_text']}'")
        print(f"    Similarity Score: {similarity:.4f} ({similarity * 100:.2f}%)")
    
    print("\n" + "="*60)
    print("BONUS EXAMPLE: Compare Different Texts")
    print("="*60)
    test_texts = [
        "Python is a great programming language.",
        "I love coding in Python.",
        "The weather is sunny today.",
        "Java is also a popular language."
    ]
    
    print("Testing semantic similarity between different texts:\n")
    test_embeddings = emb_utils.get_embeddings_batch(test_texts)
    
    # Compare first text with all others
    base_text = test_texts[0]
    base_embedding = test_embeddings[0]
    
    print(f"Base text: '{base_text}'\n")
    for i in range(1, len(test_texts)):
        sim = emb_utils.compute_similarity(base_embedding, test_embeddings[i])
        print(f"  vs '{test_texts[i]}'")
        print(f"  Similarity: {sim:.4f} ({sim * 100:.2f}%)\n")
    
    print("="*60)
    print("All examples completed successfully!")
    print("="*60)

if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"\n❌ ERROR: {str(e)}")
        print("\nMake sure you have:")
        print("1. Valid OpenAI API key in text_utils.py")
        print("2. Installed required packages: pip install openai pandas numpy scikit-learn")
        print("3. OpenAI version >= 1.0.0: pip install --upgrade openai")