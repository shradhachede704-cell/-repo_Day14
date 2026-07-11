from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import pandas as pd
import matplotlib.pyplot as plt

# Dataset of 10 sentences
sentences = [
    "I love playing football.",
    "Soccer is my favorite sport.",
    "Artificial Intelligence is changing the world.",
    "Machine learning is a branch of AI.",
    "I enjoy eating pizza on weekends.",
    "Pizza is my favorite food.",
    "The weather is sunny today.",
    "It is a bright and beautiful day.",
    "Python is an easy programming language.",
    "Coding in Python is fun."
]

# Load model
model = SentenceTransformer("all-MiniLM-L6-v2")

# Generate embeddings
embeddings = model.encode(sentences)

# Similarity matrix
similarity = cosine_similarity(embeddings)

# Save similarity matrix
df = pd.DataFrame(similarity, index=sentences, columns=sentences)
df.to_csv("similarity_matrix.csv")

# Find most similar sentence pairs
pairs = []

for i in range(len(sentences)):
    for j in range(i + 1, len(sentences)):
        pairs.append((sentences[i], sentences[j], similarity[i][j]))

pairs.sort(key=lambda x: x[2], reverse=True)

print("\nTop 5 Most Similar Sentence Pairs:\n")

for s1, s2, score in pairs[:5]:
    print(f"{score:.2f}")
    print("Sentence 1:", s1)
    print("Sentence 2:", s2)
    print()

# Plot similarity matrix
plt.figure(figsize=(8,6))
plt.imshow(similarity, cmap="Blues")
plt.colorbar()
plt.xticks(range(len(sentences)), range(1,11))
plt.yticks(range(len(sentences)), range(1,11))
plt.title("Sentence Similarity Matrix")
plt.savefig("heatmap.png")
plt.show()