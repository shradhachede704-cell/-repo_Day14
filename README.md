# -repo_Day14
Python Intermediate Day 14 Assignment
# Sentence Similarity Analyzer

## Overview

This project demonstrates semantic similarity using sentence embeddings. Instead of comparing words directly, embeddings convert each sentence into a numerical vector that represents its meaning. Cosine similarity is then used to measure how closely related two sentences are.

## Concepts Covered

### 1. Word2Vec

Word2Vec is a technique that converts words into vectors while preserving semantic relationships. Similar words have vectors that are close together.

### 2. Sentence Embeddings

Sentence embeddings represent an entire sentence as a fixed-length numerical vector. This captures the overall meaning of the sentence.

### 3. Vector Space

In vector space, every sentence is represented as a point. Sentences with similar meanings are located closer together.

### 4. Cosine Similarity

Cosine similarity measures the angle between two vectors.

* Value close to **1** → Highly similar
* Value close to **0** → Unrelated
* Value close to **-1** → Opposite direction (rare for sentence embeddings)

## Technologies Used

* Python
* sentence-transformers
* scikit-learn
* pandas
* matplotlib

## Features

* Creates a dataset of 10 sentences
* Generates sentence embeddings using the `all-MiniLM-L6-v2` model
* Computes a cosine similarity matrix
* Identifies the most semantically similar sentence pairs
* Saves the similarity matrix as a CSV file
* Visualizes the similarity matrix as a heatmap

## How to Run

1. Install the required libraries:

   ```bash
   pip install -r requirements.txt
   ```

2. Run the project:

   ```bash
   python main.py
   ```

## Output Files

* `similarity_matrix.csv` – Cosine similarity scores between all sentence pairs.
* `heatmap.png` – Visualization of the similarity matrix.

## Applications

* Semantic Search
* AI Chatbots
* Recommendation Systems
* Retrieval-Augmented Generation (RAG)
* Document Search
* Duplicate Text Detection
