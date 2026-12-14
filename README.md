# Pandas Docs RAG

A retrieval-augmented question-answering system that answers data questions from the official pandas documentation and cites the page it used.

## Problem

Analysts ask questions in everyday language ("how do I get a running total?"), while documentation uses its own terms ("cumsum"). This project measures how well different retrieval methods bridge that vocabulary gap, and how much query rewriting with a language model helps.

## Approach

1. **Index:** the pandas API reference (every public DataFrame and Series method plus 26 key functions), 430 pages split into 1,286 chunks on paragraph boundaries. Each chunk carries its page name and one-line summary.
2. **Retrieve:** BM25, TF-IDF, MiniLM sentence embeddings, and hybrids combined with reciprocal rank fusion.
3. **Rewrite:** Qwen2.5-1.5B-Instruct restates each question in pandas terminology before retrieval.
4. **Generate:** the same model answers using only the retrieved text, with a code example and the source page.

**Test set:** 40 questions phrased as a business user would ask them, each labelled with the correct pandas page or pages.

## Results

| Retriever | Hit@1 | Hit@3 | Hit@5 | MRR |
|---|---|---|---|---|
| BM25 | 17.5% | 27.5% | 30.0% | 0.25 |
| TF-IDF | 12.5% | 35.0% | 37.5% | 0.24 |
| BM25 + TF-IDF | 15.0% | 27.5% | 42.5% | 0.25 |
| MiniLM embeddings | 35.0% | 50.0% | 52.5% | 0.44 |
| BM25 + TF-IDF + MiniLM | 20.0% | 42.5% | 52.5% | 0.33 |
| **Query rewriting + hybrid** | **50.0%** | **62.5%** | **67.5%** | **0.60** |

- Keyword search finds the right page in the top 5 for at most 42.5% of questions.
- Semantic search raises this to 52.5%, and query rewriting to **67.5%**, with MRR more than doubling (0.25 to 0.60).
- Averaged word vectors were also tested and performed worse than keyword search.
- **Answer quality:** with query rewriting and hybrid retrieval, 77.5% of generated answers use a correct pandas function for the question. The model seldom follows the requested citation format (2.5% of answers cite the page in brackets), so citation formatting is the next improvement.

Hit@k is the share of questions whose correct page appears in the top k results. MRR is the mean of 1 / rank of the first correct page.

## Run

```
pip install pandas scikit-learn rank-bm25 sentence-transformers matplotlib
python "pandas docs rag - Sachit Rastogi.py" --eval
python "pandas docs rag - Sachit Rastogi.py" --eval --dense --rewrite --llm hf
python "pandas docs rag - Sachit Rastogi.py" --ask "How do I remove repeated rows?" --retriever hybrid-dense --llm hf
```

The notebook `Pandas Docs RAG - Sachit Rastogi.ipynb` runs the full evaluation in Google Colab on a T4 GPU.

## Tech stack

Python, pandas, scikit-learn, rank-bm25, sentence-transformers, Hugging Face Transformers, Google Colab

## Data and references

- pandas API reference, BSD 3-Clause licence, pandas.pydata.org
- Models: sentence-transformers all-MiniLM-L6-v2, Qwen2.5-1.5B-Instruct
- freeCodeCamp, "RAG from Scratch"
