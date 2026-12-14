"""
Pandas Docs RAG - Sachit Rastogi
Answers data questions from the pandas API reference with the source page cited.
Pipeline: chunk and index the documentation, retrieve the most relevant chunks
(BM25, TF-IDF, MiniLM embeddings or a hybrid), optionally rewrite the query with a
language model, and generate an answer grounded in the retrieved text.
Retrieval is evaluated on 40 questions with known target pages (hit@1, hit@3,
hit@5 and MRR).

Data: pandas API reference (docstrings of the installed library), BSD 3-Clause licence.

Usage
  python rag.py --eval
  python rag.py --eval --dense --rewrite --llm hf
  python rag.py --ask "How do I fill missing values?" --llm hf
"""
import argparse, csv, inspect, json, math, re, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent

# ---------------------------------------------------------------- 1. index
TOP_LEVEL = ["read_csv", "read_excel", "read_json", "read_parquet", "read_sql", "merge", "concat",
             "pivot_table", "crosstab", "melt", "get_dummies", "cut", "qcut", "to_datetime",
             "to_numeric", "date_range", "isna", "notna", "unique", "wide_to_long", "merge_asof",
             "json_normalize", "factorize", "to_timedelta", "period_range", "timedelta_range"]

def build_corpus(chunk_chars=1200):
    """Every public DataFrame / Series method plus key top-level functions, chunked."""
    import pandas as pd
    pages = []
    for cls_name, cls in (("DataFrame", pd.DataFrame), ("Series", pd.Series)):
        for name in dir(cls):
            if name.startswith("_"):
                continue
            doc = inspect.getdoc(getattr(cls, name, None))
            if doc and len(doc) > 80:
                pages.append((f"{cls_name}.{name}", doc))
    for name in TOP_LEVEL:
        doc = inspect.getdoc(getattr(pd, name, None))
        if doc:
            pages.append((name, doc))
    chunks = []
    for page, doc in pages:
        doc = re.sub(r"\n{3,}", "\n\n", doc)
        parts, cur = [], ""
        for para in doc.split("\n\n"):              # chunk on paragraph boundaries
            if cur and len(cur) + len(para) > chunk_chars:
                parts.append(cur); cur = ""
            cur += ("\n\n" if cur else "") + para
        if cur:
            parts.append(cur)
        summary = doc.strip().split("\n")[0]
        words = page.split(".")[-1].replace("_", " ")
        header = f"pandas.{page} ({words}): {summary}"
        for i, p in enumerate(parts):
            # contextual header: page name and its one-line summary go into every chunk,
            # so a chunk from deep inside a page still says what the page is about
            body = p if i else p[len(summary):].strip()
            chunks.append({"id": f"{page}#{i}", "page": page, "header": header,
                           "text": f"{header}\n{body}"})
    return chunks, pd.__version__

# ---------------------------------------------------------------- 2. retrieve
_TOKEN = re.compile(r"[a-z0-9]+")
STOP = set("a an the of to in on for and or is are be how do i can my me with by it this that from "
           "what which into as at each every so like e g".split())

def tokenize(text):
    words = _TOKEN.findall(text.lower().replace("_", " "))
    return [w for w in words if w not in STOP]

class BM25Retriever:
    """Keyword search with BM25 scoring (the classic search-engine formula)."""
    name = "BM25"
    def __init__(self, chunks):
        from rank_bm25 import BM25Okapi
        self.chunks = chunks
        self.bm25 = BM25Okapi([tokenize(c["text"]) for c in chunks])
    def search(self, q, k=5):
        scores = self.bm25.get_scores(tokenize(q))
        order = sorted(range(len(scores)), key=lambda i: -scores[i])
        return [self.chunks[i] for i in order[:k]]

class TfidfRetriever:
    """TF-IDF vectors with cosine similarity."""
    name = "TF-IDF"
    def __init__(self, chunks):
        from sklearn.feature_extraction.text import TfidfVectorizer
        self.chunks = chunks
        self.vec = TfidfVectorizer(tokenizer=tokenize, token_pattern=None, ngram_range=(1, 2),
                                   sublinear_tf=True, min_df=1)
        self.m = self.vec.fit_transform(c["text"] for c in chunks)
    def search(self, q, k=5):
        s = (self.m @ self.vec.transform([q]).T).toarray().ravel()
        return [self.chunks[i] for i in s.argsort()[::-1][:k]]

class DenseRetriever:
    """Semantic search with a sentence-embedding model (downloads a Hugging Face model)."""
    name = "Dense (MiniLM)"
    def __init__(self, chunks, model="sentence-transformers/all-MiniLM-L6-v2"):
        from sentence_transformers import SentenceTransformer
        self.chunks, self.model = chunks, SentenceTransformer(model)
        self.emb = self.model.encode([c["text"] for c in chunks], normalize_embeddings=True,
                                     batch_size=64, show_progress_bar=True)
    def search(self, q, k=5):
        s = self.emb @ self.model.encode([q], normalize_embeddings=True)[0]
        return [self.chunks[i] for i in s.argsort()[::-1][:k]]

class HybridRetriever:
    """Reciprocal rank fusion: merge the rankings of several retrievers."""
    def __init__(self, retrievers, depth=50, c=60):
        self.rs, self.depth, self.c = retrievers, depth, c
        self.name = "Hybrid (" + " + ".join(r.name for r in retrievers) + ")"
    def search(self, q, k=5):
        score, by_id = {}, {}
        for r in self.rs:
            for rank, ch in enumerate(r.search(q, self.depth)):
                score[ch["id"]] = score.get(ch["id"], 0) + 1 / (self.c + rank + 1)
                by_id[ch["id"]] = ch
        return [by_id[i] for i in sorted(score, key=lambda i: -score[i])[:k]]

REWRITE_SYSTEM = ("You turn a user's data question into a short search query for the pandas documentation. "
                  "Use pandas vocabulary and likely function or method names. Reply with the query only, "
                  "one line, at most 12 words.")

class RewriteRetriever:
    """Query rewriting: the language model restates the question in pandas terms
    (e.g. 'running total' -> 'cumsum cumulative sum'), then we search with the
    original question plus the rewrite."""
    def __init__(self, base, backend, model):
        self.base, self.backend, self.model = base, backend, model
        self.name = "Query rewrite + " + base.name
        self.cache = {}
    def search(self, q, k=5):
        if q not in self.cache:
            self.cache[q] = llm(self.backend, self.model, REWRITE_SYSTEM, q).strip().split("\n")[0]
        return self.base.search(q + " " + self.cache[q], k)

def unique_pages(hits):
    seen, out = set(), []
    for h in hits:
        if h["page"] not in seen:
            seen.add(h["page"]); out.append(h["page"])
    return out

# ---------------------------------------------------------------- 3. generate
SYSTEM = ("You answer questions about the pandas Python library. Use ONLY the documentation excerpts "
          "provided. Give a short answer with a small code example, and cite the page you used in "
          "square brackets, e.g. [DataFrame.fillna]. If the excerpts do not contain the answer, say "
          "\"I don't know from these docs.\"")

def build_prompt(question, hits):
    ctx = "\n\n".join(f"[{h['page']}]\n{h['text'][:1500]}" for h in hits)
    return f"Documentation excerpts:\n\n{ctx}\n\nQuestion: {question}\nAnswer:"

def llm(backend, model, system, prompt):
    if backend == "hf":
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        global _HF
        if "_HF" not in globals() or _HF[0] != model:
            tok = AutoTokenizer.from_pretrained(model)
            m = AutoModelForCausalLM.from_pretrained(model, torch_dtype="auto", device_map="auto")
            _HF = (model, tok, m)
        _, tok, m = _HF
        text = tok.apply_chat_template([{"role": "system", "content": system},
                                        {"role": "user", "content": prompt}],
                                       tokenize=False, add_generation_prompt=True)
        ids = tok([text], return_tensors="pt").to(m.device)
        with torch.no_grad():
            out = m.generate(**ids, max_new_tokens=300, do_sample=False)
        return tok.decode(out[0][ids["input_ids"].shape[1]:], skip_special_tokens=True)
    if backend == "ollama":
        import urllib.request
        body = json.dumps({"model": model, "stream": False, "options": {"temperature": 0},
                           "messages": [{"role": "system", "content": system},
                                        {"role": "user", "content": prompt}]}).encode()
        req = urllib.request.Request("http://localhost:11434/api/chat", body, {"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=300) as r:
            return json.loads(r.read())["message"]["content"]
    raise ValueError(backend)

def answer(question, retriever, backend=None, model=None, k=4):
    hits = retriever.search(question, k)
    if not backend:
        return {"question": question, "sources": unique_pages(hits), "answer": None, "hits": hits}
    reply = llm(backend, model, SYSTEM, build_prompt(question, hits))
    return {"question": question, "sources": unique_pages(hits), "answer": reply, "hits": hits}

# ---------------------------------------------------------------- evaluation
def load_questions(path):
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        r["gold"] = [g.strip() for g in r["gold pages"].split("|")]
    return rows

def eval_retrieval(retriever, questions, ks=(1, 3, 5)):
    hits_at = {k: 0 for k in ks}; rr = 0.0; rows = []
    for q in questions:
        pages = unique_pages(retriever.search(q["question"], 30))[:10]
        rank = next((i + 1 for i, p in enumerate(pages) if p in q["gold"]), None)
        for k in ks:
            hits_at[k] += bool(rank and rank <= k)
        rr += 1 / rank if rank else 0
        rows.append({"retriever": retriever.name, "id": q["id"], "question": q["question"],
                     "gold pages": q["gold pages"], "top 3": " | ".join(pages[:3]),
                     "rank of correct page": rank or "not in top 10"})
    n = len(questions)
    summary = {"retriever": retriever.name, **{f"hit@{k} %": round(100 * hits_at[k] / n, 1) for k in ks},
               "MRR": round(rr / n, 3), "questions": n}
    return summary, rows

def run_eval(retrievers, questions, out):
    import pandas as pd
    out.mkdir(exist_ok=True)
    summaries, details = [], []
    for r in retrievers:
        s, d = eval_retrieval(r, questions)
        summaries.append(s); details += d
        print(f"  {s['retriever']:<32} hit@1 {s['hit@1 %']:>5}%  hit@3 {s['hit@3 %']:>5}%  "
              f"hit@5 {s['hit@5 %']:>5}%  MRR {s['MRR']}")
    sdf = pd.DataFrame(summaries)
    sdf.to_csv(out / "retrieval scores - Sachit Rastogi.csv", index=False)
    pd.DataFrame(details).to_csv(out / "retrieval details - Sachit Rastogi.csv", index=False)

    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(9, 4.5))
    plot = sdf.set_index("retriever")[["hit@1 %", "hit@3 %", "hit@5 %"]]
    plot.columns = ["Top 1", "Top 3", "Top 5"]
    plot.plot.bar(ax=ax, rot=0, width=0.75)
    ax.set_ylim(0, 105); ax.set_ylabel("% of questions where the right page was found")
    ax.set_xlabel(""); ax.set_title("Pandas Docs RAG: retrieval hit rate on 40 questions - Sachit Rastogi")
    for c in ax.containers:
        ax.bar_label(c, fmt="%.0f", fontsize=8)
    ax.grid(axis="y", alpha=.3); fig.tight_layout()
    fig.savefig(out / "retrieval chart - Sachit Rastogi.png", dpi=150)
    return sdf

# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--questions", default=str(HERE / "test questions - Sachit Rastogi.csv"))
    ap.add_argument("--eval", action="store_true", help="score the retrievers on the test questions")
    ap.add_argument("--dense", action="store_true", help="also test MiniLM sentence embeddings (downloads a Hugging Face model)")
    ap.add_argument("--rewrite", action="store_true",
                    help="let the language model rewrite each question in pandas terms before searching")
    ap.add_argument("--ask", help="a question to answer")
    ap.add_argument("--retriever", default="hybrid", choices=["bm25", "tfidf", "dense", "hybrid", "hybrid-dense", "rewrite"])
    ap.add_argument("--llm", choices=["hf", "ollama"], help="language model backend for the answer")
    ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--out", default="rag results - Sachit Rastogi")
    ap.add_argument("--save-corpus", help="write the chunked docs to a JSONL file")
    a = ap.parse_args()

    chunks, version = build_corpus()
    print(f"Indexed {len(chunks)} chunks from {len({c['page'] for c in chunks})} pandas {version} doc pages.")
    if a.save_corpus:
        with open(a.save_corpus, "w", encoding="utf-8") as f:
            for c in chunks:
                f.write(json.dumps(c) + "\n")
    bm25, tfidf = BM25Retriever(chunks), TfidfRetriever(chunks)
    rs = {"bm25": bm25, "tfidf": tfidf, "hybrid": HybridRetriever([bm25, tfidf])}
    order = [bm25, tfidf, rs["hybrid"]]
    if a.dense or a.retriever in ("dense", "hybrid-dense"):
        dense = DenseRetriever(chunks)
        rs["dense"], rs["hybrid-dense"] = dense, HybridRetriever([bm25, tfidf, dense])
        order += [dense, rs["hybrid-dense"]]
    if a.rewrite:
        if not a.llm:
            sys.exit("--rewrite needs --llm hf or --llm ollama")
        best = rs.get("hybrid-dense", rs["hybrid"])
        rs["rewrite"] = RewriteRetriever(best, a.llm, a.model)
        order.append(rs["rewrite"])
    if a.eval:
        run_eval(order, load_questions(a.questions), Path(a.out))
    if a.ask:
        res = answer(a.ask, rs[a.retriever], a.llm, a.model, a.k)
        print("\nQuestion:", res["question"])
        print("Retrieved pages:", ", ".join(res["sources"]))
        if res["answer"]:
            print("\nAnswer:\n" + res["answer"])
        else:
            print("\nTop excerpt:\n" + res["hits"][0]["text"][:700])

if __name__ == "__main__":
    main()
