"""Part D Task 4: Policy chunking, ChromaDB vector retrieval, threshold calibration, and RAG."""
import glob
import os
import re
import chromadb
from chromadb.utils import embedding_functions
import pandas as pd

import mock_llm
from llm_client import call_llm, get_client_stats, reset_client_stats

FALLBACK_ANSWER = "I don't have enough information to answer that."


def chunk_text(text: str, size: int = 400, overlap: int = 60) -> list[str]:
    """Split text into overlapping character chunks without trailing redundant overlap-only chunks."""
    if not text:
        return []
    step = size - overlap
    if step <= 0:
        raise ValueError("chunk size must be strictly greater than overlap")
    chunks = []
    start = 0
    while start + overlap < len(text):
        chunks.append(text[start : start + size])
        start += step
    return chunks


class PolicyRAG:
    """In-memory ChromaDB policy retriever and grounded answer generator."""

    def __init__(
        self,
        policies_dir: str = "data/policies",
        chunk_size: int = 400,
        overlap: int = 60,
        similarity_threshold: float = 0.32,
        collection_name: str = "tataplay_policies",
    ) -> None:
        self.policies_dir = policies_dir
        self.chunk_size = chunk_size
        self.overlap = overlap
        self.similarity_threshold = similarity_threshold

        # Built-in ONNX all-MiniLM-L6-v2 runs locally without requiring PyTorch
        self.embedding_fn = embedding_functions.ONNXMiniLM_L6_V2()
        self.client = chromadb.Client()
        try:
            self.client.delete_collection(name=collection_name)
        except Exception:
            pass
        self.collection = self.client.create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"},
            embedding_function=self.embedding_fn,
        )
        self.chunk_counts_by_file: dict[str, int] = {}
        self.policy_texts: dict[str, str] = {}
        self._index_policies()

    def _index_policies(self) -> None:
        """Read policy .txt files, chunk them, and store embeddings + metadata in ChromaDB."""
        ids, docs, metas = [], [], []
        for path in sorted(glob.glob(os.path.join(self.policies_dir, "*.txt"))):
            fname = os.path.basename(path)
            with open(path, "r", encoding="utf-8") as f:
                text = f.read().strip()
            self.policy_texts[fname] = text
            chunks = chunk_text(text, size=self.chunk_size, overlap=self.overlap)
            self.chunk_counts_by_file[fname] = len(chunks)
            for idx, chunk in enumerate(chunks):
                ids.append(f"{fname}::chunk_{idx}")
                docs.append(chunk)
                metas.append({"source": fname, "chunk": idx})

        self.collection.add(ids=ids, documents=docs, metadatas=metas)

    def retrieve(self, query: str, k: int = 3) -> list[dict]:
        """Retrieve top-k chunks sorted by cosine similarity (1 - cosine_distance)."""
        res = self.collection.query(
            query_texts=[query],
            n_results=k,
            include=["documents", "metadatas", "distances"],
        )
        items = []
        for doc, meta, dist in zip(
            res["documents"][0], res["metadatas"][0], res["distances"][0]
        ):
            items.append(
                {
                    "source": meta["source"],
                    "chunk": meta["chunk"],
                    "similarity": float(1.0 - dist),
                    "text": doc,
                }
            )
        return items

    def answer(self, question: str, k: int = 3, grounded: bool = True) -> tuple[str, list[str], list[dict]]:
        """Answer a policy question using retrieved chunks and optional similarity gating."""
        retrieved = self.retrieve(question, k=k)
        top1_sim = retrieved[0]["similarity"] if retrieved else 0.0

        if grounded and top1_sim < self.similarity_threshold:
            return FALLBACK_ANSWER, [], retrieved

        context_block = "\n\n".join(f"[{r['source']}]\n{r['text']}" for r in retrieved)
        user_prompt = f"CONTEXT:\n{context_block}\n\nQUESTION:\n{question}"

        if grounded:
            system_prompt = (
                "POLICY ASSISTANT. Answer the question using only the context below. "
                "If the answer is not in the context, say \"I don't have enough information to answer that.\""
            )
        else:
            system_prompt = "POLICY ASSISTANT. Answer the question."

        reply = call_llm(
            [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ]
        )
        sources = [r["source"] for r in retrieved]
        return reply, sources, retrieved


def keyword_baseline_predict(question: str, policy_texts: dict[str, str]) -> str:
    """Pick the policy file sharing the most non-stop words with the question (ties alphabetical)."""
    q_words = set(re.findall(r"[a-z]+", question.lower())) - mock_llm.STOP
    best_file = sorted(policy_texts.keys())[0]
    best_overlap = -1
    for fname in sorted(policy_texts.keys()):
        doc_words = set(re.findall(r"[a-z]+", policy_texts[fname].lower())) - mock_llm.STOP
        overlap = len(q_words & doc_words)
        if overlap > best_overlap:
            best_overlap = overlap
            best_file = fname
    return best_file


def run_rag_evaluation(
    policies_dir: str = "data/policies",
    eval_csv: str = "data/raw/policy_eval.csv",
    output_dir: str = "outputs",
) -> dict:
    """Evaluate retrieval, threshold calibration, grounded vs ungrounded answers, and chunk sizes."""
    os.makedirs(output_dir, exist_ok=True)
    eval_df = pd.read_csv(eval_csv)
    eval_df["expected_file"] = eval_df["expected_file"].fillna("")
    eval_df["expected_fact"] = eval_df["expected_fact"].fillna("")

    # Primary RAG index (400 / 60)
    rag_400 = PolicyRAG(policies_dir=policies_dir, chunk_size=400, overlap=60, collection_name="pol_400_60")

    answerable_sims = []
    unanswerable_sims = []
    hit_at_3_count = 0
    top1_correct_count = 0
    keyword_correct_count = 0

    retrieval_cache = []
    for _, row in eval_df.iterrows():
        q = row["question"]
        exp_file = row["expected_file"]
        retrieved = rag_400.retrieve(q, k=3)
        top1_src = retrieved[0]["source"]
        top1_sim = retrieved[0]["similarity"]
        top3_srcs = [r["source"] for r in retrieved]
        hit3 = exp_file in top3_srcs if exp_file else False
        kw_pred = keyword_baseline_predict(q, rag_400.policy_texts)

        if exp_file:
            answerable_sims.append(top1_sim)
            if hit3:
                hit_at_3_count += 1
            if top1_src == exp_file:
                top1_correct_count += 1
            if kw_pred == exp_file:
                keyword_correct_count += 1
        else:
            unanswerable_sims.append(top1_sim)

        retrieval_cache.append(
            {
                "question": q,
                "expected_file": exp_file,
                "expected_fact": row["expected_fact"],
                "top1_source": top1_src,
                "top1_similarity": round(top1_sim, 4),
                "hit_at_3": hit3,
                "keyword_pred": kw_pred,
            }
        )

    min_ans = min(answerable_sims)
    max_unans = max(unanswerable_sims)
    calibrated_threshold = round((min_ans + max_unans) / 2.0, 4)
    rag_400.similarity_threshold = calibrated_threshold

    # Run grounded and ungrounded QA across all 16 questions
    mock_llm.reset()
    reset_client_stats()
    rag_rows = []
    grounded_fact_hits = 0
    unanswerable_fallbacks = 0

    for item in retrieval_cache:
        q = item["question"]
        exp_file = item["expected_file"]
        exp_fact = item["expected_fact"]

        grounded_ans, _, _ = rag_400.answer(q, k=3, grounded=True)
        ungrounded_ans, _, _ = rag_400.answer(q, k=3, grounded=False)

        if exp_file:
            if exp_fact.lower() in grounded_ans.lower():
                grounded_fact_hits += 1
        else:
            if grounded_ans == FALLBACK_ANSWER:
                unanswerable_fallbacks += 1

        rag_rows.append(
            {
                "question": q,
                "expected_file": exp_file,
                "top1_source": item["top1_source"],
                "top1_similarity": item["top1_similarity"],
                "hit_at_3": item["hit_at_3"],
                "grounded_answer": grounded_ans,
                "ungrounded_answer": ungrounded_ans,
            }
        )

    pd.DataFrame(rag_rows).to_csv(f"{output_dir}/rag_eval.csv", index=False)

    # Task 4(e): Chunk size comparison (200 / 30)
    rag_200 = PolicyRAG(
        policies_dir=policies_dir,
        chunk_size=200,
        overlap=30,
        similarity_threshold=calibrated_threshold,
        collection_name="pol_200_30",
    )
    mock_llm.reset()
    reset_client_stats()
    top3_fact_hits_200 = 0
    grounded_fact_hits_200 = 0
    for _, row in eval_df[eval_df["expected_file"] != ""].iterrows():
        q = row["question"]
        exp_fact = row["expected_fact"].lower()
        grounded_ans_200, _, ret_200 = rag_200.answer(q, k=3, grounded=True)
        combined_top3_text = " ".join(r["text"] for r in ret_200).lower()
        if exp_fact in combined_top3_text:
            top3_fact_hits_200 += 1
        if exp_fact in grounded_ans_200.lower():
            grounded_fact_hits_200 += 1

    # Also check 400/60 top-3 fact hits for direct comparison
    top3_fact_hits_400 = 0
    for _, row in eval_df[eval_df["expected_file"] != ""].iterrows():
        ret_400 = rag_400.retrieve(row["question"], k=3)
        if row["expected_fact"].lower() in " ".join(r["text"] for r in ret_400).lower():
            top3_fact_hits_400 += 1

    return {
        "chunks_400_60": {
            "total_chunks": sum(rag_400.chunk_counts_by_file.values()),
            "by_file": rag_400.chunk_counts_by_file,
        },
        "retrieval_400_60": {
            "hit_at_3": f"{hit_at_3_count} of {len(answerable_sims)}",
            "top1_correct": f"{top1_correct_count} of {len(answerable_sims)}",
            "answerable_top1_sim_range": [round(min_ans, 4), round(max(answerable_sims), 4)],
            "answerable_top1_sim_mean": round(sum(answerable_sims) / len(answerable_sims), 4),
            "unanswerable_top1_sims": [round(s, 4) for s in unanswerable_sims],
            "keyword_baseline_top1_correct": f"{keyword_correct_count} of {len(answerable_sims)}",
            "calibrated_threshold": calibrated_threshold,
            "margin_width": round(min_ans - max_unans, 4),
        },
        "qa_400_60": {
            "grounded_fact_hits": f"{grounded_fact_hits} of {len(answerable_sims)}",
            "unanswerable_fallbacks": f"{unanswerable_fallbacks} of {len(unanswerable_sims)}",
            "top3_fact_hits": f"{top3_fact_hits_400} of {len(answerable_sims)}",
            "sample_ungrounded_answer": rag_rows[0]["ungrounded_answer"],
        },
        "chunks_200_30": {
            "total_chunks": sum(rag_200.chunk_counts_by_file.values()),
            "by_file": rag_200.chunk_counts_by_file,
            "top3_fact_hits": f"{top3_fact_hits_200} of {len(answerable_sims)}",
            "grounded_fact_hits": f"{grounded_fact_hits_200} of {len(answerable_sims)}",
        },
    }
