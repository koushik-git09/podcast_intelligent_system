import numpy as np
import os
import re

from db import chunks_collection

_model = None


def _get_model():
    global _model

    if _model is None:
        from sentence_transformers import SentenceTransformer

        _model = SentenceTransformer("all-MiniLM-L6-v2")

    return _model


def _count_words(text: str) -> int:
    return len(re.findall(r"\S+", text or ""))


def _split_text_by_words(text: str, max_words: int) -> list[str]:
    words = re.findall(r"\S+", text or "")
    if not words:
        return []
    if len(words) <= max_words:
        return [" ".join(words)]
    parts: list[str] = []
    for i in range(0, len(words), max_words):
        parts.append(" ".join(words[i : i + max_words]))
    return parts


def _chunk_transcript(utterances, max_words: int = 220, overlap_words: int = 40):
    chunks: list[dict] = []

    buffer_parts: list[str] = []
    buffer_words = 0
    speaker_set: set[str] = set()

    for utt in utterances or []:
        raw_text = (utt.get("text") or "").strip()
        if not raw_text:
            continue

        speaker = (utt.get("speaker") or "UNKNOWN").strip() or "UNKNOWN"
        line = f"{speaker}: {raw_text}" if speaker != "UNKNOWN" else raw_text

        # If an individual utterance is too large, split it.
        for part in _split_text_by_words(line, max_words=max_words):
            part_words = _count_words(part)
            if buffer_parts and (buffer_words + part_words) > max_words:
                chunk_text = "\n".join(buffer_parts).strip()
                if chunk_text:
                    chunks.append(
                        {
                            "text": chunk_text,
                            "speakers": sorted(speaker_set) if speaker_set else [],
                        }
                    )

                if overlap_words and chunk_text:
                    tail_words = re.findall(r"\S+", chunk_text)[-overlap_words:]
                    tail = " ".join(tail_words).strip()
                    buffer_parts = [tail] if tail else []
                    buffer_words = _count_words(tail)
                else:
                    buffer_parts = []
                    buffer_words = 0

                speaker_set = set()

            buffer_parts.append(part)
            buffer_words += part_words
            speaker_set.add(speaker)

    final_text = "\n".join(buffer_parts).strip()
    if final_text:
        chunks.append(
            {
                "text": final_text,
                "speakers": sorted(speaker_set) if speaker_set else [],
            }
        )

    return chunks


def generate_embeddings(podcast_id, utterances):
    model = _get_model()

    chunks_collection.delete_many({"podcast_id": podcast_id})
    transcript_chunks = _chunk_transcript(
        utterances,
        max_words=int(os.getenv("CHUNK_MAX_WORDS", "220")),
        overlap_words=int(os.getenv("CHUNK_OVERLAP_WORDS", "40")),
    )

    for idx, chunk in enumerate(transcript_chunks):
        embedding = model.encode(chunk["text"]).tolist()

        chunks_collection.insert_one(
            {
                "podcast_id": podcast_id,
                "chunk_index": idx,
                "text": chunk["text"],
                "speakers": chunk.get("speakers", []),
                "embedding": embedding,
            }
        )

def cosine_similarity(a, b):
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))


def _llm_generate_answer(question: str, context: str) -> str | None:
    use_local = os.getenv("USE_LOCAL_LLM", "").strip().lower() in {"1", "true", "yes"}
    local_model_id = os.getenv("LOCAL_LLM_MODEL")

    # Local-first when explicitly enabled.
    if use_local or local_model_id:
        try:
            from llm_service import generate_answer

            local_answer = generate_answer(question=question, context=context)
            return (local_answer or "").strip() or None
        except Exception as exc:
            print(f"Local LLM unavailable: {exc}")
            # Continue to other strategies.

    use_hosted = os.getenv("USE_HOSTED_LLM", "").strip().lower() in {"1", "true", "yes"}

    token = os.getenv("HF_TOKEN")
    model_id = os.getenv("HF_LLM_MODEL", "HuggingFaceH4/zephyr-7b-beta")
    if use_hosted and token:
        try:
            from huggingface_hub import InferenceClient

            client = InferenceClient(model=model_id, token=token)
            prompt = (
                "You are an assistant answering questions about a podcast transcript. "
                "Answer strictly using the provided context. If the context is insufficient, say you don't know.\n\n"
                f"Context:\n{context}\n\n"
                f"Question: {question}\n"
                "Answer:"
            )

            text = client.text_generation(
                prompt,
                max_new_tokens=256,
                temperature=0.2,
                top_p=0.9,
                return_full_text=False,
            )
            hosted = (text or "").strip()
            if hosted:
                return hosted
        except Exception as exc:
            print(f"Hosted LLM generation unavailable, will try local fallback: {exc}")

    # Local LLM: automatic fallback when hosted inference is disabled/unavailable.
    if use_local or local_model_id or os.getenv("AUTO_LOCAL_LLM_FALLBACK", "true").strip().lower() in {"1", "true", "yes"}:
        try:
            from llm_service import generate_answer

            local_answer = generate_answer(question=question, context=context)
            return (local_answer or "").strip() or None
        except Exception as exc:
            print(f"Local LLM unavailable: {exc}")
            return None

    return None


def answer_question(podcast_id, question):
    model = _get_model()

    question_embedding = model.encode(question)

    chunks = list(chunks_collection.find({"podcast_id": podcast_id}))

    scores = []

    for chunk in chunks:
        sim = cosine_similarity(question_embedding, chunk["embedding"])
        scores.append((sim, chunk["text"]))

    scores.sort(reverse=True)

    top_k = int(os.getenv("RETRIEVAL_TOP_K", "5"))
    top_context = "\n\n".join([s[1] for s in scores[:top_k]])

    llm_answer = _llm_generate_answer(question=question, context=top_context)
    if llm_answer:
        return llm_answer

    return f"Based on podcast context:\n{top_context}"
