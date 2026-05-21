import os

_model = None
_tokenizer = None
_is_encoder_decoder = None


def _load_model():
    global _model, _tokenizer, _is_encoder_decoder

    if _model is not None and _tokenizer is not None and _is_encoder_decoder is not None:
        return _model, _tokenizer, _is_encoder_decoder

    # Default to FLAN-T5 small (CPU-friendly and fast enough for local use).
    model_id = os.getenv("LOCAL_LLM_MODEL", "google/flan-t5-small")

    try:
        import torch
        from transformers import AutoConfig, AutoTokenizer
        from transformers import AutoModelForCausalLM, AutoModelForSeq2SeqLM

        config = AutoConfig.from_pretrained(model_id)
        _is_encoder_decoder = bool(getattr(config, "is_encoder_decoder", False))

        _tokenizer = AutoTokenizer.from_pretrained(model_id)

        if _is_encoder_decoder:
            _model = AutoModelForSeq2SeqLM.from_pretrained(model_id)
        else:
            _model = AutoModelForCausalLM.from_pretrained(model_id)

        _model.eval()
        return _model, _tokenizer, _is_encoder_decoder
    except Exception as exc:
        raise RuntimeError(
            "Local LLM requires Python packages 'transformers' and 'torch' (and enough RAM/CPU). "
            f"Failed to load {model_id}: {exc}"
        )


def generate_answer(question: str, context: str) -> str | None:
    model, tokenizer, is_encoder_decoder = _load_model()

    prompt = (
        "You are an assistant answering questions about a podcast transcript. "
        "Answer strictly using the provided context. If the context is insufficient, say you don't know.\n\n"
        f"Context:\n{context}\n\n"
        f"Question: {question}\n"
        "Answer:"
    )

    max_new_tokens = int(os.getenv("LOCAL_LLM_MAX_NEW_TOKENS", "256"))

    # Keep input lengths conservative for CPU usage.
    max_input_tokens = int(os.getenv("LOCAL_LLM_MAX_INPUT_TOKENS", "512"))

    if is_encoder_decoder:
        inputs = tokenizer(
            prompt,
            return_tensors="pt",
            truncation=True,
            max_length=max_input_tokens,
        )
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
        )
        text = tokenizer.decode(outputs[0], skip_special_tokens=True)
        return (text or "").strip() or None

    # Causal models (Phi-2, Mistral, LLaMA variants).
    inputs = tokenizer(
        prompt,
        return_tensors="pt",
        truncation=True,
        max_length=max_input_tokens,
    )

    outputs = model.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        pad_token_id=getattr(tokenizer, "eos_token_id", None),
    )

    full = tokenizer.decode(outputs[0], skip_special_tokens=True)
    if not full:
        return None

    # Best-effort to strip the prompt from the generated text.
    if full.startswith(prompt):
        full = full[len(prompt) :]

    return full.strip() or None
