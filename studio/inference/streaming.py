from __future__ import annotations

from collections.abc import Iterator

def stream_tokens(
    engine,
    prompt: str,
    max_tokens: int = 64,
    temperature: float = 0.0,
    stop: tuple[str, ...] = (),
    use_chat_template: bool = True,
) -> Iterator[str]:
    # Yield generated text chunk by chunk, stopping at eos or a stop string.
    text_prompt = engine.chat_prompt(prompt) if use_chat_template else prompt
    ids = engine.encode(text_prompt)
    prompt_len = len(ids)
    emitted = ""

    for _ in range(max_tokens):
        token = engine.next_token(ids, temperature)
        ids.append(token)

        if token == engine.tokenizer.eos_token_id:
            return
        
        decoded = engine.decode(ids[prompt_len:])

        for marker in stop:
            hit = decoded.find(marker)
            if hit >= 0:
                if hit > len(emitted):
                    yield decoded[len(emitted):hit]
                return
        
        if len(decoded) > len(emitted):
            chunk = decoded[len(emitted):]
            emitted = decoded
            yield chunk

    