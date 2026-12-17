"""
One place that builds a chat prompt.

Training and serving must see byte-identical prompts. They didn't: `encode_example`
called `apply_chat_template` without `enable_thinking`, while `CachedEngine.chat_prompt`
passed `enable_thinking=False`. The two render different strings:

    without:  '<bos><|turn>system\\n<|think|>\\n<turn|>\\n<|turn>user\\n...<|turn>model\\n'
    with:     '<bos><|turn>user\\n...<|turn>model\\n'

A model fine-tuned on one prefix and served another begins generation from an
out-of-distribution state. Lesson 55's post-mortem traced a collapsed adapter to
exactly this.

The fix isn't to change both call sites correctly — it's to make them the same
call. Anything that needs a chat prompt goes through `build_prompt`, or
`build_conversation_prompt` for tool conversations.
"""

from __future__ import annotations

# Thinking is disabled: this checkpoint otherwise emits '<|channel>' followed by
# a reasoning block, which is not what a chat interface wants to show and is not
# what the training targets contain.
ENABLE_THINKING = False


def build_prompt(tokenizer, user_message: str) -> str:
    # The single definition of "what a user turn looks like" for this project.
    messages = [{"role": "user", "content": user_message}]

    if ENABLE_THINKING:
        return tokenizer.apply_chat_template(
            messages, add_generation_prompt=True, tokenize=False
        )
    try:
        return tokenizer.apply_chat_template(
            messages,
            add_generation_prompt=True,
            tokenize=False,
            enable_thinking=False,
        )
    except TypeError:
        # Older tokenizers do not accept the flag; fall back to the plain call.
        return tokenizer.apply_chat_template(
            messages, add_generation_prompt=True, tokenize=False
        )


def build_conversation_prompt(
    tokenizer,
    messages: list[dict],
    tools: list[dict] | None = None,
    *,
    add_generation_prompt: bool = False,
) -> str:
    """Render a tool conversation with the same thinking setting as serving."""
    options = {
        "tools": tools or None,
        "tokenize": False,
        "add_generation_prompt": add_generation_prompt,
    }
    try:
        return tokenizer.apply_chat_template(
            messages,
            enable_thinking=ENABLE_THINKING,
            **options,
        )
    except TypeError:
        return tokenizer.apply_chat_template(messages, **options)
