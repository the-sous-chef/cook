"""MLX-VLM adapter for Cook's text_chat.py."""

from contextlib import closing

import mlx.core as mx
from jinja2 import TemplateError
from mlx_vlm import load, stream_generate


def generate(chat, emit):
    effort = "off" if chat.reasoning_effort == "none" else chat.reasoning_effort
    try:
        ids = tokenizer.apply_chat_template(
            [m.model_dump(exclude_none=True) for m in chat.messages],
            add_generation_prompt=True,
            reasoning_effort=effort,
            tokenize=True,
            return_dict=False,
        )
    except (TemplateError, ValueError) as exc:
        raise InvalidChat("Invalid chat messages") from exc

    # Generate from the exact token sequence used to check the context.
    remaining = context - len(ids)
    limit = chat.max_completion_tokens or chat.max_tokens or remaining
    if not 0 < limit <= remaining:
        raise InvalidChat(f"Prompt and completion exceed {context} tokens")
    results = stream_generate(
        model,
        processor,
        prompt="",
        input_ids=mx.array([ids]),
        max_tokens=limit,
        temperature=chat.temperature,
        top_p=chat.top_p,
        top_k=chat.top_k,
    )
    thinking = chat.reasoning_effort != "none"
    with closing(results):
        for result in results:
            # Qwen4 opens the reasoning block in the template and ends it
            # with a single special token, including when streaming.
            text = result.text
            if thinking:
                before, end, text = text.partition("</think>")
                emit("reasoning_content", before)
                thinking = not end
            emit("content", text)
    return result.finish_reason, {
        "prompt_tokens": result.prompt_tokens,
        "completion_tokens": result.generation_tokens,
        "total_tokens": result.total_tokens,
    }


engine_name = "MLX-VLM"
print("Loading MLX-VLM")
model, processor = load(snapshot, trust_remote_code=False)
tokenizer = getattr(processor, "tokenizer", processor)
serve()
