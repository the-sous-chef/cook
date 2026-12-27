"""LiteRT-LM adapter for Cook's text_chat.py."""

import litert_lm as lm


def generate(chat, emit):
    messages = [m.model_dump(exclude_none=True) for m in chat.messages]
    for message in messages:
        if message["role"] == "developer":
            message["role"] = "system"
        if isinstance(message["content"], str):
            message["content"] = [{"type": "text", "text": message["content"]}]
    prompt = messages.pop()
    if prompt["role"] != "user":
        raise InvalidChat("Expected a final user message")
    if chat.top_k == 0:
        raise InvalidChat("LiteRT-LM requires a positive top_k")
    thinking = chat.reasoning_effort != "none"
    sampler = lm.SamplerConfig(
        temperature=chat.temperature, top_k=chat.top_k, top_p=chat.top_p
    )
    try:
        with model.create_conversation(
            messages=messages,
            thinking_config=lm.ThinkingConfig(
                enable_thinking=thinking, thinking_token_budget=-1 if thinking else 0
            ),
            sampler_config=sampler,
            automatic_tool_calling=False,
            allow_file_paths=False,
        ) as conversation:
            rendered = conversation.render_message_to_string(prompt)
            remaining = context - conversation.token_count - len(model.tokenize(rendered))
            limit = chat.max_completion_tokens or chat.max_tokens or remaining
            if not 0 < limit <= remaining:
                raise InvalidChat(f"Prompt and completion exceed {context} tokens")
            finish = "length"
            try:
                for chunk in conversation.send_message_stream(prompt, max_output_tokens=limit):
                    if chunk.finish_reason:
                        finish = "length" if chunk.finish_reason == "max_tokens" else "stop"
                    for text in chunk.channels.values():
                        emit("reasoning_content", text)
                    for part in chunk.contents:
                        if isinstance(part, lm.Content.Text):
                            emit("content", part.text)
            except (ConnectionError, TimeoutError):
                conversation.cancel_process()
                raise
            info = conversation.get_benchmark_info()
            generated = info.last_decode_token_count
            # Some LiteRT-LM executors report "stop" even at the output cap.
            if generated >= limit:
                finish = "length"
            total = max(conversation.token_count, info.last_prefill_token_count + generated)
            return finish, {
                "prompt_tokens": total - generated,
                "completion_tokens": generated,
                "total_tokens": total,
            }
    except lm.LiteRtLmError as exc:
        if exc.status_code in (lm.StatusCode.INVALID_ARGUMENT, lm.StatusCode.OUT_OF_RANGE):
            raise InvalidChat("Invalid messages or context length for LiteRT-LM") from exc
        raise


engine_name = "LiteRT-LM"
print("Loading LiteRT-LM")
with lm.Engine(
    model_path=snapshot,
    backend=lm.Backend.GPU(),
    max_num_tokens=context,
    # Avoid a second on-disk copy of the compiled weights.
    cache_dir=":nocache",
    enable_benchmark=True,
) as model:
    serve()
