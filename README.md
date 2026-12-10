# Cook

Cook serves local AI models through an authenticated HTTP API and a one-shot
CLI. Clients can use its OpenAI and Anthropic endpoints or capture the output
of `cook run`. Cook prepares missing dependencies and reuses model files and
inference runtimes.

The current implementation supports the `lfm3` text model on Apple Silicon
with macOS 15 or later. It requires Rust with Cargo and `uv` on your `PATH`.

## Generate text

```sh
cook run lfm3 "Say hello"
```

Or supply a UTF-8 prompt through stdin:

```sh
printf 'Say hello' | cook run lfm3
cook run lfm3 < prompt.txt > response.txt
```

`run` starts Cook if needed, downloads missing model files, prepares the runtime,
and waits for the model to be ready. It sends one inference request, writes the
generated text, and exits. Later calls reuse the loaded model.

The CLI contract for clients and scripts is:

- A prompt argument takes precedence over stdin. Without an argument, Cook
  reads stdin to EOF. Missing or blank input fails before loading the model.
- `run` never asks questions, opens a chat session, or keeps conversation history.
- On success, stdout contains only the generated text, with a final newline
  added if needed. The response is buffered until generation succeeds.
- Status, log locations, and errors go to stderr. Input, startup, and inference
  failures return a nonzero exit code and leave stdout empty.
- Cook and the model stay running after the command exits. Use `cook stop lfm3`
  to unload the model or `cook stop` to stop the server as well.

Cook generates text.

## Serve API clients

Start the server without loading a model:

```sh
cook start
```

Load a model for API requests without generating a response:

```sh
cook load lfm3
```

`load` starts Cook automatically if needed and returns when the model is ready.
The default API address is `http://127.0.0.1:3500`. The generated API key is in
`~/Library/Application Support/Cook/api-key`, or `COOK_HOME/api-key` when set.
Clients use that key as a Bearer token or `x-api-key`.

OpenAI clients use `http://127.0.0.1:3500/v1`; Anthropic clients use
`http://127.0.0.1:3500`. The model name is `lfm3`. See
[API examples and routes](docs/cookbook.md#local-api).

## Manage models

```sh
cook pull lfm3      # Download model files without loading inference
cook models         # Show cached and loaded models
cook models --json  # Return the full catalog as JSON
cook stop lfm3      # Unload the model and keep the API running
cook stop           # Stop Cook and all model work
```

Cached model files and runtimes remain on disk after stopping Cook.
