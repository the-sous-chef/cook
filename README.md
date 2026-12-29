# Cook

Cook runs AI models from cookbooks and serves them through a local
HTTP API and CLI. Clients can use its OpenAI and Anthropic endpoints or pass
a prompt to `cook up` and capture the answer. Cook prepares missing dependencies
and reuses model files and inference runtimes.

Cook runs local text models on Apple Silicon and has experimental support for
NVIDIA Blackwell on Linux. Build it with Rust and Cargo using `cargo build --locked`.

| Model | Engine | Requirements | Model download |
| --- | --- | --- | --- |
| [`lfm3`](cookbooks/models/lfm3/lfm3.toml) | vLLM-Metal | macOS 15 or later and `uv` on your `PATH` | About 1 GB |
| [`qwen3`](cookbooks/models/qwen3/qwen3.toml) | [llama.cpp b13468](https://github.com/ggml-org/llama.cpp/releases/tag/b13468) | macOS 13.3 or later | 639 MB |
| [`qwen4-splash`](cookbooks/models/qwen4/qwen4-splash.toml) | [Splash 1.8.2](https://github.com/incoai/splash/releases/tag/1.8.2) | Apple M3 or newer and macOS 26.4 or later | About 33 GB including the DFlash2 draft |
| [`qwen4-mlx`](cookbooks/models/qwen4/qwen4-mlx.toml) | [MLX-VLM 0.8.6](https://pypi.org/project/mlx-vlm/0.8.6/) | Apple Silicon, macOS 15 or later and `uv` on your `PATH` | 32.2 GB |
| [`qwen4-unsloth`](cookbooks/models/qwen4/qwen4-unsloth.toml) | [llama.cpp](docs/cookbook-fields.md#llamacpp-settings) with split GGUF | Apple Silicon, macOS 13.3 or later | 35.2 GB |
| [`qwen4-litert-q2`](cookbooks/models/qwen4/qwen4-litert-q2.toml) | [LiteRT-LM](docs/cookbook-fields.md#litert-lm-settings) Q2, experimental | Apple Silicon, macOS 12 or later and `uv` | 22 GB |
| [`qwen4-litert-q3`](cookbooks/models/qwen4/qwen4-litert-q3.toml) | [LiteRT-LM](docs/cookbook-fields.md#litert-lm-settings) Q3, experimental | Apple Silicon, macOS 12 or later and `uv` | 26.8 GB |
| [`qwen4-basalt`](cookbooks/models/qwen4/qwen4-basalt.toml) | [Basalt 0.10.0](https://github.com/jesdga95/basalt/releases/tag/v0.10.0) | [Linux with Blackwell SM 120 or 121](docs/cookbook-fields.md#basalt-settings), cuBLAS 13, SSD and `uv` | 34.4 GB |

Cook estimates minimum RAM for the Mac recipes from the weights and a
[buffer for the configured context](docs/cookbook-fields.md#hardware-requirements).
If the machine has less RAM, `cook up` warns and continues. Use
`cook up qwen4 --quiet` or `cook up qwen4 -q` to silence the warning.
`cook models --json` shows the estimates for downloaded models.

Given a model name, `cook pull` and `cook up` send a [hardware profile](docs/cookbook.md#custom-recipe-sources)
to cookup.sh to find a compatible recipe. For `qwen4`, the registry tries
Splash first on Mac, then MLX-VLM. On supported Linux Blackwell machines
it selects Basalt. Cook checks the selection locally before downloading.
Use a full recipe name such as `qwen4-mlx` to require a specific engine.

Cook checks the registry on every named pull and load, even with cached weights
or a local recipe of the same name. To try a trusted development registry, run
`cook pull qwen4 --url http://127.0.0.1:8000 --insecure`.
Repeat both flags for `cook up`.

On first use, `cook run qwen4` (an alias for `cook up qwen4`) installs the
recommended cookbook. Later runs keep using that version. If the registry
offers a new version or changes the default engine, Cook explains the change
on stderr and continues without prompting.

Run `cook pull qwen4` to [apply the update](docs/cookbook.md#cookbook-updates).
Cook reuses unchanged weights. A running model can finish its requests
and the next `run` or `up` switches to the update when the model is idle.
After a successful update, Cook removes replaced weights, drafts and engine
runtimes once no installed model or active job needs them. Cook keeps
earlier cookbook versions.

The model recipes follow the [reviewed engine release](docs/cookbook.md#runtime-pins)
with `latest`. Compatible recipes share one installation. For example,
Qwen3 and Qwen4 Unsloth use the same llama.cpp build on a Mac. Compare
`engine_version` and `runtime_key` in `cook models --json`.

To [test a local cookbook](docs/cookbook.md#run-a-local-cookbook), pass the
model file directly to `cook up`. Cook skips the registry, downloads any
missing weights and starts the model. The filename supplies the model name.

```sh
cook up ~/drafts/my-model.toml "Say hello"
cook down my-model
```

## Load a model or generate text

```sh
cook up lfm3              # Load the model for API requests
cook up lfm3 "Say hello"  # Load if needed and print one answer
```

`cook up` starts Cook if needed, downloads missing model files, prepares the
runtime, and waits for the model to be ready. Without a prompt it prints the
API endpoint and exits. With a prompt it prints one answer and exits. Both
forms leave the model loaded for later requests.

Load another model with `cook up`. Models that fit together share the same
gateway. Set the request's `model` field to the recipe name.

```sh
cook up lfm3
cook up qwen3 "Say hello" --thinking false
cook up qwen4 "Say hello" --thinking false
cook models --json
cook down lfm3
```

Cook tries to start the model first. If the engine reports a memory shortage
during startup and the model appears to fit on this Mac, Cook unloads the
least recently used idle model and retries. It repeats one model at a time
until startup succeeds or there are no idle models left. Active requests
and streams stay connected. Unloading leaves the files cached.

For this retry decision, Cook compares the combined size of the model and
draft snapshots with installed RAM. The estimate can differ from actual
memory use.

For [private or gated Hugging Face models](docs/cookbook.md#model-acquisition),
run `hf auth login` or set `HF_TOKEN` in the shell running `cook pull` or
`cook up`. The next download uses the current login without restarting Cook.

`cook pull qwen3` downloads a single Qwen3-0.6B GGUF. On first use,
Cook installs the verified llama.cpp release in its own cache. To use
another GGUF, see [llama.cpp settings](docs/cookbook-fields.md#llamacpp-settings).

`cook pull qwen4-splash` downloads the 4-bit Qwen4-35B-A3B model and its draft
without installing Splash. On the first `up`, Cook installs the verified
Splash release in its own cache. The package includes Python.

To run Qwen4 directly with MLX, use `cook up qwen4-mlx "Say hello" --thinking false`.
If Splash is already serving Qwen4, run `cook down qwen4` first to free memory.
The [MLX-VLM recipe](docs/cookbook-fields.md#mlx-vlm-settings) reuses the
same cached 4-bit weights and skips the draft. It serves text chat through
`/v1/chat/completions`, including streaming, with a 32,768-token context.

For a smaller memory footprint on Apple Silicon, try
`cook up qwen4-litert-q2 "Say hello" --thinking false` on a 16 GB Mac
or `cook up qwen4-litert-q3 "Say hello" --thinking false` on a 24 GB Mac.
These are [upstream sizing suggestions](https://huggingface.co/blog/litert-community/qwen4-16gb-24gb-litertlm).
The 24 GB test used a simulated memory budget. LiteRT-LM reads a lookup
table from disk as needed. Each recipe downloads its own file.

On a Linux RTX 5090 or DGX Spark, try `cook up qwen4-basalt "Say hello"`.
This loads the [NVFP4 pack](https://huggingface.co/jesdga/Qwen4-35B-A3B-Basalt)
with an 8,192-token context. Hardware validation is pending.

Use `-` as the prompt to read UTF-8 text from stdin until EOF.

```sh
printf 'Say hello' | cook up lfm3 -
cook up lfm3 - < prompt.txt > response.txt
```

LFM3 enables thinking by default. Use `cook up lfm3 "Say hello" --thinking false`
to turn it off for one request or `--thinking true` to enable it explicitly.
The flag requires a prompt. See [thinking](docs/cookbook.md#thinking) for API usage.

### Using prompts in scripts

- Cook reads stdin only for `-`. Empty or whitespace-only prompts fail before loading the model.
- `up` never asks questions, opens a chat session, or keeps conversation history.
- On success, stdout contains only the generated text, with a final newline
  added if needed. The response is buffered until generation succeeds.
- A prompt suppresses the readiness message. Errors and notices go to stderr.
  Input, startup, and inference failures return a nonzero exit code and leave
  stdout empty.
- Cook and the model stay running after the command exits, until the idle
  timeout expires. Use `cook down lfm3` to unload the model or `cook stop` to
  stop the server immediately.

Cook generates text.

## Serve API clients

Start the server without loading a model:

```sh
cook start
```

Load a model for API requests without generating a response:

```sh
cook up lfm3
```

`up` starts Cook automatically if needed and returns when the model is ready.
Cook listens only on loopback and requires no API key. Any process on the
machine, including one running under another user account, can list models
and send inference requests.

```sh
curl http://127.0.0.1:3500/v1/models
```

OpenAI clients use `http://127.0.0.1:3500/v1`. Anthropic clients use
`http://127.0.0.1:3500`. Use the loaded recipe name, such as `qwen3`. If your SDK requires an
API key, use a placeholder such as `local`. See
[API examples and routes](docs/cookbook.md#local-api).

## Idle timeout

Cook shuts down its server and model processes after **five minutes of
inactivity** by default. The idle timer starts after model setup and restarts
when the last active request finishes, including streamed responses. Health
checks and model listings do not keep Cook running. Cached files remain on disk.

Set the timeout when starting or reusing a server:

```sh
cook up lfm3 "Say hello" --ttl 10m
cook up lfm3 --ttl 1h
cook start --ttl 0                 # Keep running until explicitly stopped
```

`start` and both forms of `up` support `--ttl`. Values are whole seconds or use
an `s`, `m`, or `h` suffix; `0` disables expiry. An explicit
value changes the running server's timeout. Omitting it preserves an existing
server's setting; a new server defaults to `5m`.

API clients can set the same timeout with an `X-Cook-TTL: 10m` header on an
inference request. The most recent explicit setting applies to
the whole server until changed or restarted. The header is consumed by Cook
and is not forwarded to the inference engine. See the
[client example](docs/cookbook.md#idle-timeout).

## Manage models

```sh
cook pull lfm3      # Download model files without loading inference
cook models         # List local models, live status and uptime
cook models --json  # Return the full catalog as JSON
cook down lfm3      # Unload the model and keep the API running
cook rm lfm3        # Stop the model and delete its local files
cook stop           # Stop Cook and all model work
```

`cook models` shows the first 12 digits of the [recipe version](docs/cookbook.md#recipe-versions)
under `VERSION`. Use `cook up <name>@<version>` or `cook pull <name>@<version>`
to request a specific recipe version. The JSON output includes the
full `recipe_version` and resolved `recipe_id`.

The table shows the main model's parameter size under `PARAMS` (for
example, `1.7B`) and the total size of its downloaded files under `SIZE`.
The `WEIGHTS` column shows the provider. In terminals that support
hyperlinks, click `huggingface` to open the downloaded revision.
Each local model appears as `starting`, `idle`, `busy`, or
`stopped`. Idle and busy models are ready to serve requests. Only idle
models can be evicted. Uptime starts when a model becomes ready, and the
shared API address appears below the table.

Run `cook pull lfm3` in another terminal to follow the same download.
Ctrl+C disconnects your terminal. When the last pull client leaves, Cook
stops the transfer and keeps the partial weights. Run the same `cook pull`
or `cook up` again to resume, even after restarting Cook. Cook retries
temporary network failures automatically and checks each downloaded weight
against the pinned Hugging Face revision’s SHA-256 before using it.

Cook keeps weights and Hugging Face metadata together under `COOK_HOME/models`,
separate from the Hugging Face cache used by other apps. Stopping Cook keeps
these files on disk.

Routine changes finish quietly. Cook shows temporary progress in an interactive
terminal and reports when the requested state already holds. `cook up lfm3`
prints the endpoint when the model is ready. Use `cook start --foreground`
to keep the server in the terminal and see where it is listening.

`cook remove lfm3` (or `cook rm lfm3`) stops the model, removes its catalog
entry and logs, and deletes its weights, metadata and Cook-managed runtime
once no other model or job uses them. Cook keeps the recipes.

`cook search` is unavailable in this build.

Browse [model recipes](cookbooks/models/) and [engine definitions](cookbooks/engines/).
The [cookbook guide](docs/cookbook.md) explains how to configure a recipe.
The [field reference](docs/cookbook-fields.md) explains each field and its default value.

### Read logs

```sh
cook logs                # Cook server output
cook logs lfm3           # Downloads, setup and engine output for LFM3
cook logs -f             # Follow the server log
cook logs qwen4 -f       # Follow Qwen4
cook logs lfm3 --json    # Structured errors, one JSON object per line
```

Cook keeps up to 10 MB per file and three backups for each server, model
and structured error log.
`cook logs` prints the retained output oldest first, even after the server
stops. Add `--follow` (`-f`) to keep reading across rotations until Ctrl+C.
Use `--json` with either the server or a model to read structured errors.
