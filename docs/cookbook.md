# Cookbook entries

The [cookbook field reference](cookbook-fields.md) explains each field.
It also shows [how to change a server setting](cookbook-fields.md#change-a-server-setting).

`cook start` starts the Rust server at `http://127.0.0.1:3500` without selecting,
downloading, or loading a model. Use `cook pull lfm3` to acquire model files only,
or `cook up lfm3` to acquire files, prepare the runtime, and load inference.
Add a prompt with `cook up lfm3 "Say hello"` to generate one text response.
Use `cook up lfm3 -` to read the prompt from stdin. These model commands
start Cook automatically if needed.
`cook down lfm3` unloads inference; `cook stop` stops the server and all model work.

Cook separates [model recipes](../cookbooks/models/) from shared
[engine definitions](../cookbooks/engines/). The LFM3 recipe names its engine
with `extends = "vllm-metal.toml"`. Cook looks up that filename in `engines/`.

```text
cookbooks/
├── engines/
│   ├── basalt.toml
│   ├── litert-lm.toml
│   ├── llama.cpp.toml
│   ├── mlx-vlm.toml
│   ├── splash.toml
│   └── vllm-metal.toml
└── models/
    ├── lfm3/
    │   └── lfm3.toml
    ├── qwen3/
    │   └── qwen3.toml
    └── qwen4/
        ├── qwen4-basalt.toml
        ├── qwen4-litert-q2.toml
        ├── qwen4-litert-q3.toml
        ├── qwen4-mlx.toml
        ├── qwen4-splash.toml
        └── qwen4-unsloth.toml
```

The directory gives the model ID. The filename without `.toml` gives the
recipe ID. It must equal the model ID or start with that ID followed by a
hyphen and a variant name. Each recipe ID must be unique across groups.
The Hugging Face repository stays in `model.id`.

`cook up qwen4` asks cookup.sh to choose a recipe for this machine.
Use `cook up qwen4-splash` to require Splash. Use the name you started
for API requests and `cook down`. The [Unsloth recipe](cookbook-fields.md#llamacpp-settings)
is an opt-in example in the same group.

The [Qwen3 recipe](../cookbooks/models/qwen3/qwen3.toml) extends
[`llama.cpp.toml`](../cookbooks/engines/llama.cpp.toml). Its `model.file`
selects the Q8_0 version of [Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B-GGUF).
See [llama.cpp settings](cookbook-fields.md#llamacpp-settings) for a minimal recipe.

The [Qwen4 recipe](../cookbooks/models/qwen4/qwen4-splash.toml) extends
[`splash.toml`](../cookbooks/engines/splash.toml). The parent pins the
reviewed [Splash release](https://github.com/incoai/splash/releases/tag/1.8.2)
and its SHA-256 hash. The recipe selects that version and declares the
[MLX target](https://huggingface.co/mlx-community/Qwen4-35B-A3B-4bit),
[DFlash2 draft](https://huggingface.co/incoai/Qwen4-35B-A3B-DFlash2) and
[serving context](cookbook-fields.md#splash-settings).

The [`qwen4-mlx` recipe](../cookbooks/models/qwen4/qwen4-mlx.toml) extends
[`mlx-vlm.toml`](../cookbooks/engines/mlx-vlm.toml). It shares the main
Qwen4 snapshot with Splash. It runs without a draft and supports
[text chat and streaming](cookbook-fields.md#mlx-vlm-settings).

The experimental [Q2](../cookbooks/models/qwen4/qwen4-litert-q2.toml) and
[Q3](../cookbooks/models/qwen4/qwen4-litert-q3.toml) recipes use
[LiteRT-LM on Metal](cookbook-fields.md#litert-lm-settings). Run
`cook up qwen4-litert-q2` or `cook up qwen4-litert-q3` to select one.

The experimental [Qwen4 Blackwell recipe](../cookbooks/models/qwen4/qwen4-basalt.toml)
extends [`basalt.toml`](../cookbooks/engines/basalt.toml). Use
`cook up qwen4-basalt` on a [supported Linux system](cookbook-fields.md#basalt-settings).

The vLLM-Metal files divide responsibilities as follows.

| Parent | Child |
| --- | --- |
| Engine identity, target and approved package sources | Model revision, metadata and resource requirements |
| Shared Python, wheel and PyTorch pins under `[tool.cook.runtime]` | `vllm-metal = "latest"` or a complete compatible set of pins |
| Optional server defaults | Context, memory use and reasoning parser |

The parent's `project.version` identifies the local uv project. The
Metal wheel version identifies the engine release.

## Recipe versions

Cook computes the version from the model TOML and the engine TOML named in
`extends`. This includes edits to local files. A change to a shared engine updates every
recipe that uses it. Restoring both files byte for byte restores the version.

1. Hash the exact bytes of each file with SHA-256, including comments and line endings.
2. Join the two 32-byte binary digests, model first and engine second.
3. Hash those 64 bytes with SHA-256. Prefix the lowercase hex result with `sha256:`.

Paths, aliases and Git commits are outside the hash. For example, `qwen4`
and `qwen4-splash` have the same version when both select Splash.
The weights have their own revision, so an edit to a server setting can
change the recipe version while reusing the cached weights.

`cook models` shows the first 12 hex digits under `VERSION`. To check a
version, append `@` and those digits to the name in `cook pull` or `cook up`,
for example `cook up qwen4-splash@6da974393566`. Cook accepts 12 to 64
lowercase hex digits or the full `recipe_version` from `cook models --json`.
Use the full value for reproducible scripts.

The registry can return an earlier published version. Cook checks the
returned recipe and stops before downloading weights if the version differs
from the pin. To load a different pin directly, stop the active model with
`cook down <name>` first.
Use the name alone for the API and `cook down`.

## Cookbook updates

The first `cook run qwen4` or `cook up qwen4` installs the registry's
recommended recipe for this machine. Each subsequent run checks the
recommendation against the installed recipe ID and full version for this
name and registry. A new Git commit alone does not trigger an update.
When either the recipe or its contents change, Cook keeps the installed
pair and writes a notice to stderr. For example, if the preferred engine
changes, you might see the following while the prompt runs as usual.

```text
The default engine for qwen4 changed from splash to mlx-vlm. Run 'cook pull qwen4' to get the latest changes.
```

`cook pull qwen4` takes the current compatible default. It downloads any
missing model or draft files and reuses verified files already on disk.
A failed pull leaves the previous selection in place. A successful pull
can change the recipe even when the weights stay the same. The next load
prepares the runtime. Use `cook pull qwen4-mlx` to update just that variant.
An explicit `@version` always requests the pin and leaves the unpinned
selection alone.

After saving the new selection, Cook checks the previous weights, draft
and engine runtime separately. It keeps anything another installed model
or registry selection uses. For example, switching Qwen4 from Splash to
MLX-VLM keeps the shared 4-bit weights and can remove the DFlash2 draft
and Splash runtime. If a job still needs those files, Cook checks again
when the job exits.

Cook compares exact runtime cache keys, so two models can share one
environment and two versions of the same engine can have separate ones.
Cook only removes directories under `COOK_HOME/runtimes` marked during
successful runtime preparation. It skips unmarked directories and unsafe
paths and logs cleanup failures. Shared package caches stay in place.

This cleanup applies to unpinned updates. A failed pull, a version pin or
a local cookbook run leaves the previous selection's files alone. Cook
retains earlier cookbook versions. Rolling back to a pin may require
downloading its weights or preparing its runtime again.

Pulling while a model is serving leaves its requests connected. When
`cook models` shows `update pending`, the next `cook run` or `cook up`
replaces the idle worker. If the worker is busy, retry after it finishes.

## Run a local cookbook

To try a draft, pass a model TOML file directly to `cook up`. For example,
from the Cook repository on Apple Silicon, copy a recipe and edit it in place.

```sh
cp -n cookbooks/models/qwen3/qwen3.toml ~/my-qwen.toml
cook up ~/my-qwen.toml "Say hello"
cook down my-qwen
```

Cook reads the file on each run, skips the registry and prepares missing
weights and dependencies. You can omit the prompt to serve the model.
Use the [filename stem](#local-cookbook-layout) for API requests, logs and
`cook down`. After editing a loaded recipe, stop the model and run the
same `cook up` command again.

Use an absolute path, a relative path such as `./draft.toml`, or just
`draft.toml` in the current directory. A bare name like `qwen3` still
queries the registry. `cook pull` accepts names only. You can't combine
a file path with `--url`.

For a file under `models/<group>/`, Cook looks for its `extends` file in
the adjacent `engines/` directory alongside `models/`. Otherwise it uses
the bundled engine definition. The usual engine checks apply. Running a
file leaves the registry cache unchanged.

## Custom recipe sources

For model names, `cook pull` and `cook up` query
`https://cookup.sh/api/v1/resolve` on each invocation, including named
variants, version pins and cached models.

To use a development registry, provide its base URL including any path prefix.

```sh
cook pull qwen3 --url http://127.0.0.1:8000 --insecure
cook up qwen3@5d8de5a0fbf3 "Say hello" --url http://127.0.0.1:8000 --insecure
```

**Only use a source you trust.** Both flags are required, even on localhost.
`--insecure` acknowledges that the source can choose different model files
and runtime settings. Anyone who can replace an HTTP response can change
the recipe and its hashes together. Prefer HTTPS and check a full version
pin obtained independently. HTTPS certificate verification stays enabled.

Cook posts to `<base>/api/v1/resolve`. Both commands send the exact name
from the command line in `model`, any version pin in `version`, the Cook
version and supported engines. The registry matches the name to a model
group or a specific recipe. The request includes OS, processor, GPU and driver
details, installed RAM, total dedicated VRAM and free model storage in bytes.
Apple unified memory counts once. Missing measurements remain unknown.
Available RAM and VRAM stay on the inference host, along with paths,
device identifiers and model-host credentials.

The URL must use HTTP or HTTPS and omit credentials, query parameters
and fragments. Cook refuses redirects and responses larger than 16 KiB.

The registry can select different variants for a model such as `qwen4`.
Use `qwen4-mlx` to require a specific recipe. Cook displays the selected
variant and reason on stderr. It checks the local platform on both commands.
Rejection, malformed data and incompatible selections stop the command
before any weights or runtimes download. RAM estimates remain advisory.

The JSON response contains the model group in `model`, the filename
stem in `recipe`, the 40-digit Git commit in `catalog_revision` and the
combined `version`. Cook checks the reported `engine_version` against the
release resolved from the files. Both `cookbook.model` and `cookbook.engine` contain
the exact `toml` string and its lowercase `sha256` hex digest. Cook and
its controller verify both files, the version and the usual engine
restrictions. The reported commit is metadata supplied by the source.

The custom source receives only the recipe request. Cook still gets
weights and runtimes from their respective hosts. Hugging Face tokens
stay out of the recipe request. Cook keeps the downloaded weights and
records the version in `cook models --json`. Repeat both flags for each
custom pull or load.

After a successful pull or load, Cook saves the verified pair by full version
under `recipes/` in the Cook home, separated by registry endpoint and model.
For an installed unpinned model, Cook allows one second for the registry
to answer the update check. If the server is unreachable
or returns 503, Cook checks the last unpinned selection for that name or the
unique local match for the requested pin. It rechecks the bytes, approved
sources, pin and machine before use. An explicit rejection, redirect or
invalid response never triggers fallback. A pin does not change the cached
default. To run offline, first use `up` while online so both the weights
and engine are available. `pull` prepares only the recipe and weights.

## Runtime pins

Use `latest` to follow the reviewed build in the paired engine file.
Omitting `[runtime]` has the same effect.

```toml
extends = "llama.cpp.toml"

[runtime]
llama-cpp = "latest"
```

Cook resolves the release for the host architecture from that pair.
It never searches upstream for a newer build. The exact engine file is
part of the recipe version, so a historical `@version` keeps its original
release. A named `run` or `up` reports changes. Use `pull` to adopt the new
pair. The next load installs the runtime only if needed.

For an explicit compatibility requirement, replace `latest` with the
exact reviewed version. A mismatch fails before installation. Native
archives and the MLX-VLM and LiteRT-LM projects must still match a
definition supported by the installed Cook build. Updating those protected
definitions requires an updated Cook binary.

The [vLLM-Metal parent](../cookbooks/engines/vllm-metal.toml) contains
the complete tested environment. A model can instead supply its own
complete combination in `[runtime]`, `[runtime.vllm]`,
`[runtime.vllm-metal]` and optionally `[runtime.pytorch]`. Cook rejects
mixing a selector with individual overrides. Each engine package
has a version, wheel basename, and SHA-256 hash. Cook constructs download URLs
under the parent's approved GitHub release origins. The child cannot supply
arbitrary source URLs, package names, commands, or Python modules.

The current handler accepts Python 3.12 or 3.13. Wheels must match the named
release, Apple Silicon target, and selected Python ABI; the engine parent's minimum
macOS version cannot be below the wheel requirements. Optional PyTorch pins
are limited to torch, torchvision, and torchaudio with `pypi` or `nightly-cpu`
index selection. The nightly index is explicit and unavailable to other
packages. Cook checks the installed vLLM and Metal versions against the
resolved pins before startup.

A different set of pins selects a different cached runtime without rebuilding
Cook. Recipe authors must choose a compatible, supported combination. If a
release changes the known CLI or plugin interfaces, the handler may need an
update; incompatible installations fail rather than falling back silently.

## Local cookbook layout

A standalone file such as `~/lfm3-small.toml` can live anywhere. Run
`cook up ~/lfm3-small.toml` and use `lfm3-small` as the model name.
A second file with a different name gets a separate catalog entry even
when the recipes share weights and a runtime.

To test changes to a shared engine definition, keep the catalog layout
and pass the model file directly. From the Cook checkout, for example,
`cook up ./cookbooks/models/lfm3/lfm3.toml` reads the matching
`cookbooks/engines/vllm-metal.toml`. A named `cook up lfm3` still uses
the registry regardless of the current directory or files under `COOK_HOME`.

Names start with a lowercase ASCII letter or digit and can contain up to 128
lowercase letters, digits, periods, hyphens, and underscores. Cook reserves
`controller` for its log and `vllm-metal`, `llama.cpp`, `mlx-vlm`, `litert-lm`,
`splash` and `basalt` for the engine definitions.

For vLLM-Metal, all server fields are optional. Cook uses the value in the model recipe
first. If the recipe omits the field, Cook checks `[tool.cook.server]`
in the local parent file. Cook validates `[tool.cook.runtime]` using the
same rules as explicit model pins. All other sections must match the
parent file that comes with Cook.

| Server setting | Accepted values |
| --- | --- |
| `max-model-len` | 1–262144 tokens |
| `max-num-seqs` | 1–128 sequences per step. Cook defaults to 1. |
| `gpu-memory-utilization` | Greater than 0 and at most 0.9 |
| `dtype` | Cook defaults to `auto`. This lets vLLM choose the number format. Other options are `float16` and `bfloat16`. |
| `reasoning-parser` | Built-in `qwen3` parser |
| `startup-timeout-secs` | Optional, 1–1800 seconds. Cook defaults to 1800 seconds. |

The LFM3 recipe sets the context and memory limits. If both files omit
either limit, vLLM selects that limit.

The startup timeout covers runtime preparation, model download, and the wait
for the engine to become ready. It also applies to a standalone `cook pull`.

## Hardware requirements

The parent sets platform requirements in `[tool.cook.target]`. Model
recipes set disk space and memory guidance in `[requirements]`. On a Mac,
Cook [estimates minimum RAM](cookbook-fields.md#estimating-minimum-ram)
from the selected weights and serving context. If RAM falls short, Cook
warns and continues.

Before launching an engine, the local server checks available RAM and,
when applicable, free VRAM on the selected GPU. If memory is tight, it
logs a warning and continues. Check `cook logs <model>` for details.
A pull or a request that reuses a running model skips this check.

For existing vLLM-Metal overrides, remove `runtime.minimum-macos` from
the model and use the current parent. Its `minimum-os` includes the minor version.

## Model metadata

The child declares catalog metadata under `[model.metadata]`. Cook reads it
locally; listing models does not contact models.dev or another metadata service.
The bundled LFM3 entry uses [models.dev's model facts](https://models.dev/models/liquid/lfm3-1.7b/)
and conservative declarations for the selected engine and recipe.

| Cookbook key | Meaning |
| --- | --- |
| `display-name`, `family`, `lab` | Human-readable name, model family, and originating lab. |
| `parameter-size` | Published size label for the main model, such as `"1.7B"`. Cook uses the embedded GGUF size label if the recipe omits this field. |
| `quantization` | Main weight variant known before download, such as `"4bit"` or `"UD-Q4_K_M"`. Omit it if unknown. |
| `license` | License name or identifier. |
| `release-date`, `knowledge-cutoff` | Calendar dates in `YYYY-MM-DD` format. |
| `supported-apis` | A list drawn from `completions`, `chat-completions`, `responses`, and `messages`. |
| `modalities.input`, `modalities.output` | Lists of supported types, such as `text`, `image`, or MIME types. |
| `capabilities.tools`, `capabilities.structured-output`, `capabilities.reasoning` | Whether the selected engine and recipe support these features. |
| `capabilities.temperature`, `capabilities.top-p`, `capabilities.top-k` | Supported sampling controls. |
| `limits.context`, `limits.input`, `limits.output` | Published model token limits. Context includes input and output together. |

All metadata fields are optional. TOML has no null value: omit an unknown field
and Cook returns JSON null. Use `false` only for a feature known to be unavailable.
Unpublished input/output caps are left unknown rather than copied from the context
limit. Token limits must be positive; declared input/output caps cannot exceed a
declared model context. Unknown keys, invalid dates, and unrecognized API names
are rejected.

Capabilities and API names describe the selected serving configuration. They do
not enable features, change routes, install packages, or add engine arguments.
LFM3 advertises tools, but the bundled recipe declares `tools = false` because it
does not configure a tool parser. Structured output remains unknown until verified
for this combination. `reasoning = true` describes support. The caller controls
thinking [per request](#thinking).

Cook exposes the configured context as `limits.context` and the cookbook's model
maximum as `limits.model_context`. Declared input/output caps are bounded by the
configured context. The bundled LFM3 model has a 262144-token maximum and an
8192-token serving context. Omitted input/output caps stay null. Metadata does
not select a different runtime or alter the uv project.

## Runtime preparation

For llama.cpp, Cook verifies the SHA-256 checksum of the Apple Silicon
archive, installs it under `COOK_HOME/runtimes`, and checks the
`llama-server` build before launch. It runs the server offline with the
local GGUF, the recipe name as the model alias, and the web UI disabled.
This engine requires macOS 13.3 or later on Apple Silicon.

For Splash, Cook verifies the release archive before extracting it into a
private staging directory. It publishes the package under `COOK_HOME/runtimes`
and checks the release version and required files before launch. Splash uses
its bundled Python and native Metal engine. Cook passes local directories for
both checkpoints with `--offline` and `--language-only`. The web UI and disk
cache are disabled. Cook controls the idle timeout.

For MLX-VLM, Cook prepares a private Python 3.12 environment with `uv`.
It checks the installed package version and Qwen4 loader before starting the
worker. The worker loads the local snapshot offline with remote code disabled
and binds a private socket once the model is ready.

For LiteRT-LM, Cook uses `uv` to install a pinned Python API wheel that
includes the native library. Cook opens one local package on Metal and
serves chat requests through a private Unix socket. Each request gets a
fresh conversation. The worker disables automatic tool execution and
file inputs.

For Basalt, Cook checks the CPU, GPU and driver, verifies the release
archive for the host architecture and installs its locked dependencies
with `uv` and managed Python 3.12. Cook runs `basalt doctor` before loading
the model. An embedded adapter serves Basalt's API on the private Unix
socket and reports readiness when the model has loaded.

For vLLM-Metal, Cook writes the shared or explicitly pinned dependencies
to a private cached `pyproject.toml` and runs uv on the user's machine. A private
`uv.toml` supplies the approved indexes instead of discovering unrelated uv
configuration. Model identity and serving overrides do not affect installation.

First use resolves dependencies into a local `uv.lock` and installs the
managed Python environment. Later starts use `uv sync --locked`. Recipes with
the same runtime requirements share an environment. Model acquisition is a
separate Rust operation owned by Cook.

The vLLM-Metal handler supports the LFM3 text architecture. Cook
validates checkpoint metadata before startup and checks the engine's versions
and plugin registrations. It runs the known vLLM module with isolated Python,
safetensors loading, and remote code loading disabled.

In a terminal, `cook up` shows the current stage and elapsed time since
startup began. Depending on what the engine reports, you may see model
loading, KV cache setup, warmup, and readiness checks. Brief stages can
pass too quickly to appear. vLLM Metal reports no overall loading
percentage, so Cook shows percentages only for downloads with known sizes.

## Model acquisition

For llama.cpp, `model.file` selects a GGUF or the first shard of a
[split GGUF](cookbook-fields.md#llamacpp-settings). Cook downloads only
the selected files into `COOK_HOME/models/<owner>/<repository>/<commit>-<file>`.
In the directory name, `+` replaces each `/` in the file path. Cook stores
the shards side by side with their original filenames. On download and
reuse, Cook checks each header, the shard order and the total tensor count.
The first file includes the tokenizer and model metadata. llama.cpp loads
the tensors during `cook up`.

For Basalt, `model.file` selects one `.basalt` pack. Cook downloads that file
into its own snapshot and checks the section bounds and embedded metadata
checksum on download and reuse.

For LiteRT-LM, Cook downloads only the `.litertlm` package selected by
`model.file`. It checks the header, section bounds, model, tokenizer and
metadata entries on download and reuse. Each quantization has its own
snapshot. Removing one leaves the others intact.

For vLLM-Metal, MLX-VLM and Splash, Cook prepares a local snapshot at
`COOK_HOME/models/<owner>/<repository>/<commit>`. It downloads the model config,
tokenizer assets, and safetensors weights from the recipe's exact Hugging Face
revision. A sharded checkpoint's index determines the required weight files;
Cook validates the metadata and shard names before fetching weights. Cook uses a fixed list of supported tokenizer and config assets
and does not acquire Python model files or pickle weights.

For Qwen4 on Splash, the draft has its own revision, download lock, and manifest.
It shares the main tokenizer. Cook lists the model after both snapshots pass
validation. The catalog's `draft` contains its `id` and `revision`, and
`size_bytes` counts both snapshots. Removing a model keeps any snapshot
still used by another catalog entry or active worker.

Cook downloads missing files directly into its own snapshot. It ignores
the shared Hugging Face cache, even if another app has already downloaded
the same revision. Two Cook recipes that use the same repository,
revision, and file selection share one snapshot. Different GGUF, LiteRT-LM or Basalt files have
separate snapshots. Cook logs progress in `<model>.log`.

Each `cook pull` or `cook up` checks the current shell for `HF_TOKEN`, then
`HUGGING_FACE_HUB_TOKEN`. Otherwise Cook reads the active token saved by
`hf auth login`. Set `HF_TOKEN_PATH` to choose the token file. Its default
is `$HF_HOME/token`, usually `~/.cache/huggingface/token`. Cook also respects
`XDG_CACHE_HOME` when `HF_HOME` is unset. To ignore a saved login, set
`HF_HUB_DISABLE_IMPLICIT_TOKEN=1`. With no credentials Cook downloads
anonymously. Hugging Face manages token storage and renewal.

After login, logout or a token change, run the command again. Cook picks up
the change without a server restart. An in-progress download keeps the
credentials it started with, even if another client joins. Signing out
leaves downloaded files in the local cache.

If Hugging Face denies a download, Cook links to the repository and
explains how to sign in or check access. For a [gated model](https://huggingface.co/docs/hub/en/models-gated#access-gated-models-as-a-user),
open that page in a browser, sign in with the account that owns the token,
and accept any terms or request access. Some publishers review requests
before granting access. Retry the Cook command after approval.

In a terminal, `pull` and `up` show the current file and its position, such
as `[2/8] tokenizer.json`. Cook uses the pinned revision's file list
to count missing files. On a retry, the count excludes completed files.
If the list is unavailable, Cook checks optional files individually and
shows the count once it knows which weights to fetch. The byte count includes
saved progress. The transfer rate counts only bytes received in the current
attempt. A separate verification step checks the completed weight file.

Multiple `cook pull` clients for the same model share one download. Each
terminal shows the current progress, even if it joined partway through.
Ctrl+C exits that client with status 130. The download continues while any
pull client remains connected, including a client with redirected output.
When the last one disconnects, Cook stops the pull. A separate `cook up`
continues independently. Use `cook down <model>` to stop both operations
for everyone.

Run the same `cook pull` or `cook up` to resume a GGUF, Safetensors, LiteRT-LM or
Basalt weight file, even after restarting Cook. For a dropped connection,
timeout, HTTP 408, 429 or 5xx response, Cook retries each file up to three
times, waiting 1, 2 and 4 seconds within the recipe’s startup deadline.
If retries run out, Cook keeps the partial weight for your next attempt.
Interrupted configuration and tokenizer files restart from the beginning.

Cook requests the missing bytes from the pinned revision. If storage ignores
or rejects the range, Cook can restart that file from byte zero. Cook checks
the full size and SHA-256 before renaming the weight. A digest mismatch
discards the partial file. Earlier completed shards stay on disk.
A `complete.json` manifest records model identity, revision, filenames, and
sizes once all required artifacts are present and metadata validation passes.
Later starts check the manifest and reuse that snapshot without Hub requests
or a fresh hash of every weight.

vLLM receives the local snapshot as both its model and tokenizer path. Cook sets
Hugging Face and Transformers offline mode and removes download credentials
from the inference environment. It sets the engine's `HF_HOME` to
`<snapshot>/.huggingface` and `HF_HUB_CACHE` to `<snapshot>/.huggingface/hub`.
Offline mode is a library setting and provides no OS network sandbox.

## Remove a model

Use `cook remove <model>` or its alias `cook rm <model>` with a name from
`cook models`.

```sh
cook remove lfm3
```

Cook automatically stops the named model and cancels any load or download
in progress for it. This interrupts active inference requests for that
model and leaves the Cook server running.

Cook deletes the model's catalog entry, `<model>.log`, `logs/<model>.jsonl`
and all backups of both logs.
When no other Cook model or active job uses the snapshot, Cook deletes it,
including the weights, tokenizer, download files and private Hugging Face
directory. The same rule applies to the draft and the Cook-managed engine
runtime. Recipes and other apps' caches stay in place.
Removal normally prints nothing. Cook reports when another model or job
still needs the files. You can run `cook pull lfm3` or `cook up lfm3` to get
the model again.

Removal works with the server running or stopped. An unknown model name
returns an error. When the server is running, the CLI sends the request
over Cook's private control socket. The HTTP API has no delete route.

## Local API

Cook listens on `127.0.0.1:3500` by default. Any local process, including one
running as another user, can list models and send inference requests without
an API key. Each engine listens on its own private Unix socket.

With multiple loaded models, include the recipe name in the top-level
`model` field of each inference request. Cook rejects unknown names and
ambiguous requests. With just one model, a request without a model name
goes to that engine.

List known models with curl.

```sh
curl http://127.0.0.1:3500/v1/models
```

If an SDK requires an API key, use a placeholder such as `local`. Cook ignores
`Authorization` and `x-api-key` headers and strips them before forwarding requests.

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:3500/v1", api_key="local")
```

If a previous version of Cook is running, use `cook stop` and restart it with
the new binary. Cook leaves any old `COOK_HOME/api-key` file untouched and
ignores it.

`cook models` lists local models in order of most recent use. The table
shows name, recipe version, parameter size, disk size, quantization, weights provider,
context length, engine, status and last use. For Qwen4, `PARAMS` shows the
main model's total parameter count (`35B`). On Splash, `SIZE` includes the
downloaded draft as well. When the model has no single reported precision,
`QUANT` uses the recipe label, such as `Q2` or `Q3` for LiteRT-LM.
When a model is ready, Cook also shows uptime since readiness and prints
the shared API address once below the table.

In terminals that support hyperlinks, click `huggingface` in the `WEIGHTS`
column to open the main model's downloaded revision on Hugging Face.
For GGUF, LiteRT-LM and Basalt models, the link opens the selected file or first shard. Piped output shows
the provider as plain text. Use `cook models --json` to read `source`,
`revision`, and the optional `file` and `draft` fields in scripts.

| Status | Meaning |
| --- | --- |
| `starting` | Cook is preparing or starting the model. A first download appears in the catalog once the files are ready. |
| `idle` | The model is ready and has no requests in progress. Cook can unload it to free memory. |
| `busy` | At least one request or response stream is in progress. |
| `stopped` | The files are cached and the model is unloaded. |

Unknown values appear as `-`. A model with no recorded use shows `never`.
An empty catalog suggests `cook pull lfm3`. In JSON mode it returns `[]`.

As the terminal narrows, Cook hides `WEIGHTS` first, then `CONTEXT`
and `QUANT`. It keeps name, parameter count, size and status where space allows.
The API address appears only if it fits. Cook shortens long values with
`…` and shows just the name at very small widths. A positive `COLUMNS`
environment variable overrides the detected width. Piped output
keeps all columns unless `COLUMNS` is set. `--json` always returns the full data.

```sh
cook models
cook models --json
```

When Cook is running, the command reads its `/models` endpoint.
`--json` writes the raw response body to stdout with no formatting or status
messages. With Cook stopped, either mode reads the saved catalog without starting
Cook or downloading anything. The JSON schema stays the same, with
`status` set to `stopped`, `loaded` set to `false`, and `ready_at` set to `null`.
Listing errors go to stderr and return a nonzero exit code.

The native `GET /models` endpoint returns an array of model records in that same order:

| Field | Meaning |
| --- | --- |
| `name` | Cook model name, such as `lfm3`. |
| `recipe_id` | Resolved recipe filename stem, such as `qwen4-splash` for `qwen4`. |
| `recipe_version` | Full [recipe version](#recipe-versions) recorded for this entry, or null if unknown. |
| `running_version` | Version serving requests, or null when no worker is ready. It can differ from `recipe_version` after a pull. |
| `runtime_key` | Cache key for the installed recipe's engine environment, when known. A pull can record this before the first load prepares the runtime. |
| `engine_version` | Exact engine release selected by the installed recipe, when known. Two models share an installation when their runtime keys match. |
| `custom_source` | True for a [registry recipe](#custom-recipe-sources) or a [cookbook loaded by path](#run-a-local-cookbook). |
| `created` | When this model was first cached locally, as Unix seconds. |
| `updated` | When cached artifacts or selected model metadata last changed, as Unix seconds. |
| `last_used` | Most recent successful load or accepted inference, as Unix seconds; null if unknown or unused. |
| `context_length` | Serving context limit in tokens: the recipe override when present, otherwise the checkpoint limit. |
| `size_bytes` | Total logical size of downloaded model assets, including tokenizer/config files. |
| `parameter_size` | Main model's parameter size label, such as `"1.7B"`, or null if unknown. |
| `target` | Engine platform, driver and prerequisite information from the protected parent. |
| `requirements` | Recipe resource guidance. Nested keys follow the TOML spelling. Unknown sizes are null. |
| `recipe_quantization` | The label declared in `model.metadata.quantization`, or null if omitted. |
| `quantization` | Bits, group size and method read from the downloaded checkpoint, or null when unavailable. |
| `engine` | Engine identifier, such as `vllm-metal`, `llama.cpp`, `mlx-vlm`, `litert-lm`, `splash` or `basalt`. |
| `display_name`, `family`, `lab` | Model identity declared in the cookbook. |
| `license` | Declared model license. |
| `release_date`, `knowledge_cutoff` | Upstream model dates, separate from local cache timestamps. |
| `modalities` | `input` and `output` type lists. |
| `capabilities` | `tools`, `structured_output`, `reasoning`, `temperature`, `top_p`, and `top_k`; each may be null. |
| `limits` | Effective `context`, advertised `model_context`, and effective `input`/`output` token caps when known. |
| `supported_apis` | Declared inference protocols exposed through Cook. |
| `source` | Hugging Face repository ID. |
| `revision` | Pinned model commit. |
| `file` | Repository path to the selected GGUF, first shard, LiteRT-LM package or Basalt pack. Omitted for safetensors snapshots. |
| `status` | Live state, one of `starting`, `idle`, `busy`, or `stopped`. |
| `loaded` | True for `idle` and `busy`. |
| `ready_at` | Unix seconds when the current engine became ready, or null while starting or stopped. |

Unknown metadata is null. Updated timestamps do not change just because a model
is used or listed. Pulling an existing model does not reorder it. Catalog records
persist in `COOK_HOME/models.json`; older catalogs are enriched using the selected
cookbook and matching cached snapshot on restart or pull, without downloading
files or preparing an engine. MRU order and use timestamps are preserved.
CLI listing also works with Cook stopped.
No local paths or engine permission records are exposed.

`GET /v1/models` is a separate OpenAI-compatible response, using the standard
`{"object":"list","data":[...]}` envelope. Each model contains only `id`,
`object: "model"`, `created`, `owned_by`, and the optional standard
`shutdown_date` field (null). `GET /v1/models/lfm3` returns that same model object;
unknown IDs return 404. Cook-specific fields stay in `/models`.
See the [OpenAI model schema](https://developers.openai.com/api/reference/resources/models)
for the compatibility contract.

Both listings include cached models that are not loaded. Use `cook up lfm3`
before inference. Model timestamps describe local registration, rather than the
publisher's original model-release date. Legacy entries with no cached metadata
use zero for unknown creation/update times.

Cook exposes only the following routes.

- `GET /health`, `GET /models`, `GET /v1/models`, and `GET /v1/models/<id>`.
- `POST /v1/completions`, `POST /v1/chat/completions`, and `POST /v1/responses`.
- `POST /v1/messages` and `POST /v1/messages/count_tokens`.

Anthropic clients use `http://127.0.0.1:3500` as their base URL and the
loaded recipe name, such as `qwen3`. Cook forwards requests to the loaded engine's API handlers,
including streaming responses, without translating bodies. Compatibility is
limited to the selected engine's support; Cook does not emulate unsupported
features. Responses retrieval/cancellation and other engine routes are not
currently exposed. Browser-origin requests are rejected.

The gateway forwards inference response JSON, error bodies and SSE events
unchanged from each worker. Cook does not remove
fields, nulls, tool calls, usage, or other protocol data from inference responses.

Cook validates recipes and snapshots in Rust. The embedded MLX-VLM and
LiteRT-LM adapters serve only `POST /v1/chat/completions` for text generation.
Use the selected recipe name, for example `"model": "qwen4-litert-q2"`.

The default Cook port is 3500. Set `COOK_PORT` when starting the Cook server to
use a different port. Changing it requires restarting the server.

## Thinking

For Qwen4 on Splash or MLX-VLM, `--thinking false` sends `"reasoning_effort": "none"` and
`--thinking true` sends `"reasoning_effort": "high"`. When omitted, Splash
chooses its own default and MLX-VLM uses `high`. The MLX-VLM adapter also
accepts `low` and `xhigh`. It separates `reasoning_content` from the answer
in `content` for both regular and streamed chat completions.

LiteRT-LM uses the same CLI mapping. It treats `none` as off and `low`,
`high` and `xhigh` as on. Thinking is on by default.

For LFM3, Qwen3 and `qwen4-basalt`, use `--thinking false` to disable thinking for one
request or `--thinking true` to enable it. For example, run
`cook up qwen3 "Say hello" --thinking false`. The flag requires a prompt.
When omitted, Cook leaves the choice
to the chat template. The bundled LFM3 and Qwen3 revisions enable thinking by default.
Other GGUF models need a template that understands `enable_thinking` for this option to work.
Remove `thinking` from older local recipes before loading them.

For LFM3, Qwen3 and `qwen4-basalt`, API clients can set `chat_template_kwargs.enable_thinking` in the request body
for `/v1/chat/completions`. This example disables thinking with the OpenAI client.

```python
response = client.chat.completions.create(
    model="lfm3",
    messages=[{"role": "user", "content": "Say hello"}],
    extra_body={"chat_template_kwargs": {"enable_thinking": False}},
)
```

## Idle timeout

Cook and its model processes shut down after five idle minutes by default.
Downloads, runtime preparation, model loading, and active inference requests
prevent expiry. The full idle interval starts when the last active operation
finishes, including a streamed response completing or its client disconnecting.
Health checks and model listings do not reset the timer.

Use `--ttl` with `cook start` or `cook up` to configure the timeout. Any local
client can override it by adding a header to an inference request.

```python
response = client.chat.completions.create(
    model="lfm3",
    messages=[{"role": "user", "content": "Say hello"}],
    extra_headers={"X-Cook-TTL": "10m"},
)
```

Values are whole seconds (for example `600` or `600s`), minutes (`10m`), or hours
(`1h`). Zero disables automatic shutdown. Invalid, overflowing, or duplicate TTL
headers return 400 before forwarding to the engine. Unsupported routes and
browser-origin requests cannot change the timeout.

The most recent explicit CLI value or inference header sets the whole server's
idle timeout. Omitting the value retains that setting; restarting Cook resets it
to five minutes unless an explicit startup value is supplied. TTL headers on
health and model-listing requests are ignored. Cook removes the header before
forwarding inference to the engine. Cached models and runtimes survive expiry;
a later `cook up` starts Cook again as needed.
