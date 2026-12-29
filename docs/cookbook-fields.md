# Cookbook field reference

A cookbook contains recipes for Cook. A recipe tells Cook which model to
download, which software to install, and how to run the model.

Each model pairs a recipe with an engine definition.

| File | Purpose |
| --- | --- |
| [`cookbooks/models/lfm3/lfm3.toml`](../cookbooks/models/lfm3/lfm3.toml) | The model follows the shared vLLM-Metal release and sets server limits. |
| [`cookbooks/engines/vllm-metal.toml`](../cookbooks/engines/vllm-metal.toml) | The parent defines the platform, package sources, Python version, wheels and PyTorch pins. It can also set server defaults. |
| [`cookbooks/models/qwen3/qwen3.toml`](../cookbooks/models/qwen3/qwen3.toml) | The recipe selects a single GGUF file, llama.cpp build, and context. |
| [`cookbooks/engines/llama.cpp.toml`](../cookbooks/engines/llama.cpp.toml) | The parent pins the Apple Silicon release of llama.cpp and its checksum. |
| [`cookbooks/models/qwen4/qwen4-splash.toml`](../cookbooks/models/qwen4/qwen4-splash.toml) | The recipe selects the target, draft, Splash version, and context. |
| [`cookbooks/engines/splash.toml`](../cookbooks/engines/splash.toml) | The parent fixes the platform and the reviewed release archive. |
| [`cookbooks/models/qwen4/qwen4-mlx.toml`](../cookbooks/models/qwen4/qwen4-mlx.toml) | The text chat recipe selects a single Qwen4 snapshot and a context limit. |
| [`cookbooks/engines/mlx-vlm.toml`](../cookbooks/engines/mlx-vlm.toml) | The parent pins the MLX-VLM wheel, checksum and Python dependencies. |
| [LiteRT-LM Q2](../cookbooks/models/qwen4/qwen4-litert-q2.toml) and [Q3](../cookbooks/models/qwen4/qwen4-litert-q3.toml) | Two quantizations of Qwen4 share the [LiteRT-LM runtime](../cookbooks/engines/litert-lm.toml). |
| [`cookbooks/models/qwen4/qwen4-basalt.toml`](../cookbooks/models/qwen4/qwen4-basalt.toml) | The Linux recipe selects the Qwen4 NVFP4 pack, context and cache precision. |
| [`cookbooks/engines/basalt.toml`](../cookbooks/engines/basalt.toml) | The parent pins the Linux x86-64 and Arm64 releases and checksums. |

In TOML, a heading such as `[server]` starts a section. Each field has a name
and a value. Cook rejects unknown fields.

## Which section do I need?

| Task | Section in the model recipe |
| --- | --- |
| Select the parent file | [`extends` before the first section](#parent-file) |
| Describe disk space and memory | [Hardware requirements](#hardware-requirements) |
| Select the model files | [`[model]`](#model-files) |
| Serve a GGUF with llama.cpp | [llama.cpp settings](#llamacpp-settings) |
| Run Qwen4 directly with MLX | [MLX-VLM settings](#mlx-vlm-settings) |
| Run a LiteRT-LM package on Metal | [LiteRT-LM settings](#litert-lm-settings) |
| Serve a Basalt pack on Blackwell | [Basalt settings](#basalt-settings) |
| Change the context, memory use, or startup timeout | [`[server]`](#server-settings) |
| Select Python and the engine packages | [`[runtime]`](#runtime) |
| Describe the model in the catalog | [`[model.metadata]`](#model-metadata) |

## Parent file

The required field `extends` names a file in `cookbooks/engines/`. Cook
accepts `"vllm-metal.toml"`, `"mlx-vlm.toml"`, `"litert-lm.toml"`, `"splash.toml"`,
`"basalt.toml"` and the [llama.cpp builds](#llamacpp-settings).
Use the filename alone.

```toml
extends = "vllm-metal.toml"
```

To test one model file, [run it directly](cookbook.md#run-a-local-cookbook)
with `cook up ./draft.toml`. To try a matching engine file, use the
[local cookbook layout](cookbook.md#local-cookbook-layout) and pass
the full model path, such as `cook up ./models/lfm3/lfm3.toml`.

- A local `models/lfm3/lfm3.toml` replaces the entire model recipe. A file with only a
  `[server]` section is incomplete.
- A local `engines/vllm-metal.toml` can set `[tool.cook.server]` and a
  complete validated `[tool.cook.runtime]`. All
  [other sections](#protected-parent-fields) must match the parent file that
  comes with Cook.

For each vLLM-Metal server field, Cook uses the first value it finds in this list.

1. `[server]` in the selected model recipe
2. `[tool.cook.server]` in the local parent file
3. The [default value](#server-settings) for the field

For example, Cook uses `max-num-seqs = 1` by default. If the local parent
sets `max-num-seqs = 4`, Cook uses `4`. If the model recipe sets
`max-num-seqs = 2`, Cook uses `2`.

## Hardware requirements

Cook combines the engine's protected `[tool.cook.target]` with the model
recipe's optional `[requirements]`. See the [Splash parent](../cookbooks/engines/splash.toml)
and its [Qwen4 recipe](../cookbooks/models/qwen4/qwen4-splash.toml).

```toml
# Engine
[tool.cook.target]
os = "macos"
arch = "aarch64"
minimum-os = "26.4"
minimum-apple-m = 3
```

The Mac target uses a dotted OS version. Omit `minimum-apple-m` for any
Apple Silicon generation. The [Basalt target](../cookbooks/engines/basalt.toml)
maps each Linux CPU architecture to a CPU feature and GPU compute capability.
Its NVIDIA driver must satisfy both the general minimum and any higher
minimum for its driver branch. The optional `prerequisites` list names
external tools and libraries. Cook uses built-in engine checks and never
executes strings from the list.

```toml
# Model
[requirements]
disk-bytes = 32_969_439_941
weight-bytes = 32_945_284_113
context-bytes-per-token = 65_536
```

| Recipe field | Meaning |
| --- | --- |
| `disk-bytes` | Total bytes for the selected model files, metadata and optional draft on an empty cache. Budget additional space for runtime installation. |
| `weight-bytes` | Size of the selected weights including any draft weights. Exclude tokenizer files and other metadata. |
| `context-bytes-per-token` | Approximate extra RAM per token of serving context. Set both this and `weight-bytes` to calculate the minimum RAM estimate. |
| `minimum-ram-bytes` | Advisory RAM estimate. Set a fixed value only when omitting the two calculation inputs. |
| `minimum-vram-bytes` | Required capacity of a dedicated GPU. Omit on Apple Silicon. |
| `recommended-ram-bytes`, `recommended-vram-bytes` | Guidance for choosing a machine. Each recommendation must be at least the corresponding minimum. |
| `requires-ssd` | The serving profile needs SSD storage even with cached weights. Check the model volume manually. Cook does not probe its storage medium. |
| `[[requirements.memory-estimates]]` | One estimate per token `context` with `ram-bytes`, `vram-bytes` or both. List contexts in increasing order up to the model limit. These estimates are advisory. |

Use positive integer bytes. Omit unknown values. Apple Silicon shares
memory between the CPU and GPU, so only declare RAM.

### Estimating minimum RAM

For one request, Cook uses `weight-bytes + context-bytes-per-token × serving context`.
The Mac recipes use 64 KiB per token as a rough allowance. Cook uses
`server.max-context` or vLLM-Metal's `server.max-model-len`, including
local overrides. If the context is unknown the estimate stays unset.

| Recipe | Weight files | Context | Buffer | Estimated minimum RAM |
| --- | ---: | ---: | ---: | ---: |
| Qwen4 Splash including DFlash2 | 32,945,284,113 bytes | 32,768 | 2 GiB | 32.7 GiB |
| Qwen4 MLX-VLM | 32,154,957,785 bytes | 32,768 | 2 GiB | 31.9 GiB |
| Qwen4 LiteRT-LM Q2 | 11,296,970,959 bytes | 32,768 | 2 GiB | 12.5 GiB |
| Qwen4 LiteRT-LM Q3 | 16,061,710,503 bytes | 32,768 | 2 GiB | 17.0 GiB |
| Qwen4 Unsloth | 35,184,587,040 bytes | 8,192 | 0.5 GiB | 33.3 GiB |

`cook models --json` reports the calculated value as `requirements.minimum-ram-bytes`.
Actual usage depends on resident weights, runtime allocations, other applications
and workload. The estimates cannot guarantee a successful load.

When installed RAM falls below the estimate, `cook up` prints a warning to
stderr and continues automatically. Pass `--quiet` or `-q` to silence it.

At engine startup the local server also compares available RAM and VRAM
with the estimates for the configured context. For each memory pool, Cook
uses the matching context estimate first, then the recipe minimum. Without
either value it warns when less than 10% of capacity remains available.
On Apple Silicon, Cook counts free and inactive pages as available RAM
and checks that shared pool once. If a measurement is unavailable, Cook
skips that warning. These checks only write to local logs, even with `--quiet`.

Platform and dedicated GPU requirements still apply. `cook pull` can fetch
files for another machine. Both commands check storage for a cold cache
and the remaining bytes of each weight during transfer.

## Model files

Every `[model]` section requires both fields below. [llama.cpp](#llamacpp-settings),
[LiteRT-LM](#litert-lm-settings) and [Basalt](#basalt-settings) also require `file`.

| Field | Meaning | Required format |
| --- | --- | --- |
| `id` | The Hugging Face repository that contains the model files. | `"owner/repository"`, such as `"LiquidAI/LFM3-1.7B-MLX-4bit"` |
| `revision` | The exact version of the files in that repository. | A commit ID with 40 hexadecimal characters. Cook rejects branch names such as `"main"`. |

The recipe filename sets the [local name](cookbook.md#local-cookbook-layout).
For example, `cook up ./small.toml` loads a model named `small`. For registry
publication, place each recipe under its model ID. The filename must equal
that ID or add a hyphen and a variant, as in `models/qwen4/qwen4-mlx.toml`.

## llama.cpp settings

Use a GGUF v3 text model with an embedded tokenizer and chat template.
Choose a build with `extends`. Each parent pins the native archive and its SHA-256.

| Parent | Platform | Device and dependencies |
| --- | --- | --- |
| [llama.cpp.toml](../cookbooks/engines/llama.cpp.toml) | Apple Silicon | Metal |
| [llama.cpp-cpu.toml](../cookbooks/engines/llama.cpp-cpu.toml) | Linux x86-64 or ARM64 | CPU only, zero GPU layers |
| [llama.cpp-cuda.toml](../cookbooks/engines/llama.cpp-cuda.toml) | Linux x86-64 | CUDA0, NVIDIA driver, CUDA 12.8 runtime and cuBLAS 12 |
| [llama.cpp-vulkan.toml](../cookbooks/engines/llama.cpp-vulkan.toml) | Linux x86-64 | Vulkan0, Vulkan loader and a working GPU driver |

On Linux, `cook up` checks whether the engine can load `libgomp.so.1` before
downloading model weights. If the library is missing, Cook downloads the
[x86-64](https://packages.debian.org/bookworm/amd64/libgomp1/download) or
[ARM64](https://packages.debian.org/bookworm/arm64/libgomp1/download) Debian
package pinned in the engine file, verifies its SHA-256 and uses
[`dpkg-deb`](https://manpages.debian.org/bookworm/dpkg/dpkg-deb.1.en.html)
to extract the library beside `llama-server` in `$COOK_HOME/runtimes/`.
The private copy works offline on later starts. Cook needs no root access
and leaves system packages alone. If your system has neither the library
nor `/usr/bin/dpkg-deb`, install your distribution's GNU OpenMP runtime
(`libgomp1` on Debian and Ubuntu). `cook pull` only fetches model files.

For Linux GPU recipes, `cook up` runs the pinned `llama-server --list-devices`
before fetching weights. The selected device (`CUDA0` or `Vulkan0`) must
appear in the list. Cook rejects known software Vulkan renderers. If the
device is unavailable, check the driver and container GPU access or select
the CPU recipe explicitly. `cook pull` skips device checks.

When a Linux CPU quota or affinity mask limits the CPUs available to Cook,
Cook sets the llama.cpp thread counts for both generation and prompt processing.
It rounds fractional quotas down to whole CPUs, with a minimum of one thread.
For example, a container limited to 2.5 CPUs uses two threads for each phase.
Unrestricted hosts keep llama.cpp's default thread selection.

On Apple Silicon, try `cook up qwen3 "Say hello" --thinking false`.
To use another model, save a recipe such as this one in
`./small.toml` and change `id`, `revision`, and
`file` together. Update the quantization label to match the selected weights
or omit it if unknown. Run `cook up ./small.toml` to load it.

```toml
extends = "llama.cpp.toml"

[runtime]
llama-cpp = "latest"

[model]
id = "Qwen/Qwen3-0.6B-GGUF"
revision = "23749fefcc72300e3a2ad315e1317431b06b590a"
file = "Qwen3-0.6B-Q8_0.gguf"

[model.metadata]
quantization = "Q8_0"

[server]
max-context = 8192
```

| Required field | Accepted value |
| --- | --- |
| `runtime.llama-cpp` | `"latest"` or the reviewed build, currently [`b13468`](https://github.com/ggml-org/llama.cpp/releases/tag/b13468) |
| `model.id`, `model.revision` | Repository and commit as described under [model files](#model-files) |
| `model.file` | Repository-relative path to the GGUF or its first shard. Use up to 200 ASCII characters including `/` separators and the `.gguf` suffix. Each component starts with a letter or digit and may contain letters, digits, periods, hyphens and underscores. Consecutive periods are forbidden. |
| `server.max-context` | 1 to 1048576 tokens shared by the input and answer. Choose a size that fits the model and available memory. |

For a split GGUF, select the first shard, ending in `-00001-of-NNNNN.gguf`.
Cook fetches the numbered files from the same directory and revision.
It supports 2 to 128 shards. llama.cpp opens them together without a merge.

The [Unsloth Qwen4 example](../cookbooks/models/qwen4/qwen4-unsloth.toml)
selects both [UD-Q4_K_M shards](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/3260a77d6f04ad2a5b227b1915b6a1d148140fad/UD-Q4_K_M)
with one field in `[model]`.

```toml
file = "UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf"
```

On Linux, copy the example to `./qwen4-cuda.toml`, change its first setting
to `extends = "llama.cpp-cuda.toml"` and run `cook up ./qwen4-cuda.toml`. CPU and
Vulkan variants can reuse the same two shards. The GPU builds choose
device zero and let llama.cpp decide how many layers fit in VRAM.
For a separate offload check, use the same llama-server build with
`--verbosity 4` and look for the number of layers offloaded.

On macOS, `cook pull qwen4-unsloth` requests the recipe from the registry
and downloads about 35.18 GB. Short prompts ran on a 64 GiB M5 Pro.

Cook allows four hours for a pull or startup. It runs one server slot per
model. The llama.cpp engine does not support draft models or multimodal
projectors. Local engine definitions must match the bundled parent.

## LiteRT-LM settings

The experimental LiteRT-LM worker uses Metal on Apple Silicon. The
[pinned API wheel](../cookbooks/engines/litert-lm.toml) targets macOS 12
or later. Install `uv` for Cook's private Python 3.12 environment.

| Required field | Accepted value |
| --- | --- |
| `extends` | `"litert-lm.toml"` |
| `runtime.litert-lm` | `"latest"` or `"0.22.0.dev20261225"` |
| `model.file` | One `.litertlm` filename in the repository root. Use up to 200 ASCII letters, digits, underscores, hyphens and periods. Start with a letter or digit and avoid consecutive periods. |
| `server.max-context` | 1 to 1,048,576 tokens, subject to the model's context capacity. Both Qwen4 recipes use 32,768. |

Select the [Q2 or Q3 file](https://huggingface.co/litert-community/Qwen4-35B-A3B/tree/ea07e48a981f3ae0cc70a1e9117094fe9583276a)
and set `model.metadata.quantization` to match. The file contains its own
tokenizer. Omit `[draft]`. Count the entire package for `disk-bytes`.
For `weight-bytes`, the Qwen4 recipes count the text model, embedder
and their resident weights. They exclude vision and the 10.24 GB n-gram
table that LiteRT-LM pages in on demand.

Use `/v1/chat/completions` for one text request at a time. The adapter
supports streaming, usage, `temperature`, `top_p`, positive `top_k` and
either `max_tokens` or `max_completion_tokens`. End with a user message.
Images, tool calls and structured output are unsupported.

## Basalt settings

The experimental [`qwen4-basalt` recipe](../cookbooks/models/qwen4/qwen4-basalt.toml)
serves text on GPU 0. Cook selects one of two [Linux builds](https://github.com/jesdga95/basalt/blob/v0.10.0/docs/platforms.md).

| CPU | GPU compute capability | Example |
| --- | --- | --- |
| x86-64 with AVX2 | 12.0 (`sm_120`) | GeForce RTX 5090 |
| Arm64 with dot product instructions | 12.1 (`sm_121`) | DGX Spark |

Install `uv` and `nvidia-smi` on your `PATH`. Use NVIDIA driver 580.95.05
or later. If you use the 615 branch, upgrade to at least 615.71.09 to avoid
repeating output. The system loader must find cuBLAS 13, glibc 2.38 or later
and libstdc++ with `GLIBCXX_3.4.32`. Cook clears `LD_LIBRARY_PATH`.

| Field | Accepted value |
| --- | --- |
| `extends` | `"basalt.toml"` |
| `runtime.basalt` | `"latest"` or `"0.10.0"` |
| `model.file` | A single Basalt v2 pack in the repository root. Use up to 200 ASCII characters including the `.basalt` suffix. Start with a letter or digit. Letters, digits, underscores, hyphens and periods are allowed. Consecutive periods are forbidden. |
| `server.max-context` | Required token limit from 1 to 1,048,576. The bundled recipe uses 8,192. |
| `server.kv` | Optional KV cache precision. Choose `"int8"`, `"fp16"` or `"nvfp4"`. The bundled recipe uses `"int8"`. |

Cook rejects a separate `[draft]` for Basalt. The startup and pull timeout
is four hours.

## MLX-VLM settings

The [`qwen4-mlx` recipe](../cookbooks/models/qwen4/qwen4-mlx.toml) runs on
Apple Silicon with macOS 15 or later and `uv`. A local engine definition
must match the [bundled parent](../cookbooks/engines/mlx-vlm.toml).

| Required field | Accepted value |
| --- | --- |
| `extends` | `"mlx-vlm.toml"` |
| `runtime.mlx-vlm` | `"latest"` or `"0.8.6"` |
| `model.id`, `model.revision` | A pinned 4-bit affine MLX Qwen4-35B-A3B safetensors snapshot with tokenizer files and `chat_template.jinja` |
| `server.max-context` | 1 to 1,048,576 tokens for the prompt and answer together. The bundled recipe uses 32,768. |

Omit `model.file` and `[draft]`. Each worker serves one text chat request at
a time. The adapter supports `stream`, `stream_options.include_usage`,
`temperature`, `top_p`, `top_k`, [`reasoning_effort`](cookbook.md#thinking)
and either `max_tokens` or `max_completion_tokens`. Image input, tools,
structured output and requests for multiple completions are unsupported.

## Splash settings

The Splash handler supports text generation with 4-bit MLX Qwen4-35B-A3B and
its DFlash2 draft. All settings below are required for `extends = "splash.toml"`.
The parent file must match the bundled definition, including the version,
URL and SHA-256 checksum in `[tool.cook.release]`.

| Field | Accepted value |
| --- | --- |
| `runtime.splash` | `"latest"` or `"1.8.2"` |
| `model.id`, `model.revision` | Target repository and immutable revision |
| `draft.id`, `draft.revision` | A separate repository and revision following the same [source rules](#model-files) |
| `server.max-context` | 1 to 1048576 tokens, configured at 32768 in the bundled recipe |

The startup and pull timeout for Splash is four hours. The vLLM-Metal
settings below apply only to recipes that extend `vllm-metal.toml`.

## Server settings

For vLLM-Metal, all fields in `[server]` are optional in the model recipe. The parent file
accepts the same fields in `[tool.cook.server]`.

This example shows the complete `[server]` section of the LFM3 recipe.

```toml
[server]
reasoning-parser = "qwen3"
max-model-len = 8192
gpu-memory-utilization = 0.3
```

A token is a unit of text, such as a word or part of a word. For a single
answer, the input tokens and the answer tokens form one sequence.

| Field | Meaning | Accepted values | Default |
| --- | --- | --- | --- |
| `max-model-len` | The maximum number of tokens in one sequence. The input and the response share this limit. | Integer from `1` to `262144` | vLLM selects the limit. |
| `max-num-seqs` | The maximum number of sequences that vLLM can process in one step. At `1`, other sequences wait. | Integer from `1` to `128` | Cook sets `1`. |
| `gpu-memory-utilization` | The fraction of GPU memory that vLLM plans to use for the model and its cache. For example, `0.3` means 30%. | Greater than `0` and at most `0.9` | vLLM selects the fraction. |
| `dtype` | The number format that vLLM uses for model weights and calculations. | `"auto"`, `"float16"`, or `"bfloat16"` | Cook sets `"auto"`. This lets vLLM choose the format. |
| `reasoning-parser` | The parser separates the reasoning text from the answer. | `"qwen3"` | Cook selects no parser. |
| `startup-timeout-secs` | The time limit for Cook to prepare the software, download the model, and wait for the engine. | Integer from `1` to `1800` seconds | Cook allows 1800 seconds (30 minutes). |

The startup timeout also applies to `cook pull`. The [idle timeout](cookbook.md#idle-timeout)
controls how long Cook stays active after the last request.

The `thinking` option applies to one request. Cook rejects `thinking` in a
recipe. The LFM3 chat template enables thinking by default.
[The CLI and API examples](cookbook.md#thinking) show how to change this option.

### Change a server setting

1. If you have no local recipe, copy [`lfm3.toml`](../cookbooks/models/lfm3/lfm3.toml) to `~/lfm3.toml`.
2. Open the local `lfm3.toml` file.
3. In `[server]`, change `max-model-len = 8192` to `max-model-len = 4096`.
4. Save the file.
5. If the model is active, run `cook down lfm3`.
6. Run `cook up ~/lfm3.toml`.
7. Run `cook models --json`.
8. Make sure that `context_length` for `lfm3` is `4096`.

## Runtime

For every engine, `"latest"` selects the reviewed release in the paired
engine file. It is the default if you omit `[runtime]`. Use the exact
release only when a recipe requires that version. Cook rejects a mismatched
pin. See [runtime pins](cookbook.md#runtime-pins) for update behavior.

LFM3 uses `vllm-metal = "latest"`. The following fields describe the
complete environment under `[tool.cook.runtime]` in the engine file.
To supply a different tested environment in a model file, replace the
selector with the whole configuration under `[runtime]`, including its
nested tables. Partial overrides are invalid.

The vLLM-Metal runtime is the Python environment that runs the engine. Cook uses
`uv` to install Python and the packages. A change to a server field does
not require a new runtime.

### Python and macOS

The `[runtime]` section contains these fields.

| Field | Meaning | Accepted values |
| --- | --- | --- |
| `python` | The version of Python that the engine uses. | Required. `"3.12"` or `"3.13"`. |
| `exclude-triton` | If the value is `true`, `uv` skips the Triton package. The vLLM release for LFM3 lists Triton files that work only on Linux. | Optional. `true` or `false`. The default is `false`. |

### Engine packages

An explicit environment requires `[runtime.vllm]` and `[runtime.vllm-metal]`. The first
section selects vLLM. The second section selects the Metal plugin for
Apple Silicon.

A wheel is a Python package file. Each section requires all three fields.

| Field | Meaning | Required format |
| --- | --- | --- |
| `version` | The exact package release. | A string in the format `"major.minor.patch"`, such as `"0.34.0"`. |
| `wheel` | The name of the wheel for this release. | A macOS Arm64 filename that ends in `.whl`. Cook rejects paths and URLs. |
| `sha256` | The SHA-256 hash that `uv` uses to check the wheel. | A string with 64 hexadecimal characters. |

Cook builds each download URL from the parent file, the package version,
and the wheel name. The vLLM wheel must be the CPU build. The Metal wheel
must match the Python version. For example, `cp312` identifies Python 3.12.

### PyTorch packages

The optional `[runtime.pytorch]` section sets exact versions for three
packages. Without this section, `uv` uses the requirements from the engine
packages. If the section exists, Cook requires all four fields.

| Field | Meaning |
| --- | --- |
| `index` | The source for these three packages. Cook accepts `"pypi"` or `"nightly-cpu"`. |
| `torch` | The exact version of the main PyTorch package. |
| `torchvision` | The exact version of the PyTorch package for images. |
| `torchaudio` | The exact version of the PyTorch package for audio. |

Each version is a string, such as `"2.14.0"`. The
`"nightly-cpu"` source applies only to these three packages.

## Model metadata

Metadata describes the model in `cook models --json` and `GET /models`.
Metadata does not change how Cook installs or runs the model.

All metadata fields are optional. Cook reports an unknown value as JSON
`null`. TOML has no `null` value.

### Model details

The `[model.metadata]` section describes the model and its APIs.

| Field | Meaning | Example |
| --- | --- | --- |
| `display-name` | The model name in the catalog. | `"LFM3-1.7B"` |
| `parameter-size` | Published parameter size of the main model. If omitted, Cook uses the GGUF `general.size_label` when available. | `"1.7B"` |
| `quantization` | The main checkpoint's weight quantization or precision label, available before download. Preserve the publisher's full variant name for GGUF. | `"4bit"`, `"bf16"`, `"Q8_0"`, `"UD-Q4_K_M"`, `"NVFP4"` |
| `family` | The group of related models. | `"lfm"` |
| `lab` | The organization that created the model. | `"Liquid AI"` |
| `license` | The name or ID of the model license. | `"LFM Open License v1.0"` |
| `release-date` | The date when the publisher released the model. | `"2026-10-27"` |
| `knowledge-cutoff` | The last date that the training data covers. | LFM3 has no published date. |
| `supported-apis` | The APIs that this recipe supports. | `["chat-completions", "messages"]` |

The quantization label describes the weights pinned by `model.id`,
`model.revision` and any `model.file`. Changing the label alone leaves the
download unchanged. The draft model and KV cache can use different precisions.
For example, the Qwen4 Splash recipe uses `"4bit"` weights and a BF16 draft.

Names, quantization labels and license text must contain 1 to 256 bytes.
Cook rejects blank text and control characters. Dates use the string
format `"YYYY-MM-DD"`.

The API list must contain at least one name. Cook accepts each name only once.

| API name | Request path |
| --- | --- |
| `"completions"` | `/v1/completions` |
| `"chat-completions"` | `/v1/chat/completions` |
| `"responses"` | `/v1/responses` |
| `"messages"` | `/v1/messages` |

### Input and output types

The `[model.metadata.modalities]` section describes the types of data
that the model accepts and returns. Each list can contain 1 to 32 names.

| Field | Meaning | LFM3 value |
| --- | --- | --- |
| `input` | The types of data that the model accepts. | `["text"]` |
| `output` | The types of data that the model returns. | `["text"]` |

### Capabilities

Each field in `[model.metadata.capabilities]` describes one feature.
`true` means that the recipe supports the feature. `false` means that the
recipe lacks support. An absent field means that support is unknown.

| Field | What the recipe supports if the value is `true` |
| --- | --- |
| `tools` | The model can request a tool call. |
| `structured-output` | The model can return data in a format that the request specifies. |
| `reasoning` | The model can produce reasoning text before the answer. |
| `temperature` | The caller can control how much randomness the model uses to select the next token. |
| `top-p` | The caller can set a probability threshold. The model considers the most likely tokens until their combined probability reaches this threshold. |
| `top-k` | The caller can set how many of the most likely tokens the model considers. |

For example, the LFM3 recipe sets `tools = false` because it has no tool
parser. The recipe omits `structured-output` because support is unknown.

### Token limits

The `[model.metadata.limits]` section describes the limits that the
publisher specifies. Each value must be a positive integer.

| Field | Meaning |
| --- | --- |
| `context` | The maximum number of input and output tokens together. |
| `input` | The maximum number of input tokens. |
| `output` | The maximum number of tokens in the response. |

If the recipe specifies `context`, neither `input` nor `output` can exceed
that value. Cook leaves unknown input and output limits at `null`.

The LFM3 catalog shows two different context limits.

| Catalog field | LFM3 value | Source |
| --- | --- | --- |
| `limits.model_context` | `262144` | The `context` field in `[model.metadata.limits]` gives the model maximum. |
| `limits.context` and `context_length` | `8192` | The `max-model-len` field in `[server]` gives the server limit. |

If both files omit `max-model-len`, Cook reads `max_position_embeddings`
from `config.json` for the catalog. For each known input or output limit,
the catalog shows the smaller of that limit and the server limit.

## Protected parent fields

Cook protects the following vLLM-Metal parent fields independently of
the [server settings](#server-settings) and [runtime pins](#runtime).

| Section | Field | Meaning |
| --- | --- | --- |
| `[project]` | `name` | The name of the local `uv` project. |
| `[project]` | `version` | The version of the local project. The engine packages have separate versions. |
| `[tool.uv]` | `package` | With `false`, `uv` installs only the dependencies of the project. |
| `[tool.uv]` | `environments` | The platforms for which `uv` selects dependencies. Cook specifies macOS on Apple Silicon. |
| `[[tool.uv.index]]` | `name` | The name of the package index, `"pypi"`. |
| `[[tool.uv.index]]` | `url` | The address of the package index. |
| `[[tool.uv.index]]` | `default` | The value `true` makes PyPI the default package index. |
| `[tool.cook]` | `engine` | The engine name, `"vllm-metal"`. |
| `[tool.cook.sources]` | `vllm` | The base URL for vLLM releases. |
| `[tool.cook.sources]` | `vllm-metal` | The base URL for Metal plugin releases. |
| `[tool.cook.target]` | `os` | The operating system, `"macos"`. |
| `[tool.cook.target]` | `arch` | The processor architecture, `"aarch64"`. |
| `[tool.cook.target]` | `minimum-os` | Oldest supported macOS version. Both wheels must work on this version. |
| `[tool.cook.target]` | `prerequisites` | External tools required for setup, including `uv`. |
