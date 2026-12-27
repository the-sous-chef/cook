# Test Qwen4 on AMD Strix Halo

This branch adds `qwen4-halogen` as an experimental, text-only recipe.
Hardware validation is pending. The short name `qwen4` still selects Splash.

## Before you start

Use native x86-64 Linux on AMD Strix Halo (`gfx1151`) with the amdgpu
driver, Rust, Cargo, [rootless Podman](https://docs.podman.io/en/latest/markdown/podman-run.1.html)
and crun. Run Cook as a regular user with read and write access to
`/dev/kfd` and the GPU render node. Windows and WSL are outside this test.

```sh
uname -r
podman --version
crun --version
grep -E 'gfx_target_version|drm_render_minor' /sys/class/kfd/kfd/topology/nodes/*/properties
ls -l /dev/kfd /dev/dri/renderD*
ulimit -Hl
free -h
df -h "$HOME"
```

Look for `gfx_target_version 110501`. The `drm_render_minor` from the same
node identifies the render device. A value of 128 means `/dev/dri/renderD128`.
Review Halogen's [host setup](https://github.com/peonist-ai/halogen-flash-server/blob/8c6f390dff666060dea030ce918382da26467296/docs/host-setup.md)
for locked memory and [troubleshooting guide](https://github.com/peonist-ai/halogen-flash-server/blob/8c6f390dff666060dea030ce918382da26467296/docs/troubleshooting.md)
for memory pressure, firmware reservations and SELinux.

Allow 39.4 GB under your home directory for the
[pinned HT4 package](https://huggingface.co/peonist-ai/halogen-qwen4-35b-a3b-ht4/tree/7f2bb081a66371ef5704935ff3b52880bd935895)
plus space for the Rust build and Podman image. The 20.5 GB lookup table
uses the file cache. Record free memory before starting and during generation.

## Run the hardware test

From a Cook checkout, run the following commands.

```sh
git fetch origin halogen
git switch halogen
git rev-parse HEAD
cargo test --locked --release --test halogen linux_strix_halo_qwen4 -- --ignored --nocapture
```

The test creates a temporary Cook home under `$HOME` and uses a separate
local port. It pulls the [pinned Halogen image](../cookbooks/engines/halogen.toml)
if needed and checks GPU access in the container before downloading weights.
Cook verifies all nine model files and starts [Halogen's Qwen4 server](https://github.com/peonist-ai/halogen-flash-server/blob/8c6f390dff666060dea030ce918382da26467296/docs/qwen4-35b-a3b.md)
with one slot, 32,768 tokens and the MTP v2 head.

The test checks the catalog entry, prompts with thinking on and off,
streaming through Cook, rejection of direct unauthenticated generation,
shutdown, cached reload and removal. It prints startup times. Record the
commit, hardware, kernel, Podman version, timings and any failure output.
The reported Cook RSS excludes container memory.

The temporary model files are removed when the test ends. Podman retains
the image. For repeated manual testing with a persistent model cache, run
the following commands in a separate session. This downloads the package
again if it is absent from your normal Cook home.

```sh
cargo build --locked --release
./target/release/cook up qwen4-halogen "What is 2 + 2?" --thinking false
./target/release/cook models --json
./target/release/cook down qwen4-halogen
```

Cook mounts the snapshot read-only and gives the container a private
directory for its socket and key. The container uses an isolated network
and publishes no TCP ports. While it is running, check `podman ps` for
unexpected port mappings. After `down`, confirm that the container exits.
