//! vLLM-Metal launch policy and native startup messages.
mod config;
mod preflight;

use std::{path::Path, time::Duration};

use anyhow::{Result, ensure};
use serde_json::{Value, json};
use tokio::process::Command;

use super::{Engine, Launch, Stage};
use crate::{ModelName, artifacts, security, uv};
use config::{Dtype, ReasoningParser, Runtime, Server};

pub(super) const NAME: &str = "vllm-metal";
pub(super) const FILE: &str = "vllm-metal.toml";
const VLLM_MODULE: &str = "vllm.entrypoints.cli.main";
const VLLM_PLUGINS: &str = "metal,metal_model_metadata";

pub(super) struct VllmMetal {
    runtime: Runtime,
    server: Server,
    project: uv::Project,
}

impl Engine for VllmMetal {
    fn name(&self) -> &'static str {
        NAME
    }

    fn context_length(&self) -> Option<u32> {
        self.server.max_model_len
    }

    fn startup_timeout(&self) -> Duration {
        Duration::from_secs(self.server.startup_timeout_secs)
    }

    fn check_platform(&self) -> Result<()> {
        ensure!(
            cfg!(all(target_os = "macos", target_arch = "aarch64")),
            "vLLM-Metal requires Apple Silicon macOS"
        );
        let output = std::process::Command::new("/usr/bin/sw_vers")
            .arg("-productVersion")
            .output()?;
        ensure!(
            output.status.success(),
            "Cannot determine the macOS version"
        );
        let version = String::from_utf8(output.stdout)?;
        let major = version
            .trim()
            .split('.')
            .next()
            .unwrap_or("")
            .parse::<u32>()?;
        ensure!(
            major >= self.runtime.minimum_macos,
            "This recipe requires macOS {} or later",
            self.runtime.minimum_macos
        );
        Ok(())
    }

    fn project(&self) -> &uv::Project {
        &self.project
    }

    fn check_runtime(&self, directory: &Path) -> Result<()> {
        preflight::runtime(&self.runtime, directory)
    }

    fn check_model(&self, config: &Value) -> Result<()> {
        ensure!(
            config["model_type"] == "lfm3" && config["architectures"] == json!(["Lfm3ForCausalLM"]),
            "This recipe requires the built-in LFM3 text architecture"
        );
        Ok(())
    }

    fn command(&self, launch: Launch<'_>) -> Result<Command> {
        let Launch {
            model,
            runtime,
            snapshot,
            socket,
            key,
        } = launch;
        // The engine's offline cache follows the snapshot through removal,
        // including after an interrupted run.
        let hf_home = snapshot.join(artifacts::HF_DIRECTORY);
        let hub = hf_home.join("hub");
        security::private_dir(&hf_home)?;
        security::private_dir(&hub)?;
        let mut command = security::command(&runtime.python);
        command
            .args(self.arguments(model, socket, snapshot))
            .env("VLLM_API_KEY", key)
            .env("VLLM_PLUGINS", VLLM_PLUGINS)
            .env("VLLM_METAL_BACKEND", "mlx")
            .env("VLLM_SERVER_DEV_MODE", "0")
            .env("VLLM_ALLOW_RUNTIME_LORA_UPDATING", "0")
            .env("VLLM_HOST_IP", "127.0.0.1")
            .env("GLOO_SOCKET_IFNAME", "lo0")
            .env("PYTHONUNBUFFERED", "1")
            .env("HF_HOME", &hf_home)
            .env("HF_HUB_CACHE", hub)
            .env("HF_HUB_OFFLINE", "1")
            .env("TRANSFORMERS_OFFLINE", "1")
            .env("HF_HUB_DISABLE_TELEMETRY", "1")
            .env_remove("HF_TOKEN")
            .env_remove("HUGGING_FACE_HUB_TOKEN")
            .current_dir(&runtime.directory);

        Ok(command)
    }

    fn startup_stage(&self, output: &str) -> Option<Stage> {
        // A read can cover several stages. Report the latest recognized one.
        let stage = if output.contains("Starting vLLM server on")
            || output.contains("Waiting for application startup")
            || output.contains("Application startup complete")
        {
            Stage::Readiness
        } else if output.contains("Warming up model") || output.contains("Model warm-up complete") {
            Stage::Warmup
        } else if output.contains("MLX-VLM model loaded in")
            || output.contains("MLX-LM model loaded in")
        {
            Stage::Cache
        } else if output.contains("Resolved architecture:")
            || output.contains("Initializing a V1 LLM engine")
        {
            Stage::Loading
        } else {
            return None;
        };

        Some(stage)
    }

    fn set_thinking(&self, request: &mut Value, enabled: bool) {
        request["chat_template_kwargs"] = json!({"enable_thinking": enabled});
    }
}

impl VllmMetal {
    fn arguments(&self, model: &ModelName, socket: &Path, snapshot: &Path) -> Vec<String> {
        let mut args = vec![
            "-I".into(),
            "-m".into(),
            VLLM_MODULE.into(),
            "serve".into(),
            snapshot.to_string_lossy().into_owned(),
            "--tokenizer".into(),
            snapshot.to_string_lossy().into_owned(),
            "--served-model-name".into(),
            model.to_string(),
            "--uds".into(),
            socket.to_string_lossy().into_owned(),
            "--no-trust-remote-code".into(),
            "--load-format".into(),
            "safetensors".into(),
            "--language-model-only".into(),
            "--disable-fastapi-docs".into(),
            "--allowed-origins".into(),
            "[]".into(),
            "--dtype".into(),
            match self.server.dtype {
                Dtype::Auto => "auto",
                Dtype::Float16 => "float16",
                Dtype::Bfloat16 => "bfloat16",
            }
            .into(),
            "--max-num-seqs".into(),
            self.server.max_num_seqs.to_string(),
        ];
        for (flag, value) in [
            (
                "--max-model-len",
                self.server.max_model_len.map(|value| value.to_string()),
            ),
            (
                "--gpu-memory-utilization",
                self.server
                    .gpu_memory_utilization
                    .map(|value| value.to_string()),
            ),
        ] {
            if let Some(value) = value {
                args.extend([flag.into(), value]);
            }
        }
        if let Some(ReasoningParser::Qwen3) = self.server.reasoning_parser {
            args.extend(["--reasoning-parser".into(), "qwen3".into()]);
        }
        args
    }
}
