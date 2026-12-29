//! Live pressure belongs to the process starting the engine. Never serialize
//! these measurements or use them for admission, model choice or eviction.
use std::{path::Path, time::Duration};

use super::{Backend, LinuxTarget, Requirements, Target};
use crate::{engines, logs, recipe::Recipe, runtime, security};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Memory {
    total: u64,
    available: u64,
}

impl Memory {
    pub fn from_mib(total: &str, available: &str) -> Option<Self> {
        let bytes = |value: &str| value.trim().parse::<u64>().ok()?.checked_mul(1024 * 1024);
        let total = bytes(total)?;
        let available = bytes(available)?;
        (total > 0 && available <= total).then_some(Self { total, available })
    }

    fn warning(self, kind: &str, estimate: Option<u64>) -> Option<String> {
        let gib = |bytes: u64| bytes as f64 / (1_u64 << 30) as f64;
        let why = match estimate {
            Some(bytes) if self.available < bytes => {
                format!("the recipe estimates {:.2} GiB", gib(bytes))
            }
            None if self.available < self.total.div_ceil(10) => {
                "less than 10% of capacity is available".to_owned()
            }
            _ => return None,
        };
        Some(format!(
            "Low {kind}. {:.2} GiB available, {why}. Continuing startup.",
            gib(self.available)
        ))
    }
}

impl Requirements {
    // Only use a context-specific estimate at its declared serving length.
    fn startup_estimates(&self, context: Option<u32>) -> (Option<u64>, Option<u64>) {
        let matching = self
            .memory_estimates
            .iter()
            .find(|row| Some(row.context) == context);
        (
            matching
                .and_then(|row| row.ram_bytes)
                .or(self.minimum_ram_bytes),
            matching
                .and_then(|row| row.vram_bytes)
                .or(self.minimum_vram_bytes),
        )
    }
}

async fn output(program: &str, args: &[&str]) -> Option<String> {
    let result = security::command(program)
        .env("LC_ALL", "C")
        .args(args)
        .kill_on_drop(true)
        .output()
        .await
        .ok()?;
    result
        .status
        .success()
        .then(|| String::from_utf8_lossy(&result.stdout).trim().to_owned())
}

#[cfg(any(target_os = "linux", test))]
pub(super) fn meminfo(text: &str, key: &str) -> Option<u64> {
    let value = text.lines().find_map(|line| line.strip_prefix(key))?;
    value
        .split_whitespace()
        .next()?
        .parse::<u64>()
        .ok()?
        .checked_mul(1024)
}

#[cfg(target_os = "linux")]
async fn ram() -> Option<Memory> {
    let info = tokio::fs::read_to_string("/proc/meminfo").await.ok()?;
    let mut memory = Memory {
        total: meminfo(&info, "MemTotal:")?,
        available: meminfo(&info, "MemAvailable:")?,
    };
    // In a container /proc/meminfo can describe the whole host.
    async fn value(path: &str) -> Option<u64> {
        tokio::fs::read_to_string(path)
            .await
            .ok()?
            .trim()
            .parse()
            .ok()
    }
    if let Some(limit) = value("/sys/fs/cgroup/memory.max").await
        && let Some(usage) = value("/sys/fs/cgroup/memory.current").await
    {
        memory.total = memory.total.min(limit);
        memory.available = memory.available.min(limit.saturating_sub(usage));
    }
    Some(memory)
}

#[cfg(any(target_os = "macos", test))]
fn mac_available(vm: &str) -> Option<u64> {
    let size = vm
        .split_once("page size of ")?
        .1
        .split_whitespace()
        .next()?
        .parse::<u64>()
        .ok()?;
    let pages = |key: &str| {
        vm.lines()
            .find_map(|line| line.strip_prefix(key))?
            .trim()
            .trim_end_matches('.')
            .parse::<u64>()
            .ok()
    };
    pages("Pages free:")?
        .checked_add(pages("Pages inactive:")?)?
        .checked_mul(size)
}

#[cfg(target_os = "macos")]
async fn ram() -> Option<Memory> {
    let (stats, total) = tokio::join!(
        output("/usr/bin/vm_stat", &[]),
        output("/usr/sbin/sysctl", &["-n", "hw.memsize"])
    );
    Some(Memory {
        total: total?.parse().ok()?,
        available: mac_available(&stats?)?,
    })
}

async fn gpu(
    recipe: &Recipe,
    runtime: &runtime::Environment,
    preflight: Option<Memory>,
    cached: bool,
) -> Option<Memory> {
    match recipe.engine.target() {
        Target::Linux(LinuxTarget::Nvidia { .. }) => {
            let data = output(
                "nvidia-smi",
                &[
                    "--id=0",
                    "--query-gpu=memory.total,memory.free",
                    "--format=csv,noheader,nounits",
                ],
            )
            .await?;
            let (total, available) = data.split_once(',')?;
            Memory::from_mib(total, available)
        }
        Target::Linux(LinuxTarget::Llama {
            backend: Backend::Cuda | Backend::Vulkan,
            ..
        }) => {
            if cached {
                return preflight;
            }
            // GPU discovery ran before the download. Refresh the selected
            // device's numbers after a cold pull, including on non-NVIDIA Vulkan.
            engines::check_llama_gpu(recipe.engine.as_ref(), runtime)
                .await
                .ok()
                .flatten()
        }
        // Apple Silicon has one shared RAM pool. CPU recipes do not use a GPU.
        _ => None,
    }
}

pub(crate) async fn warn(
    recipe: &Recipe,
    runtime: &runtime::Environment,
    log: &Path,
    preflight: Option<Memory>,
    cached: bool,
) {
    let limit = Duration::from_secs(2);
    let (ram, vram) = tokio::join!(
        tokio::time::timeout(limit, ram()),
        tokio::time::timeout(limit, gpu(recipe, runtime, preflight, cached))
    );
    let (ram_estimate, vram_estimate) = recipe
        .requirements
        .startup_estimates(recipe.engine.context_length());
    for (kind, result, estimate) in [("RAM", ram, ram_estimate), ("VRAM", vram, vram_estimate)] {
        if let Ok(Some(memory)) = result
            && let Some(message) = memory.warning(kind, estimate)
        {
            let _ = logs::append(log, format!("cook: Warning: {message}\n").as_bytes());
            logs::server(format_args!("Warning for {}. {message}", recipe.name));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_available_memory_in_native_units() {
        let vm = "VM (page size of 16384 bytes)\nPages free: 10.\nPages inactive: 20.";
        assert_eq!(mac_available(vm), Some(30 * 16384));
        assert_eq!(mac_available("no counters"), None);
        let linux = "MemTotal: 8000 kB\nMemFree: 5 kB\nMemAvailable: 4200 kB";
        assert_eq!(meminfo(linux, "MemAvailable:"), Some(4200 * 1024));
        assert_eq!(meminfo("MemFree: 3 kB", "MemAvailable:"), None);
        assert_eq!(Memory::from_mib("32000", "[N/A]"), None);
        assert_eq!(Memory::from_mib("0", "0"), None);
    }

    #[test]
    fn check_each_pool_against_the_recipe_or_a_low_capacity_threshold() {
        let memory = Memory::from_mib("10000", "1000").unwrap();
        assert!(memory.warning("RAM", Some(memory.available)).is_none());
        assert!(
            memory
                .warning("RAM", Some(memory.available + 1))
                .unwrap()
                .contains("Low RAM")
        );
        assert!(memory.warning("VRAM", None).is_none());
        let tight = Memory::from_mib("10000", "999").unwrap();
        assert!(tight.warning("VRAM", None).unwrap().contains("Low VRAM"));
        assert!(tight.warning("RAM", Some(100)).is_none());
    }

    #[tokio::test]
    async fn available_vram_is_checked_before_launch_without_rejecting_missing_data() {
        let home = tempfile::tempdir().unwrap();
        let models = home.path().join("cookbooks/models/small");
        security::private_dir(&models).unwrap();
        let model = include_str!("../../cookbooks/models/qwen3/qwen3.toml")
            .replace("llama.cpp.toml", "llama.cpp-vulkan.toml");
        security::write(&models.join("small.toml"), &model).unwrap();
        let recipe = Recipe::load(home.path(), &"small".parse().unwrap()).unwrap();
        let runtime = runtime::Environment {
            directory: home.path().into(),
            executable: home.path().join("missing"),
        };
        let log = home.path().join("small.log");
        warn(
            &recipe,
            &runtime,
            &log,
            Memory::from_mib("16384", "128"),
            true,
        )
        .await;
        let text = std::fs::read_to_string(&log).unwrap();
        assert!(text.contains("Warning: Low VRAM") && text.contains("Continuing startup"));
        warn(&recipe, &runtime, &log, None, true).await;
        warn(
            &recipe,
            &runtime,
            &log,
            Memory::from_mib("16384", "15000"),
            true,
        )
        .await;
        assert_eq!(
            std::fs::read_to_string(log)
                .unwrap()
                .matches("Low VRAM")
                .count(),
            1
        );
    }

    #[test]
    fn estimates_match_the_serving_context_and_fall_back_independently() {
        let requirements:Requirements=toml::from_str("minimum-ram-bytes=100\nminimum-vram-bytes=200\n[[memory-estimates]]\ncontext=8192\nvram-bytes=300").unwrap();
        assert_eq!(
            requirements.startup_estimates(Some(8192)),
            (Some(100), Some(300))
        );
        assert_eq!(
            requirements.startup_estimates(Some(4096)),
            (Some(100), Some(200))
        );
    }
}
