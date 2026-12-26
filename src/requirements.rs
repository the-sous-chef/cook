//! Engine platform constraints and per-recipe resource guidance.
//! Resolution is host-independent. Only starting a model checks the inference host.
use std::collections::BTreeMap;

use anyhow::{Context, Result, bail, ensure};
use serde::{Deserialize, Serialize};

use crate::security;

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
#[serde(
    tag = "os",
    rename_all = "lowercase",
    rename_all_fields = "kebab-case",
    deny_unknown_fields
)]
pub(crate) enum Target {
    Macos {
        arch: String,
        minimum_os: String,
        minimum_apple_m: Option<u32>,
        #[serde(default)]
        prerequisites: Vec<String>,
    },
    Linux {
        arch: BTreeMap<String, Accelerator>,
        minimum_nvidia_driver: String,
        #[serde(default)]
        driver_branch_minimum: BTreeMap<String, String>,
        prerequisites: Vec<String>,
    },
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
#[serde(rename_all = "kebab-case", deny_unknown_fields)]
pub(crate) struct Accelerator {
    cpu_feature: String,
    compute_capability: String,
}

#[derive(Clone, Debug, Default, Deserialize, Serialize, PartialEq)]
#[serde(default, rename_all = "kebab-case", deny_unknown_fields)]
pub(crate) struct Requirements {
    pub disk_bytes: Option<u64>,
    minimum_ram_bytes: Option<u64>,
    recommended_ram_bytes: Option<u64>,
    minimum_vram_bytes: Option<u64>,
    recommended_vram_bytes: Option<u64>,
    requires_ssd: bool,
    memory_estimates: Vec<Estimate>,
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
#[serde(rename_all = "kebab-case", deny_unknown_fields)]
struct Estimate {
    context: u32,
    ram_bytes: Option<u64>,
    vram_bytes: Option<u64>,
}

impl Requirements {
    pub fn validate(&self, target: &Target, max_context: Option<u32>) -> Result<()> {
        ensure!(self.disk_bytes != Some(0), "disk-bytes must be positive");
        for (kind, min, recommended) in [
            ("RAM", self.minimum_ram_bytes, self.recommended_ram_bytes),
            ("VRAM", self.minimum_vram_bytes, self.recommended_vram_bytes),
        ] {
            ensure!(
                min != Some(0) && recommended != Some(0),
                "{kind} capacities must be positive"
            );
            ensure!(
                min.zip(recommended).is_none_or(|(m, r)| m <= r),
                "Recommended {kind} is below the minimum"
            );
        }
        if matches!(target, Target::Macos { .. }) {
            ensure!(
                self.minimum_vram_bytes.is_none()
                    && self.recommended_vram_bytes.is_none()
                    && self.memory_estimates.iter().all(|e| e.vram_bytes.is_none()),
                "Use RAM alone for Apple Silicon unified memory"
            );
        }
        let mut previous = 0;
        for e in &self.memory_estimates {
            ensure!(
                e.context > previous && max_context.is_none_or(|max| e.context <= max),
                "Memory estimate contexts must be positive, increasing and within the model limit"
            );
            ensure!(
                e.ram_bytes.or(e.vram_bytes).is_some()
                    && e.ram_bytes != Some(0)
                    && e.vram_bytes != Some(0),
                "A memory estimate needs positive RAM or VRAM bytes"
            );
            previous = e.context;
        }
        Ok(())
    }
}

fn version(value: &str) -> Result<(u32, u32, u32)> {
    let parts = value
        .trim()
        .split('.')
        .map(str::parse::<u32>)
        .collect::<Result<Vec<_>, _>>()?;
    match *parts.as_slice() {
        [major, minor] => Ok((major, minor, 0)),
        [major, minor, patch] => Ok((major, minor, patch)),
        _ => bail!("Invalid version {value}"),
    }
}

fn supported_chip(brand: &str, minimum: u32) -> bool {
    brand
        .strip_prefix("Apple M")
        .and_then(|rest| rest.split_whitespace().next())
        .and_then(|major| major.parse::<u32>().ok())
        .is_some_and(|major| major >= minimum)
}

impl Target {
    // Only read the protected parent, never execute a command named by a recipe.
    pub fn read(parent: &toml::Value) -> Result<Self> {
        let target: Self = parent
            .get("tool")
            .and_then(|t| t.get("cook"))
            .and_then(|c| c.get("target"))
            .context("Missing [tool.cook.target]")?
            .clone()
            .try_into()
            .context("Invalid engine target")?;
        match &target {
            Self::Macos {
                arch,
                minimum_os,
                minimum_apple_m,
                ..
            } => {
                ensure!(
                    arch == "aarch64" && *minimum_apple_m != Some(0),
                    "Invalid Mac target"
                );
                version(minimum_os)?;
            }
            Self::Linux {
                arch,
                minimum_nvidia_driver,
                driver_branch_minimum,
                ..
            } => {
                ensure!(!arch.is_empty(), "Missing Linux architecture targets");
                version(minimum_nvidia_driver)?;
                for (branch, floor) in driver_branch_minimum {
                    ensure!(
                        version(floor)?.0.to_string() == *branch,
                        "Invalid driver branch minimum"
                    );
                }
            }
        }
        Ok(target)
    }

    pub fn macos_floor(&self) -> Result<(u32, u32, u32)> {
        let Self::Macos { minimum_os, .. } = self else {
            bail!("Expected a macOS target")
        };
        version(minimum_os)
    }

    pub fn check(&self, engine: &str, requirements: &Requirements) -> Result<()> {
        let cpu = std::env::consts::ARCH;
        match self {
            Self::Macos {
                arch,
                minimum_os,
                minimum_apple_m,
                ..
            } => {
                ensure!(
                    cfg!(target_os = "macos") && cpu == arch,
                    "{engine} requires Apple Silicon macOS"
                );
                let output = std::process::Command::new("/usr/bin/sw_vers")
                    .arg("-productVersion")
                    .output()?;
                ensure!(
                    output.status.success(),
                    "Cannot determine the macOS version"
                );
                ensure!(
                    version(std::str::from_utf8(&output.stdout)?)? >= self.macos_floor()?,
                    "{engine} requires macOS {minimum_os} or later"
                );
                if let Some(min) = minimum_apple_m {
                    let chip = std::process::Command::new("/usr/sbin/sysctl")
                        .args(["-n", "machdep.cpu.brand_string"])
                        .output()?;
                    ensure!(
                        chip.status.success()
                            && supported_chip(std::str::from_utf8(&chip.stdout)?, *min),
                        "{engine} requires an Apple M{min} or newer"
                    );
                }
            }
            Self::Linux { arch, .. } => {
                ensure!(
                    cfg!(target_os = "linux"),
                    "{engine} requires Linux with an NVIDIA Blackwell GPU"
                );
                let feature = &arch
                    .get(cpu)
                    .context("Unsupported CPU architecture")?
                    .cpu_feature;
                let supported = match feature.as_str() {
                    #[cfg(target_arch = "x86_64")]
                    "avx2" => std::is_x86_feature_detected!("avx2"),
                    #[cfg(target_arch = "aarch64")]
                    "dotprod" => std::arch::is_aarch64_feature_detected!("dotprod"),
                    _ => false,
                };
                ensure!(supported, "{engine} requires {feature} on {cpu}");
                let query = if requirements.minimum_vram_bytes.is_some() {
                    "--query-gpu=compute_cap,driver_version,memory.total"
                } else {
                    "--query-gpu=compute_cap,driver_version"
                };
                let output = security::command("nvidia-smi")
                    .args(["--id=0", query, "--format=csv,noheader,nounits"])
                    .as_std_mut()
                    .output()
                    .context("Cannot run nvidia-smi to check Blackwell support")?;
                ensure!(
                    output.status.success(),
                    "Cannot query GPU 0 with nvidia-smi"
                );
                self.check_gpu(
                    cpu,
                    std::str::from_utf8(&output.stdout)?,
                    requirements.minimum_vram_bytes,
                )?;
            }
        }
        if let Some(minimum) = requirements.minimum_ram_bytes {
            let ram = physical_memory().context("Cannot determine installed RAM")?;
            ensure!(
                ram >= minimum,
                "Recipe requires {minimum} bytes RAM, detected {ram}"
            );
        }
        Ok(())
    }

    fn check_gpu(&self, cpu: &str, gpu: &str, vram: Option<u64>) -> Result<()> {
        let Self::Linux {
            arch,
            minimum_nvidia_driver,
            driver_branch_minimum,
            ..
        } = self
        else {
            bail!("Expected a Linux target")
        };
        ensure!(
            gpu.trim().lines().count() == 1,
            "Expected one GPU from nvidia-smi"
        );
        let mut fields = gpu.trim().split(',').map(str::trim);
        let required = &arch
            .get(cpu)
            .context("Unsupported CPU architecture")?
            .compute_capability;
        ensure!(
            fields.next() == Some(required),
            "GPU 0 requires compute capability {required} on {cpu}"
        );
        let driver = version(fields.next().context("Missing NVIDIA driver version")?)?;
        for floor in std::iter::once(minimum_nvidia_driver)
            .chain(driver_branch_minimum.get(&driver.0.to_string()))
        {
            ensure!(
                driver >= version(floor)?,
                "Basalt requires NVIDIA driver {floor} or newer"
            );
        }
        if let Some(minimum) = vram {
            let total = fields
                .next()
                .context("Cannot determine GPU memory")?
                .parse::<u64>()?
                .checked_mul(1024 * 1024)
                .context("Invalid GPU memory size")?;
            ensure!(
                total >= minimum,
                "Recipe requires {minimum} bytes VRAM, detected {total}"
            );
        }
        ensure!(fields.next().is_none(), "Unexpected nvidia-smi output");
        Ok(())
    }
}

pub(crate) fn physical_memory() -> Option<u64> {
    #[cfg(target_os = "linux")]
    {
        let info = std::fs::read_to_string("/proc/meminfo").ok()?;
        let kb = info
            .lines()
            .find_map(|line| line.strip_prefix("MemTotal:"))?;
        kb.split_whitespace()
            .next()?
            .parse::<u64>()
            .ok()?
            .checked_mul(1024)
    }
    #[cfg(not(target_os = "linux"))]
    {
        let output = std::process::Command::new("/usr/sbin/sysctl")
            .args(["-n", "hw.memsize"])
            .output()
            .ok()?;
        if !output.status.success() {
            return None;
        }
        std::str::from_utf8(&output.stdout)
            .ok()?
            .trim()
            .parse()
            .ok()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn target(text: &str) -> Target {
        Target::read(&toml::from_str(text).unwrap()).unwrap()
    }

    #[test]
    fn resource_guidance_is_optional_and_strict() {
        let mac = target(include_str!("../cookbooks/engines/splash.toml"));
        let linux = target(include_str!("../cookbooks/engines/basalt.toml"));
        let valid = |text: &str, target: &Target| -> Result<()> {
            toml::from_str::<Requirements>(text)?.validate(target, Some(32768))
        };
        valid("", &mac).unwrap();
        valid("minimum-ram-bytes = 8192\nrecommended-ram-bytes = 16384\n[[memory-estimates]]\ncontext = 8192\nram-bytes = 10000", &mac).unwrap();
        valid("minimum-vram-bytes = 2048", &linux).unwrap();
        for invalid in [
            "disk-bytes = 0",
            "min-ram-bytes = 100",
            "minimum-ram-bytes = -1",
            "minimum-ram-bytes = 1024\nrecommended-ram-bytes = 512",
            "minimum-vram-bytes = 2048",
            "memory-estimates = [{context=8192}]",
            "memory-estimates = [{context=8192,vram-bytes=1}]",
            "memory-estimates = [{context=0,ram-bytes=1}]",
            "memory-estimates = [{context=65536,ram-bytes=1}]",
            "memory-estimates = [{context=1,ram-bytes=2},{context=1,ram-bytes=3}]",
        ] {
            assert!(valid(invalid, &mac).is_err(), "{invalid}");
        }
    }

    #[test]
    fn catalog_has_protected_platforms_and_snapshot_sizes() {
        use crate::recipe::Recipe;
        let home = tempfile::tempdir().unwrap();
        for (id, size, floor) in [
            ("lfm3", 991_059_565, (15, 0, 0)),
            ("qwen3", 639_446_688, (13, 3, 0)),
            ("qwen4", 32_969_439_941, (26, 4, 0)),
            ("qwen4-mlx", 32_179_111_541, (15, 0, 0)),
        ] {
            let recipe = Recipe::load(home.path(), &id.parse().unwrap()).unwrap();
            assert_eq!(recipe.requirements.disk_bytes, Some(size));
            assert_eq!(recipe.engine.target().macos_floor().unwrap(), floor);
            assert!(recipe.requirements.minimum_ram_bytes.is_none());
        }
        let basalt = Recipe::load(home.path(), &"qwen4-basalt".parse().unwrap()).unwrap();
        assert!(basalt.requirements.requires_ssd);
        let target = basalt.engine.target();
        for (mib, pass) in [(15_000, false), (16_384, true)] {
            let query = format!("12.0, 580.95.05, {mib}");
            assert_eq!(
                target
                    .check_gpu("x86_64", &query, Some(16 * 1024 * 1024 * 1024))
                    .is_ok(),
                pass
            );
        }
    }

    #[test]
    fn platform_check_recognizes_apple_silicon_generations() {
        for chip in ["Apple M3", "Apple M5 Pro\n", "Apple M10 Max"] {
            assert!(supported_chip(chip, 3));
        }
        for chip in ["Apple M1 Max", "Apple M2 Ultra", "Apple M", "Intel"] {
            assert!(!supported_chip(chip, 3));
        }
    }

    #[test]
    fn blackwell_must_match_the_release_and_driver() {
        let target = target(include_str!("../cookbooks/engines/basalt.toml"));
        let check_gpu = |arch: &str, gpu: &str| target.check_gpu(arch, gpu, None);
        assert!(check_gpu("x86_64", "12.0, 580.95.05\n").is_ok());
        assert!(check_gpu("x86_64", "12.0, 615.71.09").is_ok());
        assert!(check_gpu("aarch64", "12.1, 590.44").is_ok());
        for invalid in [
            "12.1, 580.95.05",
            "10.0, 600.00",
            "8.9, 590.00",
            "12.0, 575.10",
            "12.0, 580.95.04",
            "12.0, 615.71.08",
            "12.0, N/A",
            "",
            "12.0, 590.00\n8.9, 560.0",
        ] {
            assert!(check_gpu("x86_64", invalid).is_err(), "{invalid}");
        }
        assert!(check_gpu("aarch64", "12.0, 590.00").is_err());
    }
}
