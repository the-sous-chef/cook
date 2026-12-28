//! Only send facts used by the resolver. Never serialize diagnostic output,
//! local paths, device identifiers, environment variables or the engine cache.
use std::{
    env::consts::{ARCH, OS},
    path::Path,
    time::Duration,
};

use crate::{requirements::physical_memory, security};
use serde_json::{Value, json};

async fn probe(program: &str, args: &[&str]) -> Option<String> {
    let mut command = security::command(program);
    command.env("LC_ALL", "C").args(args).kill_on_drop(true);
    let result = tokio::time::timeout(Duration::from_secs(4), command.output())
        .await
        .ok()?
        .ok()?;
    result
        .status
        .success()
        .then(|| String::from_utf8_lossy(&result.stdout).trim().to_owned())
}

fn fields(text: &str, name: &str) -> Option<String> {
    text.lines()
        .filter_map(|line| line.split_once(':'))
        .find(|(key, _)| key.trim() == name)
        .map(|(_, value)| value.trim().to_owned())
}

#[cfg(any(target_os = "linux", test))]
fn nvidia(text: &str) -> Vec<Value> {
    text.lines()
        .filter_map(|line| {
            let columns: Vec<_> = line.split(',').map(str::trim).collect();
            let [name, capability, driver, total, free] = columns.as_slice() else {
                return None;
            };
            let mib = |s: &str| s.parse::<u64>().ok()?.checked_mul(1024 * 1024);
            let mut gpu = json!({
                "vendor":"nvidia","name":name,"compute_capability":capability,
                "driver":driver, "vram_bytes":mib(total),"available_vram_bytes":mib(free)
            });
            gpu.as_object_mut()?.retain(|_, v| !v.is_null());
            Some(gpu)
        })
        .collect()
}

#[cfg(target_os = "linux")]
pub(super) fn medium(path: &Path) -> Option<&'static str> {
    use std::{fs, os::unix::fs::MetadataExt};
    let dev = fs::metadata(path).ok()?.dev();
    let block = fs::canonicalize(format!(
        "/sys/dev/block/{}:{}",
        libc::major(dev),
        libc::minor(dev)
    ))
    .ok()?;
    for parent in block.ancestors() {
        if let Ok(flag) = fs::read_to_string(parent.join("queue/rotational")) {
            return match flag.trim() {
                "0" if parent.file_name()?.to_str()?.starts_with("nvme") => Some("nvme"),
                "0" => Some("ssd"),
                "1" => Some("rotational"),
                _ => None,
            };
        }
    }
    None
}

#[cfg(target_os = "macos")]
fn available_memory(vm: &str) -> Option<u64> {
    let size = vm
        .split_once("page size of ")?
        .1
        .split_whitespace()
        .next()?
        .parse::<u64>()
        .ok()?;
    let count = |key| fields(vm, key)?.trim_end_matches('.').parse::<u64>().ok();
    count("Pages free")?
        .checked_add(count("Pages inactive")?)?
        .checked_mul(size)
}

pub(super) fn volume(home: &Path) -> std::path::PathBuf {
    let root = home.join("models");
    root.ancestors()
        .find(|path| path.is_dir())
        .unwrap_or(home)
        .to_owned()
}

pub(super) async fn profile(home: &Path) -> Value {
    let volume = volume(home);
    let mut hardware = json!({
        "os": OS, "arch": ARCH,
        "ram_bytes": physical_memory(),
        "free_model_bytes": fs2::available_space(&volume).ok(),
        "unified_memory": false, "gpus": [], "cpu_features": []
    });
    #[cfg(target_os = "macos")]
    {
        let (os, cpu, vm, disk) = tokio::join!(
            probe("/usr/bin/sw_vers", &["-productVersion"]),
            probe("/usr/sbin/sysctl", &["-n", "machdep.cpu.brand_string"]),
            probe("/usr/bin/vm_stat", &[]),
            disk_info(&volume)
        );
        hardware["os_version"] = json!(os);
        hardware["cpu"] = json!(cpu);
        hardware["available_ram_bytes"] = json!(vm.as_deref().and_then(available_memory));
        hardware["model_storage"] = json!(disk);
        if ARCH == "aarch64" {
            hardware["unified_memory"] = json!(true);
            hardware["gpus"] = json!([{"vendor":"apple", "name":cpu, "driver":os}]);
        }
    }
    #[cfg(target_os = "linux")]
    {
        use std::fs;
        hardware["os_version"] = json!(probe("uname", &["-r"]).await);
        let cpu = fs::read_to_string("/proc/cpuinfo").unwrap_or_default();
        hardware["cpu"] = json!(fields(&cpu, "model name").or_else(|| fields(&cpu, "Processor")));
        let mem = fs::read_to_string("/proc/meminfo").unwrap_or_default();
        hardware["available_ram_bytes"] = json!(fields(&mem, "MemAvailable").and_then(|m| {
            m.split_whitespace()
                .next()?
                .parse::<u64>()
                .ok()?
                .checked_mul(1024)
        }));
        hardware["model_storage"] = json!(medium(&volume));
        #[cfg(target_arch = "x86_64")]
        if std::is_x86_feature_detected!("avx2") {
            hardware["cpu_features"] = json!(["avx2"]);
        }
        #[cfg(target_arch = "aarch64")]
        if std::arch::is_aarch64_feature_detected!("dotprod") {
            hardware["cpu_features"] = json!(["dotprod"]);
        }
        if let Some(data) = probe(
            "nvidia-smi",
            &[
                "--query-gpu=name,compute_cap,driver_version,memory.total,memory.free",
                "--format=csv,noheader,nounits",
            ],
        )
        .await
        {
            hardware["gpus"] = json!(nvidia(&data));
        }
    }
    hardware
        .as_object_mut()
        .unwrap()
        .retain(|_, v| !v.is_null());
    hardware
}

#[cfg(target_os = "macos")]
async fn disk_info(volume: &Path) -> Option<&'static str> {
    // The APFS data volume can be mounted through a firmlink such as /Users.
    let df = probe("/bin/df", &["-P", volume.to_str()?]).await?;
    let device = df.lines().nth(1)?.split_whitespace().next()?;
    if !device.starts_with("/dev/disk") {
        return None;
    }
    let disk = probe("/usr/sbin/diskutil", &["info", device]).await?;
    match fields(&disk, "Solid State")?.as_str() {
        "Yes" => Some("ssd"),
        "No" => Some("rotational"),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn gpu_memory_is_per_device_and_missing_information_is_not_zero() {
        let gpus = nvidia(
            "RTX 5090, 12.0, 580.95.05, 32768, 16384\nGB10, 12.1, 580.95.05, [N/A], [N/A]\n",
        );
        assert_eq!(gpus[0]["vram_bytes"], 32u64 << 30);
        assert_eq!(gpus[0]["available_vram_bytes"], 16u64 << 30);
        assert_eq!(gpus[1]["compute_capability"], "12.1");
        assert!(gpus[1].get("vram_bytes").is_none());
    }
    #[cfg(target_os = "macos")]
    #[test]
    fn estimates_reclaimable_pages_using_the_reported_page_size() {
        assert_eq!(
            available_memory("VM (page size of 16384 bytes)\nPages free: 10.\nPages inactive: 20."),
            Some(30 * 16384)
        );
    }
}
