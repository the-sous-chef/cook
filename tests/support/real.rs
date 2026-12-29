use std::{
    fs,
    net::TcpListener,
    os::unix::fs::PermissionsExt,
    process::{Command, Stdio},
};

use anyhow::{Context, Result, ensure};
use tempfile::TempDir;
use tokio::{io::AsyncWriteExt, net::UnixStream};

mod catalog;

pub struct Cook {
    registry: String,
    pub home: TempDir,
    pub port: u16,
}

impl Cook {
    pub fn new() -> Result<Self> {
        let home = tempfile::Builder::new()
            .prefix("cook-live-")
            .permissions(fs::Permissions::from_mode(0o700))
            .tempdir_in("/tmp")?;
        let port = TcpListener::bind("127.0.0.1:0")?.local_addr()?.port();
        eprintln!("Testing {} on port {port}", home.path().display());
        let registry = catalog::start(home.path())?;
        Ok(Self {
            home,
            port,
            registry,
        })
    }

    pub fn command(&self, args: &[&str]) -> Command {
        let mut command = Command::new(env!("CARGO_BIN_EXE_cook"));
        command
            .args(args)
            .env("COOK_HOME", self.home.path())
            .env("HF_HOME", self.home.path().join("external-hf"))
            .env("HF_HUB_CACHE", self.home.path().join("external-hf/hub"))
            .env("COOK_PORT", self.port.to_string());
        // These engine tests seed files for the recipes in this checkout.
        if matches!(args, ["pull" | "up", ..]) {
            command.args(["--url", &self.registry, "--insecure"]);
        }
        command
    }

    pub async fn check(&self, args: &[&str]) -> Result<String> {
        let mut command = tokio::process::Command::from(self.command(args));
        command.kill_on_drop(true);
        let output = if args.last() == Some(&"-") {
            let mut child = command
                .stdin(Stdio::piped())
                .stdout(Stdio::piped())
                .stderr(Stdio::piped())
                .spawn()?;
            child.stdin.take().unwrap().write_all(b"Say hello").await?;
            child.wait_with_output().await?
        } else {
            command.output().await?
        };
        if !output.status.success() {
            let name = args.get(1).unwrap_or(&"controller");
            let log = fs::read_to_string(self.home.path().join(format!("{name}.log")))
                .unwrap_or_default();
            anyhow::bail!(
                "cook {args:?}: {}\n{}",
                String::from_utf8_lossy(&output.stderr),
                log.lines()
                    .skip(log.lines().count().saturating_sub(20))
                    .collect::<Vec<_>>()
                    .join("\n")
            );
        }
        Ok(String::from_utf8(output.stdout)?)
    }

    pub async fn peer(&self, socket: &str) -> Result<i32> {
        UnixStream::connect(self.home.path().join(socket))
            .await?
            .peer_cred()?
            .pid()
            .context("Missing socket peer PID")
    }
}

impl Drop for Cook {
    fn drop(&mut self) {
        // Also stop the detached controller on a failed assertion.
        if self.home.path().join("control.sock").exists() {
            let _ = self.command(&["stop"]).output();
        }
    }
}

// Each worker launched by Cook leads a separate process group. Sample RSS
// across those groups and the controller, without reading command lines.
pub fn rss_kib(controller: i32) -> Result<u64> {
    let output = Command::new("ps")
        .args(["-axo", "ppid=,pgid=,rss="])
        .output()?;
    ensure!(output.status.success(), "Cannot sample process memory");
    let table = String::from_utf8(output.stdout)?;
    let mut rows = Vec::new();
    for line in table.lines() {
        let mut fields = line.split_whitespace();
        let ppid: i32 = fields.next().context("Missing parent PID")?.parse()?;
        let group: i32 = fields.next().context("Missing process group")?.parse()?;
        let rss: u64 = fields.next().context("Missing RSS")?.parse()?;
        rows.push((ppid, group, rss));
    }
    let mut groups = vec![controller];
    for &(ppid, group, _) in &rows {
        if ppid == controller {
            groups.push(group);
        }
    }
    Ok(rows
        .iter()
        .filter(|(_, group, _)| groups.contains(group))
        .map(|row| row.2)
        .sum())
}
