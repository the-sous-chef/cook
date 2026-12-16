//! Process groups shared by runtime setup and inference.
use std::{
    fmt, fs,
    process::{ExitStatus, Stdio},
    time::Duration,
};

use anyhow::{Context, Result};
use tokio::{
    process::{Child, Command},
    time::{sleep, timeout},
};

#[derive(Debug)]
pub(crate) enum ProcessExit {
    Engine(ExitStatus),
    Setup(ExitStatus),
}

impl fmt::Display for ProcessExit {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Engine(_) => write!(f, "The engine exited unexpectedly"),
            Self::Setup(status) => write!(f, "Runtime preparation exited with {status}"),
        }
    }
}

impl std::error::Error for ProcessExit {}

pub(crate) struct Process {
    pub child: Child,
    group: i32,
}

impl Process {
    pub fn spawn(mut command: Command, output: &fs::File) -> Result<Self> {
        command
            .stdin(Stdio::null())
            .stdout(output.try_clone()?)
            .stderr(output.try_clone()?)
            .process_group(0)
            .kill_on_drop(true);
        // The engine binds its own Unix socket. Restrict it from its first creation,
        // including the interval before readiness lets us verify its mode.
        unsafe {
            command.pre_exec(|| {
                libc::umask(0o077);
                Ok(())
            });
        }
        let child = command.spawn()?;
        let group = child.id().context("Process has no PID")? as i32;
        Ok(Self { child, group })
    }

    fn signal(&self, signal: i32) {
        // A freshly spawned process group includes the engine's worker processes.
        unsafe {
            libc::kill(-self.group, signal);
        }
    }

    pub async fn shutdown(&mut self) {
        self.signal(libc::SIGTERM);
        let _ = timeout(Duration::from_secs(10), async {
            let _ = self.child.wait().await;
            while unsafe { libc::kill(-self.group, 0) } == 0 {
                sleep(Duration::from_millis(50)).await;
            }
        })
        .await;
        self.signal(libc::SIGKILL);
        let _ = self.child.wait().await;
        self.group = 0;
    }
}

impl Drop for Process {
    fn drop(&mut self) {
        if self.group != 0 {
            self.signal(libc::SIGKILL);
        }
    }
}
