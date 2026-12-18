//! Process groups shared by runtime setup and inference.
use std::{
    fmt,
    path::Path,
    process::{ExitStatus, Stdio},
    time::Duration,
};

use anyhow::{Context, Result};
use tokio::{
    io::AsyncReadExt,
    process::{Child, Command},
    task::JoinHandle,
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
    output: JoinHandle<()>,
}

impl Process {
    pub fn spawn(mut command: Command, log: &Path) -> Result<Self> {
        crate::security::private_file(log, true)?;
        // Merge stdout and stderr at the source so their order survives rotation.
        let (writer, mut reader) = tokio::net::unix::pipe::pipe()?;
        let writer = writer.into_blocking_fd()?;
        command
            .stdin(Stdio::null())
            .stdout(writer.try_clone()?)
            .stderr(writer)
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
        let path = log.to_owned();
        let output = tokio::spawn(async move {
            let mut bytes = vec![0; 16 * 1024];
            while let Ok(n) = reader.read(&mut bytes).await {
                if n == 0 {
                    break;
                }
                // Keep draining the pipe even if the disk fills up.
                let _ = crate::logs::append(&path, &bytes[..n]);
            }
        });
        Ok(Self {
            child,
            group,
            output,
        })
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
        // Capture the final diagnostic before checking for a startup failure.
        if timeout(Duration::from_secs(2), &mut self.output)
            .await
            .is_err()
        {
            self.output.abort();
            let _ = (&mut self.output).await;
        }
    }
}

impl Drop for Process {
    fn drop(&mut self) {
        self.output.abort();
        if self.group != 0 {
            self.signal(libc::SIGKILL);
        }
    }
}
