#![cfg(unix)]

use std::{
    fs,
    io::Write,
    os::unix::fs::symlink,
    path::Path,
    process::{Command, Stdio},
    time::Duration,
};

use tokio::{io::AsyncReadExt, time::timeout};

fn logs(home: &Path) -> Command {
    let mut command = Command::new(env!("CARGO_BIN_EXE_cook"));
    command
        .arg("logs")
        .env("COOK_HOME", home)
        .env_remove("COOK_PORT");
    command
}

#[test]
fn selects_server_or_model_output_without_starting_cook() {
    let dir = tempfile::tempdir_in("/tmp").unwrap();
    let home = dir.path();
    fs::create_dir(home.join("logs")).unwrap();
    let large = [b'x'; 80 * 1024];
    let model = [large.as_slice(), b"\n\xffno newline"].concat();
    let cases = [
        (
            "controller.log",
            vec![],
            b"Listening on localhost\n".as_slice(),
        ),
        ("old-model.log", vec!["old-model"], model.as_slice()),
        (
            "logs/controller.jsonl",
            vec!["--json"],
            b"{\"code\":\"port_in_use\"}\n",
        ),
        (
            "logs/old-model.jsonl",
            vec!["old-model", "--json"],
            b"{\"code\":\"engine_exited\"}\n",
        ),
    ];
    for (name, _, bytes) in &cases {
        fs::write(home.join(name), bytes).unwrap();
    }
    for (_, args, bytes) in cases {
        let result = logs(home).args(args).output().unwrap();
        assert!(result.status.success(), "{:?}", result.stderr);
        assert!(result.stderr.is_empty());
        assert_eq!(result.stdout, bytes);
    }
    assert_eq!(fs::read_dir(home).unwrap().count(), 3);
}

#[test]
fn reads_retained_output_and_structured_errors_oldest_first() {
    let dir = tempfile::tempdir_in("/tmp").unwrap();
    let home = dir.path();
    fs::create_dir(home.join("logs")).unwrap();
    for (path, args) in [
        ("lfm3.log", vec!["lfm3"]),
        ("logs/controller.jsonl", vec!["--json"]),
    ] {
        for (suffix, bytes) in [(".3", "1\n"), (".2", "2\n"), (".1", "3\n"), ("", "4\n")] {
            fs::write(home.join(format!("{path}{suffix}")), bytes).unwrap();
        }
        let output = logs(home).args(args).output().unwrap();
        assert!(output.status.success(), "{output:?}");
        assert_eq!(output.stdout, b"1\n2\n3\n4\n");
    }
}

#[test]
fn missing_logs_give_a_notice_without_creating_files() {
    let dir = tempfile::tempdir_in("/tmp").unwrap();
    let home = dir.path().join("absent");
    for args in [vec![], vec!["lfm3"], vec!["--json"]] {
        let result = logs(&home).args(args).output().unwrap();
        assert!(result.status.success());
        assert!(result.stdout.is_empty());
        assert!(!result.stderr.is_empty());
    }
    assert!(!home.exists());
}

#[test]
fn rejects_invalid_names_and_unsafe_files() {
    let dir = tempfile::tempdir_in("/tmp").unwrap();
    let home = dir.path();
    let other = tempfile::tempdir_in("/tmp").unwrap();
    fs::write(other.path().join("controller.jsonl"), "private").unwrap();
    symlink(other.path(), home.join("logs")).unwrap();
    symlink(other.path().join("controller.jsonl"), home.join("lfm3.log")).unwrap();
    fs::create_dir(home.join("controller.log")).unwrap();
    symlink(
        other.path().join("controller.jsonl"),
        home.join("qwen4.log.1"),
    )
    .unwrap();
    for args in [
        vec!["../escape"],
        vec!["qwen4"],
        vec!["controller"],
        vec!["--json"],
        vec!["lfm3"],
        vec![],
    ] {
        let result = logs(home).args(args).output().unwrap();
        assert!(!result.status.success());
        assert!(result.stdout.is_empty());
        assert!(!result.stderr.is_empty());
    }
}

#[tokio::test]
async fn follow_waits_for_creation_then_tracks_appends_truncation_and_replacement() {
    let dir = tempfile::tempdir_in("/tmp").unwrap();
    let home = dir.path();
    let path = home.join("controller.log");
    let mut child = tokio::process::Command::from(logs(home))
        .arg("-f")
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .kill_on_drop(true)
        .spawn()
        .unwrap();
    let mut output = child.stdout.take().unwrap();
    timeout(Duration::from_secs(8), async {
        let mut byte = [0];
        assert!(
            timeout(Duration::from_millis(300), output.read(&mut byte))
                .await
                .is_err()
        );
        assert!(!path.exists());
        for part in ["startup\n", "new output", "short", "replaced\n"] {
            match part {
                "new output" => fs::OpenOptions::new()
                    .append(true)
                    .open(&path)
                    .unwrap()
                    .write_all(part.as_bytes())
                    .unwrap(),
                "replaced\n" => {
                    fs::rename(&path, home.join("old.log")).unwrap();
                    fs::write(&path, part).unwrap();
                }
                _ => fs::write(&path, part).unwrap(),
            }
            let mut received = vec![0; part.len()];
            output.read_exact(&mut received).await.unwrap();
            assert_eq!(received, part.as_bytes());
        }
        // Include the last write to the previous generation even if it
        // rotates before the next poll. Never replay its earlier bytes.
        fs::OpenOptions::new()
            .append(true)
            .open(&path)
            .unwrap()
            .write_all(b"last\n")
            .unwrap();
        fs::rename(&path, home.join("controller.log.1")).unwrap();
        fs::write(&path, "first\n").unwrap();
        let mut received = [0; 11];
        output.read_exact(&mut received).await.unwrap();
        assert_eq!(&received, b"last\nfirst\n");
        assert_eq!(
            unsafe { libc::kill(child.id().unwrap() as i32, libc::SIGINT) },
            0
        );
        let result = child.wait_with_output().await.unwrap();
        assert!(result.stderr.is_empty());
        assert!(!result.status.success());
    })
    .await
    .unwrap();
}
