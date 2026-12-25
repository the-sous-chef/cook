//! A loopback Hub that can close a real socket in the middle of a response.
use super::*;
use sha2::{Digest, Sha256};
use tokio::{
    io::{AsyncBufReadExt, AsyncWriteExt, BufReader},
    net::TcpListener,
};

const DATA: &[u8] = b"abcdefghijklmnop";
const NAME: &str = "model.safetensors";

struct Reply {
    offset: usize,
    status: &'static str,
    headers: &'static str,
    body: &'static [u8],
}

const BROKEN: Reply = Reply {
    offset: 0,
    status: "200 OK",
    headers: "Content-Length: 16",
    body: b"abcde",
};
const REST: Reply = Reply {
    offset: 5,
    status: "206 Partial Content",
    headers: "Content-Range: bytes 5-15/16\r\nContent-Length: 11",
    body: b"fghijklmnop",
};
const FULL: Reply = Reply {
    body: DATA,
    ..BROKEN
};

// Each entry represents a GET. The Hub returns a new redirect on every
// HEAD, with the digest on that response, never on the storage response.
async fn fetch(home: &Path, replies: Vec<Reply>) -> Result<()> {
    let recipe = tests::recipe(home);
    let listener = TcpListener::bind("127.0.0.1:0").await?;
    let origin = format!("http://{}", listener.local_addr()?);
    let server = tokio::spawn(async move {
        for reply in replies {
            loop {
                let (mut conn, _) = listener.accept().await.unwrap();
                let mut lines = BufReader::new(&mut conn).lines();
                let request = lines.next_line().await.unwrap().unwrap();
                let mut range = None;
                while let Some(line) = lines.next_line().await.unwrap() {
                    if line.is_empty() {
                        break;
                    }
                    if let Some(value) = line.to_ascii_lowercase().strip_prefix("range: ") {
                        range = Some(value.to_owned());
                    }
                }
                if request.starts_with("HEAD ") {
                    assert!(range.is_none());
                    let head = format!(
                        "HTTP/1.1 302 Found\r\nLocation: /storage\r\nX-Repo-Commit: {}\r\nX-Linked-ETag: \"{:x}\"\r\nX-Linked-Size: 16\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
                        "d".repeat(40),
                        Sha256::digest(DATA)
                    );
                    conn.write_all(head.as_bytes()).await.unwrap();
                    continue;
                }
                assert!(request.starts_with("GET "));
                assert_eq!(
                    range,
                    (reply.offset > 0).then(|| format!("bytes={}-", reply.offset))
                );
                let head = format!(
                    "HTTP/1.1 {}\r\n{}\r\nConnection: close\r\n\r\n",
                    reply.status, reply.headers
                );
                conn.write_all(head.as_bytes()).await.unwrap();
                conn.write_all(reply.body).await.unwrap();
                conn.shutdown().await.unwrap();
                break;
            }
        }
    });
    let client = http_client(false, reqwest::redirect::Policy::limited(5))?;
    let phase = watch::channel(Phase::Downloading(None)).0;
    let log = home.join("test.log");
    let mut fetch = Fetch {
        hub: http_client(false, reqwest::redirect::Policy::none())?,
        client: &client,
        source: &recipe.model.source,
        selected_files: None,
        role: Role::Main,
        required: &[],
        origin: &origin,
        token: None,
        snapshot: home,
        phase: &phase,
        log: &log,
        completed: 0,
        total: Some(1),
    };
    let result = tokio::time::timeout(Duration::from_secs(15), fetch.file(NAME, true)).await?;
    tokio::time::timeout(Duration::from_secs(2), server).await??;
    if let Some(artifact) = result? {
        assert_eq!(artifact.size, DATA.len() as u64);
    }
    Ok(())
}

fn partial(home: &Path) -> Option<PathBuf> {
    fs::read_dir(home)
        .unwrap()
        .map(|e| e.unwrap().path())
        .find(|p| {
            p.file_name()
                .unwrap()
                .to_string_lossy()
                .ends_with(".partial")
        })
}

#[tokio::test]
async fn reset_resumes_at_the_last_written_byte() {
    let temp = tempfile::tempdir().unwrap();
    let root = temp.path();
    fetch(root, vec![BROKEN, REST]).await.unwrap();
    assert_eq!(fs::read(root.join(NAME)).unwrap(), DATA);
    assert!(partial(root).is_none());
    let log = fs::read_to_string(root.join("test.log")).unwrap();
    assert!(log.contains("Retrying model.safetensors in 1s"));
    assert!(log.contains("Resuming model.safetensors at byte 5"));
}

#[tokio::test]
async fn exhausted_retries_leave_a_resumable_file_and_no_published_weight() {
    let temp = tempfile::tempdir().unwrap();
    let home = temp.path();
    const FAIL: Reply = Reply {
        offset: 5,
        status: "503 Service Unavailable",
        headers: "Content-Length: 0",
        body: b"",
    };
    assert!(fetch(home, vec![BROKEN, FAIL, FAIL, FAIL]).await.is_err());
    assert!(!home.join(NAME).exists());
    assert_eq!(fs::read(partial(home).unwrap()).unwrap(), BROKEN.body);
    let log = fs::read_to_string(home.join("test.log")).unwrap();
    for delay in [1, 2, 4] {
        assert!(log.contains(&format!("in {delay}s")));
    }
    fetch(home, vec![REST]).await.unwrap();
    assert_eq!(fs::read(home.join(NAME)).unwrap(), DATA);
    assert!(partial(home).is_none());
}

#[tokio::test]
async fn invalid_ranges_never_append_and_a_full_response_replaces_the_prefix() {
    let temp = tempfile::tempdir().unwrap();
    let home = temp.path();
    for (i, headers) in [
        "Content-Range: bytes 4-15/16",
        "Content-Range: bytes 5-15/17",
        "Content-Range: bytes 5-14/16",
        "Content-Length: 11",
        "Content-Range: bytes 5-15/16\r\nContent-Length: 10",
    ]
    .into_iter()
    .enumerate()
    {
        let mut replies = Vec::new();
        if i == 0 {
            replies.push(BROKEN);
        }
        replies.push(Reply { headers, ..REST });
        let err = fetch(home, replies).await.unwrap_err();
        assert!(format!("{err:#}").contains("Invalid Content-Range"));
        assert_eq!(fs::read(partial(home).unwrap()).unwrap(), BROKEN.body);
        assert!(!home.join(NAME).exists());
    }
    fetch(home, vec![Reply { offset: 5, ..FULL }])
        .await
        .unwrap();
    assert_eq!(fs::read(home.join(NAME)).unwrap(), DATA);
}

#[tokio::test]
async fn rejected_range_restarts_without_appending() {
    let temp = tempfile::tempdir().unwrap();
    fetch(
        temp.path(),
        vec![
            BROKEN,
            Reply {
                offset: 5,
                status: "416 Range Not Satisfiable",
                headers: "Content-Range: bytes */16",
                body: b"",
            },
            FULL,
        ],
    )
    .await
    .unwrap();
    assert_eq!(fs::read(temp.path().join(NAME)).unwrap(), DATA);
}

#[tokio::test]
async fn wrong_digest_discards_even_a_correct_length_resumed_weight() {
    let temp = tempfile::tempdir().unwrap();
    let home = temp.path();
    let err = fetch(
        home,
        vec![
            Reply {
                body: b"xxxxx",
                ..BROKEN
            },
            REST,
        ],
    )
    .await
    .unwrap_err();
    assert!(format!("{err:#}").contains("SHA-256 mismatch"));
    assert!(partial(home).is_none());
    assert!(!home.join(NAME).exists());
    fetch(home, vec![FULL]).await.unwrap();
    assert_eq!(fs::read(home.join(NAME)).unwrap(), DATA);
}

#[tokio::test]
async fn cancelling_backoff_preserves_only_the_pinned_prefix() {
    let temp = tempfile::tempdir().unwrap();
    let root = temp.path();
    // Drop the future after the interrupted response has flushed to disk.
    let stopped = async {
        loop {
            if fs::read_to_string(root.join("test.log")).is_ok_and(|s| s.contains("Retrying")) {
                return;
            }
            sleep(Duration::from_millis(5)).await;
        }
    };
    tokio::select! {
        _ = stopped => (),
        result = fetch(root, vec![BROKEN]) => panic!("expected retry: {result:?}"),
    }
    let path = partial(root).unwrap();
    let digest = format!("{:x}", Sha256::digest(DATA));
    assert_eq!(Partial::weight(root, NAME, &digest).path, path);
    assert_ne!(
        Partial::weight(root, "other.safetensors", &digest).path,
        path
    );
    assert_ne!(Partial::weight(root, NAME, &"0".repeat(64)).path, path);
    assert!(!root.join(NAME).exists());
    fetch(root, vec![REST]).await.unwrap();
    assert_eq!(fs::read(root.join(NAME)).unwrap(), DATA);
}

#[tokio::test]
async fn oversized_partial_is_replaced_and_permanent_errors_are_not_retried() {
    let temp = tempfile::tempdir().unwrap();
    let root = temp.path();
    let staged = Partial::weight(root, NAME, &format!("{:x}", Sha256::digest(DATA)));
    fs::write(&staged.path, [0u8; 17]).unwrap();
    let forbidden = Reply {
        status: "403 Forbidden",
        headers: "Content-Length: 0",
        body: b"",
        offset: 0,
    };
    let error = fetch(root, vec![forbidden]).await.unwrap_err();
    assert!(error.is::<auth::Denied>());
    assert!(
        !fs::read_to_string(root.join("test.log"))
            .unwrap()
            .contains("Retrying")
    );
    assert!(!root.join(NAME).exists());
    fetch(root, vec![FULL]).await.unwrap();
    assert_eq!(fs::read(root.join(NAME)).unwrap(), DATA);
}
