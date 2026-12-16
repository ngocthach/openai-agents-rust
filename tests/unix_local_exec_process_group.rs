//! A UnixLocal `exec` runs in its own process group. A cancelled call or a timeout stops every
//! process the command started, not only the shell that leads it, and leaves other commands
//! alone.
#![cfg(all(feature = "sandbox", unix))]

use std::sync::Arc;
use std::time::{Duration, Instant};

use openai_agents_sdk::sandbox::ErrorCode;
use openai_agents_sdk::sandbox::sandboxes::unix_local::UnixLocalSandboxClient;
use openai_agents_sdk::sandbox::session::{ExecRequest, SandboxClient, SandboxSession};

async fn session() -> Arc<dyn SandboxSession> {
    let session = UnixLocalSandboxClient::new()
        .create(None)
        .await
        .expect("created");
    session.start().await.expect("started");
    session
}

/// Wait for the command to report the pid of the background process it started.
async fn background_pid(session: &Arc<dyn SandboxSession>, file: &str) -> i32 {
    let deadline = Instant::now() + Duration::from_secs(10);
    loop {
        if let Ok(bytes) = session.read_file(file).await
            && let Ok(pid) = String::from_utf8_lossy(&bytes).trim().parse()
        {
            return pid;
        }
        assert!(Instant::now() < deadline, "the command never started");
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
}

fn alive(pid: i32) -> bool {
    // SAFETY: signal 0 only checks that the process exists.
    unsafe { libc::kill(pid, 0) == 0 }
}

/// Whether `pid` stops within a few seconds (an orphan is reaped by init shortly after it dies).
async fn stops(pid: i32) -> bool {
    let deadline = Instant::now() + Duration::from_secs(5);
    while Instant::now() < deadline {
        if !alive(pid) {
            return true;
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    false
}

/// Python's `test_unix_local_exec_cancellation_stops_only_its_group`.
#[tokio::test]
async fn a_cancelled_exec_stops_only_its_own_group() {
    let session = session().await;
    let survivor = {
        let session = session.clone();
        tokio::spawn(async move { session.exec(ExecRequest::shell("sleep 1; echo done")).await })
    };
    let cancelled = {
        let session = session.clone();
        tokio::spawn(async move {
            session
                .exec(ExecRequest::shell("sleep 30 & echo $! > child.pid; wait"))
                .await
        })
    };
    let child = background_pid(&session, "child.pid").await;
    assert!(alive(child));

    cancelled.abort();
    assert!(cancelled.await.unwrap_err().is_cancelled());

    assert!(
        stops(child).await,
        "the background process outlived the cancelled exec"
    );
    let survived = survivor.await.unwrap().expect("the other exec finishes");
    assert_eq!(survived.stdout, b"done\n");
}

/// Python's `test_unix_local_exec_timeout_still_stops_child_after_shell_exit`: the shell exits
/// at once, but the process it left behind holds the output pipe until the timeout stops it.
#[tokio::test]
async fn a_timeout_stops_the_group_after_the_shell_exits() {
    let session = session().await;
    let started = Instant::now();
    let error = session
        .exec(
            ExecRequest::shell("sleep 30 & echo $! > child.pid")
                .with_timeout(Some(Duration::from_millis(500))),
        )
        .await
        .expect_err("the pipe stays open until the timeout");
    assert_eq!(error.code, ErrorCode::ExecTimeout);
    assert!(started.elapsed() < Duration::from_secs(10));

    let child = background_pid(&session, "child.pid").await;
    assert!(
        stops(child).await,
        "the background process outlived the timeout"
    );
}

/// An exec that finishes normally still returns its output and exit code.
#[tokio::test]
async fn a_finished_exec_returns_its_output() {
    let session = session().await;
    let result = session
        .exec(ExecRequest::shell("echo out; echo err >&2; exit 3"))
        .await
        .expect("ran");
    assert_eq!(result.stdout, b"out\n");
    // The confined login shell can add its own notice ahead of the command's output.
    assert!(result.stderr.ends_with(b"err\n"), "{:?}", result.stderr);
    assert_eq!(result.exit_code, 3);
}
