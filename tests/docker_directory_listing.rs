//! Docker directory listings report every file name exactly, whatever characters it holds: the
//! names come from the listing script's NUL-separated paths, never from `ls`'s display text.
#![cfg(all(feature = "sandbox", unix))]

use std::os::unix::ffi::OsStrExt;
use std::path::PathBuf;
use std::sync::Arc;

use openai_agents_sdk::sandbox::manifest::Manifest;
use openai_agents_sdk::sandbox::sandboxes::docker::{
    DockerRunner, DockerSandboxClient, DockerSandboxClientOptions,
};
use openai_agents_sdk::sandbox::types::ExecResult;
use openai_agents_sdk::sandbox::{ErrorCode, SandboxClient, SandboxResult, SandboxSession};

const ROOT: &str = "/workspace";

/// Runs the listing script on this host, with a temporary directory standing in for the
/// container's workspace; every other command (path resolution, start-up) succeeds.
#[derive(Debug)]
struct HostListing {
    host_root: PathBuf,
    /// Replaces the script's output when set.
    canned: Option<Vec<u8>>,
}

#[async_trait::async_trait]
impl DockerRunner for HostListing {
    async fn run(&self, argv: &[String], _stdin: Option<&[u8]>) -> SandboxResult<ExecResult> {
        let ok = |stdout: Vec<u8>| ExecResult {
            stdout,
            stderr: Vec::new(),
            exit_code: 0,
        };
        let listing = argv.windows(3).position(|window| {
            window[0] == "sh" && window[1] == "-c" && window[2].contains("emit_batch")
        });
        let Some(script) = listing else {
            return Ok(ok(b"container-id\n".to_vec()));
        };
        if let Some(canned) = &self.canned {
            return Ok(ok(canned.clone()));
        }
        let host = self.host_root.to_string_lossy().into_owned();
        let target = argv[script + 4].replacen(ROOT, &host, 1);
        let output = std::process::Command::new("sh")
            .args(["-c", &argv[script + 2], "sh", &target])
            .output()
            .expect("sh runs");
        // Report container paths, as the real container would.
        let stdout = String::from_utf8(output.stdout)
            .expect("UTF-8 names")
            .replace(&host, ROOT)
            .into_bytes();
        Ok(ExecResult {
            stdout,
            stderr: output.stderr,
            exit_code: output.status.code().unwrap_or(1),
        })
    }
}

async fn session(runner: HostListing) -> Arc<dyn SandboxSession> {
    DockerSandboxClient::with_options(DockerSandboxClientOptions::new("image"))
        .with_runner(Arc::new(runner))
        .create(Some(Manifest::new().with_root(ROOT)))
        .await
        .expect("created")
}

/// Python's `test_docker_ls_preserves_names_*`: names with newlines, arrows, tabs, quotes,
/// leading dashes and dots come back exactly, in byte order, with their kinds and sizes.
#[tokio::test]
async fn names_are_reported_exactly() {
    let host = tempfile::tempdir().unwrap();
    // Canonical, so the stand-in root matches what `cd -P` reports on macOS (`/private/var`).
    let host_root = host.path().canonicalize().unwrap();
    let dir = host_root.join("dir");
    std::fs::create_dir(&dir).unwrap();
    let files = [
        "line\nbreak",
        "a -> b",
        "tab\tname",
        "-dash",
        ".hidden",
        "..dots",
        "space name",
        "quote\"name",
        "back\\slash",
    ];
    for name in files {
        std::fs::write(dir.join(name), name.as_bytes()).unwrap();
    }
    std::fs::create_dir(dir.join("sub dir")).unwrap();
    std::os::unix::fs::symlink("line\nbreak", dir.join("link -> x")).unwrap();

    let session = session(HostListing {
        host_root: host_root.clone(),
        canned: None,
    })
    .await;
    let listing = session.ls("dir").await.expect("listed");

    let mut expected: Vec<&str> = files.to_vec();
    expected.extend(["sub dir", "link -> x"]);
    expected.sort_unstable_by(|left, right| left.as_bytes().cmp(right.as_bytes()));
    let names: Vec<&str> = listing.iter().map(|entry| entry.name.as_str()).collect();
    assert_eq!(names, expected);
    for entry in &listing {
        assert_eq!(entry.path, format!("{ROOT}/dir/{}", entry.name));
        assert_eq!(entry.is_dir, entry.name == "sub dir", "{}", entry.name);
        assert_eq!(
            entry.is_symlink,
            entry.name == "link -> x",
            "{}",
            entry.name
        );
        if files.contains(&entry.name.as_str()) {
            assert_eq!(entry.size, Some(entry.name.len() as u64), "{}", entry.name);
        }
    }

    // Listing a file reports that file alone; an empty directory lists nothing.
    let file = session.ls("dir/a -> b").await.expect("listed a file");
    assert_eq!(file.len(), 1);
    assert_eq!(file[0].path, format!("{ROOT}/dir/a -> b"));
    std::fs::create_dir(host_root.join("empty")).unwrap();
    assert!(session.ls("empty").await.expect("listed").is_empty());
    assert!(
        dir.join(std::ffi::OsStr::from_bytes(b"line\nbreak"))
            .exists()
    );
}

/// Python's `test_parse_directory_listing_rejects_*`: output that does not pair exact child
/// paths with metadata is refused rather than guessed at.
#[tokio::test]
async fn a_malformed_listing_is_refused() {
    let row = b"-rw-r--r-- 1 root root 5 Jan  1 00:00 shown\n";
    let batch = |count: &str, paths: &[&str], rows: &[u8]| {
        let mut out = format!("{count}\0").into_bytes();
        for path in paths {
            out.extend_from_slice(path.as_bytes());
            out.push(0);
        }
        out.extend_from_slice(rows);
        out.push(0);
        out
    };
    let cases: Vec<(&str, Vec<u8>)> = vec![
        (
            "outside the directory",
            batch("1", &["/workspace/other/x"], row),
        ),
        ("grandchild", batch("1", &["/workspace/dir/a/b"], row)),
        ("dot-dot", batch("1", &["/workspace/dir/.."], row)),
        ("count mismatch", batch("2", &["/workspace/dir/a"], row)),
        ("bad count", batch("x", &["/workspace/dir/a"], row)),
        (
            "rows mismatch",
            batch("2", &["/workspace/dir/a", "/workspace/dir/b"], row),
        ),
        (
            "duplicate",
            [
                batch("1", &["/workspace/dir/a"], row),
                batch("1", &["/workspace/dir/a"], row),
            ]
            .concat(),
        ),
        (
            "truncated",
            batch("1", &["/workspace/dir/a"], row)[..20].to_vec(),
        ),
        (
            "the directory itself",
            batch(
                "1",
                &["/workspace/dir"],
                b"drwxr-xr-x 2 root root 64 Jan  1 00:00 dir\n",
            ),
        ),
    ];
    for (case, canned) in cases {
        let session = session(HostListing {
            host_root: PathBuf::new(),
            canned: Some(canned),
        })
        .await;
        let error = session.ls("dir").await.expect_err(case);
        assert_eq!(error.code, ErrorCode::ExecTransportError, "{case}: {error}");
    }
}

/// `ls` prints a batch's rows in C-locale byte order whatever order its operands came in, so
/// each row is paired with the paths sorted the same way.
#[tokio::test]
async fn rows_pair_with_paths_in_byte_order() {
    let canned = b"2\0/workspace/dir/b\0/workspace/dir/a\0\
drwxr-xr-x 2 root root 64 Jan  1 00:00 a\n\
-rw-r--r-- 1 root root 7 Jan  1 00:00 b\n\0"
        .to_vec();
    let session = session(HostListing {
        host_root: PathBuf::new(),
        canned: Some(canned),
    })
    .await;
    let listing = session.ls("dir").await.expect("listed");
    let shape: Vec<(&str, bool, Option<u64>)> = listing
        .iter()
        .map(|entry| (entry.name.as_str(), entry.is_dir, entry.size))
        .collect();
    assert_eq!(shape[0].0, "a");
    assert!(shape[0].1);
    assert_eq!(shape[1], ("b", false, Some(7)));
}
