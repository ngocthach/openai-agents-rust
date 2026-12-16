//! UnixLocal computes its workspace fingerprint with the packaged helper script run inline. The
//! "sandbox" is the host, so a helper installed under the shared `/tmp/openai-agents/bin` path
//! could have been planted by another local user and must never be executed.

#![cfg(all(unix, feature = "sandbox"))]

use openai_agents_sdk::sandbox::runtime_helpers::{
    HELPER_INSTALL_ROOT, WORKSPACE_FINGERPRINT_HELPER,
};
use openai_agents_sdk::sandbox::sandboxes::unix_local::UnixLocalSandboxSession;
use openai_agents_sdk::sandbox::{
    Manifest, SandboxPathGrant, SandboxSession, compute_and_cache_snapshot_fingerprint,
    read_cached_snapshot_fingerprint,
};

/// Python: `test_unix_fingerprint_uses_packaged_source_and_preserves_cache_and_skips`.
#[tokio::test]
async fn unix_fingerprint_runs_the_packaged_script_and_honours_cache_and_skips() {
    let dir = tempfile::tempdir().expect("temp dir");
    let workspace = dir.path().join("workspace with spaces");
    std::fs::create_dir(&workspace).expect("create workspace");
    let durable = workspace.join("notes.txt");
    std::fs::write(&durable, "saved content").expect("write notes");
    let skipped = workspace.join("scratch.txt");
    std::fs::write(&skipped, "temporary one").expect("write scratch");
    // The helper caches its record outside the workspace, so that directory is granted, as
    // Python's test grants its cache directory.
    let cache_root = "/tmp/openai-agents/session-state";
    std::fs::create_dir_all(cache_root).expect("create the cache root");
    let session = UnixLocalSandboxSession::new(
        Manifest::new()
            .with_root(workspace.to_string_lossy().into_owned())
            .with_extra_path_grant(SandboxPathGrant::new(cache_root).expect("grant")),
        false,
    )
    .expect("session");
    session
        .register_persist_workspace_skip_path("scratch.txt")
        .expect("register skip path");

    let command = session
        .workspace_fingerprint_helper_command()
        .await
        .expect("helper command");
    assert_eq!(command[..2], ["/bin/sh", "-c"]);
    assert_eq!(command[2], WORKSPACE_FINGERPRINT_HELPER.content);
    assert!(
        command
            .iter()
            .all(|arg| !arg.starts_with(HELPER_INSTALL_ROOT)),
        "{:?}",
        &command[3..]
    );

    let first = compute_and_cache_snapshot_fingerprint(&session, Some("test-version"))
        .await
        .expect("fingerprint");
    assert_eq!(first.version, "test-version");
    assert_eq!(
        read_cached_snapshot_fingerprint(&session)
            .await
            .expect("cached"),
        first
    );
    std::fs::write(&skipped, "temporary two").expect("rewrite scratch");
    assert_eq!(
        compute_and_cache_snapshot_fingerprint(&session, Some("test-version"))
            .await
            .expect("fingerprint"),
        first
    );
    std::fs::write(&durable, "changed saved content").expect("rewrite notes");
    assert_ne!(
        compute_and_cache_snapshot_fingerprint(&session, Some("test-version"))
            .await
            .expect("fingerprint"),
        first
    );
    assert_ne!(
        compute_and_cache_snapshot_fingerprint(&session, Some("another-version"))
            .await
            .expect("fingerprint"),
        first
    );
}
