//! A workspace archive restored into a backend never gives a regular file setuid or setgid:
//! the bits are cleared before the bytes leave the host, while ordinary modes, directory
//! setgid/sticky bits, contents and extension records are kept.
#![cfg(feature = "sandbox")]

use std::io::Read;
use std::sync::{Arc, Mutex};

use openai_agents_sdk::sandbox::archive::prepare_tar_bytes_for_hydration;
use openai_agents_sdk::sandbox::sandboxes::docker::{
    DockerRunner, DockerSandboxClient, DockerSandboxClientOptions,
};
use openai_agents_sdk::sandbox::types::ExecResult;
use openai_agents_sdk::sandbox::{SandboxClient, SandboxResult};

const LONG_NAME: &str = "a-directory-name-that-is-long-enough/to-need-a-gnu-long-name-record/\
                         because-it-is-over-one-hundred-bytes/tool";

fn file(builder: &mut tar::Builder<Vec<u8>>, path: &str, mode: u32, contents: &[u8]) {
    let mut header = tar::Header::new_gnu();
    header.set_entry_type(tar::EntryType::Regular);
    header.set_mode(mode);
    header.set_size(contents.len() as u64);
    header.set_uid(1000);
    header.set_gid(1000);
    builder.append_data(&mut header, path, contents).unwrap();
}

fn directory(builder: &mut tar::Builder<Vec<u8>>, path: &str, mode: u32) {
    let mut header = tar::Header::new_gnu();
    header.set_entry_type(tar::EntryType::Directory);
    header.set_mode(mode);
    header.set_size(0);
    header.set_uid(0);
    header.set_gid(0);
    builder.append_data(&mut header, path, &[][..]).unwrap();
}

fn archive(privileged: bool) -> Vec<u8> {
    let mut builder = tar::Builder::new(Vec::new());
    directory(&mut builder, "shared", 0o3775);
    file(
        &mut builder,
        "shared/run",
        if privileged { 0o4755 } else { 0o755 },
        b"#!/bin/sh\n",
    );
    file(
        &mut builder,
        "group",
        if privileged { 0o2775 } else { 0o775 },
        b"group data",
    );
    file(
        &mut builder,
        LONG_NAME,
        if privileged { 0o6750 } else { 0o750 },
        b"long",
    );
    file(&mut builder, "plain", 0o644, b"plain");
    file(
        &mut builder,
        "sticky",
        if privileged { 0o5755 } else { 0o1755 },
        b"sticky",
    );
    builder.into_inner().unwrap()
}

fn gzip(raw: &[u8]) -> Vec<u8> {
    let mut encoder = flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::default());
    std::io::Write::write_all(&mut encoder, raw).unwrap();
    encoder.finish().unwrap()
}

/// Every member as `(path, mode, uid, contents)`.
fn members(raw: &[u8]) -> Vec<(String, u32, u64, Vec<u8>)> {
    let reader: Box<dyn Read> = if raw.starts_with(&[0x1f, 0x8b]) {
        Box::new(flate2::read::GzDecoder::new(raw))
    } else {
        Box::new(raw)
    };
    let mut archive = tar::Archive::new(reader);
    archive
        .entries()
        .unwrap()
        .map(|entry| {
            let mut entry = entry.unwrap();
            let path = entry.path().unwrap().to_string_lossy().into_owned();
            let mode = entry.header().mode().unwrap();
            let uid = entry.header().uid().unwrap();
            let mut contents = Vec::new();
            entry.read_to_end(&mut contents).unwrap();
            (path, mode, uid, contents)
        })
        .collect()
}

/// Python's `test_prepare_tar_for_hydration_*` cases.
#[test]
fn regular_files_lose_setuid_and_setgid_only() {
    for gzipped in [false, true] {
        let raw = archive(true);
        let raw = if gzipped { gzip(&raw) } else { raw };
        let prepared = prepare_tar_bytes_for_hydration(&raw).expect("prepared");
        assert_eq!(
            prepared.starts_with(&[0x1f, 0x8b]),
            gzipped,
            "the codec is kept"
        );

        let modes: Vec<(String, u32)> = members(&prepared)
            .into_iter()
            .map(|(path, mode, uid, _)| {
                assert_eq!(uid, if path == "shared" { 0 } else { 1000 }, "{path}");
                (path, mode)
            })
            .collect();
        assert_eq!(
            modes,
            [
                ("shared".to_string(), 0o3775),
                ("shared/run".to_string(), 0o755),
                ("group".to_string(), 0o775),
                (LONG_NAME.to_string(), 0o750),
                ("plain".to_string(), 0o644),
                ("sticky".to_string(), 0o1755),
            ],
            "gzipped={gzipped}"
        );
        let contents: Vec<Vec<u8>> = members(&prepared).into_iter().map(|m| m.3).collect();
        let original: Vec<Vec<u8>> = members(&raw).into_iter().map(|m| m.3).collect();
        assert_eq!(contents, original);
    }
}

#[test]
fn an_archive_without_privileged_files_is_returned_as_given() {
    let raw = gzip(&archive(false));
    let prepared = prepare_tar_bytes_for_hydration(&raw).expect("prepared");
    assert!(matches!(prepared, std::borrow::Cow::Borrowed(_)));
    assert_eq!(&*prepared, &raw[..]);
}

/// The bytes piped into the container's `tar` carry no setuid or setgid file.
#[tokio::test]
async fn docker_hydration_sends_the_prepared_archive() {
    #[derive(Debug, Default)]
    struct Recorder {
        stdin: Mutex<Vec<Vec<u8>>>,
    }

    #[async_trait::async_trait]
    impl DockerRunner for Recorder {
        async fn run(&self, _argv: &[String], stdin: Option<&[u8]>) -> SandboxResult<ExecResult> {
            if let Some(stdin) = stdin {
                self.stdin.lock().unwrap().push(stdin.to_vec());
            }
            Ok(ExecResult {
                stdout: b"container-id\n".to_vec(),
                stderr: Vec::new(),
                exit_code: 0,
            })
        }
    }

    let runner = Arc::new(Recorder::default());
    let client = DockerSandboxClient::with_options(DockerSandboxClientOptions::new("image"))
        .with_runner(runner.clone());
    let session = client.create(None).await.expect("created");
    let raw = gzip(&archive(true));
    session.hydrate_workspace(&raw).await.expect("hydrated");

    let sent = runner.stdin.lock().unwrap().clone();
    let archive = sent
        .iter()
        .find(|bytes| bytes.starts_with(&[0x1f, 0x8b]))
        .expect("the archive was piped to the container");
    for (path, mode, _, _) in members(archive) {
        if path != "shared" {
            assert_eq!(mode & 0o6000, 0, "{path} kept a privilege bit");
        }
    }
}
