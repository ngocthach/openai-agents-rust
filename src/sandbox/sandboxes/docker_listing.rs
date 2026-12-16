//! Directory listings for the Docker backend that keep every file name exact.
//!
//! `ls -la` prints names for people: a newline, a ` -> ` or a control character in a name makes
//! the displayed text ambiguous. The listing script therefore prints each entry's real path as
//! its own NUL-terminated field, next to a block of `ls -ld` metadata for the same operands, and
//! the name is never read from the metadata.

use crate::sandbox::types::{FileEntry, try_parse_ls_la};

/// The `sh -c` script that lists `$1`. Mirrors Python's `LIST_DIRECTORY_SCRIPT`.
///
/// A batch is a count, that many exact paths and one metadata block, every field NUL-terminated.
/// Batches of at most 128 operands bound the argument size of each `ls`.
pub(crate) const LIST_DIRECTORY_SCRIPT: &str = r#"
set -eu
LC_ALL=C
export LC_ALL

# Keep control characters in displayed names and link targets off separate
# lines. Never use the displayed name to determine a path.
flags=-ldQ
if ! ls "$flags" -- / >/dev/null 2>&1; then
    flags=-ldq
    if ! ls "$flags" -- / >/dev/null 2>&1; then
        flags=-ld
    fi
fi

emit_batch() {
    printf '%s\000' "$#"
    for name do
        printf '%s/%s\000' "$directory" "$name"
    done
    ls "$flags" -- "$@"
    printf '\000'
}

# Keep each C-sorted glob separate and pass only basenames to ls.
emit_group() {
    if [ "$#" -eq 1 ] && [ ! -e "$1" ] && [ ! -L "$1" ]; then
        return
    fi
    count=0
    for entry do
        if [ "$count" -eq 0 ]; then
            set --
        fi
        set -- "$@" "$entry"
        count=$((count + 1))
        if [ "$count" -eq 128 ]; then
            emit_batch "$@"
            count=0
        fi
    done
    if [ "$count" -gt 0 ]; then
        emit_batch "$@"
    fi
}

if [ -d "$1" ] && [ ! -L "$1" ]; then
    directory=${1%/}
    cd -P "$1"
    # Detect unreadable directories before expanding the three disjoint globs.
    ls -la -- . > /dev/null
    emit_group .[!.]*
    emit_group ..?*
    emit_group *
else
    printf '1\000%s\000' "$1"
    ls "$flags" -- "$1"
    printf '\000'
fi
"#;

/// One listed entry: its path and its `ls` metadata line, both as raw bytes.
type ListingRecord<'a> = (&'a [u8], &'a [u8]);

/// Split the script's output into `(path, metadata line)` records.
fn listing_records(output: &[u8]) -> Result<Vec<ListingRecord<'_>>, String> {
    let mut fields: Vec<&[u8]> = output.split(|byte| *byte == 0).collect();
    if fields.pop() != Some(&[][..]) {
        return Err("Incomplete directory listing".into());
    }
    let mut records = Vec::new();
    let mut index = 0;
    while index < fields.len() {
        let raw_count = fields[index];
        let count = std::str::from_utf8(raw_count)
            .ok()
            .filter(|text| !text.is_empty() && text.len() <= 3)
            .filter(|text| text.bytes().all(|byte| byte.is_ascii_digit()))
            .and_then(|text| text.parse::<usize>().ok())
            .filter(|count| (1..=128).contains(count))
            .ok_or("Invalid directory listing batch size")?;
        index += 1;
        let end = index + count;
        if end >= fields.len() || !fields[end].ends_with(b"\n") {
            return Err("Incomplete directory listing batch".into());
        }
        // `ls` sorts its operands by their bytes in the C locale; quoted or replaced display
        // characters can make two different names print alike, so pair by that order.
        let mut paths = fields[index..end].to_vec();
        paths.sort_unstable();
        let block = &fields[end][..fields[end].len() - 1];
        let rows: Vec<&[u8]> = block.split(|byte| *byte == b'\n').collect();
        if rows.len() != paths.len() {
            return Err("Directory listing metadata does not match the batch".into());
        }
        records.extend(paths.into_iter().zip(rows));
        index = end + 1;
    }
    Ok(records)
}

/// Parse the listing script's output for `base` into entries sorted by name bytes.
///
/// Every path must be `base` itself (a listed file) or exactly one child of it; the metadata is
/// parsed with a placeholder name, so nothing in a displayed name can change an entry's path.
pub(crate) fn parse_directory_listing(output: &[u8], base: &str) -> Result<Vec<FileEntry>, String> {
    let base_bytes = base.as_bytes();
    let mut prefix = base.trim_end_matches('/').as_bytes().to_vec();
    prefix.push(b'/');
    let mut entries: Vec<(&[u8], FileEntry)> = Vec::new();
    let mut seen = std::collections::HashSet::new();
    for (path, metadata) in listing_records(output)? {
        if path != base_bytes {
            let name = path
                .strip_prefix(prefix.as_slice())
                .ok_or("Directory listing path is not a direct child of the requested path")?;
            if matches!(name, b"" | b"." | b"..") || name.contains(&b'/') {
                return Err(
                    "Directory listing path is not a direct child of the requested path".into(),
                );
            }
        }
        if !seen.insert(path) {
            return Err("Duplicate directory listing path".into());
        }
        let metadata = String::from_utf8_lossy(metadata);
        let header: Vec<&str> = metadata.split_whitespace().collect();
        let device = header
            .first()
            .is_some_and(|mode| mode.starts_with('c') || mode.starts_with('b'));
        let columns = if device && header.get(4).is_some_and(|size| size.ends_with(',')) {
            9
        } else {
            8
        };
        if header.len() <= columns || path.is_empty() {
            return Err("Invalid directory listing metadata".into());
        }
        let line = format!("{} entry", header[..columns].join(" "));
        let mut parsed = try_parse_ls_la(&line, "/")?;
        if parsed.len() != 1 {
            return Err("Invalid directory listing metadata".into());
        }
        let mut entry = parsed.remove(0).entry;
        // A name that is not UTF-8 is shown with replacement characters; a command built from it
        // names a different file, which then fails to resolve rather than aliasing this one.
        entry.path = String::from_utf8_lossy(path).into_owned();
        entry.name = entry
            .path
            .rsplit('/')
            .next()
            .unwrap_or(&entry.path)
            .to_string();
        entries.push((path, entry));
    }
    if seen.contains(base_bytes) && (entries.len() != 1 || entries[0].1.is_dir) {
        return Err(
            "Directory listing contains the requested directory instead of its children".into(),
        );
    }
    // The shell's glob groups are separate; restore `ls`'s C-locale order by name bytes.
    entries.sort_by(|left, right| left.0.cmp(right.0));
    Ok(entries.into_iter().map(|(_, entry)| entry).collect())
}

/// Refuse names a Windows host cannot join under a local directory without changing meaning: a
/// backslash splits the name, and a drive prefix replaces the destination.
pub(crate) fn check_windows_host_names(entries: &[FileEntry]) -> Result<(), String> {
    for entry in entries {
        if entry.path.contains('\\') {
            return Err("Docker file names with a backslash cannot be used on Windows".into());
        }
        let has_drive = entry.path.split('/').any(|part| {
            let bytes = part.as_bytes();
            bytes.len() >= 2 && bytes[0].is_ascii_alphabetic() && bytes[1] == b':'
        });
        if has_drive {
            return Err("Docker file names with a drive prefix cannot be used on Windows".into());
        }
    }
    Ok(())
}
