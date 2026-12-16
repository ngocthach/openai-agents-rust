//! Empty branches of `AdvancedSqliteSession`: a branch created from its first turn, or popped
//! until nothing is left, stays available until it is deleted or the session is cleared. The
//! schema migration that records this keeps databases written by earlier releases readable, and
//! writers from those releases cannot bring a retired branch back. Branching by content matches
//! the turn in the same transaction as the copy.
#![cfg(feature = "sqlite")]

use std::path::{Path, PathBuf};

use openai_agents_sdk::InputItem;
use openai_agents_sdk::memory::{AdvancedSqliteSession, BranchInfo, Session};
use serde_json::json;

fn user(text: &str) -> InputItem {
    InputItem::user(text)
}

fn assistant(text: &str) -> InputItem {
    InputItem::from_value(json!({"role": "assistant", "content": text}))
}

fn three_turns() -> Vec<InputItem> {
    vec![
        user("Turn one question"),
        assistant("Turn one answer"),
        user("Turn two question"),
        assistant("Turn two answer"),
        user("Turn three question"),
        assistant("Turn three answer"),
    ]
}

fn database(name: &str) -> (tempfile::TempDir, PathBuf) {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join(name);
    (dir, path)
}

fn create(path: &Path) -> AdvancedSqliteSession {
    AdvancedSqliteSession::open("upgrade", path).unwrap()
}

/// Reopen without creating tables, as a second process would.
fn reopen(path: &Path) -> AdvancedSqliteSession {
    AdvancedSqliteSession::open_with("upgrade", path, false).unwrap()
}

fn raw(path: &Path) -> rusqlite::Connection {
    rusqlite::Connection::open(path).unwrap()
}

async fn branches(session: &AdvancedSqliteSession) -> Vec<BranchInfo> {
    session.list_branches().await.unwrap()
}

async fn branch_ids(session: &AdvancedSqliteSession) -> Vec<String> {
    let mut ids: Vec<String> = branches(session)
        .await
        .into_iter()
        .map(|b| b.branch_id)
        .collect();
    ids.sort();
    ids
}

async fn branch(session: &AdvancedSqliteSession, id: &str) -> BranchInfo {
    branches(session)
        .await
        .into_iter()
        .find(|b| b.branch_id == id)
        .unwrap_or_else(|| panic!("branch {id} is not listed"))
}

/// Replays what an earlier release writes when it creates a branch from turn 2: a two-column
/// reservation and the copied structure rows.
fn earlier_release_fills(path: &Path, branch_id: &str) {
    let conn = raw(path);
    conn.execute(
        "INSERT OR IGNORE INTO branch_reservations (session_id, branch_id) VALUES (?, ?)",
        ["upgrade", branch_id],
    )
    .unwrap();
    conn.execute(
        "INSERT INTO message_structure
            (session_id, message_id, branch_id, message_type, sequence_number,
             user_turn_number, branch_turn_number, tool_name)
         SELECT session_id, message_id, ?, message_type, sequence_number + 100,
                user_turn_number, branch_turn_number, tool_name
         FROM message_structure
         WHERE session_id = ? AND branch_id = 'main' AND branch_turn_number < 2",
        [branch_id, "upgrade"],
    )
    .unwrap();
}

/// Replays an earlier release's branch deletion, which knows nothing of the new columns.
fn earlier_release_deletes(path: &Path, branch_id: &str) {
    let conn = raw(path);
    for table in ["turn_usage", "message_structure"] {
        conn.execute(
            &format!("DELETE FROM {table} WHERE session_id = ? AND branch_id = ?"),
            ["upgrade", branch_id],
        )
        .unwrap();
    }
}

fn assert_err(result: openai_agents_sdk::Result<impl std::fmt::Debug>, needle: &str) {
    let error = result.unwrap_err().to_string();
    assert!(error.contains(needle), "expected {needle:?} in {error:?}");
}

/// Python: `test_empty_branch_remains_available_until_deleted`.
#[tokio::test]
async fn an_empty_branch_remains_available_until_deleted() {
    for turn in [1, 2] {
        let (_dir, path) = database("branches.db");
        let session = create(&path);
        let items = three_turns();
        session.add_items(items.clone()).await.unwrap();
        let id = session
            .create_branch_from_turn(turn, Some("alternative"))
            .await
            .unwrap();
        if turn == 2 {
            while session.pop_item().await.unwrap().is_some() {}
        }
        let info = branch(&session, &id).await;
        assert!(info.is_current, "turn {turn}");
        assert_eq!((info.message_count, info.user_turns), (0, 0), "turn {turn}");
        assert!(info.created_at.is_some(), "turn {turn}");
        session.switch_to_branch(id.clone()).await.unwrap();
        assert!(session.get_items(None).await.unwrap().is_empty());
        session.close();

        let reopened = reopen(&path);
        reopened.switch_to_branch(id.clone()).await.unwrap();
        assert!(reopened.get_items(None).await.unwrap().is_empty());
        reopened.delete_branch(&id, true).await.unwrap();
        assert_eq!(reopened.get_items(None).await.unwrap(), items);
        assert_eq!(branch_ids(&reopened).await, ["main"]);
        assert_err(
            reopened.switch_to_branch(id.clone()).await,
            "does not exist",
        );
        assert_err(
            reopened.create_branch_from_turn(1, Some(&id)).await,
            "already been used",
        );
    }
}

/// Python: `test_legacy_reservations_only_restore_branches_with_history`. Reservations an
/// earlier release left behind keep their ids used, but only a branch with history comes back.
#[tokio::test]
async fn earlier_reservations_restore_only_branches_with_history() {
    let (_dir, path) = database("legacy-branches.db");
    let session = create(&path);
    session.add_items(three_turns()).await.unwrap();
    session
        .create_branch_from_turn(2, Some("live"))
        .await
        .unwrap();
    session.close();
    raw(&path)
        .execute_batch(
            "DROP TABLE branch_reservations;
             CREATE TABLE branch_reservations (session_id TEXT, branch_id TEXT,
                PRIMARY KEY (session_id, branch_id));
             INSERT INTO branch_reservations VALUES
                ('upgrade', 'main'), ('upgrade', 'live'), ('upgrade', 'deleted');",
        )
        .unwrap();

    let reopened = reopen(&path);
    reopened.switch_to_branch("live").await.unwrap();
    while reopened.pop_item().await.unwrap().is_some() {}
    assert_eq!(branch_ids(&reopened).await, ["live", "main"]);
    reopened.clear_session().await.unwrap();
    assert!(branches(&reopened).await.is_empty());
    reopened.add_items(three_turns()).await.unwrap();
    for used in ["live", "deleted"] {
        assert_err(
            reopened.create_branch_from_turn(1, Some(used)).await,
            "already been used",
        );
    }
}

/// Python: `test_released_writer_populated_branch_after_upgrade_remains_visible`.
#[tokio::test]
async fn a_branch_an_earlier_release_fills_after_the_upgrade_is_listed() {
    let (_dir, path) = database("legacy-populated.db");
    let session = create(&path);
    let items = three_turns();
    session.add_items(items.clone()).await.unwrap();
    earlier_release_fills(&path, "legacy-created");
    assert_eq!(branch(&session, "legacy-created").await.message_count, 2);
    session.switch_to_branch("legacy-created").await.unwrap();
    assert_eq!(session.get_items(None).await.unwrap(), items[..2]);
}

/// Python: `test_released_writer_delete_does_not_revive_empty_identity`.
#[tokio::test]
async fn a_deletion_by_an_earlier_release_does_not_revive_the_branch() {
    for initially_empty in [false, true] {
        let (_dir, path) = database("legacy-delete.db");
        let session = create(&path);
        session.add_items(three_turns()).await.unwrap();
        let id = session
            .create_branch_from_turn(if initially_empty { 1 } else { 2 }, Some("retired"))
            .await
            .unwrap();
        let stale = reopen(&path);
        stale.switch_to_branch(id.clone()).await.unwrap();
        if initially_empty {
            earlier_release_fills(&path, &id);
        }
        earlier_release_deletes(&path, &id);
        assert_eq!(branch_ids(&session).await, ["main"], "{initially_empty}");
        assert_err(
            stale.add_items(vec![user("stale append")]).await,
            "does not exist",
        );
        session.switch_to_branch("main").await.unwrap();
        assert_err(
            session.create_branch_from_turn(1, Some(&id)).await,
            "already been used",
        );
    }
}

/// Python: `test_released_writer_clear_retires_new_empty_markers`.
#[tokio::test]
async fn a_clear_by_an_earlier_release_retires_empty_branches() {
    let (_dir, path) = database("legacy-clear.db");
    let session = create(&path);
    session.add_items(three_turns()).await.unwrap();
    let id = session
        .create_branch_from_turn(1, Some("empty-before-clear"))
        .await
        .unwrap();
    let conn = raw(&path);
    for table in [
        "turn_usage",
        "message_structure",
        "agent_messages",
        "agent_sessions",
    ] {
        conn.execute(
            &format!("DELETE FROM {table} WHERE session_id = ?"),
            ["upgrade"],
        )
        .unwrap();
    }
    conn.execute(
        "UPDATE session_clear_generations SET generation = generation + 1 WHERE session_id = ?",
        ["upgrade"],
    )
    .unwrap();
    assert!(branches(&session).await.is_empty());
    session
        .add_items(vec![user("new main history")])
        .await
        .unwrap();
    assert_eq!(branch_ids(&session).await, ["main"]);
    assert_err(
        session.create_branch_from_turn(1, Some(&id)).await,
        "already been used",
    );
}

/// Python: `test_unrelated_released_fill_keeps_explicit_empty_branch`.
#[tokio::test]
async fn an_unrelated_fill_by_an_earlier_release_keeps_an_empty_branch() {
    let (_dir, path) = database("unrelated-legacy-fill.db");
    let session = create(&path);
    session.add_items(three_turns()).await.unwrap();
    let id = session
        .create_branch_from_turn(1, Some("untouched-empty"))
        .await
        .unwrap();
    earlier_release_fills(&path, "other-legacy-branch");
    earlier_release_deletes(&path, "other-legacy-branch");
    assert_eq!(branch_ids(&session).await, ["main", "untouched-empty"]);
    assert_eq!(branch(&session, &id).await.message_count, 0);
    session.switch_to_branch(id).await.unwrap();
    assert!(session.get_items(None).await.unwrap().is_empty());
}

/// Python: `test_branch_birth_time_survives_fill_until_clear_generation_changes`.
#[tokio::test]
async fn a_branch_keeps_its_creation_time_until_a_clear() {
    let (_dir, path) = database("branch-birth.db");
    let session = create(&path);
    session.add_items(three_turns()).await.unwrap();
    // A historical time makes the check independent of the clock's resolution.
    raw(&path)
        .execute_batch(
            "UPDATE branch_reservations SET active_since = '2000-01-01 00:00:00'
             WHERE session_id = 'upgrade' AND branch_id = 'main'",
        )
        .unwrap();
    session
        .add_items(vec![user("same generation")])
        .await
        .unwrap();
    assert_eq!(
        branches(&session).await[0].created_at.as_deref(),
        Some("2000-01-01 00:00:00")
    );
    session.clear_session().await.unwrap();
    session
        .add_items(vec![user("new generation")])
        .await
        .unwrap();
    let listed = branches(&session).await;
    assert_eq!(listed.len(), 1);
    assert!(listed[0].created_at.as_deref().unwrap() > "2000-01-01 00:00:00");
}

/// Python: `test_populated_legacy_birth_times_and_order_survive_upgrade`.
#[tokio::test]
async fn the_upgrade_keeps_populated_branches_creation_times_and_order() {
    let (_dir, path) = database("legacy-birth.db");
    let session = create(&path);
    session.add_items(three_turns()).await.unwrap();
    session
        .create_branch_from_turn(2, Some("legacy"))
        .await
        .unwrap();
    session.close();
    raw(&path)
        .execute_batch(
            "DROP TABLE branch_reservations;
             CREATE TABLE branch_reservations (session_id TEXT, branch_id TEXT,
                PRIMARY KEY (session_id, branch_id));
             UPDATE message_structure SET created_at = CASE branch_id
                WHEN 'main' THEN '2000-01-01 00:00:00' ELSE '2001-01-01 00:00:00' END;",
        )
        .unwrap();

    let reopened = reopen(&path);
    let listed: Vec<(String, Option<String>)> = branches(&reopened)
        .await
        .into_iter()
        .map(|b| (b.branch_id, b.created_at))
        .collect();
    assert_eq!(
        listed,
        [
            ("main".to_string(), Some("2000-01-01 00:00:00".to_string())),
            (
                "legacy".to_string(),
                Some("2001-01-01 00:00:00".to_string())
            ),
        ]
    );
    reopened.switch_to_branch("legacy").await.unwrap();
    assert_eq!(reopened.get_items(None).await.unwrap(), three_turns()[..2]);
}

/// Python: `test_active_since_prototype_empty_branch_keeps_birth_on_upgrade`. A reservation
/// table that already had `active_since` marks a timestamped branch without rows as empty, and
/// leaves an untimestamped one retired.
#[tokio::test]
async fn an_empty_branch_recorded_by_the_prototype_schema_survives_the_upgrade() {
    let (_dir, path) = database("prototype-empty.db");
    let session = create(&path);
    session.add_items(three_turns()).await.unwrap();
    let id = session
        .create_branch_from_turn(1, Some("prototype-empty"))
        .await
        .unwrap();
    let birth = branch(&session, &id).await.created_at;
    session.close();
    raw(&path)
        .execute_batch(
            "CREATE TABLE prototype AS
                SELECT session_id, branch_id, active_since FROM branch_reservations;
             DROP TABLE branch_reservations;
             CREATE TABLE branch_reservations (session_id TEXT, branch_id TEXT,
                active_since TIMESTAMP, PRIMARY KEY (session_id, branch_id));
             INSERT INTO branch_reservations SELECT * FROM prototype;
             DROP TABLE prototype;
             INSERT INTO branch_reservations VALUES ('upgrade', 'retired', NULL);",
        )
        .unwrap();

    let reopened = reopen(&path);
    let info = branch(&reopened, &id).await;
    assert_eq!(info.created_at, birth);
    assert_eq!(info.message_count, 0);
    assert!(!branch_ids(&reopened).await.contains(&"retired".to_string()));
    reopened.switch_to_branch(id).await.unwrap();
    assert!(reopened.get_items(None).await.unwrap().is_empty());
}

/// Python: `test_content_branch_cannot_copy_unmatched_history` and
/// `test_invalid_content_does_not_reserve_branch`. The match is taken from the branch current
/// when the copy runs; a search that matches nothing there leaves the name free for a retry.
#[tokio::test]
async fn content_is_matched_on_the_current_branch_and_a_miss_reserves_nothing() {
    let session = AdvancedSqliteSession::in_memory("branch-switch").unwrap();
    let add = |texts: &'static [&'static str]| {
        let session = session.clone();
        async move {
            session
                .add_items(texts.iter().map(|t| user(t)).collect())
                .await
                .unwrap();
        }
    };
    add(&["main prefix", "unique main phrase"]).await;
    session
        .create_branch_from_turn(1, Some("other"))
        .await
        .unwrap();
    add(&["other prefix", "unrelated turn"]).await;

    assert_err(
        session
            .create_branch_from_content("unique main phrase", Some("copy"))
            .await,
        "No user turns found containing 'unique main phrase'",
    );
    assert!(!branch_ids(&session).await.contains(&"copy".to_string()));
    assert_eq!(session.current_branch(), "other");

    session.switch_to_branch("main").await.unwrap();
    assert_eq!(
        session
            .create_branch_from_content("unique main phrase", Some("copy"))
            .await
            .unwrap(),
        "copy"
    );
    assert_eq!(
        session.get_items(None).await.unwrap(),
        vec![user("main prefix")]
    );
}
