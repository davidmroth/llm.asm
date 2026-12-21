//! The model page keeps its latest reply in the same database as the
//! dashboard. The account has its own row because specialist counts change
//! only when a reply is measured, and they must not be copied into every
//! dashboard save.
use super::{Document, Reports};
use rusqlite::OptionalExtension;
use std::io::{self, Error};

const CREATE: &str = "CREATE TABLE IF NOT EXISTS model_account (
    id INTEGER PRIMARY KEY CHECK (id = 1),
    document TEXT NOT NULL
)";

pub(crate) fn ensure(db: &rusqlite::Connection) -> io::Result<()> {
    db.execute(CREATE, []).map_err(Error::other)?;
    Ok(())
}

pub(crate) fn load(db: &rusqlite::Connection) -> io::Result<Reports> {
    let document: Option<String> = db
        .query_row(
            "SELECT document FROM model_account WHERE id = 1",
            [],
            |row| row.get(0),
        )
        .optional()
        .map_err(Error::other)?;
    let Some(document) = document else {
        return Ok(Reports::default());
    };
    let parsed: Document = serde_json::from_str(&document).map_err(|err| {
        Error::other(format!("model account could not be read: {err}"))
    })?;
    Reports::from_document(parsed)
        .map_err(|err| Error::other(format!("model account could not be read: {err}")))
}

pub(crate) fn save(db: &rusqlite::Connection, document: &Document) -> io::Result<()> {
    let document = serde_json::to_string(document).map_err(Error::other)?;
    db.execute(
        "INSERT OR REPLACE INTO model_account (id, document) VALUES (1, ?1)",
        [document],
    )
    .map_err(Error::other)?;
    Ok(())
}
