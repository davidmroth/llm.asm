//! Human names and descriptions for scorecard suites and tests.

use super::{RunSummary, Snapshot};
use serde::Deserialize;
use std::{collections::HashMap, sync::OnceLock};

#[derive(Debug, Deserialize)]
struct Catalog {
    suites: HashMap<String, CatalogEntry>,
    groups: HashMap<String, String>,
    tests: HashMap<String, CatalogEntry>,
}

#[derive(Debug, Deserialize)]
struct CatalogEntry {
    name: String,
    #[serde(default)]
    description: String,
}

fn catalog() -> &'static Catalog {
    static CATALOG: OnceLock<Catalog> = OnceLock::new();
    CATALOG.get_or_init(|| {
        serde_json::from_str(include_str!("../../../eval/test_catalog.json"))
            .expect("scorecard catalog must be valid JSON")
    })
}

pub fn suite_title(suite_id: &str) -> String {
    catalog()
        .suites
        .get(suite_id)
        .map(|entry| entry.name.clone())
        .filter(|name| !name.is_empty())
        .unwrap_or_else(|| suite_id.to_string())
}

pub fn suite_description(suite_id: &str) -> Option<String> {
    catalog()
        .suites
        .get(suite_id)
        .map(|entry| entry.description.clone())
        .filter(|text| !text.is_empty())
}

pub fn group_title(group_id: &str) -> String {
    catalog()
        .groups
        .get(group_id)
        .cloned()
        .filter(|name| !name.is_empty())
        .unwrap_or_else(|| group_id.to_string())
}

pub fn test_title(test_id: &str, fallback: Option<&str>) -> String {
    if let Some(entry) = catalog().tests.get(test_id)
        && !entry.name.is_empty()
    {
        return entry.name.clone();
    }
    fallback
        .map(str::trim)
        .filter(|name| !name.is_empty() && *name != test_id)
        .unwrap_or(test_id)
        .to_string()
}

pub fn test_description(test_id: &str, fallback: Option<&str>) -> Option<String> {
    if let Some(entry) = catalog().tests.get(test_id)
        && !entry.description.is_empty()
    {
        return Some(entry.description.clone());
    }
    fallback
        .map(str::trim)
        .filter(|text| !text.is_empty())
        .map(str::to_string)
}

pub fn enrich_snapshot(snapshot: &mut Snapshot) {
    if let Some(suite_id) = snapshot.suite_id.as_deref() {
        snapshot.suite_name = suite_title(suite_id);
        snapshot.description = suite_description(suite_id);
    }
    for test in &mut snapshot.tests {
        test.name = test_title(&test.test_id, Some(&test.name));
        test.description = test_description(&test.test_id, test.description.as_deref());
        if let Some(group) = test.group.as_deref() {
            test.group_name = Some(group_title(group));
        }
    }
}

pub fn enrich_run(run: &mut RunSummary) {
    run.suite_name = suite_title(&run.suite_id);
    run.description = suite_description(&run.suite_id);
}
