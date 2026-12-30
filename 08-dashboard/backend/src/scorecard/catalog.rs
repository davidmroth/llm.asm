//! Human names and descriptions for scorecard suites and tests.

use super::{RunSummary, Snapshot};
use serde::{Deserialize, Serialize};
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
    #[serde(default)]
    launch_script: String,
    #[serde(default)]
    launch_from_scorecard: bool,
    #[serde(default)]
    group: String,
}

#[derive(Clone, Debug, Serialize)]
pub struct LaunchableSuite {
    pub suite_id: String,
    pub name: String,
    pub description: String,
    pub launch_script: String,
}

#[derive(Clone, Debug, Serialize)]
pub struct CatalogTest {
    pub test_id: String,
    pub name: String,
    pub description: String,
    pub group: String,
    pub group_name: String,
    pub suite_id: String,
    pub suite_name: String,
}

fn catalog() -> &'static Catalog {
    static CATALOG: OnceLock<Catalog> = OnceLock::new();
    CATALOG.get_or_init(|| {
        serde_json::from_str(include_str!("../../catalog/test_catalog.json"))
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

pub fn launchable_suites() -> Vec<LaunchableSuite> {
    let mut suites: Vec<_> = catalog()
        .suites
        .iter()
        .filter(|(_, entry)| entry.launch_from_scorecard && !entry.launch_script.is_empty())
        .map(|(suite_id, entry)| LaunchableSuite {
            suite_id: suite_id.clone(),
            name: entry.name.clone(),
            description: entry.description.clone(),
            launch_script: entry.launch_script.clone(),
        })
        .collect();
    suites.sort_by(|left, right| {
        let left_all = left.suite_id == "all-tests";
        let right_all = right.suite_id == "all-tests";
        right_all.cmp(&left_all).then(left.name.cmp(&right.name))
    });
    suites
}

pub fn catalog_tests() -> Vec<CatalogTest> {
    let mut tests: Vec<_> = catalog()
        .tests
        .iter()
        .map(|(test_id, entry)| {
            let group = if entry.group.is_empty() {
                "tests".into()
            } else {
                entry.group.clone()
            };
            let suite_id = home_suite_id(&group).to_string();
            CatalogTest {
                test_id: test_id.clone(),
                name: if entry.name.is_empty() {
                    test_id.clone()
                } else {
                    entry.name.clone()
                },
                description: entry.description.clone(),
                group_name: group_title(&group),
                suite_name: suite_title(&suite_id),
                suite_id,
                group,
            }
        })
        .collect();
    tests.sort_by(|left, right| {
        left.suite_name
            .cmp(&right.suite_name)
            .then(left.name.cmp(&right.name))
            .then(left.test_id.cmp(&right.test_id))
    });
    tests
}

pub fn launch_script(suite_id: &str) -> Option<String> {
    catalog()
        .suites
        .get(suite_id)
        .filter(|entry| entry.launch_from_scorecard && !entry.launch_script.is_empty())
        .map(|entry| entry.launch_script.clone())
}

pub fn home_suite_id(group_id: &str) -> &'static str {
    match group_id {
        "crash-safeguards" => "crash-safeguards",
        "tool-calling" => "tool-calling",
        "gpu-check" => "gpu-check",
        "quick-greedy" => "quick-greedy",
        "variants" | "incidents" | "heldout" => "greedy-23",
        "full" | "checks" => "fast-suite",
        _ => "eval-checks",
    }
}

pub fn group_title(group_id: &str) -> String {
    catalog()
        .groups
        .get(group_id)
        .cloned()
        .filter(|name| !name.is_empty())
        .unwrap_or_else(|| group_id.to_string())
}

pub fn test_group(test_id: &str) -> Option<String> {
    catalog()
        .tests
        .get(test_id)
        .map(|entry| entry.group.clone())
        .filter(|group| !group.is_empty())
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
        if let Some(group) = test_group(&test.test_id) {
            test.group = Some(group);
        }
        if let Some(group) = test.group.as_deref() {
            test.group_name = Some(group_title(group));
        }
    }
}

pub fn enrich_run(run: &mut RunSummary) {
    run.suite_name = suite_title(&run.suite_id);
    run.description = suite_description(&run.suite_id);
}
