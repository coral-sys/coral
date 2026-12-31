//! **Who takes Coral's serving loop and scheduler with an executor of their own links no HTTP
//! server.** The edge that would bring one back is named here.
use serde_json::Value;
use std::collections::BTreeMap;
use std::process::Command;

/// Coral's frontend over HTTP, and what makes it one: the server, its runtime, the tokenizer and
/// the chat templates.
const HTTP: [&str; 8] = [
    "coral-frontend-openai",
    "http",
    "hyper",
    "hyper-util",
    "tokio",
    "mio",
    "tokenizers",
    "minijinja",
];
/// What a build of this crate has to link, or this test read nothing.
const LINKED: [&str; 3] = [
    "coral-server-worker",
    "coral-server-scheduling-policy",
    "coral-runtime-executor",
];

fn text(v: &Value) -> &str {
    v.as_str().expect("a text")
}

fn list(v: &Value) -> &[Value] {
    v.as_array().expect("a list")
}

/// Every package that a build of this crate links, by its normal and build edges, each with the
/// way to it.
fn linked() -> BTreeMap<String, String> {
    let said = Command::new(env!("CARGO"))
        .args(["metadata", "--format-version", "1", "--offline"])
        .args(["--filter-platform", "x86_64-unknown-linux-gnu"])
        .args([
            "--manifest-path",
            concat!(env!("CARGO_MANIFEST_DIR"), "/Cargo.toml"),
        ])
        .output()
        .expect("cargo runs");
    assert!(
        said.status.success(),
        "{}",
        String::from_utf8_lossy(&said.stderr)
    );
    let all: Value = serde_json::from_slice(&said.stdout).expect("cargo's own form");
    let names: BTreeMap<&str, &str> = list(&all["packages"])
        .iter()
        .map(|p| (text(&p["id"]), text(&p["name"])))
        .collect();
    let edges: BTreeMap<&str, &[Value]> = list(&all["resolve"]["nodes"])
        .iter()
        .map(|n| (text(&n["id"]), list(&n["deps"])))
        .collect();
    let own = names
        .iter()
        .find(|(_, name)| **name == env!("CARGO_PKG_NAME"));
    let own = *own.expect("this crate").0;
    let (mut ways, mut next) = (BTreeMap::new(), vec![(own, names[own].to_string())]);
    while let Some((id, way)) = next.pop() {
        if ways.contains_key(id) {
            continue;
        }
        for dep in edges[id] {
            if list(&dep["dep_kinds"]).iter().any(|k| k["kind"] != "dev") {
                let to = text(&dep["pkg"]);
                next.push((to, format!("{way} -> {}", names[to])));
            }
        }
        ways.insert(id, way);
    }
    ways.into_iter()
        .map(|(id, way)| (names[id].to_string(), way))
        .collect()
}

#[test]
fn a_build_links_no_http_server() {
    let linked = linked();
    for name in LINKED {
        assert!(
            linked.contains_key(name),
            "{name} is not linked: {linked:?}"
        );
    }
    let back: Vec<&String> = HTTP.iter().filter_map(|name| linked.get(*name)).collect();
    assert!(back.is_empty(), "an HTTP server is linked again: {back:#?}");
}
