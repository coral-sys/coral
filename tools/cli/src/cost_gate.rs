//! **`cargo coral cost-gate`**: the per-function solver-cost ratchet. coral-main-verus runs it
//! after a merge (`--sweep`); the merge bar runs its `--line` form before one
//! ([`crate::cost_line`]).
//!
//! A crate split can raise the solver cost of the proofs it leaves behind while the split's own
//! diff touches none of them, so no reviewer looks there. Measured case: moving a 179-line proof
//! module into a leaf crate, with one import changed, raised `submit_one_step` in the crate left
//! behind from 26,318,115 to 48,007,527 `rlimit` (1.82x).
//!
//! The gate runs no Verus of its own for the head. The caller's `cargo verus build` of the crates
//! runs with `--smt-option smt.random_seed=0 --output-json --time-expanded`, and its driver wrapper
//! keeps each compiler run's stdout in one file, `<results>/<package>.<crate>.<pid>`, and the gate
//! reads each package's per-function `rlimit` from those files ([`cost::parse_run`]).
//!
//! The base is the same packages at one main commit, at the same seed, read from a cache. The cache
//! is looked up first by content, `<cache>/content-<verus>/<package>-<hash>.json`
//! ([`content_file`]; the key material is [`crate::cost_key::material`]: the git trees of the
//! package and its dependency closure, the toolchain files, the workspace manifest and the Verus
//! release), so an entry measured at one main commit serves every later one that leaves those
//! inputs unchanged; then by commit, `<cache>/<rev>-<verus>/<package>.json`. Both are keyed on the
//! Verus release, so a toolchain bump never compares against stale costs. A miss measures the
//! package once at the base ([`cost::measure_base`], seed 0, a worktree and target directory of
//! their own, one run at a time) and fills the cache; the sweep on main records each verified
//! crate's costs there too (`--record REV`). Cache files are written to a temporary name and
//! renamed, so parallel runs never read half a file.
//!
//! The offenders are [`cost::compare`]'s. A `Cost-Explained:` commit trailer (`--explained`, one
//! per trailer) accepts only the functions it names ([`parse_explained`], [`verdict`]): one
//! explained offender on a long-lived branch must never excuse an unrelated regression in the same
//! commit range.
//!
//! After merge, the `verus` job of .github/workflows/coral-main-verus.yml runs the gate on each
//! sweep's crates with `--sweep` ([`GateOpts::sweep`]): against the previous sweep's recorded
//! costs, from cached bases only, recording the head's costs for the next sweep (a package that
//! sweep did not reach: against its own last record, [`last_recorded`]), and naming each refused
//! function in a GitHub annotation ([`sweep_report`]). A refusal exits [`REFUSED_EXIT`], which the
//! sweep reports without failing its `verus` job.

use std::collections::{BTreeMap, BTreeSet};

use serde_json::Value;

use crate::cost::{self, FunctionCost};
use crate::cost_line::Recorded;

/// The seed the bar's Verus run and every base measurement use: one seed on both sides, so the
/// comparison reads like against like.
pub const SEED: u32 = 0;

/// The exit code of a run that refused an offender (every cost was read and judged): distinct from
/// 1, a run that could not judge (an error), and from the exit codes of the CI image wrapper (3:
/// the checkout changed), `timeout` (124, 137) and docker (125 to 127). bar.sh fails on any nonzero
/// code; the post-merge sweep turns this one into an annotation and keeps its `verus` job green, so
/// a cost refusal never reads as a Verus break.
pub const REFUSED_EXIT: u8 = 10;

/// The options of `cargo coral cost-gate`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GateOpts {
    /// The workspace manifest (`Cargo.toml`).
    pub manifest: String,
    /// The packages to judge (the verified crates that the Verus run built).
    pub packages: Vec<String>,
    /// The per-compiler-run results directory.
    pub results: String,
    /// The cost cache directory.
    pub cache: String,
    /// The Verus release, part of every cache key.
    pub verus: String,
    /// Compare against this commit (its cached costs, measured on a miss): `--base REV`.
    pub base: Option<String>,
    /// Record the head's costs in the cache as this commit's: `--record REV` (the sweep on main).
    pub record: Option<String>,
    /// The `Cost-Explained:` trailers of the commit range, one `--explained` each
    /// ([`parse_explained`]).
    pub explained: Vec<String>,
    /// `--sweep`: the trailers of the commits before `base`, one `--explained-earlier` each, with
    /// its commit ([`parse_earlier`]). Each speaks only for the packages judged against an older
    /// record than that commit ([`last_recorded`]), never for one judged against `base`.
    pub explained_earlier: Vec<String>,
    /// The post-merge sweep's mode (`--sweep`, .github/workflows/coral-main-verus.yml): its Verus
    /// run is incremental and it has no time to measure a base. A package with no compiler run in
    /// the results (cargo found it fresh) reads its head costs from the content-keyed cache at
    /// `--record REV`; a package the base sweep left without costs (its deadline cut it) is judged
    /// against its own last record ([`last_recorded`]); one with no record at all, or a fresh one
    /// with no cached head, is named as not judged (unknown, never a pass), never measured. Then
    /// [`sweep_report`].
    pub sweep: bool,
    /// The pre-merge check (`--line`, [`crate::cost_line`]): every function against
    /// [`cost::REFUSE_LINE`], beside the costs a post-merge sweep recorded at `--base REV` or an
    /// ancestor of it; no Verus run.
    pub line: bool,
}

/// One package's cached costs at one commit: `None` for a package absent at that commit.
pub type Cached = Option<BTreeMap<String, u64>>;

/// A cache key segment: the characters a file name can hold unquoted, others as `_`.
fn segment(s: &str) -> String {
    s.chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || matches!(c, '.' | '-' | '_') {
                c
            } else {
                '_'
            }
        })
        .collect()
}

/// The cache file of `package` at commit `rev` under Verus release `verus`.
pub fn cache_file(cache: &str, rev: &str, verus: &str, package: &str) -> String {
    format!(
        "{cache}/{}-{}/{}.json",
        segment(rev),
        segment(verus),
        segment(package)
    )
}

/// The content-keyed cache file of `package` under Verus release `verus` for key material
/// `material` ([`crate::cost_key::material`]): found by the material's hash, read only when the
/// stored material equals it.
pub fn content_file(cache: &str, verus: &str, package: &str, material: &str) -> String {
    content_file_at(cache, verus, package, material, SEED)
}

/// [`content_file`] at Z3 seed `seed`: the same file for [`SEED`], one with a `-seed<N>` suffix for
/// another.
pub fn content_file_at(
    cache: &str,
    verus: &str,
    package: &str,
    material: &str,
    seed: u32,
) -> String {
    let suffix = if seed == SEED {
        String::new()
    } else {
        format!("-seed{seed}")
    };
    format!(
        "{cache}/content-{}/{}-{}{suffix}.json",
        segment(verus),
        segment(package),
        crate::cost_key::digest(material)
    )
}

/// A content-keyed cache file's contents: [`encode`]'s, plus the whole key material.
pub fn encode_content(
    package: &str,
    rev: &str,
    verus: &str,
    material: &str,
    costs: &Cached,
) -> String {
    encode_content_at(package, rev, verus, material, SEED, costs)
}

/// [`encode_content`] at Z3 seed `seed`.
pub fn encode_content_at(
    package: &str,
    rev: &str,
    verus: &str,
    material: &str,
    seed: u32,
    costs: &Cached,
) -> String {
    let mut v: Value =
        serde_json::from_str(&encode_at(package, rev, verus, seed, costs)).unwrap_or_default();
    if let Some(o) = v.as_object_mut() {
        o.insert("material".to_string(), Value::String(material.to_string()));
    }
    format!("{}\n", serde_json::to_string_pretty(&v).unwrap_or_default())
}

/// Read a content-keyed cache file: [`decode`]'s checks, and `Err` unless its stored material
/// equals `material` (a hash collision, or a file of another recipe, is never read as this
/// package's base). `Ok((costs, rev))`, `rev` the commit it was measured at.
pub fn decode_content(
    text: &str,
    package: &str,
    verus: &str,
    material: &str,
) -> Result<(Cached, String), String> {
    decode_content_at(text, package, verus, material, SEED)
}

/// [`decode_content`] at Z3 seed `seed`: `Err` for a file of another seed.
pub fn decode_content_at(
    text: &str,
    package: &str,
    verus: &str,
    material: &str,
    seed: u32,
) -> Result<(Cached, String), String> {
    let v: Value = serde_json::from_str(text).map_err(|e| format!("cache file: {e}"))?;
    if v.get("material").and_then(Value::as_str) != Some(material) {
        return Err(format!("cache file's key material is not {package}'s now"));
    }
    let rev = v
        .get("rev")
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_string();
    Ok((decode_at(text, package, verus, seed)?, rev))
}

/// The newest record of `package` at one of `revs` (newest first), as (landings back from the
/// first, its commit and costs): `None` when no commit has one, or the newest one says that the
/// package was absent. `read` gives the text of a cache file, if there is one.
///
/// # Errors
///
/// A cache file that is not this package's ([`decode`]).
pub fn last_recorded<'a>(
    revs: impl IntoIterator<Item = &'a str>,
    cache: &str,
    package: &str,
    verus: &str,
    read: &mut dyn FnMut(&str) -> Option<String>,
) -> Result<Option<(usize, Recorded)>, String> {
    for (back, at) in revs.into_iter().enumerate() {
        if let Some(text) = read(&cache_file(cache, at, verus, package)) {
            return Ok(decode(&text, package, verus)?.map(|costs| {
                (
                    back,
                    Recorded {
                        rev: at.to_string(),
                        costs,
                    },
                )
            }));
        }
    }
    Ok(None)
}

/// [`judge`]'s report on a package judged against its own older record `at`: each line of a rise or
/// a warning names that commit, since the sweep's range does not hold every landing that can have
/// caused it.
pub fn since(report: &str, at: &str) -> String {
    let short = &at[..at.len().min(12)];
    let end = |l: &str| {
        if l.contains(", not refused (") {
            format!(" since {short}\n")
        } else {
            "\n".to_string()
        }
    };
    report.lines().map(|l| format!("{l}{}", end(l))).collect()
}

/// A cache file's contents.
pub fn encode(package: &str, rev: &str, verus: &str, costs: &Cached) -> String {
    encode_at(package, rev, verus, SEED, costs)
}

/// [`encode`] at Z3 seed `seed`.
pub fn encode_at(package: &str, rev: &str, verus: &str, seed: u32, costs: &Cached) -> String {
    let v = serde_json::json!({
        "package": package,
        "rev": rev,
        "verus": verus,
        "seed": seed,
        "absent": costs.is_none(),
        "functions": costs.clone().unwrap_or_default(),
    });
    format!("{}\n", serde_json::to_string_pretty(&v).unwrap_or_default())
}

/// Read a cache file; `Err` for one that is not this package's, at this seed and Verus release
/// (never trusted).
pub fn decode(text: &str, package: &str, verus: &str) -> Result<Cached, String> {
    decode_at(text, package, verus, SEED)
}

/// [`decode`] at Z3 seed `seed`: `Err` for a file of another seed.
pub fn decode_at(text: &str, package: &str, verus: &str, seed: u32) -> Result<Cached, String> {
    let v: Value = serde_json::from_str(text).map_err(|e| format!("cache file: {e}"))?;
    let field = |k: &str| v.get(k).and_then(Value::as_str).unwrap_or("");
    if field("package") != package
        || field("verus") != verus
        || v.get("seed").and_then(Value::as_u64) != Some(seed.into())
    {
        return Err(format!(
            "cache file is not {package}'s at seed {seed} under Verus {verus}"
        ));
    }
    if v.get("absent").and_then(Value::as_bool) == Some(true) {
        return Ok(None);
    }
    let fns = v
        .get("functions")
        .and_then(Value::as_object)
        .ok_or("cache file has no functions")?;
    let mut out = BTreeMap::new();
    for (f, r) in fns {
        out.insert(
            f.clone(),
            r.as_u64()
                .ok_or_else(|| format!("cache file: {f} has no integer rlimit"))?,
        );
    }
    Ok(Some(out))
}

/// The head costs of `package` (library crate `krate`) from the bar's results directory listing
/// `files` (file name, contents): the library's compiler runs (`<package>.<krate>.<pid>`, not the
/// `.err` copies), read by [`cost::parse_run`]. `Ok(None)` for a library Verus verified with
/// nothing to verify (its results object reads 0 verified, 0 errors: no `verus!` code, so no
/// per-function cost). `Err` when no run of the library is there (the bar's Verus step did not
/// verify it) or the run has no per-function `rlimit` (the flags did not reach Verus).
pub fn head_costs(
    files: &[(String, String)],
    package: &str,
    krate: &str,
) -> Result<Option<BTreeMap<String, u64>>, String> {
    let runs = library_runs(files, package, krate);
    if runs.is_empty() {
        return Err(format!(
            "no compiler run of {package}'s library in the results directory"
        ));
    }
    let text = runs.join("\n");
    match cost::parse_run(&text, package, krate) {
        Ok(costs) => Ok(Some(costs)),
        Err(e) => {
            let results: Vec<Value> = cost::json_objects(&text)
                .into_iter()
                .filter_map(|v| v.get("verification-results").cloned())
                .collect();
            let nothing = |r: &Value| {
                r.get("verified").and_then(Value::as_u64) == Some(0)
                    && r.get("errors").and_then(Value::as_u64) == Some(0)
            };
            if !results.is_empty() && results.iter().all(nothing) {
                Ok(None)
            } else {
                Err(e)
            }
        }
    }
}

/// The stdout of each compiler run of `package`'s library crate `krate` in the results directory
/// listing `files` (`<package>.<krate>.<pid>`, not the `.err` copies). Empty when cargo ran no
/// compiler for it (a fresh crate).
pub fn library_runs<'a>(files: &'a [(String, String)], package: &str, krate: &str) -> Vec<&'a str> {
    let prefix = format!("{package}.{krate}.");
    files
        .iter()
        .filter(|(n, _)| n.starts_with(&prefix) && !n.ends_with(".err"))
        .map(|(_, t)| t.as_str())
        .collect()
}

/// One seed's costs as [`FunctionCost`] rows ([`cost::compare`]'s input).
pub fn rows(costs: &BTreeMap<String, u64>) -> Vec<FunctionCost> {
    costs
        .iter()
        .map(|(f, &r)| FunctionCost {
            function: f.clone(),
            per_seed: vec![r],
        })
        .collect()
}

/// A function's path without its crate segment: the key a function keeps when it moves to another
/// crate.
fn in_crate_path(f: &str) -> &str {
    f.split_once("::").map_or(f, |(_, rest)| rest)
}

/// One package's verdict lines and offenders. `base` is its costs at the base commit (`None`:
/// absent there); `bases` lists every judged package's base costs, those at the sweep's base first,
/// then those of an older record. A head function its own base lacks is matched by its path without
/// the crate segment across the first of `bases` that has a candidate (a function that moved
/// between crates, as in a split; its place in an older record says nothing once the base has it):
/// a unique match is judged against that cost; no match, or several, is reported as unmatched and
/// not judged (the PR's own before/after table is the evidence then). A function with a
/// [`cost::Note`] is a line of the text, never an offender; the main watcher reads those lines (a
/// warning is mailed to the author, a rise is only listed).
pub fn judge(
    package: &str,
    base: &Cached,
    head: &BTreeMap<String, u64>,
    bases: &[&[(String, BTreeMap<String, u64>)]],
) -> (String, Vec<cost::Offender>) {
    let own = base.clone().unwrap_or_default();
    let (mut b, mut h) = (own.clone(), BTreeMap::new());
    let mut s = String::new();
    for (f, &r) in head {
        if own.contains_key(f) {
            h.insert(f.clone(), r);
            continue;
        }
        let key = in_crate_path(f);
        let candidates =
            |tier: &&'_ [(String, BTreeMap<String, u64>)]| -> Vec<(String, String, u64)> {
                tier.iter()
                    .flat_map(|(p, fs)| {
                        fs.iter()
                            .filter(move |(g, _)| {
                                in_crate_path(g) == key && !(p == package && *g == f)
                            })
                            .map(move |(g, &v)| (p.clone(), g.clone(), v))
                    })
                    .collect()
            };
        let found = bases
            .iter()
            .map(candidates)
            .find(|c| !c.is_empty())
            .unwrap_or_default();
        match found.as_slice() {
            [(p, g, v)] => {
                b.insert(f.clone(), *v);
                h.insert(f.clone(), r);
                s.push_str(&format!(
                    "{package}: moved: {f} matched {g} ({p} at the base)\n"
                ));
            }
            _ => s.push_str(&format!(
                "{package}: unmatched (not judged): {r:>10}  {f} ({} candidate(s) at the base)\n",
                found.len()
            )),
        }
    }
    let (b, h) = (rows(&b), rows(&h));
    for (note, o) in cost::notes(&b, &h) {
        let what = match note {
            cost::Note::Warn => format!(
                "warn, not refused ({} to {})",
                cost::WARN_LINE,
                cost::SOFT_LINE
            ),
            cost::Note::Rise => format!("rise, not refused (under {})", cost::WARN_LINE),
        };
        let was = o.base.map_or("new".to_string(), |b| b.to_string());
        s.push_str(&format!(
            "{package}: {what}: {}: rlimit {was} -> {}\n",
            o.function, o.head
        ));
    }
    (s, cost::compare(&b, &h))
}

/// The form a `Cost-Explained:` trailer must take: the function paths it accepts (as the gate's
/// report names them), then the reason.
pub const EXPLAINED_FORM: &str = "Cost-Explained: <crate::path::fn>[, <crate::path::fn>]: <reason>";

/// One `Cost-Explained:` trailer: the functions it accepts and why.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Explanation {
    /// Full function paths, as the gate's report prints them.
    pub functions: Vec<String>,
    /// Why their growth is accepted.
    pub reason: String,
}

/// A function path: at least one `::`, no blank, no leading or trailing `:` (a reason word never
/// passes).
fn is_function_path(f: &str) -> bool {
    f.contains("::")
        && !f.starts_with(':')
        && !f.ends_with(':')
        && f.chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | ':' | '<' | '>'))
}

/// Parse one trailer value (`<fn>[, <fn>]: <reason>`; paths hold `::`, never `": "`, so the first
/// `": "` ends the list). `Err` for a blanket trailer (no function list, a word that is not a path,
/// or no reason), naming the form.
pub fn parse_explained(s: &str) -> Result<Explanation, String> {
    let refuse = || {
        format!(
            "the trailer `Cost-Explained: {s}` names no function; write it as `{EXPLAINED_FORM}`"
        )
    };
    let (head, reason) = s.split_once(": ").ok_or_else(refuse)?;
    let functions: Vec<String> = head.split(',').map(|f| f.trim().to_string()).collect();
    if reason.trim().is_empty()
        || functions.is_empty()
        || !functions.iter().all(|f| is_function_path(f))
    {
        return Err(refuse());
    }
    Ok(Explanation {
        functions,
        reason: reason.trim().to_string(),
    })
}

/// Parse one `--explained-earlier`: `<commit> <trailer>`
/// (`main_verus_plan.py explained --commits`), the commit in full.
///
/// # Errors
///
/// No full commit in front, or [`parse_explained`]'s.
pub fn parse_earlier(s: &str) -> Result<(String, Explanation), String> {
    match s.split_once(' ') {
        Some((c, t)) if c.len() == 40 && c.bytes().all(|b| b.is_ascii_hexdigit()) => {
            Ok((c.to_string(), parse_explained(t)?))
        }
        _ => Err(format!(
            "`--explained-earlier {s}` does not begin with the full commit of its trailer"
        )),
    }
}

/// The trailer that accepts offender `o`: the first one naming its function.
fn explanation_of<'a>(o: &cost::Offender, explained: &'a [Explanation]) -> Option<&'a Explanation> {
    explained.iter().find(|e| e.functions.contains(&o.function))
}

/// One `#[verifier::rlimit(N)]` grants N of these `rlimit` units (Verus's default is 10 of them,
/// [`cost::BUDGET`]).
pub const RLIMIT_UNIT: u64 = 3_000_000;

/// A function whose head `rlimit` is over this fraction (numerator, denominator) of its own limit
/// is printed by every sweep ([`near_limit`]), so its owner sees it before a neighbour's change
/// pushes it past the limit and fails verification.
pub const NEAR_LIMIT: (u64, u64) = (9, 10);

/// The `#[verifier::rlimit(N)]` annotations of one source file, as (function name, its limit in
/// `rlimit` units): an attribute on its own line applies to the next `fn` item (other attributes
/// and qualifiers such as `pub`, `proof` or `open spec` may come between); one on anything else (a
/// `mod`, an `impl`), a commented-out one, or one whose N is not a number is skipped (its functions
/// keep the default limit, so a skipped attribute can only hide a warning, never raise one).
/// verus-lint's `rlimit-cap` keeps N at or under the default.
pub fn rlimit_annotations(src: &str) -> Vec<(String, u64)> {
    const ATTR: &str = "#[verifier::rlimit(";
    let lines: Vec<&str> = src.lines().map(str::trim).collect();
    let mut out = Vec::new();
    for (i, line) in lines.iter().enumerate() {
        let Some(rest) = line.strip_prefix(ATTR) else {
            continue;
        };
        let Some(n) = rest
            .split_once(")]")
            .and_then(|(n, _)| n.trim().parse::<f64>().ok())
        else {
            continue;
        };
        if !(n.is_finite() && n > 0.0) {
            continue;
        }
        // The item the attribute applies to: the first later line that is not another attribute or
        // a comment.
        let Some(item) = lines[i + 1..]
            .iter()
            .find(|l| !l.is_empty() && !l.starts_with("#[") && !l.starts_with("//"))
        else {
            continue;
        };
        let words: Vec<&str> = item
            .split(|c: char| c.is_whitespace() || c == '(' || c == '<')
            .collect();
        let Some(at) = words.iter().position(|w| *w == "fn") else {
            continue;
        };
        if let Some(name) = words.get(at + 1).filter(|w| !w.is_empty()) {
            out.push((name.to_string(), (n * RLIMIT_UNIT as f64) as u64));
        }
    }
    out
}

/// The limit of function `f` (a Verus path, `krate::...::name`): its annotated limit from
/// `annotated` (keyed `krate::name`, the lowest when one crate annotates several functions of that
/// name), else [`cost::BUDGET`].
pub fn limit_of(f: &str, annotated: &BTreeMap<String, u64>) -> u64 {
    let krate = f.split("::").next().unwrap_or(f);
    let name = f.rsplit("::").next().unwrap_or(f);
    annotated
        .get(&format!("{krate}::{name}"))
        .copied()
        .unwrap_or(cost::BUDGET)
}

/// The head functions over [`NEAR_LIMIT`] of their limit ([`limit_of`]), as (`rlimit`, limit,
/// function), closest to its limit first.
pub fn near_limit(
    heads: &[(String, BTreeMap<String, u64>)],
    annotated: &BTreeMap<String, u64>,
) -> Vec<(u64, u64, String)> {
    let mut out: Vec<(u64, u64, String)> = heads
        .iter()
        .flat_map(|(_, fs)| fs.iter())
        .map(|(f, &r)| (r, limit_of(f, annotated), f.clone()))
        .filter(|(r, l, _)| NEAR_LIMIT.1 * r > NEAR_LIMIT.0 * l)
        .collect();
    out.sort_by(|a, b| {
        (b.0 as u128 * a.1 as u128)
            .cmp(&(a.0 as u128 * b.1 as u128))
            .then(a.2.cmp(&b.2))
    });
    out
}

/// The sweep's near-limit lines ([`near_limit`]): one `::warning` per function (its `rlimit`, its
/// limit and the share used), or one plain line saying none is near. Printed on every sweep, also
/// one with no Verus base.
pub fn near_limit_report(
    heads: &[(String, BTreeMap<String, u64>)],
    annotated: &BTreeMap<String, u64>,
) -> String {
    let near = near_limit(heads, annotated);
    if near.is_empty() {
        return format!(
            "near the rlimit: no function over {}/{} of its limit\n",
            NEAR_LIMIT.0, NEAR_LIMIT.1
        );
    }
    near.iter()
        .map(|(r, l, f)| {
            format!(
                "::warning title=near its rlimit::{f}: rlimit {r} of its limit {l} ({:.0}%); cut its cost before a \
                 change pushes it past the limit\n",
                *r as f64 * 100.0 / *l as f64
            )
        })
        .collect()
}

/// The sweep's report after [`verdict`] (`--sweep`), in GitHub's workflow-command form so the run's
/// annotations name it: one `::error` per refused offender (its function, base and head `rlimit`,
/// ratio and the base commit), one `::warning` naming every package not judged and why (unknown is
/// never a pass), then a plain log line per head function at or over [`cost::SOFT_LINE`] that is no
/// offender (a warning only; it fails nothing). `heads`: the judged packages' head costs;
/// `unjudged`: (package, why).
pub fn sweep_report(
    rev: &str,
    offenders: &[cost::Offender],
    explained: &[Explanation],
    heads: &[(String, BTreeMap<String, u64>)],
    unjudged: &[(String, String)],
) -> String {
    let short = &rev[..rev.len().min(12)];
    let mut s = String::new();
    for o in offenders
        .iter()
        .filter(|o| explanation_of(o, explained).is_none())
    {
        let (base, ratio) = match o.base {
            Some(b) if b > 0 => (
                b.to_string(),
                format!(" ({:.2}x)", o.head as f64 / b as f64),
            ),
            Some(b) => (b.to_string(), String::new()),
            None => ("new".to_string(), String::new()),
        };
        s.push_str(&format!(
            "::error title=solver cost regression::{}: rlimit {base} -> {}{ratio} since {short}; fix it, or land a \
             commit with `{EXPLAINED_FORM}`\n",
            o.function, o.head
        ));
    }
    if !unjudged.is_empty() {
        let names: Vec<String> = unjudged
            .iter()
            .map(|(p, why)| format!("{p} ({why})"))
            .collect();
        s.push_str(&format!(
            "::warning title=solver cost not judged::{} package(s) against {short}: {}\n",
            unjudged.len(),
            names.join("; ")
        ));
    }
    let mut soft: Vec<(u64, &str)> = heads
        .iter()
        .flat_map(|(_, fs)| fs.iter())
        .filter(|(f, &r)| r >= cost::SOFT_LINE && !offenders.iter().any(|o| &o.function == *f))
        .map(|(f, &r)| (r, f.as_str()))
        .collect();
    soft.sort_by(|a, b| b.cmp(a));
    for (r, f) in soft {
        s.push_str(&format!(
            "warning: over the soft line ({}): {r:>10}  {f}\n",
            cost::SOFT_LINE
        ));
    }
    s
}

/// The gate's verdict on `offenders` against base `rev`: each one accepted only when a trailer
/// names its function. The report lists every offender with its base and head cost and why it was
/// accepted or refused, and names any trailer function that is no offender (not a failure: the cost
/// may have come back down). `true` when every offender is accepted.
pub fn verdict(
    rev: &str,
    offenders: &[cost::Offender],
    explained: &[Explanation],
) -> (String, bool) {
    let mut s = format!("against {rev}: {} offender(s)\n", offenders.len());
    let mut ok = true;
    for o in offenders {
        let base = o.base.map_or("new".to_string(), |b| b.to_string());
        let verdict = match explanation_of(o, explained) {
            Some(e) => format!("accepted (Cost-Explained: {})", e.reason),
            None => {
                ok = false;
                "refused: no Cost-Explained trailer names it".to_string()
            }
        };
        s.push_str(&format!(
            "{base:>10} -> {:>10}  {}  {verdict}\n",
            o.head, o.function
        ));
    }
    for e in explained {
        for f in e
            .functions
            .iter()
            .filter(|f| !offenders.iter().any(|o| &&o.function == f))
        {
            s.push_str(&format!(
                "note: Cost-Explained names {f}, which is no offender here\n"
            ));
        }
    }
    if ok {
        s.push_str(if offenders.is_empty() {
            "no offender\n"
        } else {
            "every offender explained\n"
        });
    } else {
        s.push_str(&format!(
            "refused: name each offender's function in a trailer `{EXPLAINED_FORM}`\n"
        ));
    }
    (s, ok)
}

/// A package's costs on both sides.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CostPair {
    /// The package.
    pub package: String,
    /// The commit `base` was recorded at: `--base`, or with `--sweep` the package's own older
    /// record's.
    pub rev: String,
    /// Its costs there.
    pub base: Cached,
    /// Its costs at the head.
    pub head: BTreeMap<String, u64>,
}

/// The run's report and whether it accepts every offender: one verdict for each commit that
/// packages were compared with, `rev` (`--base`) first, so a refusal names the commit its function
/// was compared with. `earlier`: the trailers from before `rev`, each with its commit; one speaks
/// for the packages whose record is older than that commit. `before`: the commits from `rev` back,
/// newest first. `unjudged`: with `--sweep`, the packages not judged, named once.
pub fn verdicts(
    rev: &str,
    judged: &[CostPair],
    explained: &[Explanation],
    earlier: &[(String, Explanation)],
    before: &[&str],
    unjudged: Option<&[(String, String)]>,
) -> (String, bool) {
    let costs = |at_rev: bool| -> Vec<(String, BTreeMap<String, u64>)> {
        let mine = judged.iter().filter(|j| (j.rev == rev) == at_rev);
        mine.filter_map(|j| j.base.clone().map(|b| (j.package.clone(), b)))
            .collect()
    };
    let (at_base, older) = (costs(true), costs(false));
    let back = |c: &str| before.iter().position(|b| *b == c);
    let mut revs = vec![rev];
    revs.extend(
        judged
            .iter()
            .map(|j| j.rev.as_str())
            .filter(|r| *r != rev)
            .collect::<BTreeSet<_>>(),
    );
    let (mut s, mut all_ok) = (String::new(), true);
    for at in revs {
        let since_at = |c: &str| matches!((back(c), back(at)), (Some(c), Some(at)) if c < at);
        let mut why = explained.to_vec();
        // None for `rev` itself, the newest of `before`.
        why.extend(
            earlier
                .iter()
                .filter(|(c, _)| since_at(c))
                .map(|(_, e)| e.clone()),
        );
        let (mut offenders, mut heads) = (Vec::new(), Vec::new());
        for j in judged.iter().filter(|j| j.rev == at) {
            let (report, off) = judge(&j.package, &j.base, &j.head, &[&at_base, &older]);
            s.push_str(&if at == rev {
                report
            } else {
                since(&report, at)
            });
            offenders.extend(off);
            heads.push((j.package.clone(), j.head.clone()));
        }
        let (report, ok) = verdict(at, &offenders, &why);
        s.push_str(&report);
        if let Some(unjudged) = unjudged {
            s.push_str(&sweep_report(
                at,
                &offenders,
                &why,
                &heads,
                if at == rev { unjudged } else { &[] },
            ));
        }
        all_ok &= ok;
    }
    (s, all_ok)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// One crate's results object as the bar's wrapper keeps it (pretty JSON, as Verus prints with
    /// --output-json).
    fn run(fns: &[(&str, u64)]) -> String {
        let rows: Vec<Value> = fns
            .iter()
            .map(|(f, r)| serde_json::json!({"function": f, "rlimit": r}))
            .collect();
        let v = serde_json::json!({
            "verification-results": {"success": true, "verified": rows.len(), "errors": 0},
            "times-ms": {"smt": {"smt-run-module-times": [{"module": "m", "function-breakdown": rows}]}},
        });
        serde_json::to_string_pretty(&v).unwrap()
    }

    fn costs(fns: &[(&str, u64)]) -> BTreeMap<String, u64> {
        fns.iter().map(|&(f, r)| (f.to_string(), r)).collect()
    }

    /// The five `mtp_step` functions of the GPU server in one recorded run, in the order
    /// submit_one_step, verify_rules_of, lend_step_rings, fill_rules, row_rules.
    fn mtp_step(r: [u64; 5]) -> BTreeMap<String, u64> {
        let names = [
            "submit_one_step",
            "verify_rules_of",
            "lend_step_rings",
            "fill_rules",
            "row_rules",
        ];
        names
            .iter()
            .zip(r)
            .map(|(n, r)| (format!("coral_serve_server_gpu::mtp_step::{n}"), r))
            .collect()
    }

    fn offenders(base: [u64; 5], head: [u64; 5]) -> Vec<String> {
        let (_, off) = judge(
            "coral-serve-server-gpu",
            &Some(mtp_step(base)),
            &mtp_step(head),
            &[],
        );
        off.iter()
            .map(|o| o.function.rsplit("::").next().unwrap_or("").to_string())
            .collect()
    }

    /// Negative control, a measured case (`rlimit` at the default seed): moving a proof module into
    /// a leaf crate, one import changed, raised submit_one_step from 26,318,115 to 48,007,527
    /// (1.82x, under 2x) and verify_rules_of from 409,691 to 1,167,061; verify_rules_of and
    /// lend_step_rings stopped verifying. The gate refuses both growths, and `--explained` accepts
    /// them.
    #[test]
    fn the_recorded_crate_split_is_refused() {
        let base = [26_318_115, 409_691, 191_949, 248_403, 201_248]; // the module in the server's crate
        let head = [48_007_527, 1_167_061, 344_978, 273_360, 222_785]; // the module in a leaf crate
        assert_eq!(
            offenders(base, head),
            ["submit_one_step", "verify_rules_of"]
        );
        // Under the 2x arm alone, submit_one_step passed: only the 3/2 arm for large functions
        // catches it.
        assert!(head[0] < 2 * base[0]);
        let (_, off) = judge(
            "coral-serve-server-gpu",
            &Some(mtp_step(base)),
            &mtp_step(head),
            &[],
        );
        assert!(cost::compare_report("b", &off, None).contains("refused"));
        assert!(
            cost::compare_report("b", &off, Some("split")).contains("accepted, explained: split")
        );
    }

    /// The same split measured on another baseline: `submit_one_step` 13,133,683 -> 20,978,702
    /// (1.60x), refused; moving the file back gives costs at the main level, which pass.
    #[test]
    fn the_recorded_split_on_a_later_main_is_refused_and_moving_back_passes() {
        let main = [13_133_683, 411_668, 283_514, 259_172, 212_173];
        let split = [20_978_702, 1_309_522, 352_401, 267_261, 193_310];
        let back = [10_603_435, 424_609, 279_751, 266_762, 192_834];
        assert_eq!(
            offenders(main, split),
            ["submit_one_step", "verify_rules_of"]
        );
        assert!(offenders(main, back).is_empty());
    }

    /// A fixture change: one function's cost doubles, the head read from the bar's results files,
    /// the base from a cache file written the way `--record` writes it. Refused; the unchanged twin
    /// passes.
    #[test]
    fn a_doubled_function_read_from_results_and_cache_is_refused() {
        let cached = encode(
            "srv",
            "abc",
            "v1",
            &Some(costs(&[("srv::f", 2_000_000), ("srv::g", 3_000_000)])),
        );
        let base = decode(&cached, "srv", "v1").unwrap();
        let files = vec![
            (
                "srv.srv.42".to_string(),
                run(&[("srv::f", 4_000_000), ("srv::g", 3_000_000)]),
            ),
            ("srv.srv.42.err".to_string(), "warning: x".to_string()),
            ("srv.build_script_build.41".to_string(), String::new()),
            ("other.other.43".to_string(), run(&[("other::f", 1)])),
        ];
        let head = head_costs(&files, "srv", "srv").unwrap().unwrap();
        let (_, off) = judge("srv", &base, &head, &[]);
        assert_eq!(
            off.iter()
                .map(|o| (o.function.as_str(), o.base, o.head))
                .collect::<Vec<_>>(),
            vec![("srv::f", Some(2_000_000), 4_000_000)]
        );
        let same = head_costs(
            &[(
                "srv.srv.42".to_string(),
                run(&[("srv::f", 2_000_000), ("srv::g", 3_000_000)]),
            )],
            "srv",
            "srv",
        )
        .unwrap()
        .unwrap();
        assert!(judge("srv", &base, &same, &[]).1.is_empty());
    }

    /// The package's text names a warning and a rise, and neither is an offender; 300k to 1.1M is
    /// one.
    #[test]
    fn a_warning_and_a_rise_are_printed_and_accepted() {
        let base = Some(costs(&[
            ("s::w", 300_000),
            ("s::r", 200_000),
            ("s::o", 300_000),
        ]));
        let head = costs(&[
            ("s::w", 950_000),
            ("s::r", 600_000),
            ("s::o", 1_100_000),
            ("s::n", 910_000),
        ]);
        let (text, off) = judge("s", &base, &head, &[]);
        assert!(
            text.contains(
                "s: warn, not refused (800000 to 1000000): s::w: rlimit 300000 -> 950000\n"
            ),
            "{text}"
        );
        assert!(
            text.contains("s: rise, not refused (under 800000): s::r: rlimit 200000 -> 600000\n"),
            "{text}"
        );
        assert_eq!(
            off.iter().map(|o| o.function.as_str()).collect::<Vec<_>>(),
            ["s::o"]
        );
        assert!(!text.contains("s::o"), "{text}");
    }

    /// Growth under 3/2 in a large function is not an offender (one seed on each side reads some
    /// noise).
    #[test]
    fn large_growth_under_three_halves_passes() {
        let base = Some(costs(&[("s::f", 10_000_000)]));
        assert!(judge("s", &base, &costs(&[("s::f", 14_000_000)]), &[])
            .1
            .is_empty());
        assert_eq!(
            judge("s", &base, &costs(&[("s::f", 15_000_001)]), &[])
                .1
                .len(),
            1
        );
    }

    /// A function crossing half of Verus's default budget from below is an offender even at small
    /// growth.
    #[test]
    fn crossing_half_the_budget_is_refused() {
        let base = Some(costs(&[("s::f", cost::NEAR_BUDGET - 1_000_000)]));
        let (_, off) = judge(
            "s",
            &base,
            &costs(&[("s::f", cost::NEAR_BUDGET + 1_000_000)]),
            &[],
        );
        assert_eq!(off.len(), 1);
    }

    /// Negative control: a package whose library has no compiler run in the results (the Verus step
    /// reused a cached result, or the wrapper was not engaged) is an error, never an empty pass.
    #[test]
    fn a_package_without_results_is_an_error() {
        let files = vec![("srv.srv.42.err".to_string(), String::new())];
        assert!(head_costs(&files, "srv", "srv")
            .unwrap_err()
            .contains("no compiler run"));
    }

    /// Negative control: a run without per-function rlimits (the flags did not reach Verus) is an
    /// error.
    #[test]
    fn a_run_without_rlimits_is_an_error() {
        let files = vec![(
            "srv.srv.42".to_string(),
            "verification results:: 5 verified, 0 errors\n".to_string(),
        )];
        assert!(head_costs(&files, "srv", "srv").is_err());
    }

    /// Negative control: a cache file of another package, seed or Verus release is refused, never
    /// read as a baseline.
    #[test]
    fn a_cache_file_of_another_key_is_refused() {
        let text = encode("srv", "abc", "v1", &Some(costs(&[("srv::f", 1)])));
        assert!(decode(&text, "srv", "v2").is_err());
        assert!(decode(&text, "other", "v1").is_err());
        assert!(decode(&text.replace("\"seed\": 0", "\"seed\": 3"), "srv", "v1").is_err());
    }

    /// A package the head adds is cached as absent at the base. Its functions that moved from a
    /// judged crate are matched across crates by their path without the crate segment and judged
    /// against their old cost; a function with no match (or several) is reported as unmatched and
    /// not judged, never as new growth.
    #[test]
    fn moved_functions_are_matched_across_crates_and_the_rest_unmatched() {
        let base = decode(&encode("new", "abc", "v1", &None), "new", "v1").unwrap();
        assert_eq!(base, None);
        let bases = vec![
            (
                "old".to_string(),
                costs(&[("old::sim::step", 2_000_000), ("old::sim::tick", 3_000_000)]),
            ),
            (
                "other".to_string(),
                costs(&[("other::dup::f", 1), ("other2::dup::f", 1)]),
            ),
        ];
        let head = costs(&[
            ("new::sim::step", 4_000_000), // moved and doubled: refused against old::sim::step
            ("new::sim::tick", 3_000_000), // moved, unchanged
            ("new::fresh", cost::SOFT_LINE), // no match: unmatched, not judged
            ("new::dup::f", cost::SOFT_LINE), // two candidates: unmatched
        ]);
        let (report, off) = judge("new", &base, &head, &[&bases]);
        assert_eq!(
            off.iter()
                .map(|o| (o.function.as_str(), o.base))
                .collect::<Vec<_>>(),
            vec![("new::sim::step", Some(2_000_000))]
        );
        assert!(
            report.contains("new: moved: new::sim::step matched old::sim::step (old at the base)"),
            "{report}"
        );
        assert!(
            report.contains("unmatched (not judged):    1000000  new::fresh (0 candidate(s)"),
            "{report}"
        );
        assert!(report.contains("new::dup::f (2 candidate(s)"), "{report}");
    }

    /// A crate with no `verus!` code verifies nothing: its results object reads 0 verified, 0
    /// errors, and it is skipped (`None`), not an error. Negative control: a results object
    /// reporting an error is still an error.
    #[test]
    fn a_crate_with_nothing_to_verify_is_skipped() {
        let empty = serde_json::json!({"verification-results": {"success": true, "verified": 0, "errors": 0}});
        let files = vec![(
            "harness.harness.7".to_string(),
            serde_json::to_string_pretty(&empty).unwrap(),
        )];
        assert_eq!(head_costs(&files, "harness", "harness"), Ok(None));
        let failed = serde_json::json!({"verification-results": {"success": false, "verified": 0, "errors": 1}});
        let files = vec![(
            "harness.harness.7".to_string(),
            serde_json::to_string_pretty(&failed).unwrap(),
        )];
        assert!(head_costs(&files, "harness", "harness").is_err());
    }

    fn offender(f: &str) -> cost::Offender {
        cost::Offender {
            function: f.to_string(),
            base: Some(1_000_000),
            head: 3_000_000,
        }
    }

    /// A named trailer parses into its functions and reason; several functions share one reason.
    #[test]
    fn a_named_trailer_parses() {
        assert_eq!(
            parse_explained(
                "spine::engine::engine_decode: the trace branch moves decode into one proof"
            ),
            Ok(Explanation {
                functions: vec!["spine::engine::engine_decode".into()],
                reason: "the trace branch moves decode into one proof".into()
            })
        );
        let e = parse_explained("a::f, b::Vec<u8>::g: split pending").unwrap();
        assert_eq!(e.functions, ["a::f", "b::Vec<u8>::g"]);
    }

    /// Negative controls: a blanket trailer (`Cost-Explained: REASON`), a reason word in place of a
    /// path and an empty reason are refused, and the refusal gives the form.
    #[test]
    fn a_blanket_trailer_is_refused() {
        for t in [
            "split pending a lemma",
            "split pending: a lemma",
            "a::f:",
            "a::f: ",
            ": reason",
            "a::f reason",
        ] {
            let e = parse_explained(t).unwrap_err();
            assert!(e.contains(EXPLAINED_FORM), "{t}: {e}");
        }
    }

    /// One offender explained on a long-lived branch must not excuse a second, unrelated offender
    /// in the same commit range (negative control); naming both passes.
    #[test]
    fn a_trailer_accepts_only_the_functions_it_names() {
        let offenders = [
            offender("spine::engine::engine_decode"),
            offender("spine::read::read_verify_sampled"),
        ];
        let one = [
            parse_explained("spine::engine::engine_decode: decode moved into one proof").unwrap(),
        ];
        let (report, ok) = verdict("b", &offenders, &one);
        assert!(!ok, "{report}");
        assert!(
            report.contains("spine::engine::engine_decode  accepted (Cost-Explained: decode moved"),
            "{report}"
        );
        assert!(report.contains(
            "spine::read::read_verify_sampled  refused: no Cost-Explained trailer names it"
        ));
        assert!(report.contains(EXPLAINED_FORM));
        let both = [
            one[0].clone(),
            parse_explained("spine::read::read_verify_sampled: sampled reads join the trace")
                .unwrap(),
        ];
        assert!(verdict("b", &offenders, &both).1);
        assert!(verdict("b", &[], &[]).1);
        let (report, ok) = verdict("b", &[], &one);
        assert!(
            ok && report.contains(
                "note: Cost-Explained names spine::engine::engine_decode, which is no offender"
            )
        );
    }

    /// The cache key keeps file-name-safe characters and replaces the rest.
    #[test]
    fn cache_file_names_are_file_name_safe() {
        assert_eq!(
            cache_file("/c", "abc123", "0.2026.07.18+x/y", "coral-x"),
            "/c/abc123-0.2026.07.18_x_y/coral-x.json"
        );
    }

    /// One crate's results object as Verus prints it with `--output-json --time-expanded` (the
    /// sweep's Verus flags), kept by the driver wrapper as `<results>/srv.srv.<pid>`: `f` regressed
    /// past the soft line, `g` grew under the growth floor's caps, `h` was already over the soft
    /// line and barely moved, `tiny` doubled under the floor.
    const SWEEP_RUN: &str = include_str!("cost_gate_sweep_fixture.json");

    /// The sweep's whole report path on the fixture: head read from the results file, base from a
    /// cache file, the verdict and the annotations. `(verdict ok, report)`.
    fn sweep(base: &[(&str, u64)], explained: &[Explanation]) -> (bool, String) {
        let files = vec![("srv.srv.4242".to_string(), SWEEP_RUN.to_string())];
        let head = head_costs(&files, "srv", "srv").unwrap().unwrap();
        let cached = decode(
            &encode("srv", "abcdef0123456789", "v1", &Some(costs(base))),
            "srv",
            "v1",
        )
        .unwrap();
        let (_, off) = judge("srv", &cached, &head, &[]);
        let (_, ok) = verdict("abcdef0123456789", &off, explained);
        let heads = vec![("srv".to_string(), head)];
        let unjudged = vec![(
            "fresh-crate".to_string(),
            "fresh, no cached head cost".to_string(),
        )];
        (
            ok,
            sweep_report("abcdef0123456789", &off, explained, &heads, &unjudged),
        )
    }

    const SWEEP_BASE: [(&str, u64); 4] = [
        ("srv::regress::f", 400_000),
        ("srv::regress::g", 100_000),
        ("srv::steady::h", 1_550_000),
        ("srv::steady::tiny", 4_000),
    ];

    /// The regressor is named by function in one `::error` annotation (base, head, ratio, base
    /// commit); the function already over the soft line is a logged warning, not an error; the
    /// package not judged is a warning.
    #[test]
    fn the_sweep_names_the_regressor_from_a_fixture_run() {
        let (ok, report) = sweep(&SWEEP_BASE, &[]);
        assert!(!ok);
        let errors: Vec<&str> = report
            .lines()
            .filter(|l| l.starts_with("::error"))
            .collect();
        assert_eq!(
            errors,
            vec![
                "::error title=solver cost regression::srv::regress::f: rlimit 400000 -> 1200000 (3.00x) since \
                 abcdef012345; fix it, or land a commit with `Cost-Explained: <crate::path::fn>[, <crate::path::fn>]: \
                 <reason>`"
            ]
        );
        assert!(
            report.contains("warning: over the soft line (1000000):    1600000  srv::steady::h\n")
        );
        assert!(
            !report.contains("over the soft line (1000000):    1200000"),
            "an offender is an error, not a warning"
        );
        assert!(
            report.contains("::warning title=solver cost not judged::1 package(s) against abcdef012345: fresh-crate")
        );
    }

    /// Three recorded sweeps of main, newest first: 28af7785 recorded nothing of the witness crates
    /// (its deadline cut them), 6edd9909 recorded one, 726dabaf all. Each is compared with the
    /// sweep that last proved it, and a record of that sweep is never passed over for an older one.
    #[test]
    fn a_package_the_last_sweep_cut_has_its_own_last_record_as_its_base() {
        let revs = [
            "28af7785140b",
            "a-landing-between",
            "6edd9909cf12",
            "726dabafd534",
        ];
        let cache: BTreeMap<String, String> = [
            ("6edd9909cf12", "block", 874_675),
            ("726dabafd534", "block", 1),
            ("726dabafd534", "skeleton", 895_199),
        ]
        .iter()
        .map(|(at, p, v)| {
            (
                cache_file("/c", at, "v1", p),
                encode(p, at, "v1", &Some(costs(&[("k::f", *v)]))),
            )
        })
        .collect();
        let mut read = |p: &str| cache.get(p).cloned();
        let mut last = |p: &str| {
            last_recorded(revs, "/c", p, "v1", &mut read)
                .unwrap()
                .map(|(n, r)| (n, r.rev, r.costs))
        };
        assert_eq!(
            last("block"),
            Some((2, "6edd9909cf12".to_string(), costs(&[("k::f", 874_675)])))
        );
        assert_eq!(
            last("skeleton"),
            Some((3, "726dabafd534".to_string(), costs(&[("k::f", 895_199)])))
        );
        assert_eq!(last("never-swept"), None);
    }

    /// Negative controls: a record that says the package was absent hides the older ones, and
    /// another package's file in its place is an error, not a miss.
    #[test]
    fn a_wrong_or_absent_record_is_no_base() {
        let at = |text: String| {
            let mut read = |p: &str| {
                (p == "/c/new-v1/k.json").then(|| text.clone()).or_else(|| {
                    (p == "/c/old-v1/k.json")
                        .then(|| encode("k", "old", "v1", &Some(costs(&[("k::f", 1)]))))
                })
            };
            last_recorded(["new", "old"], "/c", "k", "v1", &mut read)
        };
        assert!(matches!(at(encode("k", "new", "v1", &None)), Ok(None)));
        assert!(at(encode("other", "new", "v1", &None)).is_err());
    }

    /// The watcher takes a note's range from its line: one from an older record says so, every
    /// other line stays.
    #[test]
    fn a_note_from_an_older_record_names_its_commit() {
        let head = costs(&[("srv::f", 950_000), ("srv::g", 5)]);
        let base: Cached = Some(costs(&[("srv::f", 500_000)]));
        let (report, off) = judge("srv", &base, &head, &[]);
        assert!(off.is_empty() && report.lines().count() == 2, "{report}");
        let marked = since(&report, "726dabafd534ea31");
        let (note, rest): (Vec<_>, Vec<_>) =
            marked.lines().partition(|l| l.contains("not refused"));
        assert_eq!(note.len(), 1);
        assert!(
            note[0].ends_with("srv::f: rlimit 500000 -> 950000 since 726dabafd534"),
            "{marked}"
        );
        assert!(
            rest.len() == 1 && report.contains(rest[0]) && !rest[0].contains("since"),
            "{marked}"
        );
    }

    const BASE: &str = "3333333333333333333333333333333333333333";
    const LATE: &str = "2222222222222222222222222222222222222222";
    const OLD: &str = "1111111111111111111111111111111111111111";
    const EARLY: &str = "0000000000000000000000000000000000000000";

    fn judged(package: &str, rev: &str, base: &[(&str, u64)], head: &[(&str, u64)]) -> CostPair {
        CostPair {
            package: package.to_string(),
            rev: rev.to_string(),
            base: Some(costs(base)),
            head: costs(head),
        }
    }

    /// The report and verdict on `j`, with trailers for `cut::f` from before the base, at commits
    /// `earlier`.
    fn two_groups(j: &[CostPair], earlier: &[&str]) -> (String, bool) {
        let earlier: Vec<_> = earlier
            .iter()
            .map(|c| parse_earlier(&format!("{c} cut::f: why")).unwrap())
            .collect();
        let unjudged = [("lost".to_string(), "no cached base".to_string())];
        verdicts(
            BASE,
            j,
            &[],
            &earlier,
            &[BASE, LATE, OLD, EARLY],
            Some(&unjudged),
        )
    }

    /// Two groups, a rise in either or both: refused whichever comes last, each named once and
    /// since its own commit, the package not judged named once.
    #[test]
    fn a_rise_is_refused_in_the_base_s_group_and_in_an_older_one() {
        let run = |here: u64, cut: u64| {
            let j = [
                judged("cut", OLD, &[("cut::f", 500_000)], &[("cut::f", cut)]),
                judged("here", BASE, &[("here::g", 500_000)], &[("here::g", here)]),
            ];
            let (s, ok) = two_groups(&j, &[]);
            let errors: Vec<String> = s
                .lines()
                .filter(|l| l.starts_with("::error"))
                .map(str::to_string)
                .collect();
            assert_eq!(s.matches("solver cost not judged").count(), 1, "{s}");
            (ok, errors)
        };
        let is = |e: &str, f: &str, since: &str| {
            e.contains(&format!("{f}: rlimit")) && e.contains(&format!("since {}", &since[..12]))
        };
        assert_eq!(run(500_000, 500_000), (true, vec![]));
        let (ok, e) = run(1_400_000, 500_000);
        assert!(!ok && e.len() == 1 && is(&e[0], "here::g", BASE), "{e:?}");
        let (ok, e) = run(500_000, 1_400_000);
        assert!(!ok && e.len() == 1 && is(&e[0], "cut::f", OLD), "{e:?}");
        let (ok, e) = run(1_400_000, 1_400_000);
        assert!(
            !ok && e.len() == 2 && is(&e[0], "here::g", BASE) && is(&e[1], "cut::f", OLD),
            "{e:?}"
        );
    }

    /// A trailer from before the base speaks for a package whose record is older than it: not for
    /// one it is no news to (its own commit or an earlier one), and never for a package judged
    /// against the base.
    #[test]
    fn an_earlier_trailer_speaks_only_for_an_older_record() {
        let at = |rev: &str| {
            [judged(
                "cut",
                rev,
                &[("cut::f", 500_000)],
                &[("cut::f", 1_400_000)],
            )]
        };
        assert!(two_groups(&at(OLD), &[LATE]).1);
        for landed in [OLD, EARLY, "4444444444444444444444444444444444444444"] {
            assert!(!two_groups(&at(OLD), &[landed]).1, "{landed}");
        }
        assert!(!two_groups(&at(BASE), &[LATE]).1);
        for wrong in ["cut::f: why", "2222222 cut::f: why"] {
            assert!(parse_earlier(wrong).is_err(), "{wrong}");
        }
    }

    /// `f` was in `a` at its old record, is in `b` at the base and moves to `c`: judged against
    /// `b`'s cost. With no candidate at the base the old record is the match, and two candidates at
    /// the base are still none.
    #[test]
    fn a_moved_function_is_looked_for_at_the_base_first() {
        let c = judged("c", BASE, &[("c::k", 1)], &[("c::m::f", 1_400_000)]);
        let a = judged("a", OLD, &[("a::m::f", 1_390_000)], &[]);
        let b = |p: &str| judged(p, BASE, &[(&format!("{p}::m::f"), 500_000)], &[]);
        let (s, ok) = two_groups(&[a.clone(), b("b"), c.clone()], &[]);
        assert!(
            !ok && s.contains("c: moved: c::m::f matched b::m::f"),
            "{s}"
        );
        let (s, ok) = two_groups(&[a.clone(), c.clone()], &[]);
        assert!(ok && s.contains("c: moved: c::m::f matched a::m::f"), "{s}");
        let (s, ok) = two_groups(&[a, b("b"), b("d"), c], &[]);
        assert!(ok && s.contains("c::m::f (2 candidate(s)"), "{s}");
    }

    /// Negative control: the same fixture against a base equal to it has no `::error` line and
    /// passes; only the soft line warning remains.
    #[test]
    fn the_sweep_reports_no_regressor_when_costs_are_unchanged() {
        let same = [
            ("srv::regress::f", 1_200_000),
            ("srv::regress::g", 130_000),
            ("srv::steady::h", 1_600_000),
            ("srv::steady::tiny", 9_000),
        ];
        let (ok, report) = sweep(&same, &[]);
        assert!(ok);
        assert!(!report.contains("::error"), "{report}");
        assert!(
            report.contains("srv::regress::f\n"),
            "f over the soft line at both ends is a warning: {report}"
        );
    }

    /// A merged `Cost-Explained:` trailer naming the regressor accepts it: no `::error` line, the
    /// verdict passes.
    #[test]
    fn the_sweep_accepts_an_explained_regressor() {
        let why = parse_explained("srv::regress::f: one more case split, measured").unwrap();
        let (ok, report) = sweep(&SWEEP_BASE, &[why]);
        assert!(ok);
        assert!(!report.contains("::error"), "{report}");
    }

    /// The fixture's `f` (1,200,000) is near a lowered limit of 1,200,000 / 0.9 or less; `h` is far
    /// from the default. An annotation on a `fn` after other attributes and qualifiers counts; one
    /// on an `impl`, a commented-out one and a non-number are skipped.
    #[test]
    fn rlimit_annotations_bind_to_the_next_fn() {
        let src =
            "#[verifier::rlimit(2)]\n#[verifier::spinoff_prover]\npub proof fn lemma_a(x: u8)\n\
                   // #[verifier::rlimit(1)]\nfn commented() {}\n\
                   #[verifier::rlimit(0.4)]\nimpl Foo {}\n\
                   #[verifier::rlimit(big)]\nfn not_a_number() {}\n\
                   #[verifier::rlimit(0.5)]\n    pub open spec fn g<T>(t: T) -> bool {}\n";
        assert_eq!(
            rlimit_annotations(src),
            vec![
                ("lemma_a".to_string(), 6_000_000),
                ("g".to_string(), 1_500_000)
            ]
        );
    }

    /// The sweep prints the functions over 9/10 of their own limit, closest first; a function at
    /// exactly 9/10 and one with the same name in another crate keep their own limits.
    #[test]
    fn the_sweep_prints_functions_near_their_rlimit() {
        let heads = vec![
            (
                "srv".to_string(),
                costs(&[
                    ("srv::m::f", 1_400_000),
                    ("srv::m::h", 27_000_001),
                    ("srv::m::at", 27_000_000),
                ]),
            ),
            ("other".to_string(), costs(&[("other::m::f", 1_400_000)])),
        ];
        let annotated: BTreeMap<String, u64> = [("srv::f".to_string(), 1_500_000)].into();
        let near = near_limit(&heads, &annotated);
        assert_eq!(
            near,
            vec![
                (1_400_000, 1_500_000, "srv::m::f".to_string()),
                (27_000_001, 30_000_000, "srv::m::h".to_string())
            ]
        );
        let report = near_limit_report(&heads, &annotated);
        assert!(report.starts_with(
            "::warning title=near its rlimit::srv::m::f: rlimit 1400000 of its limit 1500000 (93%)"
        ));
        assert_eq!(report.lines().count(), 2, "{report}");
    }

    /// Negative control: with every function under 9/10 of its limit the sweep warns about none.
    #[test]
    fn no_function_near_its_rlimit_prints_no_warning() {
        let heads = vec![(
            "srv".to_string(),
            costs(&[("srv::m::f", 1_350_000), ("srv::m::h", 27_000_000)]),
        )];
        let annotated: BTreeMap<String, u64> = [("srv::f".to_string(), 1_500_000)].into();
        let report = near_limit_report(&heads, &annotated);
        assert!(!report.contains("::warning"), "{report}");
        assert!(report.contains("no function over 9/10"));
    }

    /// A package cargo found fresh has no compiler run in the results: the sweep looks for its
    /// cached head instead.
    #[test]
    fn a_fresh_package_has_no_library_run() {
        let files = vec![
            ("srv.srv.4242".to_string(), SWEEP_RUN.to_string()),
            ("srv.srv.4242.err".to_string(), String::new()),
        ];
        assert_eq!(library_runs(&files, "srv", "srv").len(), 1);
        assert!(library_runs(&files, "other", "other").is_empty());
        assert!(library_runs(&files, "srv", "srv_build").is_empty());
    }
}
