//! **`cargo coral cost`**: the solver cost (Verus `rlimit`) of every function of one crate, at
//! several Z3 seeds, and the worst seed per function.
//!
//! Each seed is one `cargo verus focus -p PKG -- --smt-option smt.random_seed=N --output-json
//! --time-expanded` (the per-function `rlimit` is only in the expanded timing). `focus` gives the
//! arguments after `--` to the named crate alone and builds its dependencies without verifying
//! them. `build` gives them to every verified crate, vstd too, and vstd is proved at its own seed
//! only: at seed 1 one of its lemmas runs out of the solver's limit, and no crate is measured. A
//! package's own `rlimit` is the same either way: its queries read the dependencies'
//! specifications, not their proofs.
//!
//! Cargo's fingerprint does not record that a dependency was built unverified, so a later
//! `cargo verus build` in the same directory would take it as checked. Each measurement therefore
//! has a target directory of its own ([`target_dir`]).
//!
//! Cargo does not rebuild a crate when only the arguments after
//! `--` change, so a second run would reuse the first result and print no results at all. The
//! command touches the crate's library root before every run, and refuses (exit 1) any run that
//! prints no verification results for the crate or reports a failed verification: a seed that
//! measured nothing cannot pass as a measurement.

use std::collections::BTreeMap;

use serde_json::Value;

use crate::host::Host;
use crate::Invocation;

/// How many of a refused run's last stderr lines the error quotes.
const STDERR_TAIL: usize = 8;

/// The options of `cargo coral cost`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CostOpts {
    /// The workspace manifest (`Cargo.toml`).
    pub manifest: String,
    /// The package to measure.
    pub package: String,
    /// The Z3 seeds, one Verus run each.
    pub seeds: Vec<u32>,
    /// How many functions to print, most expensive first.
    pub top: usize,
    /// Extra arguments for Verus, after the seed and `--output-json`.
    pub verus_args: Vec<String>,
    /// The Cargo target directory (`--target-dir`), one that no other build reads; `None`: the
    /// head's ([`target_dir`]).
    pub target_dir: Option<String>,
    /// Compare against this git revision ([`compare`]): `--base REF`.
    pub base: Option<String>,
    /// Why the offenders [`compare`] finds are accepted: `--explained REASON`.
    pub explained: Option<String>,
}

/// One function's `rlimit` at each seed, in seed order.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FunctionCost {
    /// The function's path, as Verus names it.
    pub function: String,
    /// Its `rlimit` per seed (every seed lists the same functions, [`measure`]).
    pub per_seed: Vec<u64>,
}

impl FunctionCost {
    /// The worst seed's `rlimit`.
    pub fn worst(&self) -> u64 {
        self.per_seed.iter().copied().max().unwrap_or(0)
    }
}

/// Every JSON object in `text` that starts at the beginning of a line. The arguments after `--`
/// reach every verified crate the build rebuilds, so a dependency rebuilt in the same run prints
/// its own results object too; cargo builds the package after its dependencies, so the package's
/// object is the last.
pub(crate) fn json_objects(text: &str) -> Vec<Value> {
    let mut out = Vec::new();
    let mut at = 0;
    while let Some(off) = text[at..].find('{') {
        let i = at + off;
        let line_start = i == 0 || text.as_bytes()[i - 1] == b'\n';
        if line_start {
            let mut it = serde_json::Deserializer::from_str(&text[i..]).into_iter::<Value>();
            if let Some(Ok(v)) = it.next() {
                at = i + it.byte_offset();
                out.push(v);
                continue;
            }
        }
        at = i + 1;
    }
    out
}

/// Collect `(function, rlimit)` from every `function-breakdown` list in `v`. `Err` for a row whose
/// `rlimit` is not an integer (Verus reports `null` for a solver other than Z3): such a run
/// measured nothing.
fn breakdown(v: &Value, out: &mut Vec<(String, u64)>) -> Result<(), String> {
    match v {
        Value::Object(m) => {
            if let Some(Value::Array(rows)) = m.get("function-breakdown") {
                for r in rows {
                    let Some(f) = r.get("function").and_then(Value::as_str) else {
                        continue;
                    };
                    let rl = r.get("rlimit").and_then(Value::as_u64);
                    out.push((
                        f.to_string(),
                        rl.ok_or_else(|| format!("{f} has no integer rlimit (not Z3?)"))?,
                    ));
                }
            }
            m.values().try_for_each(|x| breakdown(x, out))
        }
        Value::Array(xs) => xs.iter().try_for_each(|x| breakdown(x, out)),
        _ => Ok(()),
    }
}

/// Whether a results object reports a verification without errors. A run scoped with
/// `--verify-module`, `--verify-function` or `--verify-root` has no `success` field; it passes when
/// it reports no error.
fn verified(res: &Value) -> bool {
    match res.get("success").and_then(Value::as_bool) {
        Some(ok) => ok,
        None => {
            res.get("encountered-error").and_then(Value::as_bool) == Some(false)
                && res.get("errors").and_then(Value::as_u64) == Some(0)
        }
    }
}

/// The per-function `rlimit` of `package` (library crate `krate`) in one run's output: the last
/// results object that names a function of the library. Dependencies rebuilt in the same run print
/// their objects before it, and a verified binary of the package prints its object after it.
/// Function paths are as Verus names them: a method of an impl block is named after its type, which
/// may live in another crate (`alloc::vec::Vec::same`). Two functions with one path (two impls of a
/// trait for one type) keep the larger `rlimit`. `Err` when the run printed no results (a cached
/// build, or a build that stopped before verifying the package), no object names the library, every
/// function of the library's results object reads `rlimit` 0, the verification failed, or a
/// function has no integer `rlimit`.
pub fn parse_run(
    output: &str,
    package: &str,
    krate: &str,
) -> Result<BTreeMap<String, u64>, String> {
    let prefix = format!("{krate}::");
    let objects: Vec<Value> = json_objects(output)
        .into_iter()
        .filter(|v| v.get("verification-results").is_some())
        .collect();
    if objects.is_empty() {
        return Err(format!(
            "no verification results for {package}: the build reused a cached result or stopped before verifying it"
        ));
    }
    let mut chosen = None;
    for v in objects.iter().rev() {
        let mut rows = Vec::new();
        breakdown(v, &mut rows)?;
        if rows.iter().any(|(f, _)| f.starts_with(&prefix)) {
            chosen = Some((v, rows));
            break;
        }
    }
    let Some((v, rows)) = chosen else {
        return Err(format!(
            "no verification results name a function of {krate}: {package}'s library was not verified (or recorded no \
             solver query; is --time-expanded missing?)"
        ));
    };
    if !verified(&v["verification-results"]) {
        let errors = v["verification-results"]
            .get("errors")
            .and_then(Value::as_u64)
            .unwrap_or(0);
        return Err(format!(
            "Verus reports a failed verification of {package} ({errors} errors)"
        ));
    }
    // A solver query always spends some rlimit: a results object whose every function reads 0 measured nothing.
    if rows.iter().all(|&(_, rl)| rl == 0) {
        return Err(format!(
            "every function of {krate} reads rlimit 0: the run measured nothing"
        ));
    }
    let mut out: BTreeMap<String, u64> = BTreeMap::new();
    for (f, rl) in rows {
        let e = out.entry(f).or_insert(0);
        *e = (*e).max(rl);
    }
    Ok(out)
}

/// The target kinds that are a package's library.
const LIB_KINDS: [&str; 4] = ["lib", "rlib", "dylib", "proc-macro"];

/// The library target of `package` in `cargo metadata` output: its root (`src_path`) and its crate
/// name (the target's `name` with dashes as underscores), the prefix of the library's function
/// paths; `None` when the workspace has no such package (a crate the head adds is absent at its
/// base).
pub fn lib_target(metadata: &str, package: &str) -> Result<Option<(String, String)>, String> {
    let v: Value =
        serde_json::from_str(metadata).map_err(|e| format!("cargo metadata output: {e}"))?;
    let pkgs = v
        .get("packages")
        .and_then(Value::as_array)
        .ok_or("cargo metadata output has no packages")?;
    let Some(pkg) = pkgs
        .iter()
        .find(|p| p.get("name").and_then(Value::as_str) == Some(package))
    else {
        return Ok(None);
    };
    let targets = pkg
        .get("targets")
        .and_then(Value::as_array)
        .ok_or("package has no targets")?;
    let lib = targets
        .iter()
        .find(|t| {
            t.get("kind").and_then(Value::as_array).is_some_and(|k| {
                k.iter()
                    .any(|x| LIB_KINDS.contains(&x.as_str().unwrap_or("")))
            })
        })
        .ok_or_else(|| format!("{package} has no library target"))?;
    let root = lib
        .get("src_path")
        .and_then(Value::as_str)
        .ok_or("library target has no src_path")?;
    let name = lib
        .get("name")
        .and_then(Value::as_str)
        .ok_or("library target has no name")?;
    Ok(Some((root.to_string(), name.replace('-', "_"))))
}

/// The directory that the measurement builds in: the one that `o` names (the base's), else
/// `cost-head` under `$CARGO_TARGET_DIR`, else under the workspace's `target`.
pub fn target_dir(o: &CostOpts) -> String {
    o.target_dir.clone().unwrap_or_else(|| {
        let shared = std::env::var("CARGO_TARGET_DIR").unwrap_or_else(|_| {
            let workspace = std::path::Path::new(&o.manifest).with_file_name("target");
            workspace.display().to_string()
        });
        format!("{shared}/cost-head")
    })
}

/// The `cargo verus focus` invocation for one seed.
pub fn verus_run(o: &CostOpts, seed: u32) -> Invocation {
    let mut args = vec![
        "verus".to_string(),
        "focus".to_string(),
        "--manifest-path".to_string(),
        o.manifest.clone(),
        "-p".to_string(),
        o.package.clone(),
        "--target-dir".to_string(),
        target_dir(o),
        "--".to_string(),
        "--smt-option".to_string(),
        format!("smt.random_seed={seed}"),
        "--output-json".to_string(),
        "--time-expanded".to_string(),
    ];
    args.extend(o.verus_args.iter().cloned());
    Invocation {
        program: "cargo".to_string(),
        args,
    }
}

/// The package's library target in the workspace `o.manifest` names ([`lib_target`]).
pub fn library(o: &CostOpts, host: &mut dyn Host) -> Result<Option<(String, String)>, String> {
    lib_target(&metadata(&o.manifest, host)?, &o.package)
}

/// `cargo metadata --no-deps` of the workspace `manifest` names ([`lib_target`]'s input).
pub fn metadata(manifest: &str, host: &mut dyn Host) -> Result<String, String> {
    let meta = Invocation {
        program: "cargo".to_string(),
        args: [
            "metadata",
            "--no-deps",
            "--format-version",
            "1",
            "--manifest-path",
        ]
        .iter()
        .map(|s| s.to_string())
        .chain([manifest.to_string()])
        .collect(),
    };
    let out = host.run(&meta, true)?;
    if out.code != 0 {
        return Err(format!(
            "cargo metadata failed (exit {}): {}",
            out.code, out.stderr
        ));
    }
    Ok(out.stdout)
}

/// Measure: find the library root, then for each seed touch it (`touch`) and run Verus. Every
/// function of the crate, most expensive worst seed first.
pub fn measure(
    o: &CostOpts,
    host: &mut dyn Host,
    touch: &mut dyn FnMut(&str) -> Result<(), String>,
) -> Result<Vec<FunctionCost>, String> {
    let (root, krate) =
        library(o, host)?.ok_or_else(|| format!("no package {} in the workspace", o.package))?;
    let mut table: BTreeMap<String, Vec<u64>> = BTreeMap::new();
    for (k, &seed) in o.seeds.iter().enumerate() {
        let rows = measure_seed(o, host, touch, &root, &krate, seed)?;
        // Every seed verifies the same code, so it lists the same functions; a seed listing others
        // read another run.
        if k > 0 && !(rows.len() == table.len() && rows.keys().all(|f| table.contains_key(f))) {
            return Err(format!(
                "seed {seed} lists {} functions, seed {} listed {}: the runs did not verify the same crate",
                rows.len(),
                o.seeds[0],
                table.len()
            ));
        }
        for (f, rl) in rows {
            table.entry(f).or_insert_with(|| vec![0; o.seeds.len()])[k] = rl;
        }
    }
    let mut costs: Vec<FunctionCost> = table
        .into_iter()
        .map(|(function, per_seed)| FunctionCost { function, per_seed })
        .collect();
    costs.sort_by(|a, b| b.worst().cmp(&a.worst()).then(a.function.cmp(&b.function)));
    Ok(costs)
}

/// One seed of [`measure`]: touch the library root, run Verus at `seed`, and read each function's
/// rlimit.
fn measure_seed(
    o: &CostOpts,
    host: &mut dyn Host,
    touch: &mut dyn FnMut(&str) -> Result<(), String>,
    root: &str,
    krate: &str,
    seed: u32,
) -> Result<BTreeMap<String, u64>, String> {
    touch(root)?;
    let run = host.run(&verus_run(o, seed), true)?;
    parse_run(
        &format!("{}\n{}", run.stdout, run.stderr),
        &o.package,
        krate,
    )
    .map_err(|e| seed_failure(o, seed, &e, &run))
}

/// The last `STDERR_TAIL` lines of `text` worth quoting: not blank and, for stdout, not inside a
/// JSON object (the results objects can run to thousands of lines; their error count is quoted
/// separately).
fn tail(text: &str, skip_json: bool) -> String {
    let keep = |l: &&str| {
        let t = l.trim_start();
        !t.is_empty()
            && !(skip_json && (l.starts_with(' ') || t.starts_with(['{', '}', '[', ']', '"'])))
    };
    let lines: Vec<&str> = text.lines().filter(keep).collect();
    lines[lines.len().saturating_sub(STDERR_TAIL)..].join("\n")
}

/// The error for a seed whose run measured nothing: the reason, the exit code, both streams' last
/// lines (cargo-verus and Verus's JSON mode put some errors on stdout) and the error counts of any
/// results objects, so a failure is never silent. The full streams are kept under `cost-logs/` of
/// the measurement's [`target_dir`], and the error names the files.
fn seed_failure(o: &CostOpts, seed: u32, why: &str, run: &crate::host::RunOutput) -> String {
    let dir = std::path::Path::new(&target_dir(o)).join("cost-logs");
    let stem = dir.join(format!("{}-seed{seed}-{}", o.package, std::process::id()));
    let (out, err) = (stem.with_extension("stdout"), stem.with_extension("stderr"));
    let kept = std::fs::create_dir_all(&dir)
        .and_then(|()| std::fs::write(&out, &run.stdout))
        .and_then(|()| std::fs::write(&err, &run.stderr))
        .map_or_else(
            |e| format!("not kept ({e})"),
            |()| format!("{} and {}", out.display(), err.display()),
        );
    let results: Vec<String> = json_objects(&format!("{}\n{}", run.stdout, run.stderr))
        .iter()
        .filter_map(|v| v.get("verification-results"))
        .map(|r| format!("{r}"))
        .collect();
    format!(
        "seed {seed}: {why} (exit {}; stdout {} bytes, stderr {} bytes)\nlast stderr lines:\n{}\nlast stdout lines \
         (outside JSON):\n{}\nresults objects: {}\nfull output: {kept}",
        run.code,
        run.stdout.len(),
        run.stderr.len(),
        tail(&run.stderr, false),
        tail(&run.stdout, true),
        if results.is_empty() { "none".to_string() } else { results.join("; ") },
    )
}

/// The report: the `top` most expensive functions, each with its worst seed and every seed's
/// `rlimit`.
pub fn report(o: &CostOpts, costs: &[FunctionCost]) -> String {
    let seeds: Vec<String> = o.seeds.iter().map(|s| format!("seed {s}")).collect();
    let mut s = format!(
        "{}: {} functions, worst seed first ({})\n",
        o.package,
        costs.len(),
        seeds.join(", ")
    );
    for c in costs.iter().take(o.top) {
        let per: Vec<String> = c.per_seed.iter().map(u64::to_string).collect();
        s.push_str(&format!(
            "{:>10}  {}  [{}]\n",
            c.worst(),
            c.function,
            per.join(" ")
        ));
    }
    s
}

/// The soft line on one function's worst-seed `rlimit`: a proof at or past it is dear, and named;
/// it holds no request.
pub const SOFT_LINE: u64 = 1_000_000;

/// A function that ends at or above this worst-seed `rlimit`, under [`SOFT_LINE`], and was under it
/// at the base is a warning ([`Note`]) of the sweep behind the merge.
pub const WARN_LINE: u64 = 800_000;

/// Under [`WARN_LINE`], a function past this many times its base cost is a rise the gate prints and
/// accepts ([`Note`]). Most such rises still end far under [`SOFT_LINE`].
pub const MAX_GROWTH: u64 = 2;

/// Functions under this worst-seed `rlimit` at the head are not looked at for a rise: a small
/// function doubling is noise.
pub const GROWTH_FLOOR: u64 = 50_000;

/// Verus's default per-function budget, in the `rlimit` units Verus reports: 10 units of 3,000,000
/// (verus-lint rule `rlimit-cap` forbids raising it).
pub const BUDGET: u64 = 30_000_000;

/// A change that takes a function to this cost is refused before it lands ([`crate::cost_line`]): a
/// sixth of [`BUDGET`], since the same text was measured at up to nine times its cost after a
/// rename or at another seed.
pub const REFUSE_LINE: u64 = BUDGET / 6;

/// Half of [`BUDGET`]: a function reaching it from below has lost half its headroom in one change.
pub const NEAR_BUDGET: u64 = BUDGET / 2;

/// For a function at or above [`SOFT_LINE`] at the head, growth past this ratio (numerator,
/// denominator) of its base cost is an offender: a large function's growth is the cost of its
/// neighbours' changes (measured case: a crate split raised a function in the crate left behind
/// from 26,318,115 to 48,007,527, 1.82x, under 2x).
pub const LARGE_GROWTH: (u64, u64) = (3, 2);

/// An offender: a function whose worst-seed `rlimit` reached [`SOFT_LINE`] or [`NEAR_BUDGET`] from
/// below (a new function at or past [`SOFT_LINE`] counts), or, at or above [`SOFT_LINE`], grew past
/// [`LARGE_GROWTH`] of its base cost. Nothing under [`SOFT_LINE`] is one.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Offender {
    /// The function's path, as Verus names it.
    pub function: String,
    /// Its worst-seed `rlimit` at the base (`None`: new at the head).
    pub base: Option<u64>,
    /// Its worst-seed `rlimit` at the head.
    pub head: u64,
}

/// The offenders among the head's functions against the base's, most expensive head first.
pub fn compare(base: &[FunctionCost], head: &[FunctionCost]) -> Vec<Offender> {
    let at_base: BTreeMap<&str, u64> = base
        .iter()
        .map(|c| (c.function.as_str(), c.worst()))
        .collect();
    let mut out: Vec<Offender> = head
        .iter()
        .filter_map(|c| {
            let h = c.worst();
            let b = at_base.get(c.function.as_str()).copied();
            let off = match b {
                Some(b) => {
                    (h >= SOFT_LINE && (b < SOFT_LINE || LARGE_GROWTH.1 * h > LARGE_GROWTH.0 * b))
                        || (h >= NEAR_BUDGET && b < NEAR_BUDGET)
                }
                None => h >= SOFT_LINE,
            };
            off.then(|| Offender {
                function: c.function.clone(),
                base: b,
                head: h,
            })
        })
        .collect();
    out.sort_by(|a, b| b.head.cmp(&a.head).then(a.function.cmp(&b.function)));
    out
}

/// What the gate says of a function under [`SOFT_LINE`]: printed, never refused.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Note {
    /// It reached [`WARN_LINE`] from below, or is new there.
    Warn,
    /// It is under [`WARN_LINE`], at or above [`GROWTH_FLOOR`], and past [`MAX_GROWTH`] times its
    /// base cost.
    Rise,
}

/// The head's functions under [`SOFT_LINE`] that have a [`Note`], most expensive head first.
pub fn notes(base: &[FunctionCost], head: &[FunctionCost]) -> Vec<(Note, Offender)> {
    let at_base: BTreeMap<&str, u64> = base
        .iter()
        .map(|c| (c.function.as_str(), c.worst()))
        .collect();
    let mut out: Vec<(Note, Offender)> = head
        .iter()
        .filter_map(|c| {
            let (h, b) = (c.worst(), at_base.get(c.function.as_str()).copied());
            let note = match h {
                WARN_LINE..SOFT_LINE if b.is_none_or(|b| b < WARN_LINE) => Note::Warn,
                GROWTH_FLOOR..WARN_LINE if b.is_some_and(|b| h > MAX_GROWTH * b) => Note::Rise,
                _ => return None,
            };
            Some((
                note,
                Offender {
                    function: c.function.clone(),
                    base: b,
                    head: h,
                },
            ))
        })
        .collect();
    out.sort_by(|a, b| {
        b.1.head
            .cmp(&a.1.head)
            .then(a.1.function.cmp(&b.1.function))
    });
    out
}

/// The comparison's report: each offender's base and head worst seed and their ratio, then the
/// verdict (with the explanation when one was given).
pub fn compare_report(base_ref: &str, offenders: &[Offender], explained: Option<&str>) -> String {
    let mut s = format!(
        "against {base_ref}: {} offender(s) (worst seed > {}/{} base at >= \
         {SOFT_LINE}, or reaching {SOFT_LINE} or {NEAR_BUDGET})\n",
        offenders.len(),
        LARGE_GROWTH.0,
        LARGE_GROWTH.1
    );
    for o in offenders {
        let base = o.base.map_or("new".to_string(), |b| b.to_string());
        let ratio = o.base.filter(|&b| b > 0).map_or(String::new(), |b| {
            format!(" ({:.1}x)", o.head as f64 / b as f64)
        });
        s.push_str(&format!(
            "{:>10} -> {:>10}{ratio}  {}\n",
            base, o.head, o.function
        ));
    }
    match (offenders.is_empty(), explained) {
        (true, _) => s.push_str("no offender\n"),
        (false, Some(why)) => s.push_str(&format!("accepted, explained: {why}\n")),
        (false, None) => s.push_str("refused: pass --explained \"REASON\" to accept\n"),
    }
    s
}

/// Where `--base` checks out and builds the base: a plain directory tree (`tree`, no git metadata)
/// kept across runs and brought to each run's base revision file by file, so files that did not
/// change keep their timestamps and the base build stays warm, and its own target directory
/// (`target`), so neither the head's build nor the base's evicts the other. Both live under the
/// run's target directory, which is writable in every build container.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BasePaths {
    /// The base tree (an absolute path).
    pub tree: String,
    /// The base build's target directory.
    pub target: String,
}

/// Bring `tree` to revision `rev` of `workspace`'s repository and return the workspace path inside
/// it that matches `workspace`. It only reads the repository: `git archive` exports `rev` into a
/// staging directory beside `tree`, and [`sync_tree`] copies across only the files whose bytes
/// differ and deletes the ones `rev` lacks. Build containers mount the shared clone's `.git`
/// read-only, so a `git worktree add` (which writes under `.git/worktrees`) fails there.
fn base_checkout(
    host: &mut dyn Host,
    workspace: &str,
    rev: &str,
    tree: &str,
) -> Result<String, String> {
    let prefix = host.run(
        &Invocation {
            program: "git".to_string(),
            args: [
                "-C",
                workspace,
                "rev-parse",
                "--show-toplevel",
                "--show-prefix",
            ]
            .iter()
            .map(|s| s.to_string())
            .collect(),
        },
        true,
    )?;
    if prefix.code != 0 {
        // A linked worktree's git directory lives in its main clone: inside a container, mount that
        // clone's `.git` too (`ci/in-image.sh` does, read-only).
        return Err(format!(
            "git rev-parse failed (--base needs the repository's git directory; from a linked worktree in a container, \
             mount its main clone's .git): {}",
            prefix.stderr
        ));
    }
    // `git archive` run inside a subdirectory exports only that subdirectory: export from the
    // repository's top level.
    let mut lines = prefix.stdout.lines();
    let (top, prefix) = (
        lines.next().unwrap_or("").to_string(),
        lines.next().unwrap_or("").to_string(),
    );
    if top.is_empty() {
        return Err(format!(
            "git rev-parse --show-toplevel printed nothing for {workspace}"
        ));
    }
    let staging = format!("{tree}.new");
    remove_path(std::path::Path::new(&staging))?;
    std::fs::create_dir_all(&staging).map_err(|e| format!("cannot create {staging}: {e}"))?;
    let export = Invocation {
        program: "bash".to_string(),
        args: [
            "-o",
            "pipefail",
            "-c",
            r#"git -C "$1" archive --format=tar "$2" | tar -x -C "$3""#,
            "export",
            &top,
            rev,
            &staging,
        ]
        .iter()
        .map(|s| s.to_string())
        .collect(),
    };
    let step = host.run(&export, true)?;
    if step.code != 0 {
        remove_path(std::path::Path::new(&staging))?;
        return Err(format!(
            "exporting {rev} with git archive into {staging} failed: {}",
            step.stderr
        ));
    }
    sync_tree(std::path::Path::new(&staging), std::path::Path::new(tree))?;
    remove_path(std::path::Path::new(&staging))?;
    Ok(format!("{tree}/{}", prefix.trim())
        .trim_end_matches('/')
        .to_string())
}

/// Make `dst` hold exactly `src`'s files: a file whose bytes (or symbolic link whose target)
/// already match is left alone, so its timestamp, and with it cargo's fingerprint of the crate
/// holding it, stays; a differing one is replaced; a path `src` lacks is deleted.
pub fn sync_tree(src: &std::path::Path, dst: &std::path::Path) -> Result<(), String> {
    use std::fs;
    let err = |p: &std::path::Path, e: std::io::Error| format!("{}: {e}", p.display());
    match fs::symlink_metadata(dst) {
        Ok(m) if m.is_dir() => {}
        Ok(_) => fs::remove_file(dst)
            .and_then(|()| fs::create_dir_all(dst))
            .map_err(|e| err(dst, e))?,
        Err(_) => fs::create_dir_all(dst).map_err(|e| err(dst, e))?,
    }
    let mut keep = std::collections::BTreeSet::new();
    for entry in fs::read_dir(src).map_err(|e| err(src, e))? {
        let entry = entry.map_err(|e| err(src, e))?;
        let (from, name) = (entry.path(), entry.file_name());
        let to = dst.join(&name);
        keep.insert(name);
        let kind = entry.file_type().map_err(|e| err(&from, e))?;
        let have = fs::symlink_metadata(&to).ok();
        if kind.is_dir() {
            sync_tree(&from, &to)?;
        } else if kind.is_symlink() {
            let target = fs::read_link(&from).map_err(|e| err(&from, e))?;
            if have.as_ref().is_some_and(|m| m.is_symlink())
                && fs::read_link(&to).ok() == Some(target.clone())
            {
                continue;
            }
            remove_path(&to)?;
            std::os::unix::fs::symlink(&target, &to).map_err(|e| err(&to, e))?;
        } else {
            let same = have.as_ref().is_some_and(|m| m.is_file())
                && fs::read(&from)
                    .ok()
                    .is_some_and(|a| fs::read(&to).ok().is_some_and(|b| a == b));
            if !same {
                remove_path(&to)?;
                fs::copy(&from, &to).map_err(|e| err(&to, e))?;
            }
        }
    }
    for entry in fs::read_dir(dst).map_err(|e| err(dst, e))? {
        let entry = entry.map_err(|e| err(dst, e))?;
        if !keep.contains(&entry.file_name()) {
            remove_path(&entry.path())?;
        }
    }
    Ok(())
}

/// Remove a file, symbolic link or directory tree at `p`, if any.
fn remove_path(p: &std::path::Path) -> Result<(), String> {
    match std::fs::symlink_metadata(p) {
        Ok(m) if m.is_dir() => std::fs::remove_dir_all(p),
        Ok(_) => std::fs::remove_file(p),
        Err(_) => Ok(()),
    }
    .map_err(|e| format!("{}: {e}", p.display()))
}

/// `--base`: the same package at `o.base` ([`measure`]) in the base checkout `paths`. `None` when
/// the package does not exist there (a crate the head adds): its functions are then judged by
/// [`SOFT_LINE`] alone.
pub fn measure_base(
    o: &CostOpts,
    workspace: &str,
    paths: &BasePaths,
    host: &mut dyn Host,
    touch: &mut dyn FnMut(&str) -> Result<(), String>,
) -> Result<Option<Vec<FunctionCost>>, String> {
    match base_opts(o, workspace, paths, host)? {
        None => Ok(None),
        Some(at_base) => measure(&at_base, host, touch).map(Some),
    }
}

/// The base checkout of `o.base` in `paths`, and the options that measure `o.package` there; `None`
/// when the package does not exist at the base.
fn base_opts(
    o: &CostOpts,
    workspace: &str,
    paths: &BasePaths,
    host: &mut dyn Host,
) -> Result<Option<CostOpts>, String> {
    let rev = o.base.clone().ok_or("no --base revision")?;
    let ws = base_checkout(host, workspace, &rev, &paths.tree)?;
    let at_base = CostOpts {
        manifest: format!("{ws}/Cargo.toml"),
        target_dir: Some(paths.target.clone()),
        ..o.clone()
    };
    if library(&at_base, host)?.is_none() {
        return Ok(None);
    }
    Ok(Some(at_base))
}

/// The functions at or above [`GROWTH_FLOOR`] that only one side lists, for the reader to pair up:
/// a renamed function shows as gone at the base name and new at the head name, and a new name is
/// judged by [`SOFT_LINE`] alone.
pub fn churn_report(base: &[FunctionCost], head: &[FunctionCost]) -> String {
    let names = |cs: &[FunctionCost]| {
        cs.iter()
            .map(|c| c.function.clone())
            .collect::<std::collections::BTreeSet<_>>()
    };
    let (at_base, at_head) = (names(base), names(head));
    let mut s = String::new();
    for (what, side, other) in [
        ("new at head", head, &at_base),
        ("gone at head", base, &at_head),
    ] {
        for c in side
            .iter()
            .filter(|c| c.worst() >= GROWTH_FLOOR && !other.contains(&c.function))
        {
            s.push_str(&format!("{what}: {:>10}  {}\n", c.worst(), c.function));
        }
    }
    s
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::host::RunOutput;

    /// One crate's results object, as Verus prints it (pretty JSON on its own lines).
    fn results(crate_fn: &[(&str, u64)], success: bool) -> String {
        let rows: Vec<Value> = crate_fn
            .iter()
            .map(|(f, r)| serde_json::json!({"function": f, "time": 1, "rlimit": r}))
            .collect();
        let v = serde_json::json!({
            "verification-results": {"success": success, "verified": rows.len(), "errors": if success { 0 } else { 1 }},
            "times-ms": {"smt": {"smt-run-module-times": [{"module": "m", "function-breakdown": rows}]}},
        });
        format!(
            "warning: something\n{}\n    Finished\n",
            serde_json::to_string_pretty(&v).unwrap()
        )
    }

    /// The seed reaches the named crate alone: `focus`, and the seed behind `--`. With `build` vstd
    /// gets it too, and fails at seed 1. What `focus` leaves unverified stays in a directory of the
    /// measurement's own.
    #[test]
    fn a_seed_reaches_the_named_crate_alone_in_a_directory_of_its_own() {
        for target in [None, Some("base/target".to_string())] {
            let o = CostOpts {
                target_dir: target.clone(),
                ..opts(&[1])
            };
            let args = verus_run(&o, 1).args;
            assert_eq!(args[..2], ["verus", "focus"]);
            let behind = args.iter().position(|a| a == "--").unwrap();
            let seed = args.iter().position(|a| a == "smt.random_seed=1").unwrap();
            assert!(
                behind < seed && !args[..behind].iter().any(|a| a.contains("seed")),
                "{args:?}"
            );
            let at = args.iter().position(|a| a == "--target-dir").unwrap();
            assert!(at < behind, "{args:?}");
            match target {
                Some(t) => assert_eq!(args[at + 1], t),
                None => assert!(args[at + 1].ends_with("/cost-head"), "{args:?}"),
            }
        }
    }

    fn opts(seeds: &[u32]) -> CostOpts {
        CostOpts {
            manifest: "ws/Cargo.toml".to_string(),
            package: "my-crate".to_string(),
            seeds: seeds.to_vec(),
            top: 20,
            verus_args: vec![],
            target_dir: None,
            base: None,
            explained: None,
        }
    }

    #[test]
    fn a_run_reads_every_function_and_keeps_the_larger_of_two_with_one_path() {
        let out = results(
            &[
                ("my_crate::a", 7),
                ("alloc::vec::Vec::same", 4),
                ("my_crate::Foo::from", 2),
                ("my_crate::Foo::from", 9),
            ],
            true,
        );
        let rows = parse_run(&out, "my-crate", "my_crate").unwrap();
        assert_eq!(
            rows.into_iter().collect::<Vec<_>>(),
            vec![
                ("alloc::vec::Vec::same".into(), 4),
                ("my_crate::Foo::from".into(), 9),
                ("my_crate::a".into(), 7)
            ]
        );
    }

    /// A run scoped to one module reports no `success` field; it passes when it reports no error.
    #[test]
    fn a_scoped_run_without_a_success_field_is_read() {
        let v = serde_json::json!({
            "verification-results": {"encountered-error": false, "verified": 1, "errors": 0},
            "times-ms": {"smt": {"smt-run-module-times": [{"function-breakdown": [{"function": "my_crate::m::f", "rlimit": 5}]}]}},
        });
        let rows = parse_run(
            &serde_json::to_string_pretty(&v).unwrap(),
            "my-crate",
            "my_crate",
        )
        .unwrap();
        assert_eq!(rows.get("my_crate::m::f"), Some(&5));
    }

    /// Negative control: a function with no integer rlimit (a non-Z3 solver reports `null`) is
    /// refused, not read as 0.
    #[test]
    fn a_null_rlimit_is_refused() {
        let v = serde_json::json!({
            "verification-results": {"success": true, "errors": 0},
            "times-ms": {"smt": {"smt-run-module-times": [{"function-breakdown": [{"function": "my_crate::f", "rlimit": null}]}]}},
        });
        let err = parse_run(
            &serde_json::to_string_pretty(&v).unwrap(),
            "my-crate",
            "my_crate",
        )
        .unwrap_err();
        assert!(err.contains("no integer rlimit"), "{err}");
    }

    /// Negative control: a results object with no solver query (no `--time-expanded`) is refused.
    #[test]
    fn a_run_with_no_solver_query_is_refused() {
        let err = parse_run(&results(&[], true), "my-crate", "my_crate").unwrap_err();
        assert!(err.contains("no solver query"), "{err}");
    }

    /// A dependency rebuilt in the same run prints its results first; the package's own, last, are
    /// read.
    #[test]
    fn the_packages_results_follow_its_dependencies() {
        let out = format!(
            "{}{}",
            results(&[("vstd::seq::f", 900)], true),
            results(&[("my_crate::a", 7)], true)
        );
        let rows = parse_run(&out, "my-crate", "my_crate").unwrap();
        assert_eq!(
            rows.into_iter().collect::<Vec<_>>(),
            vec![("my_crate::a".into(), 7)]
        );
    }

    /// A verified binary of the package prints its results after the library's; the library's are
    /// read.
    #[test]
    fn the_librarys_results_precede_a_verified_binarys() {
        let out = format!(
            "{}{}",
            results(&[("my_crate::a", 7)], true),
            results(&[("my_bin::main", 300)], true)
        );
        let rows = parse_run(&out, "my-crate", "my_crate").unwrap();
        assert_eq!(
            rows.into_iter().collect::<Vec<_>>(),
            vec![("my_crate::a".into(), 7)]
        );
    }

    /// Negative control: only a dependency's results (the package itself not verified) are refused,
    /// not reported as the package's.
    #[test]
    fn only_a_dependencys_results_are_refused() {
        let err = parse_run(
            &results(&[("vstd::seq::f", 900)], true),
            "my-crate",
            "my_crate",
        )
        .unwrap_err();
        assert!(err.contains("name a function of my_crate"), "{err}");
    }

    /// Negative control: a results object whose every function of the library reads rlimit 0
    /// measured nothing; it is refused, not reported as a crate that costs nothing.
    #[test]
    fn a_run_whose_every_function_reads_zero_is_refused() {
        let out = format!(
            "{}{}",
            results(&[("vstd::seq::f", 900)], true),
            results(&[("my_crate::a", 0), ("my_crate::b", 0)], true)
        );
        let err = parse_run(&out, "my-crate", "my_crate").unwrap_err();
        assert!(err.contains("reads rlimit 0"), "{err}");
        // One function at 0 among measured ones is a reading, not a failure.
        let rows = parse_run(
            &results(&[("my_crate::a", 0), ("my_crate::b", 3)], true),
            "my-crate",
            "my_crate",
        )
        .unwrap();
        assert_eq!(rows.get("my_crate::a"), Some(&0));
        // A method of an impl block is named after its type, which may live in another crate: it
        // counts too.
        let out = results(&[("my_crate::a", 0), ("alloc::vec::Vec::same", 7)], true);
        assert_eq!(
            parse_run(&out, "my-crate", "my_crate")
                .unwrap()
                .get("alloc::vec::Vec::same"),
            Some(&7)
        );
    }

    fn costs(rows: &[(&str, u64)]) -> Vec<FunctionCost> {
        rows.iter()
            .map(|&(f, w)| FunctionCost {
                function: f.to_string(),
                per_seed: vec![w],
            })
            .collect()
    }

    /// A small function can grow many times over and stay under the soft line: a warning and a
    /// rise, no offender. The same growth past the soft line is refused (control).
    #[test]
    fn a_6x_growth_is_a_rise_under_the_line_and_refused_over_it() {
        let base = costs(&[
            ("s::accept::accept", 135_866),
            ("s::seeded::holds", 21_999),
            ("s::verify::verify_rules", 355_182),
        ]);
        let head = costs(&[
            ("s::accept::accept", 845_229),
            ("s::seeded::holds", 759_149),
            ("s::verify::verify_rules", 355_182),
        ]);
        assert!(compare(&base, &head).is_empty());
        let rises: Vec<(Note, String)> = notes(&base, &head)
            .into_iter()
            .map(|(n, o)| (n, o.function))
            .collect();
        assert_eq!(
            rises,
            [
                (Note::Warn, "s::accept::accept".into()),
                (Note::Rise, "s::seeded::holds".into())
            ]
        );
        let off = compare(&base, &costs(&[("s::accept::accept", 1_845_229)]));
        assert_eq!(off.len(), 1);
        assert!(compare_report("b", &off, None).contains("refused"));
        assert!(compare_report("b", &off, Some("split pending"))
            .contains("accepted, explained: split pending"));
    }

    /// Identical costs pass, as does a doubling that stays below the cost floor.
    #[test]
    fn identical_costs_and_small_doublings_pass() {
        let same = costs(&[("s::f", 2_618_117), ("s::g", 912_024)]);
        assert!(compare(&same, &same).is_empty());
        assert!(compare(
            &costs(&[("s::tiny", 10_000)]),
            &costs(&[("s::tiny", 30_000)])
        )
        .is_empty());
    }

    /// Where a function ends decides: from 200,000, 600k is listed; from 300,000, 950k is a
    /// warning and 1.1M is refused. The band edges, a function already past the warning line, and a
    /// new one.
    #[test]
    fn a_function_is_listed_warned_or_refused_by_where_it_ends() {
        let of = |b: u64, h: u64| {
            let (base, head) = (costs(&[("s::f", b)]), costs(&[("s::f", h)]));
            (
                notes(&base, &head).first().map(|(n, _)| *n),
                compare(&base, &head).len(),
            )
        };
        assert_eq!(of(200_000, 600_000), (Some(Note::Rise), 0));
        assert_eq!(of(300_000, 600_000), (None, 0), "exactly 2x is no rise");
        assert_eq!(of(300_000, 799_999), (Some(Note::Rise), 0));
        assert_eq!(of(300_000, 800_000), (Some(Note::Warn), 0));
        assert_eq!(of(300_000, 950_000), (Some(Note::Warn), 0));
        assert_eq!(of(500_000, 950_000), (Some(Note::Warn), 0));
        assert_eq!(of(500_000, 799_999), (None, 0));
        assert_eq!(of(300_000, 999_999), (Some(Note::Warn), 0));
        assert_eq!(of(300_000, 1_000_000), (None, 1));
        assert_eq!(of(300_000, 1_100_000), (None, 1));
        assert_eq!(of(920_000, 990_000), (None, 0));
        let new = |h: u64| notes(&[], &costs(&[("s::new", h)])).len();
        assert_eq!((new(799_999), new(800_000), new(1_000_000)), (0, 1, 0));
    }

    /// Reaching the soft line from below is an offender even under 2x; a new function past the line
    /// too.
    #[test]
    fn reaching_the_soft_line_is_refused() {
        let off = compare(
            &costs(&[("s::f", 900_000)]),
            &costs(&[("s::f", 1_000_500), ("s::new", 1_200_000)]),
        );
        assert_eq!(
            off.iter()
                .map(|o| (o.function.as_str(), o.base))
                .collect::<Vec<_>>(),
            vec![("s::new", None), ("s::f", Some(900_000))]
        );
    }

    /// A fresh scratch directory for one test.
    fn scratch(name: &str) -> std::path::PathBuf {
        let d = std::env::temp_dir().join(format!("cost-test-{}-{name}", std::process::id()));
        std::fs::remove_dir_all(&d).unwrap_or(());
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    /// A git that answers `rev-parse --show-toplevel --show-prefix` with `/repo` and `coral/` and
    /// exports, for the `bash` archive pipeline, the files in `files` into its staging directory;
    /// records every call and lets the rest through to the cargo fake.
    struct Git {
        inner: Fake,
        files: Vec<(&'static str, &'static str)>,
        calls: Vec<Vec<String>>,
    }

    impl Host for Git {
        fn run(&mut self, inv: &Invocation, capture: bool) -> Result<RunOutput, String> {
            if inv.program == "git" || inv.program == "bash" {
                self.calls.push(inv.args.clone());
                let mut stdout = String::new();
                if inv.args.contains(&"--show-prefix".to_string()) {
                    stdout = "/repo\ncoral/\n".to_string();
                } else if inv.program == "bash" {
                    let staging = std::path::Path::new(inv.args.last().unwrap());
                    for (rel, text) in &self.files {
                        let p = staging.join(rel);
                        std::fs::create_dir_all(p.parent().unwrap()).unwrap();
                        std::fs::write(p, text).unwrap();
                    }
                }
                return Ok(RunOutput {
                    code: 0,
                    stdout,
                    stderr: String::new(),
                });
            }
            self.inner.run(inv, capture)
        }
    }

    fn base_paths(d: &std::path::Path) -> BasePaths {
        BasePaths {
            tree: d.join("tree").display().to_string(),
            target: d.join("target").display().to_string(),
        }
    }

    /// `--base`: the base is exported with `git archive` (no git command writes) and measured in
    /// the base tree with its own target directory. A second run keeps every unchanged file's
    /// timestamp (the base build stays warm), replaces a changed file and deletes a file the new
    /// base lacks.
    #[test]
    fn the_base_is_exported_and_synced_keeping_unchanged_files() {
        let d = scratch("sync");
        let paths = base_paths(&d);
        let mut o = opts(&[0]);
        o.base = Some("origin/main".to_string());
        let fake = || Fake {
            runs: vec![results(&[("my_crate::a", 4)], true)],
            calls: vec![],
            base_has_package: true,
        };
        let files = vec![
            ("coral/Cargo.toml", "[workspace]"),
            ("coral/a.rs", "a"),
            ("coral/o.rs", "old"),
        ];
        let mut host = Git {
            inner: fake(),
            files,
            calls: vec![],
        };
        let base = measure_base(&o, "ws", &paths, &mut host, &mut |_: &str| Ok(()))
            .unwrap()
            .unwrap();
        assert_eq!(base[0].worst(), 4);
        assert_eq!(
            host.calls[0][2..],
            ["rev-parse", "--show-toplevel", "--show-prefix"]
        );
        assert_eq!(
            host.calls[1][5], "/repo",
            "the archive is exported from the repository's top level"
        );
        assert_eq!(host.calls[1][..3], ["-o", "pipefail", "-c"]);
        assert!(
            host.calls[1][3].starts_with("git -C \"$1\" archive"),
            "{:?}",
            host.calls[1]
        );
        assert!(
            host.calls
                .iter()
                .all(|a| !a.contains(&"worktree".to_string())),
            "{:?}",
            host.calls
        );
        let run = host.inner.calls.last().unwrap();
        assert!(
            run.args
                .contains(&format!("{}/coral/Cargo.toml", paths.tree)),
            "{:?}",
            run.args
        );
        assert!(run
            .args
            .windows(2)
            .any(|w| w[0] == "--target-dir" && w[1] == paths.target));
        // the base verifies the package alone (its own target directory; dependencies built, not
        // verified)
        assert_eq!(run.args[..2], ["verus", "focus"], "{:?}", run.args);
        assert!(
            !std::path::Path::new(&format!("{}.new", paths.tree)).exists(),
            "the staging directory is removed"
        );

        let tree = std::path::Path::new(&paths.tree);
        let old = std::time::SystemTime::UNIX_EPOCH + std::time::Duration::from_secs(1_000_000);
        for f in ["coral/Cargo.toml", "coral/a.rs"] {
            std::fs::File::options()
                .write(true)
                .open(tree.join(f))
                .unwrap()
                .set_modified(old)
                .unwrap();
        }
        let files = vec![
            ("coral/Cargo.toml", "[workspace]"),
            ("coral/a.rs", "a2"),
            ("coral/n.rs", "n"),
        ];
        let mut host = Git {
            inner: fake(),
            files,
            calls: vec![],
        };
        measure_base(&o, "ws", &paths, &mut host, &mut |_: &str| Ok(())).unwrap();
        let mtime = |f: &str| std::fs::metadata(tree.join(f)).unwrap().modified().unwrap();
        assert_eq!(
            mtime("coral/Cargo.toml"),
            old,
            "an unchanged file keeps its timestamp"
        );
        assert_ne!(mtime("coral/a.rs"), old, "a changed file is replaced");
        assert_eq!(
            std::fs::read_to_string(tree.join("coral/a.rs")).unwrap(),
            "a2"
        );
        assert!(tree.join("coral/n.rs").exists());
        assert!(
            !tree.join("coral/o.rs").exists(),
            "a file the base lacks is deleted"
        );
        std::fs::remove_dir_all(&d).unwrap_or(());
    }

    /// Negative control, the read-only case: with the repository's `.git` read-only (as build
    /// containers mount it), the base checkout still succeeds, through the real git and tar, and
    /// writes nothing under `.git`.
    #[test]
    fn the_base_checkout_never_writes_to_the_git_directory() {
        struct Real;
        impl Host for Real {
            fn run(&mut self, inv: &Invocation, _capture: bool) -> Result<RunOutput, String> {
                let out = std::process::Command::new(&inv.program)
                    .args(&inv.args)
                    .output()
                    .map_err(|e| e.to_string())?;
                Ok(RunOutput {
                    code: out.status.code().unwrap_or(-1),
                    stdout: String::from_utf8_lossy(&out.stdout).into_owned(),
                    stderr: String::from_utf8_lossy(&out.stderr).into_owned(),
                })
            }
        }
        let d = scratch("readonly");
        let repo = d.join("repo");
        std::fs::create_dir_all(repo.join("coral")).unwrap();
        std::fs::write(repo.join("coral/Cargo.toml"), "[workspace]\n").unwrap();
        let git = |args: &[&str]| {
            let ok = std::process::Command::new("git")
                .arg("-C")
                .arg(&repo)
                .args("-c user.name=t -c user.email=t@t -c commit.gpgsign=false".split(' '))
                // Git's own upkeep goes on behind a commit, and would write under .git while the
                // test lists it: it is off.
                .args("-c maintenance.auto=false -c gc.auto=0".split(' '))
                .args(args)
                .output()
                .unwrap();
            assert!(
                ok.status.success(),
                "git {args:?}: {}",
                String::from_utf8_lossy(&ok.stderr)
            );
        };
        git(&["init", "-q"]);
        git(&["add", "-A"]);
        git(&["commit", "-qm", "base"]);
        // Every path under .git read-only, and a listing of it (path, length, mtime) to compare
        // after.
        fn walk(
            p: &std::path::Path,
            out: &mut Vec<(String, u64, std::time::SystemTime)>,
            ro: Option<bool>,
        ) {
            for e in std::fs::read_dir(p).unwrap() {
                let e = e.unwrap();
                let m = e.metadata().unwrap();
                if m.is_dir() {
                    walk(&e.path(), out, ro);
                }
                if let Some(ro) = ro {
                    let mut perm = m.permissions();
                    perm.set_readonly(ro);
                    std::fs::set_permissions(e.path(), perm).unwrap();
                }
                out.push((
                    e.path().display().to_string(),
                    m.len(),
                    m.modified().unwrap(),
                ));
            }
        }
        let dotgit = repo.join(".git");
        let mut before = Vec::new();
        walk(&dotgit, &mut before, Some(true));
        let ro = |on: bool| {
            let mut perm = std::fs::metadata(&dotgit).unwrap().permissions();
            perm.set_readonly(on);
            std::fs::set_permissions(&dotgit, perm).unwrap();
        };
        ro(true);
        let tree = d.join("tree").display().to_string();
        let ws = repo.join("coral").display().to_string();
        let got = base_checkout(&mut Real, &ws, "HEAD", &tree);
        let mut after = Vec::new();
        walk(&dotgit, &mut after, None);
        ro(false);
        walk(&dotgit, &mut Vec::new(), Some(false)); // writable again, so the scratch directory can be removed
        assert_eq!(got, Ok(format!("{tree}/coral")));
        assert_eq!(
            std::fs::read_to_string(format!("{tree}/coral/Cargo.toml")).unwrap(),
            "[workspace]\n"
        );
        assert_eq!(before, after, "the base checkout wrote under .git");
        std::fs::remove_dir_all(&d).unwrap_or(());
    }

    /// A crate the head adds has no base: it is measured as new (judged by the soft line alone),
    /// not refused.
    #[test]
    fn a_crate_absent_at_the_base_has_no_base_costs() {
        let d = scratch("absent");
        let mut o = opts(&[0]);
        o.base = Some("origin/main".to_string());
        let inner = Fake {
            runs: vec![],
            calls: vec![],
            base_has_package: false,
        };
        let mut host = Git {
            inner,
            files: vec![("coral/Cargo.toml", "")],
            calls: vec![],
        };
        assert_eq!(
            measure_base(&o, "ws", &base_paths(&d), &mut host, &mut |_: &str| Ok(())),
            Ok(None)
        );
        let head = costs(&[("my_crate::small", 400_000), ("my_crate::big", 1_200_000)]);
        let off = compare(&[], &head);
        assert_eq!(
            off.iter().map(|o| o.function.as_str()).collect::<Vec<_>>(),
            vec!["my_crate::big"]
        );
        std::fs::remove_dir_all(&d).unwrap_or(());
    }

    /// The report pairs up names only one side lists (a rename shows as gone and new), at or above
    /// the growth floor.
    #[test]
    fn functions_only_one_side_lists_are_reported() {
        let base = costs(&[
            ("my_crate::old", 100_000),
            ("my_crate::kept", 60_000),
            ("my_crate::tiny", 10),
        ]);
        let head = costs(&[("my_crate::renamed", 900_000), ("my_crate::kept", 61_000)]);
        assert_eq!(
            churn_report(&base, &head),
            "new at head:     900000  my_crate::renamed\ngone at head:     100000  my_crate::old\n"
        );
    }

    struct Fake {
        runs: Vec<String>,
        calls: Vec<Invocation>,
        /// Whether the workspace at a base checkout (a manifest under a base tree, `.../tree/`) has
        /// the package.
        base_has_package: bool,
    }

    impl Host for Fake {
        fn run(&mut self, inv: &Invocation, _capture: bool) -> Result<RunOutput, String> {
            self.calls.push(inv.clone());
            let metadata = inv.args.first().map(String::as_str) == Some("metadata");
            let at_base = inv.args.iter().any(|a| a.contains("/tree/"));
            let stdout = if metadata && at_base && !self.base_has_package {
                r#"{"packages":[]}"#.to_string()
            } else if metadata {
                r#"{"packages":[{"name":"my-crate","targets":[{"kind":["lib"],"name":"my_crate","src_path":"/w/my-crate/src/lib.rs"}]}]}"#
                    .to_string()
            } else {
                self.runs.remove(0)
            };
            Ok(RunOutput {
                code: 0,
                stdout,
                stderr: String::new(),
            })
        }
    }

    #[test]
    fn every_seed_touches_the_root_and_reports_the_worst_seed() {
        let mut host = Fake {
            runs: vec![
                results(&[("my_crate::a", 5), ("my_crate::b", 9)], true),
                results(&[("my_crate::a", 11), ("my_crate::b", 4)], true),
            ],
            calls: vec![],
            base_has_package: true,
        };
        let mut touched = Vec::new();
        let costs = measure(&opts(&[0, 3]), &mut host, &mut |p: &str| {
            touched.push(p.to_string());
            Ok(())
        })
        .unwrap();
        assert_eq!(touched, vec!["/w/my-crate/src/lib.rs"; 2]);
        assert!(host.calls[1]
            .args
            .contains(&"smt.random_seed=0".to_string()));
        assert!(host.calls[1].args.contains(&"--time-expanded".to_string()));
        assert!(host.calls[2]
            .args
            .contains(&"smt.random_seed=3".to_string()));
        let rows: Vec<(String, Vec<u64>, u64)> = costs
            .iter()
            .map(|c| (c.function.clone(), c.per_seed.clone(), c.worst()))
            .collect();
        assert_eq!(
            rows,
            vec![
                ("my_crate::a".into(), vec![5, 11], 11),
                ("my_crate::b".into(), vec![9, 4], 9)
            ]
        );
    }

    /// Negative control: the second seed reused a cached build (no results), so the whole
    /// measurement fails.
    #[test]
    fn a_seed_that_measured_nothing_fails_the_measurement() {
        let mut host = Fake {
            runs: vec![
                results(&[("my_crate::a", 5)], true),
                "    Finished\n".to_string(),
            ],
            calls: vec![],
            base_has_package: true,
        };
        let err = measure(&opts(&[0, 1]), &mut host, &mut |_: &str| Ok(())).unwrap_err();
        assert!(err.starts_with("seed 1: no verification results"), "{err}");
    }

    /// Negative control, the silent-failure report: a seed whose build exits 101 with an empty
    /// stderr and its error on stdout (as cargo-verus can print it) fails with the exit code, the
    /// stdout error line, the results objects that did print (a dependency's) and the paths of the
    /// kept full output, never an empty message.
    #[test]
    fn a_failed_seed_reports_every_stream_and_keeps_the_output() {
        struct Fails;
        impl Host for Fails {
            fn run(&mut self, inv: &Invocation, _capture: bool) -> Result<RunOutput, String> {
                if inv.args.first().map(String::as_str) == Some("metadata") {
                    let meta = r#"{"packages":[{"name":"my-crate","targets":[{"kind":["lib"],"name":"my_crate","src_path":"/w/l.rs"}]}]}"#;
                    return Ok(RunOutput {
                        code: 0,
                        stdout: meta.to_string(),
                        stderr: String::new(),
                    });
                }
                let dep = results(&[("vstd::seq::f", 4)], true);
                Ok(RunOutput {
                    code: 101,
                    stdout: format!("{dep}error: verus driver stopped\n"),
                    stderr: String::new(),
                })
            }
        }
        let d = scratch("seedfail");
        let mut o = opts(&[1]);
        o.target_dir = Some(d.display().to_string());
        let err = measure(&o, &mut Fails, &mut |_: &str| Ok(())).unwrap_err();
        assert!(err.contains("(exit 101; stdout "), "{err}");
        let stdout_tail = err
            .split("last stdout lines (outside JSON):\n")
            .nth(1)
            .unwrap_or("");
        assert!(
            stdout_tail
                .split("\nresults objects:")
                .next()
                .unwrap_or("")
                .contains("error: verus driver stopped"),
            "{err}"
        );
        assert!(err.contains("results objects: {"), "{err}");
        let kept = d
            .join("cost-logs")
            .join(format!("my-crate-seed1-{}.stdout", std::process::id()));
        assert!(err.contains(&kept.display().to_string()), "{err}");
        assert!(std::fs::read_to_string(&kept)
            .unwrap()
            .contains("error: verus driver stopped"));
        std::fs::remove_dir_all(&d).unwrap_or(());
    }

    /// A cold target directory: the first seed rebuilds and verifies the dependencies too, which
    /// print their results first; the next seed (warm) rebuilds only the package. Both read the
    /// package's own functions.
    #[test]
    fn a_cold_first_seed_measures_the_package_like_a_warm_one() {
        let cold = format!(
            "{}{}",
            results(&[("vstd::seq::f", 4_407_088)], true),
            results(&[("my_crate::a", 5)], true)
        );
        let mut host = Fake {
            runs: vec![cold, results(&[("my_crate::a", 7)], true)],
            calls: vec![],
            base_has_package: true,
        };
        let costs = measure(&opts(&[0, 1]), &mut host, &mut |_: &str| Ok(())).unwrap();
        let rows: Vec<(String, Vec<u64>)> = costs
            .iter()
            .map(|c| (c.function.clone(), c.per_seed.clone()))
            .collect();
        assert_eq!(rows, vec![("my_crate::a".into(), vec![5, 7])]);
    }

    /// Negative control: a seed listing other functions than the first (a run that read another
    /// object) is refused, not filled with zeros.
    #[test]
    fn seeds_listing_different_functions_fail_the_measurement() {
        let mut host = Fake {
            runs: vec![
                results(&[("my_crate::a", 5), ("my_crate::b", 9)], true),
                results(&[("my_crate::a", 11)], true),
            ],
            calls: vec![],
            base_has_package: true,
        };
        let err = measure(&opts(&[0, 1]), &mut host, &mut |_: &str| Ok(())).unwrap_err();
        assert!(err.contains("did not verify the same crate"), "{err}");
    }
}
