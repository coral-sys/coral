//! The `cargo-coral` binary: plans the command line ([`cargo_coral::plan`]) and runs it.

use std::path::Path;
use std::process::{Command, ExitCode, Stdio};

use cargo_coral::host::{Host, RunOutput};
use cargo_coral::{
    baseline_only, control_packages, cost, cost_gate, cost_key, cost_line, listed_here,
    mutants_costs, fitted, plan, shard_commands, shard_count, shard_cover, shard_ids, shard_plan,
    shares, split_shared, CargoAction, ControlCosts, Invocation, MATRIX_JOBS, USAGE,
};

/// Runs tools as child processes. `cargo` means the cargo that invoked this subcommand: Cargo sets
/// `CARGO` to its own path when it runs a subcommand.
struct Processes {
    cargo: String,
}

impl Host for Processes {
    fn run(&mut self, inv: &Invocation, capture: bool) -> Result<RunOutput, String> {
        let program = if inv.program == "cargo" {
            self.cargo.as_str()
        } else {
            inv.program.as_str()
        };
        let mut cmd = Command::new(program);
        cmd.args(&inv.args);
        if capture {
            let out = cmd
                .stdin(Stdio::null())
                .output()
                .map_err(|e| e.to_string())?;
            Ok(RunOutput {
                code: out.status.code().unwrap_or(-1),
                stdout: String::from_utf8_lossy(&out.stdout).into_owned(),
                stderr: String::from_utf8_lossy(&out.stderr).into_owned(),
            })
        } else {
            let status = cmd.status().map_err(|e| e.to_string())?;
            Ok(RunOutput {
                code: status.code().unwrap_or(-1),
                ..RunOutput::default()
            })
        }
    }
}

/// `cargo coral meanings`: print every plugin's digest; with `check`, `Ok(false)` unless each
/// `meaning_exec` returns it.
fn meanings_run(ws: &str, check: bool) -> Result<bool, String> {
    use cargo_coral::meanings::{digest, literal, meanings, status, workspace_sources};
    let files = workspace_sources(Path::new(ws))?;
    let (found, refused) = meanings(&files);
    for (file, ty) in cargo_coral::meanings::skipped_test_impls(&files) {
        println!("skipped (test code): {file} {ty}");
    }
    let mut ok = true;
    for m in &found {
        let d = digest(m);
        let status = status(m);
        ok &= status == "ok";
        let hex: String = d.iter().map(|b| format!("{b:02x}")).collect();
        println!("{} {} {hex} {status}", m.file, m.ty);
        if status != "ok" {
            println!("  meaning_exec should return {}", literal(&d));
        }
    }
    for r in &refused {
        println!("refused: {r}");
    }
    // A refusal always fails the command: a digest that could not be taken is never reported as
    // checked.
    Ok(refused.is_empty() && (!check || ok))
}

/// Give `path` a new mtime (content unchanged), so cargo re-verifies the crate whose library root
/// it is.
fn touch_file(path: &str) -> Result<(), String> {
    std::fs::File::options()
        .write(true)
        .open(path)
        .and_then(|f| f.set_modified(std::time::SystemTime::now()))
        .map_err(|e| format!("cannot touch {path}: {e}"))
}

/// The directory of a workspace manifest path (`.` for a bare `Cargo.toml`).
fn workspace_of(manifest: &str) -> String {
    Path::new(manifest).parent().map_or(".".to_string(), |p| {
        if p.as_os_str().is_empty() {
            ".".to_string()
        } else {
            p.display().to_string()
        }
    })
}

/// The base checkout's root (`$CARGO_TARGET_DIR/cost-base`) and its lock: one run at a time owns
/// the base checkout, taken before any build so a second run is refused at once; the lock is
/// released when the process exits, however it exits.
fn base_lock(workspace: &str) -> Result<(std::path::PathBuf, std::fs::File), String> {
    let root = std::env::var("CARGO_TARGET_DIR")
        .map(|t| format!("{t}/cost-base"))
        .unwrap_or_else(|_| format!("{workspace}/target/cost-base"));
    let root = std::fs::create_dir_all(&root)
        .and_then(|()| std::fs::canonicalize(&root))
        .map_err(|e| format!("cannot create {root}: {e}"))?;
    let lock = root.join("lock");
    let held = std::fs::File::create(&lock)
        .and_then(|f| f.try_lock().map(|()| f).map_err(std::io::Error::other));
    match held {
        Ok(f) => Ok((root, f)),
        Err(e) => Err(format!(
            "another cost run holds the base checkout lock {} ({e})",
            lock.display()
        )),
    }
}

/// Write `text` to `path` through a temporary file in the same directory and a rename, so a
/// parallel reader sees the old file or the whole new one.
fn write_atomic(path: &str, text: &str) -> Result<(), String> {
    let p = Path::new(path);
    if let Some(dir) = p.parent() {
        std::fs::create_dir_all(dir)
            .map_err(|e| format!("cannot create {}: {e}", dir.display()))?;
    }
    let tmp = format!("{path}.tmp.{}", std::process::id());
    std::fs::write(&tmp, text)
        .and_then(|()| std::fs::rename(&tmp, p))
        .map_err(|e| format!("cannot write {path}: {e}"))
}

/// The content key material of `package` at `rev` ([`cost_key::material`]), the commit's tree read
/// once per run into `trees`. `None`, with the reason printed, on any read or parse error: the
/// caller then uses the commit key only (fail closed: a miss measures again, never reuses a base
/// whose inputs it could not read).
fn key_material(
    trees: &mut std::collections::BTreeMap<String, Result<cost_key::BaseTree, String>>,
    host: &mut Processes,
    workspace: &str,
    rev: &str,
    package: &str,
    verus: &str,
) -> Option<String> {
    let tree = trees
        .entry(rev.to_string())
        .or_insert_with(|| cost_key::read_tree(host, workspace, rev));
    match tree
        .as_ref()
        .map_err(String::clone)
        .and_then(|t| cost_key::material(t, package, verus))
    {
        Ok(m) => Some(m),
        Err(e) => {
            println!(
                "{package}: no content key at {rev} ({e}); the cache is looked up by commit only"
            );
            None
        }
    }
}

/// `cargo coral cost-gate` ([`cost_gate`]): `Ok(true)` when no package has an unexplained offender.
fn cost_gate_run(g: &cost_gate::GateOpts, host: &mut Processes) -> Result<bool, String> {
    let mut files = Vec::new();
    for e in std::fs::read_dir(&g.results).map_err(|e| format!("cannot read {}: {e}", g.results))? {
        let e = e.map_err(|e| e.to_string())?;
        let name = e.file_name().to_string_lossy().into_owned();
        files.push((name, std::fs::read_to_string(e.path()).unwrap_or_default()));
    }
    let workspace = workspace_of(&g.manifest);
    if g.line {
        return cost_line_run(g, &files, &workspace, host);
    }
    let mut base_root = None;
    let mut trees = std::collections::BTreeMap::new();
    // First every package's head and base costs, then the verdicts: a function that moved between
    // crates is matched against any judged package's base (`cost_gate::judge`).
    let mut judged: Vec<cost_gate::CostPair> = Vec::new();
    // `--sweep`: the commits from the base back, listed once, when the first package without a
    // record there needs them.
    let mut before_base: Option<String> = None;
    // `--sweep`: the packages named as not judged, and why.
    let mut unjudged: Vec<(String, String)> = Vec::new();
    // `--sweep`: every package's head costs (judged or not) and its `#[verifier::rlimit(N)]`
    // limits, for the near-limit lines (`cost_gate::near_limit_report`).
    let mut heads: Vec<(String, std::collections::BTreeMap<String, u64>)> = Vec::new();
    let mut annotated: std::collections::BTreeMap<String, u64> = std::collections::BTreeMap::new();
    let at = |package: &str, seeds: Vec<u32>, base: Option<String>| cost::CostOpts {
        manifest: g.manifest.clone(),
        package: package.to_string(),
        seeds,
        top: 0,
        verus_args: vec![],
        target_dir: None,
        base,
        explained: None,
    };
    let explained = g
        .explained
        .iter()
        .map(|t| cost_gate::parse_explained(t))
        .collect::<Result<Vec<_>, _>>()?;
    // One `cargo metadata` for every package (a sweep can judge over 100).
    let metadata = cost::metadata(&g.manifest, host)?;
    for package in &g.packages {
        let (root, krate) = cost::lib_target(&metadata, package)?
            .ok_or_else(|| format!("no package {package} in the workspace"))?;
        let fresh = g.sweep && cost_gate::library_runs(&files, package, &krate).is_empty();
        let head = if fresh {
            // Cargo found it fresh, so its costs are those recorded for the same inputs by an
            // earlier run.
            let rev = g.record.as_ref().ok_or("--sweep needs --record REV")?;
            let cached = key_material(&mut trees, host, &workspace, rev, package, &g.verus)
                .and_then(|m| {
                    let text = std::fs::read_to_string(cost_gate::content_file(
                        &g.cache, &g.verus, package, &m,
                    ))
                    .ok()?;
                    cost_gate::decode_content(&text, package, &g.verus, &m).ok()
                });
            match cached {
                Some((Some(h), from)) => {
                    println!(
                        "{package}: cargo found it fresh; head costs from the cache by content (recorded at {from})"
                    );
                    h
                }
                _ => {
                    println!("{package}: not judged: cargo found it fresh and no cost is cached for its inputs");
                    unjudged.push((package.clone(), "fresh, no cached head cost".to_string()));
                    continue;
                }
            }
        } else {
            let Some(head) = cost_gate::head_costs(&files, package, &krate)? else {
                println!(
                    "{package}: skipped: its library verified nothing (no Verus code), so it has no per-function cost"
                );
                continue;
            };
            head
        };
        println!(
            "{package}: {} functions at the head (seed {})",
            head.len(),
            cost_gate::SEED
        );
        if g.sweep {
            rlimit_annotations_under(
                Path::new(&root).parent().unwrap_or(Path::new(&root)),
                &krate,
                &mut annotated,
            );
            heads.push((package.clone(), head.clone()));
        }
        if let (Some(rev), false) = (&g.record, fresh) {
            let path = cost_gate::cache_file(&g.cache, rev, &g.verus, package);
            write_atomic(
                &path,
                &cost_gate::encode(package, rev, &g.verus, &Some(head.clone())),
            )?;
            if let Some(m) = key_material(&mut trees, host, &workspace, rev, package, &g.verus) {
                let path = cost_gate::content_file(&g.cache, &g.verus, package, &m);
                write_atomic(
                    &path,
                    &cost_gate::encode_content(package, rev, &g.verus, &m, &Some(head.clone())),
                )?;
            }
            println!("{package}: recorded as {rev}'s costs");
        }
        let Some(rev) = &g.base else { continue };
        let material = key_material(&mut trees, host, &workspace, rev, package, &g.verus);
        let content_path = material
            .as_ref()
            .map(|m| cost_gate::content_file(&g.cache, &g.verus, package, m));
        let by_content = match (&material, &content_path) {
            (Some(m), Some(p)) => match std::fs::read_to_string(p) {
                Ok(text) => match cost_gate::decode_content(&text, package, &g.verus, m) {
                    Ok(hit) => Some(hit),
                    Err(e) => {
                        println!("{package}: content-keyed entry not used ({e})");
                        None
                    }
                },
                Err(_) => None,
            },
            _ => None,
        };
        let path = cost_gate::cache_file(&g.cache, rev, &g.verus, package);
        let cached = match by_content {
            Some((b, at)) => {
                println!("{package}: baseline {rev} from the cache by content (its inputs are unchanged since {at})");
                Some(b)
            }
            None => match std::fs::read_to_string(&path) {
                Ok(text) => Some(cost_gate::decode(&text, package, &g.verus)?),
                Err(_) => None,
            },
        };
        if let (Some(b), Some(m), Some(p)) = (&cached, &material, &content_path) {
            if std::fs::metadata(p).is_err() {
                write_atomic(p, &cost_gate::encode_content(package, rev, &g.verus, m, b))?;
            }
        }
        let base = match cached {
            Some(b) => {
                println!("{package}: baseline {rev} from the cache");
                b
            }
            // A package the base lacks needs no measurement: its functions are judged by the soft
            // line alone.
            None if g.sweep && material.as_deref().is_some_and(cost_key::absent) => None,
            None if g.sweep => {
                let revs = match &before_base {
                    Some(revs) => revs,
                    None => before_base.insert(first_parents(host, &workspace, rev)?),
                };
                let mut read = |p: &str| std::fs::read_to_string(p).ok();
                let found = cost_gate::last_recorded(
                    revs.split_whitespace(),
                    &g.cache,
                    package,
                    &g.verus,
                    &mut read,
                )?;
                let Some((back, cost_line::Recorded { rev: at, costs })) = found else {
                    println!("{package}: not judged: no cost cached for {rev} (the sweep never measures a base)");
                    unjudged.push((package.clone(), "no cached base".to_string()));
                    continue;
                };
                println!(
                    "{package}: the sweep at {rev} left no costs of it; judged against its last record, {at}, {back} landing(s) before"
                );
                judged.push(cost_gate::CostPair {
                    package: package.clone(),
                    rev: at,
                    base: Some(costs),
                    head,
                });
                continue;
            }
            None => {
                if base_root.is_none() {
                    base_root = Some(base_lock(&workspace)?);
                }
                let (root, _) = base_root.as_ref().ok_or("no base checkout")?;
                let paths = cost::BasePaths {
                    tree: root.join("tree").display().to_string(),
                    target: root.join("target").display().to_string(),
                };
                let started = std::time::Instant::now();
                let measured = cost::measure_base(
                    &at(package, vec![cost_gate::SEED], Some(rev.clone())),
                    &workspace,
                    &paths,
                    host,
                    &mut touch_file,
                )?
                .map(|cs| cs.iter().map(|c| (c.function.clone(), c.worst())).collect());
                write_atomic(&path, &cost_gate::encode(package, rev, &g.verus, &measured))?;
                if let (Some(m), Some(p)) = (&material, &content_path) {
                    write_atomic(
                        p,
                        &cost_gate::encode_content(package, rev, &g.verus, m, &measured),
                    )?;
                }
                println!(
                    "{package}: baseline {rev} not cached; measured it once ({} s) and cached it",
                    started.elapsed().as_secs()
                );
                measured
            }
        };
        if base.is_none() {
            println!(
                "{package}: absent at {rev}; its functions are matched across the judged crates"
            );
        }
        judged.push(cost_gate::CostPair {
            package: package.clone(),
            rev: rev.clone(),
            base,
            head,
        });
    }
    if g.sweep {
        print!("{}", cost_gate::near_limit_report(&heads, &annotated));
    }
    let Some(rev) = &g.base else { return Ok(true) };
    let earlier = g
        .explained_earlier
        .iter()
        .map(|t| cost_gate::parse_earlier(t))
        .collect::<Result<Vec<_>, _>>()?;
    let before: Vec<&str> = before_base
        .as_deref()
        .unwrap_or("")
        .split_whitespace()
        .collect();
    let unjudged = g.sweep.then_some(unjudged.as_slice());
    let (report, ok) = cost_gate::verdicts(rev, &judged, &explained, &earlier, &before, unjudged);
    print!("{report}");
    Ok(ok)
}

/// Every `#[verifier::rlimit(N)]` annotation ([`cost_gate::rlimit_annotations`]) in the `.rs` files
/// under `dir` (a library's source directory), into `out` as `krate::name` -> limit, keeping the
/// lowest limit per name. An unreadable file or directory is skipped: its functions keep the
/// default limit.
fn rlimit_annotations_under(
    dir: &Path,
    krate: &str,
    out: &mut std::collections::BTreeMap<String, u64>,
) {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    for e in entries.flatten() {
        let p = e.path();
        if p.is_dir() {
            rlimit_annotations_under(&p, krate, out);
        } else if p.extension().is_some_and(|x| x == "rs") {
            for (name, limit) in
                cost_gate::rlimit_annotations(&std::fs::read_to_string(&p).unwrap_or_default())
            {
                let slot = out.entry(format!("{krate}::{name}")).or_insert(limit);
                *slot = (*slot).min(limit);
            }
        }
    }
}

/// The planted controls as JSON: the file `listed` when it is given and names this commit's
/// controls ([`cargo_coral::listed_here`]), else what `list` prints.
fn listing(
    host: &mut Processes,
    list: &Invocation,
    listed: Option<&str>,
    ws: &str,
) -> Result<String, String> {
    if let Some(file) = listed {
        let text = std::fs::read_to_string(file).map_err(|e| format!("--listed {file}: {e}"))?;
        let dir = Path::new(ws).join("config/planted-faults");
        let entries = std::fs::read_dir(&dir).map_err(|e| format!("{}: {e}", dir.display()))?;
        let names: Result<Vec<_>, _> = entries
            .map(|e| e.map(|e| e.file_name().to_string_lossy().into_owned()))
            .collect();
        listed_here(
            &text,
            &names.map_err(|e| format!("{}: {e}", dir.display()))?,
        )?;
        return Ok(text);
    }
    let out = host.run(list, true)?;
    if out.code != 0 {
        return Err(format!(
            "`{} {}` failed (exit {}): {}",
            list.program,
            list.args.join(" "),
            out.code,
            out.stderr
        ));
    }
    Ok(out.stdout)
}

/// The controls that a plan or a shard is of, and the costs that it is cut by
/// ([`cargo_coral::fitted`]): all of [`listing`], or those that the file `only` names
/// ([`cargo_coral::only`]).
fn asked(
    host: &mut Processes,
    (list, listed, only): (&Invocation, Option<&str>, Option<&str>),
    ws: &str,
) -> Result<(String, ControlCosts), String> {
    let controls = listing(host, list, listed, ws)?;
    let costs = ControlCosts::load(ws)?;
    let (controls, costs) = match only {
        Some(file) => {
            let text = std::fs::read_to_string(file).map_err(|e| format!("--only {file}: {e}"))?;
            cargo_coral::only(&controls, &text, &costs)?
        }
        None => (controls, costs),
    };
    let costs = fitted(&controls, &costs)?;
    Ok((controls, costs))
}

/// Shard `shard` of `of` of the planted controls ([`asked`]), those of the shard appended to `run`
/// as `--mutant ID` ([`cargo_coral::shard_ids`]). Each package is verified clean (its baseline)
/// once a run, by the shard holding its first piece ([`cargo_coral::ShardPlan::baseline_of`]): with
/// `--planted-profile P`, the shard's other packages run in a second invocation with profile
/// `P-later-piece` (no baseline; `.verus-mutants.toml`). A first piece that is the baseline alone
/// runs as `--baseline-only`. Where the listing gives controls of the shard one Verus run (`turn`),
/// they run `--together`.
fn shard_main(
    host: &mut Processes,
    asks: (&Invocation, Option<&str>, Option<&str>),
    run: Invocation,
    (shard, of): (usize, usize),
    ws: &str,
) -> Result<bool, String> {
    let (controls, costs) = asked(host, asks, ws)?;
    let ids = shard_ids(&controls, shard, of, &costs)?;
    let mut with_baseline = shard_plan(&controls, of, &costs)?.baselines(shard);
    let package_of = control_packages(&controls)?;
    let packages: std::collections::BTreeSet<&String> =
        ids.iter().filter_map(|id| package_of.get(id)).collect();
    println!(
        "cargo coral mutate: shard {shard}/{of}: {} planted controls in {} packages",
        ids.len(),
        packages.len()
    );
    // A run without a named profile keeps every package's baseline: there is no later-piece profile
    // to name.
    let profile = run
        .args
        .iter()
        .position(|a| a == "--planted-profile")
        .and_then(|i| run.args.get(i + 1))
        .cloned();
    if profile.is_none() {
        with_baseline.extend(packages.iter().map(|p| (*p).clone()));
    }
    // Verified clean here with no control of theirs beside it.
    let alone: Vec<&String> = with_baseline
        .iter()
        .filter(|p| !packages.contains(p))
        .collect();
    let clean = baseline_only(&run, &alone);
    println!(
        "cargo coral mutate: shard {shard}/{of}: baselines of {} (verified clean here, once a run); {} later pieces",
        if with_baseline.is_empty() {
            "no package".to_string()
        } else {
            with_baseline.iter().cloned().collect::<Vec<_>>().join(", ")
        },
        packages.iter().filter(|p| !with_baseline.contains(**p)).count()
    );
    let mut ok = true;
    if !alone.is_empty() {
        ok &= run_controls(host, &clean)?;
    }
    if ids.is_empty() {
        println!("cargo coral mutate: shard {shard}/{of}: no planted control to run");
        return Ok(ok);
    }
    for part in split_shared(
        &controls,
        shard_commands(&ids, &package_of, &with_baseline, &costs),
    )? {
        let mut inv = run.clone();
        if !part.apart && shares(&controls, &part.ids)? {
            inv.args.push("--together".to_string());
        }
        let profile = profile.as_ref().map(|p| {
            if part.first {
                p.clone()
            } else {
                format!("{p}-later-piece")
            }
        });
        if let (Some(p), Some(i)) = (
            profile,
            inv.args.iter().position(|a| a == "--planted-profile"),
        ) {
            inv.args[i + 1] = p;
        }
        inv.args.extend(
            part.ids
                .into_iter()
                .flat_map(|id| ["--mutant".to_string(), id]),
        );
        ok &= run_controls(host, &inv)?;
    }
    Ok(ok)
}

/// The cost table measured from the job logs in `dirs`, one coral-mutants run a directory
/// ([`mutants_costs::table`]).
fn measure_costs(dirs: &[String], ws: &str) -> Result<String, String> {
    let mut runs = Vec::new();
    for dir in dirs {
        let mut run = mutants_costs::RunCosts::default();
        let entries = std::fs::read_dir(dir).map_err(|e| format!("{dir}: {e}"))?;
        for entry in entries {
            let path = entry.map_err(|e| format!("{dir}: {e}"))?.path();
            run.add_log(
                &std::fs::read_to_string(&path).map_err(|e| format!("{}: {e}", path.display()))?,
            );
        }
        runs.push(run);
    }
    let sources: Vec<String> = dirs
        .iter()
        .map(|d| {
            Path::new(d)
                .file_name()
                .map_or(d.clone(), |n| n.to_string_lossy().into_owned())
        })
        .collect();
    // The planted controls: one file `PF-<package>.<name>.toml` a control.
    let sites = Path::new(ws).join("config/planted-faults");
    let mut ids = std::collections::BTreeSet::new();
    for entry in std::fs::read_dir(&sites).map_err(|e| format!("{}: {e}", sites.display()))? {
        let name = entry
            .map_err(|e| format!("{}: {e}", sites.display()))?
            .file_name();
        if let Some(id) = name
            .to_string_lossy()
            .strip_suffix(".toml")
            .filter(|id| id.starts_with("PF-"))
        {
            ids.insert(id.to_string());
        }
    }
    Ok(mutants_costs::table(
        &runs,
        &sources,
        &ControlCosts::load(ws)?,
        &ids,
    ))
}

/// Run one `cargo verus-mutants run` of planted controls. Returns whether it exited 0.
fn run_controls(host: &mut Processes, run: &Invocation) -> Result<bool, String> {
    let code = host.run(run, false)?.code;
    if code != 0 {
        eprintln!(
            "cargo coral: `{} {}` failed (exit {code})",
            run.program,
            run.args.join(" ")
        );
    }
    Ok(code == 0)
}

/// How many first-parent commits back from its base the gate looks for a sweep's record
/// ([`cost_gate::last_recorded`]): over a day of landings.
const RECORDED_WITHIN: &str = "600";

/// The commits of [`RECORDED_WITHIN`] from `rev` back along main, newest first, one a line.
fn first_parents(host: &mut Processes, workspace: &str, rev: &str) -> Result<String, String> {
    let log = git(
        host,
        workspace,
        &["rev-list", "--first-parent", "-n", RECORDED_WITHIN, rev],
    )?;
    match log.code {
        0 => Ok(log.stdout),
        c => Err(format!(
            "`git rev-list {rev}` failed (exit {c}): {}",
            log.stderr.trim()
        )),
    }
}

/// `cost-gate --line --base REV` ([`cost_line`]): no Verus run and no write. Each package's head
/// costs come from the bar's results `files`, its merge-base costs from the newest record at REV or
/// a first-parent ancestor in the cache.
fn cost_line_run(
    g: &cost_gate::GateOpts,
    files: &[(String, String)],
    workspace: &str,
    host: &mut Processes,
) -> Result<bool, String> {
    let rev = g.base.as_ref().ok_or("--line needs --base REV")?;
    let revs = first_parents(host, workspace, rev)?;
    let metadata = cost::metadata(&g.manifest, host)?;
    let (mut heads, mut unjudged) = (Vec::new(), Vec::new());
    let mut recorded = std::collections::BTreeMap::new();
    for package in &g.packages {
        let (_, krate) = cost::lib_target(&metadata, package)?
            .ok_or_else(|| format!("no package {package} in the workspace"))?;
        if cost_gate::library_runs(files, package, &krate).is_empty() {
            unjudged.push((
                package.clone(),
                "no compiler run in this bar: cargo found it fresh".to_string(),
            ));
            continue;
        }
        let Some(costs) = cost_gate::head_costs(files, package, &krate)? else {
            unjudged.push((package.clone(), "no Verus code".to_string()));
            continue;
        };
        heads.push((package.clone(), costs));
        let mut read = |p: &str| std::fs::read_to_string(p).ok();
        if let Some((back, newest)) = cost_gate::last_recorded(
            revs.split_whitespace(),
            &g.cache,
            package,
            &g.verus,
            &mut read,
        )? {
            println!(
                "{package}: main's costs recorded at {}, {back} landing(s) before the merge base",
                newest.rev
            );
            recorded.insert(package.clone(), newest);
        }
    }
    let (report, ok) = cost_line::line_verdict(&heads, &recorded, &unjudged);
    print!("{report}");
    Ok(ok)
}

/// Run git in workspace `ws` and return its stdout.
fn git(host: &mut Processes, ws: &str, args: &[&str]) -> Result<RunOutput, String> {
    let mut v = vec!["-C".to_string(), ws.to_string()];
    v.extend(args.iter().map(|a| (*a).to_string()));
    host.run(
        &Invocation {
            program: "git".to_string(),
            args: v,
        },
        true,
    )
}

/// `cargo coral renamed`: a line `old name, tab, new name` for each function that the change since
/// merge-base(`base`, HEAD) only renames.
fn renamed_run(
    host: &mut Processes,
    ws: &str,
    base: &str,
    old: &str,
    new: &str,
) -> Result<String, String> {
    let said = |o: RunOutput, what: &str| match o.code {
        0 => Ok(o.stdout),
        c => Err(format!(
            "`git {what}` failed (exit {c}): {}",
            o.stderr.trim()
        )),
    };
    let at = said(git(host, ws, &["merge-base", base, "HEAD"])?, "merge-base")?;
    let was = said(
        git(host, ws, &["show", &format!("{}:./{old}", at.trim())])?,
        "show",
    )?;
    let now =
        std::fs::read_to_string(Path::new(ws).join(new)).map_err(|e| format!("{new}: {e}"))?;
    Ok(cargo_coral::renamed::renamed(&was, &now)
        .iter()
        .map(|(now, was)| format!("{was}\t{now}\n"))
        .collect())
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut host = Processes {
        cargo: std::env::var("CARGO").unwrap_or_else(|_| "cargo".to_string()),
    };
    let invocations = match plan(&args) {
        Ok(CargoAction::Help) => {
            print!("{USAGE}");
            return ExitCode::SUCCESS;
        }
        Ok(CargoAction::Version) => {
            println!("cargo-coral {}", env!("CARGO_PKG_VERSION"));
            return ExitCode::SUCCESS;
        }
        Ok(CargoAction::Tcb(o)) => {
            // `$VERUS_LINT_AST` (`coral/tools/lint.sh tools verus-lint-ast` prints the pinned
            // build's path), else PATH.
            let vla =
                std::env::var("VERUS_LINT_AST").unwrap_or_else(|_| "verus-lint-ast".to_string());
            return match cargo_coral::tcb::run(&o, &mut host, &vla) {
                Ok(r) if o.json => match serde_json::to_string_pretty(&r) {
                    Ok(text) => {
                        println!("{text}");
                        ExitCode::SUCCESS
                    }
                    Err(e) => {
                        eprintln!("cargo coral tcb: {e}");
                        ExitCode::FAILURE
                    }
                },
                Ok(r) => {
                    print!("{}", cargo_coral::tcb::render(&r));
                    ExitCode::SUCCESS
                }
                Err(e) => {
                    eprintln!("cargo coral tcb: {e}");
                    ExitCode::FAILURE
                }
            };
        }
        Ok(CargoAction::Meanings { ws, check }) => {
            return match meanings_run(&ws, check) {
                Ok(true) => ExitCode::SUCCESS,
                Ok(false) => ExitCode::FAILURE,
                Err(e) => {
                    eprintln!("cargo coral meanings: {e}");
                    ExitCode::FAILURE
                }
            };
        }
        Ok(CargoAction::Renamed { ws, base, old, new }) => {
            return match renamed_run(&mut host, &ws, &base, &old, &new) {
                Ok(text) => {
                    print!("{text}");
                    ExitCode::SUCCESS
                }
                Err(e) => {
                    eprintln!("cargo coral renamed: {e}");
                    ExitCode::FAILURE
                }
            };
        }
        Ok(CargoAction::CostGate(g)) => {
            return match cost_gate_run(&g, &mut host) {
                Ok(true) => ExitCode::SUCCESS,
                Ok(false) => ExitCode::from(cost_gate::REFUSED_EXIT),
                Err(e) => {
                    eprintln!("cargo coral cost-gate: {e}");
                    ExitCode::FAILURE
                }
            };
        }
        Ok(CargoAction::Cost(o)) => {
            let mut touch = touch_file;
            let fail = |e: String| {
                eprintln!("cargo coral cost: {e}");
                ExitCode::FAILURE
            };
            let workspace = workspace_of(&o.manifest);
            let stale = cargo_coral::own_build::stale_sources(Path::new(&workspace));
            if !stale.is_empty() {
                return fail(format!(
                    "this cargo-coral was not built from {workspace}/tools/cli ({} differ), so \
                     it measures with other code: run `cargo run -p cargo-coral -- coral cost ..`",
                    stale.join(", ")
                ));
            }
            let base_root = match o.base.as_ref() {
                None => None,
                Some(_) => match base_lock(&workspace) {
                    Ok(held) => Some(held),
                    Err(e) => return fail(e),
                },
            };
            // The head's report prints before the base is measured, so a failed base keeps the
            // head's numbers.
            let head = match cost::measure(&o, &mut host, &mut touch) {
                Ok(costs) => costs,
                Err(e) => return fail(e),
            };
            print!("{}", cost::report(&o, &head));
            let (Some(base_ref), Some((root, _held))) = (o.base.clone(), base_root) else {
                return ExitCode::SUCCESS;
            };
            let paths = cost::BasePaths {
                tree: root.join("tree").display().to_string(),
                target: root.join("target").display().to_string(),
            };
            let base = match cost::measure_base(&o, &workspace, &paths, &mut host, &mut touch) {
                Ok(Some(base)) => base,
                Ok(None) => {
                    println!(
                        "{} does not exist at {base_ref}: its functions are judged by the soft line alone",
                        o.package
                    );
                    Vec::new()
                }
                Err(e) => return fail(e),
            };
            print!("{}", cost::churn_report(&base, &head));
            let offenders = cost::compare(&base, &head);
            print!(
                "{}",
                cost::compare_report(&base_ref, &offenders, o.explained.as_deref())
            );
            return if offenders.is_empty() || o.explained.is_some() {
                ExitCode::SUCCESS
            } else {
                ExitCode::FAILURE
            };
        }
        Ok(CargoAction::Run(v)) => v,
        Ok(CargoAction::MutateMeasureCosts { dirs, ws }) => {
            return match measure_costs(&dirs, &ws) {
                Ok(table) => {
                    print!("{table}");
                    ExitCode::SUCCESS
                }
                Err(e) => {
                    eprintln!("cargo coral mutate: {e}");
                    ExitCode::FAILURE
                }
            };
        }
        Ok(CargoAction::MutateShardPlan {
            list,
            ws,
            listed,
            only,
            first,
        }) => {
            let fail = |e: String| {
                eprintln!("cargo coral mutate: {e}");
                ExitCode::FAILURE
            };
            let (controls, costs) =
                match asked(&mut host, (&list, listed.as_deref(), only.as_deref()), &ws) {
                    Ok(c) => c,
                    Err(e) => return fail(e),
                };
            let of = match shard_count(&controls, &costs) {
                Ok(n) => n,
                Err(e) => return fail(e),
            };
            let all: Vec<usize> = match &first {
                None => (0..of).collect(),
                Some(file) => match std::fs::read_to_string(file)
                    .map_err(|e| format!("--first {file}: {e}"))
                    .and_then(|text| cargo_coral::first(&controls, of, &text, &costs))
                {
                    Ok(order) => order,
                    Err(e) => return fail(e),
                },
            };
            return match shard_cover(&controls, of, &all, &costs) {
                Ok(lines) => {
                    for l in lines {
                        eprintln!("cargo coral mutate: {l}");
                    }
                    // A GitHub matrix runs at most MATRIX_JOBS jobs: the rest go to the second
                    // planted matrix.
                    let (first, second) = all.split_at(of.min(MATRIX_JOBS));
                    println!("{{\"of\": {of}, \"shards\": {first:?}, \"shards2\": {second:?}}}");
                    ExitCode::SUCCESS
                }
                Err(e) => fail(e),
            };
        }
        Ok(CargoAction::MutateShard {
            list,
            run,
            shard,
            of,
            ws,
            listed,
            only,
        }) => {
            let asks = (&list, listed.as_deref(), only.as_deref());
            return match shard_main(&mut host, asks, run, (shard, of), &ws) {
                Ok(true) => ExitCode::SUCCESS,
                Ok(false) => ExitCode::FAILURE,
                Err(e) => {
                    eprintln!("cargo coral mutate: {e}");
                    ExitCode::FAILURE
                }
            };
        }
        Err(e) => {
            eprintln!("cargo coral: {e}");
            return ExitCode::from(2);
        }
    };
    let mut failed = false;
    for inv in &invocations {
        match host.run(inv, false).map(|o| o.code) {
            Ok(0) => {}
            Ok(code) => {
                eprintln!(
                    "cargo coral: `{} {}` failed (exit {code})",
                    inv.program,
                    inv.args.join(" ")
                );
                failed = true;
            }
            Err(e) => {
                eprintln!("cargo coral: cannot run `{}`: {e}", inv.program);
                failed = true;
            }
        }
    }
    if failed {
        ExitCode::FAILURE
    } else {
        ExitCode::SUCCESS
    }
}
