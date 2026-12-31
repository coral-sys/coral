//! **The planted-control cost table, measured from CI logs**
//! (`cargo coral mutate --measure-costs DIR ..`): each `DIR` holds the job logs of one
//! coral-mutants run's planted shards (`gh api repos/<repo>/actions/jobs/<id>/logs`), and the table
//! printed is [`crate::COSTS_FILE`], whole: per package, its slowest baseline (to its first
//! control's start: the dependencies' build when the target directory is stale, then the package's
//! clean verification) and its slowest run's mean seconds per control (a package measured only one
//! way keeps the current row's other number); `setup`, the median shard's time from the job's start
//! to its first baseline line; `piece`, the 90th-percentile later piece's build of all packages,
//! and `build:`, each package's own (its `--no-verify` baseline; in older logs, with an `echo`
//! baseline, its first control's time over its package's mean); `default`, the largest baseline and
//! per-control time of any package, so a package not yet measured is planned as the costliest one
//! (more shards, never a shard over the job limit). `budget` is policy, kept from the current
//! table, as is `piece` when no run has a later piece.

use std::collections::BTreeMap;

/// The fewest measurements that a `build:` row, or how much dearer a package's controls became, is
/// taken from.
pub const FEWEST: usize = 3;

/// One run's measurements: per package its baselines and control seconds, each later piece's
/// package and first control seconds, and each shard's setup seconds.
#[derive(Debug, Default)]
pub struct RunCosts {
    baselines: BTreeMap<String, Vec<f64>>,
    controls: BTreeMap<String, Vec<f64>>,
    later_firsts: Vec<(String, f64)>,
    later_builds: Vec<f64>,
    /// The controls that had a Verus run of their own, with the seconds of the slowest: never a
    /// share of a run of several.
    alone: BTreeMap<String, f64>,
    setups: Vec<f64>,
    /// Per package, the seconds of each later piece's build.
    builds: BTreeMap<String, Vec<f64>>,
    /// The controls that were asked alone in a job whose others of the package shared a run: they
    /// spoiled that run, or were missing from it.
    apart: std::collections::BTreeSet<String>,
    /// Several of its controls shared a Verus run. Those asked alone are then a part of each
    /// package, often its quick ones: their mean is not the package's.
    shared: bool,
}

/// Seconds since the epoch of a GitHub log line's timestamp (`2026-12-21T10:22:12.1234567Z ...`),
/// or `None`.
fn stamp(line: &str) -> Option<f64> {
    let line = line.trim_start_matches('\u{feff}'); // a job log's first line starts with a byte-order mark
    let t = line.get(..19)?;
    let num = |r: std::ops::Range<usize>| t.get(r).and_then(|x| x.parse::<i64>().ok());
    let (y, m, d) = (num(0..4)?, num(5..7)?, num(8..10)?);
    let (hh, mm, ss) = (num(11..13)?, num(14..16)?, num(17..19)?);
    // Days from the civil date (Howard Hinnant's days_from_civil).
    let y = if m <= 2 { y - 1 } else { y };
    let era = y.div_euclid(400);
    let yoe = y - era * 400;
    let doy = (153 * (if m > 2 { m - 3 } else { m + 9 }) + 2) / 5 + d - 1;
    let days = era * 146_097 + yoe * 365 + yoe / 4 - yoe / 100 + doy;
    let frac: f64 = line
        .get(19..)
        .and_then(|r| r.split('Z').next())
        .and_then(|f| format!("0{f}").parse().ok())?;
    Some((days * 86_400 + hh * 3600 + mm * 60 + ss) as f64 + frac)
}

impl RunCosts {
    /// Read one planted job's log: its setup (first line to its first `planted baseline:` line),
    /// each `planted baseline: cargo verus focus -p P --features mutant` to the next control's
    /// start (or to its own end, where no control follows), each control's `(N s)` outcome under
    /// its package, and a later piece's build: its `planted baseline: cargo verus focus -p P
    /// --features mutant -- --no-verify` to the next control's start (older logs: the first control
    /// after a `planted baseline: echo` line). In a package whose controls shared a run, a control
    /// without the line `refused at its site, with N others in one run` is one asked apart.
    pub fn add_log(&mut self, log: &str) {
        let (mut t0, mut set) = (None, false);
        let (mut base, mut build, mut package) =
            (None::<(String, f64)>, None::<f64>, None::<String>);
        let mut control = None::<String>;
        // Whether the next outcome is a later piece's first control.
        let (mut echoed, mut later) = (false, false);
        // The packages with a shared run, and the control whose own lines are read, in such a
        // package.
        let mut sharing = std::collections::BTreeSet::new();
        let mut asked = None::<String>;
        for line in log.lines() {
            let Some(t) = stamp(line) else { continue };
            t0.get_or_insert(t);
            let text = line.split_once(' ').map_or("", |(_, r)| r);
            if text.starts_with("planted baseline: ") && !std::mem::replace(&mut set, true) {
                self.setups.push(t - t0.unwrap_or(t));
            }
            if text.starts_with("planted   refused at its site, with ") {
                asked = None;
            }
            if let Some(p) = text.strip_prefix("planted baseline: cargo verus focus -p ") {
                match p.trim_end().split_once(" --features mutant") {
                    Some((_, " -- --no-verify")) => build = Some(t),
                    Some((p, "")) => base = Some((p.to_string(), t)),
                    _ => {}
                }
            } else if let Some((p, _)) = text
                .strip_prefix("planted ")
                .and_then(|r| r.split_once(": baseline passed ("))
            {
                // A shard's baseline with no control after it.
                if let Some((bp, bt)) = base.take().filter(|(bp, _)| bp == p) {
                    self.baselines.entry(bp).or_default().push(t - bt);
                }
            } else if let Some((p, _)) = text
                .strip_prefix("together ")
                .and_then(|r| r.split_once(", run "))
            {
                // A run of several controls begins: the clean verification or the build before it
                // ends here.
                self.shared = true;
                sharing.insert(p.to_string());
                if let Some((bp, bt)) = base.take().filter(|(bp, _)| bp == p) {
                    self.baselines.entry(bp).or_default().push(t - bt);
                }
                if let Some(bt) = build.take() {
                    self.later_builds.push(t - bt);
                    self.builds.entry(p.to_string()).or_default().push(t - bt);
                }
                echoed = false;
            } else if text.starts_with("planted baseline: echo ") {
                echoed = true;
            } else if let Some((p, name)) = text
                .strip_prefix("planted ")
                .and_then(|r| r.split_once(": "))
                .filter(|(_, n)| n.starts_with("mut-"))
            {
                if let Some((bp, bt)) = base.take().filter(|(bp, _)| bp == p) {
                    self.baselines.entry(bp).or_default().push(t - bt);
                }
                if let Some(bt) = build.take() {
                    self.later_builds.push(t - bt);
                    self.builds.entry(p.to_string()).or_default().push(t - bt);
                }
                self.apart.extend(asked.take());
                let id = format!("PF-{p}.{}", name.trim());
                asked = sharing.contains(p).then_some(id);
                later = std::mem::take(&mut echoed);
                package = Some(p.to_string());
                control = Some(format!("PF-{p}.{}", name.trim()));
            } else if let (Some(p), Some(secs)) = (&package, control_secs(text)) {
                // A later piece's first control carries the dependencies' build: `piece`, not the
                // mean.
                if std::mem::take(&mut later) {
                    self.later_firsts.push((p.clone(), secs));
                } else {
                    self.controls.entry(p.clone()).or_default().push(secs);
                    if let Some(id) = control.take() {
                        if !sharing.contains(p) || asked.as_ref() == Some(&id) {
                            let e = self.alone.entry(id).or_insert(0.0);
                            *e = e.max(secs);
                        }
                    }
                }
            }
        }
        self.apart.extend(asked);
    }
}

/// A control's outcome line, `planted   KilledByProof (35.11s)`: its seconds.
fn control_secs(text: &str) -> Option<f64> {
    let r = text.strip_prefix("planted ")?.trim_start();
    let (outcome, rest) = r.split_once(" (")?;
    if outcome.is_empty() || outcome.contains(' ') {
        return None;
    }
    rest.strip_suffix("s)")?.parse().ok()
}

/// The table [`crate::COSTS_FILE`] holds, measured from `runs` (one [`RunCosts`] per coral-mutants
/// run, named in `sources`), with `budget` (and `piece`, when no run has a later piece) kept from
/// `current`; only the controls `ids` (`PF-<package>.<name>`) still planted and their packages get
/// rows (a crate or control deleted since a run is not measured). A control that had a Verus run of
/// its own gets a `control` row, the mean of its times in `runs`. One that had none (it shared its
/// runs) keeps its price, times how much dearer or cheaper its package's measured controls became
/// ([`FEWEST`] of them, the median): the prices of a package move together, and a plan with some of
/// them new and some old cuts its dear shards too long. A package's `build:` row is the median of
/// its later pieces' builds, [`FEWEST`] or more, else it keeps its row. A control asked `apart`, in
/// these runs or by the current table, is named so: the logs of a run that asked it apart no longer
/// say why.
pub fn table(
    runs: &[RunCosts],
    sources: &[String],
    current: &crate::ControlCosts,
    ids: &std::collections::BTreeSet<String>,
) -> String {
    let packages: std::collections::BTreeSet<&str> = ids
        .iter()
        .filter_map(|id| {
            id.strip_prefix("PF-")
                .and_then(|r| r.split_once('.'))
                .map(|(p, _)| p)
        })
        .collect();
    let max = |a: f64, b: f64| a.max(b);
    let mut rows: BTreeMap<&str, (f64, f64)> = BTreeMap::new();
    let mut setups: Vec<f64> = runs.iter().flat_map(|r| r.setups.iter().copied()).collect();
    setups.sort_by(f64::total_cmp);
    let setup = setups
        .get(setups.len() / 2)
        .copied()
        .unwrap_or(current.setup);
    let median = |mut v: Vec<f64>| {
        v.sort_by(f64::total_cmp);
        v[v.len() / 2]
    };
    // Each control's own seconds, the mean of the runs that asked it alone.
    let mut own: BTreeMap<&str, Vec<f64>> = BTreeMap::new();
    for (id, secs) in runs
        .iter()
        .flat_map(|r| r.alone.iter())
        .filter(|(id, _)| ids.contains(*id))
    {
        own.entry(id).or_default().push(*secs);
    }
    let own: BTreeMap<&str, f64> = own
        .into_iter()
        .map(|(id, v)| (id, v.iter().sum::<f64>() / v.len() as f64))
        .collect();
    let package = |id: &str| {
        id.strip_prefix("PF-")
            .and_then(|r| r.split_once('.'))
            .map_or(String::new(), |(p, _)| p.to_string())
    };
    let mut dearer: BTreeMap<String, Vec<f64>> = BTreeMap::new();
    for (id, secs) in &own {
        let p = package(id);
        if current.packages.contains_key(&p) || current.controls.contains_key(*id) {
            dearer
                .entry(p.clone())
                .or_default()
                .push(secs / current.control(&p, id));
        }
    }
    let dearer: BTreeMap<String, f64> = dearer
        .into_iter()
        .filter(|(_, v)| v.len() >= FEWEST)
        .map(|(p, v)| (p, median(v)))
        .collect();
    let moved = |p: &str| dearer.get(p).copied().unwrap_or(1.0);
    for run in runs {
        for (p, b) in &run.baselines {
            let e = rows.entry(p).or_insert((0.0, 0.0));
            e.0 = b.iter().copied().fold(e.0, max);
        }
        for (p, c) in run.controls.iter().filter(|_| !run.shared) {
            let e = rows.entry(p).or_insert((0.0, 0.0));
            e.1 = e.1.max(c.iter().sum::<f64>() / c.len() as f64);
        }
        rows.retain(|p, _| packages.contains(*p));
    }
    // A later piece's build, or (older logs) its first control over its package's mean per-control
    // time: the 90th percentile, since a stale target directory's rebuild has a long tail and the
    // budget leaves a shard several minutes of margin under the 10-minute limit.
    let mut builds: Vec<f64> = runs
        .iter()
        .flat_map(|r| r.later_firsts.iter())
        .map(|(p, secs)| secs - rows.get(p.as_str()).map_or(0.0, |r| r.1))
        .chain(runs.iter().flat_map(|r| r.later_builds.iter().copied()))
        .collect();
    builds.sort_by(f64::total_cmp);
    let piece = builds
        .get(builds.len() * 9 / 10)
        .or(builds.last())
        .map_or(current.piece, |x| x.max(1.0));
    // Round up to whole seconds (tenths per control); never 0, which the table refuses.
    let up = |x: f64, q: f64| ((x * q).ceil() / q).max(1.0 / q);
    // A package measured in only one way (its first-piece shard did not finish, or its controls
    // shared their runs) keeps its current row's number for the other, else the default's: the
    // largest of all packages, those numbers included.
    let or = |x: f64, y: f64| if x > 0.0 { x } else { y };
    // Nor does a package that these runs did not reach lose its row.
    for p in current
        .packages
        .keys()
        .filter(|p| packages.contains(p.as_str()))
    {
        rows.entry(p).or_default();
    }
    for (p, (b, c)) in rows.iter_mut() {
        let (cb, cc) = current.packages.get(*p).copied().unwrap_or((0.0, 0.0));
        (*b, *c) = (or(*b, cb), or(*c, cc * moved(p)));
    }
    let (b, c) = rows.values().fold((0.0_f64, 0.0_f64), |(b, c), (rb, rc)| {
        (b.max(*rb), c.max(*rc))
    });
    let default = (
        up(or(b, current.default.0), 1.0),
        up(or(c, current.default.1), 10.0),
    );
    for (b, c) in rows.values_mut() {
        (*b, *c) = (or(*b, default.0), or(*c, default.1));
    }
    let mut out = String::from(
        "# Measured cost of the planted negative controls, read by `cargo coral mutate --shard-plan` and `--shard K/N`\n\
         # (tools/cli/src/lib.rs, ControlCosts and shard_plan). Seconds on the mainq runners. GENERATED by\n\
         # `cargo coral mutate --measure-costs DIR ..` (tools/cli/src/mutants_costs.rs) from the planted jobs' logs of\n\
         # one coral-mutants run per DIR, each behind an option of its own; regenerate it from newer runs, never edit the numbers by hand.\n\
         #   budget S          the predicted time one shard may hold, setup included (policy, kept on regeneration;\n\
         #                     the margin for a loaded host is its distance from the job's 600 s, and in no other row)\n\
         #   setup S           each shard's fixed time: checkout, CI image, tools, the listing (the median shard's)\n\
         #   piece S           each later piece of a package without a `build:` row: its build with no verification\n\
         #                     (`--no-verify`), 90th percentile of all packages'\n\
         #   default B C       a package with no row: the largest baseline and per-control time measured\n\
         #   <package> B C     B: the package's slowest baseline (with its dependencies' build), paid by the\n\
         #                     shard holding its first piece;\n\
         #                     C: the slowest run's mean time per control\n\
         #   build:<package> S  the build that a later piece of it begins with (the median)\n\
         #   control ID S      a control's own seconds: the mean of the runs that asked it alone, or its earlier row moved as\n\
         #                     its package's measured controls moved\n\
         #   apart ID          a control not asked in one Verus run with others: beside them it makes an error too many, or is missing\n",
    );
    out += &format!("# Measured from: {}\n", sources.join(", "));
    out += &format!(
        "budget\t{}\nsetup\t{}\npiece\t{}\n",
        current.budget,
        up(setup, 1.0),
        up(piece, 1.0)
    );
    out += &format!("default\t{}\t{}\n", default.0, default.1);
    for (p, (b, c)) in &rows {
        out += &format!("{p}\t{}\t{}\n", up(*b, 1.0), up(*c, 10.0));
    }
    let mut builds: BTreeMap<&str, f64> = current
        .builds
        .iter()
        .map(|(p, s)| (p.as_str(), *s))
        .collect();
    let mut measured: BTreeMap<&str, Vec<f64>> = BTreeMap::new();
    for (p, s) in runs.iter().flat_map(|r| r.builds.iter()) {
        measured.entry(p).or_default().extend(s);
    }
    builds.extend(
        measured
            .into_iter()
            .filter(|(_, s)| s.len() >= FEWEST)
            .map(|(p, s)| (p, median(s))),
    );
    for (p, s) in builds.iter().filter(|(p, _)| packages.contains(**p)) {
        out += &format!("build:{p}\t{}\n", up(*s, 1.0));
    }
    let kept = current
        .controls
        .iter()
        .filter(|(id, _)| ids.contains(*id))
        .map(|(id, s)| (id.as_str(), s * moved(&package(id))));
    let prices: BTreeMap<&str, f64> = kept.chain(own.iter().map(|(id, s)| (*id, *s))).collect();
    for (id, secs) in prices {
        out += &format!("control\t{id}\t{}\n", up(secs, 1.0));
    }
    let apart: std::collections::BTreeSet<&String> = runs
        .iter()
        .flat_map(|r| r.apart.iter())
        .chain(current.apart.iter())
        .filter(|id| ids.contains(*id))
        .collect();
    for id in apart {
        out += &format!("apart\t{id}\n");
    }
    out
}
