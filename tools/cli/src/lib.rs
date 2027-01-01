//! **`cargo coral`**, the command line of the Coral workspace. It turns a command line into an
//! action; `main.rs` runs it. Planning is a pure function, and the commands run their tools through
//! a [`host::Host`], so the tests check every command without starting a process.
//!
//! | Command | Does |
//! | --- | --- |
//! | `cargo coral lint` | `cargo strata check` (crate layering, `strata.toml`) and `verus-lint-ast` (source gates, `verus-lint.toml`) |
//! | `cargo coral mutate [ARGS..]` | `cargo verus-mutants` on the planted negative controls (or `--automatic`) |
//! | `cargo coral cost -p PKG` | every function's Verus `rlimit` at several seeds, worst seed first ([`cost`]) |
//! | `cargo coral meanings [--check]` | every op and codec plugin's meaning digest; `--check` refuses one whose `meaning_exec` returns another ([`meanings`]) |
//! | `cargo coral renamed --base REV OLD NEW` | the functions of file `NEW` that were in `OLD` at `REV` under another name ([`renamed`]), for `tools/cap_delta.py` |
//! | `cargo coral cost-gate` | the merge bar's per-function cost ratchet over its own Verus run's results ([`cost_gate`]) |
//! | `cargo coral tcb --bin NAME` | the trusted code one binary links: each counted crate's lines and trust assumptions ([`tcb`]) |
//!
//! They act on one Coral workspace: `--workspace DIR` (default: the current directory) holds its
//! `Cargo.toml`, `strata.toml`, `verus-lint.toml` (with the directories they include)
//! and `.verus-mutants.toml`.
//!
//! `mutate` renames options for `cargo verus-mutants` (uw-syfi/verus-mutants), which discovers,
//! runs and classifies the mutants; `--shard K/N` lists the planted controls and runs shard `K` of
//! `N` ([`shard_plan`]), so parallel CI jobs share a run. A planted negative control is a file of
//! `config/planted-faults/`: its package with that text in it must fail with a Verus proof error or
//! a compiler error in the source. A clean build, or a failure for another reason (a package
//! without `mutant`, a manifest error), fails the command.

use clap::error::ErrorKind;
use clap::{Parser, Subcommand};

pub mod cost;
pub mod cost_gate;
pub mod cost_key;
pub mod cost_line;
pub mod functions;
pub mod host;
pub mod meanings;
pub mod mutants_costs;
pub mod pin;
pub mod renamed;
pub mod tcb;

#[cfg(test)]
mod tests;

/// The help text `cargo coral --help` prints.
pub const USAGE: &str = "\
cargo coral: the Coral workspace's command line

Usage: cargo coral [--workspace DIR] <COMMAND> [ARGS..]

Workspace commands (act on the --workspace DIR):
  lint            check crate layering (cargo strata, strata.toml) and source gates (verus-lint-ast, verus-lint.toml)
  meanings [--check]
                  every op and codec plugin's meaning digest (architecture 2.7, Meaning.spec): the SHA-256 of its
                  exact and rel (a codec's decode) and every workspace item they reach (not cli/ and tools/, and of tests/ three crates), one
                  line `<file> <Type> <hex> <ok|pending|differs>` each; --check fails unless every plugin's
                  meaning_exec returns its digest, or on a name the closure reaches that is defined twice
  renamed --base REV OLD NEW
                  the functions of file NEW that the change since merge-base(REV, HEAD) only renames, OLD being the file's
                  path there: a line `<old name> <tab> <new name>` each (tools/cap_delta.py asks it)
  tcb --bin NAME [--features F] [--json]
                  the trusted code binary NAME links (read-only, checks nothing): every crate of its normal-dependency
                  closure (cargo metadata) that the tcb-inventory instance (config/lint-rules/tcb-inventory.toml) counts,
                  with its counted non-test and total code lines and the trust assumptions (trust/assumptions) that name
                  it, and the total; also the linked crates a trust assumption names that are not counted. The counts come
                  from tools/cap_delta.py --tcb-crates (the merge gate's counter); needs python3 and verus-lint-ast
                    --features F     passed to cargo metadata
                    --json           print the report as JSON
  mutate [ARGS]   check that every planted negative control (a `mut-*` value of the cfg `coral_mut`) still fails to build
                  (cargo verus-mutants run --planted-only). ARGS:
                    --all            every planted control in the workspace (the default)
                    --changed REF    only packages a change since merge-base(REF, HEAD) can affect
                    -p NAME          only this package (repeatable)
                    --jobs N         parallel workers (source-editing campaigns)
                    --list           print the (package, control) pairs; run nothing
                    --shard K/N      run only shard K of N (0-based) of the planted controls, for parallel CI jobs
                    --listed FILE    with --shard or --shard-plan: the controls are those of FILE, the output of
                                     `cargo verus-mutants list --planted-only --json` at this commit, so the shards
                                     of a run do not each list them again; refused unless FILE names exactly the
                                     controls of config/planted-faults
                    --only FILE      with --listed: only those of them that FILE names (ci/planted_run.py writes it), and
                                     no package's clean verification but of those that it says are owed one
                    --first FILE     with --shard-plan and --listed: the shards that hold a control that FILE names (as for
                                     --only) come first in the plan, so that their jobs begin first; none is left out
                    --measure-costs DIR  print tools/cli/mutants-costs.tsv measured from the planted job logs in
                                     DIR (one coral-mutants run a DIR; repeatable); run nothing
                    --automatic      the zero-config automatic campaign instead of the planted controls
                    other arguments go to cargo verus-mutants unchanged
  cost -p PKG [--seeds 0,1,2,3] [--top N] [-- VERUS_ARGS..]
                  every function's Verus rlimit in package PKG at each seed (one cargo verus focus per seed, in
                  $CARGO_TARGET_DIR/cost-head; no dependency gets the seed), worst
                  seed first. Touches the package's library root before each run, so no seed reuses a cached result,
                  and fails when a run prints no verification results for PKG, records no solver query, reports a
                  failed verification or gives a function no rlimit
                    --seeds N,..     the Z3 seeds (default 0,1,2,3); VERUS_ARGS may not set the seed
                    --top N          how many functions to print (default 20)
                    --base REF       also measure PKG at git revision REF (a tree exported with git archive and a target
                                     directory kept under $CARGO_TARGET_DIR/cost-base, one run at a time) and fail on any function
                                     whose worst seed reaches 1M from below, or at 1M or more is past 1.5x REF's;
                                     a PKG absent at REF is judged by the 1M line alone
                    --explained R    accept those offenders, printing reason R
  cost-gate --results DIR --cache DIR --verus V [--base REV] [--record REV] [--line] [--explained T]..
            [--sweep [--explained-earlier T]..] -p PKG..
                  the merge bar's cost ratchet (tools/bar.sh step cost): each PKG's per-function rlimit from the bar's
                  own Verus run (per-compiler-run files in DIR, run with seed 0, --output-json --time-expanded)
                    --base REV       compare against REV's costs, cached as DIR/REV-V/PKG.json under --cache; a miss
                                     measures PKG at REV once (seed 0, under $CARGO_TARGET_DIR/cost-base) and fills
                                     the cache; fails on the offenders `cost --base` names
                    --record REV     write the head's costs to the cache as REV's (the --full run on main)
                  a PKG whose library verified nothing (no Verus code) is skipped; a function its own base lacks is
                  matched across the judged PKGs by its path without the crate name (moved in a split), and one with
                  no unique match is reported as unmatched, not judged
                    --explained T    one Cost-Explained trailer, `<crate::path::fn>[, <crate::path::fn>]: <reason>`
                                     (repeatable): accepts only the offenders it names; a trailer naming no
                                     function is refused
                    --sweep          the post-merge sweep (coral-main-verus; needs --record): a PKG cargo found fresh
                                     takes its head costs from the cache by content at --record REV, or is named as not
                                     judged; a base miss is never measured: PKG is judged against its newest record
                                     under --cache at a first-parent ancestor of the base, whose commit its lines
                                     name, or named as not judged if it has none; prints GitHub annotations naming
                                     each refused function and logs each function over 1M
                    --explained-earlier T  with --sweep: `<full commit> <trailer>`, of a commit before --base REV;
                                     speaks only for a PKG whose older record is from before that commit
                    --line           the pre-merge bar's check (needs --base REV; no Verus run): refuses a function
                                     that is at or over 5M, a sixth of the solver's limit, and was under it or
                                     absent in the newest costs recorded under --cache at REV or a first-parent
                                     ancestor; every other function over 1M passes with a note


Options:
  --workspace DIR  the Coral workspace (its Cargo.toml, strata.toml, verus-lint.toml); default: .
  -h, --help       print this help
  -V, --version    print the version

Tools: verus-lint-ast ($VERUS_LINT_AST overrides), cargo-verus, cargo-verus-mutants and cargo-strata are installed
separately.
";

/// One program to run, with its arguments.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Invocation {
    /// The program; `cargo` means the cargo that invoked this subcommand.
    pub program: String,
    /// Its arguments.
    pub args: Vec<String>,
}

/// What a command line asks for.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CargoAction {
    /// Print [`USAGE`].
    Help,
    /// Print the version.
    Version,
    /// Run these invocations in order; the command fails if any of them fails.
    Run(Vec<Invocation>),
    /// Run one shard of the planted controls: `list` prints every control as JSON, and `run` runs
    /// shard `shard` of [`shard_plan`] (package pieces weighted by their measured cost,
    /// [`ControlCosts`]), each control passed as `--mutant ID`.
    MutateShard {
        /// The `cargo verus-mutants list --json` invocation.
        list: Invocation,
        /// The `cargo verus-mutants run` invocation the shard's ids are appended to.
        run: Invocation,
        /// This shard, `0 <= shard < of`.
        shard: usize,
        /// The number of shards.
        of: usize,
        /// The workspace directory (its [`COSTS_FILE`] holds the measured costs).
        ws: String,
        /// `--listed FILE`: the output of `list`, made once for all shards ([`listed_here`]).
        listed: Option<String>,
        /// `--only FILE`: the ones to ask, of those ([`only`]).
        only: Option<String>,
    },
    /// Plan the planted shards: `of` the fewest shards whose predicted time stays within the cost
    /// table's budget ([`shard_count`], [`ControlCosts`] read from `ws`'s [`COSTS_FILE`]), checked
    /// to cover every control exactly once ([`shard_cover`]), printed as
    /// `{"of": N, "shards": [0, .., N-1]}` for a CI matrix; `list` prints every control as JSON.
    MutateShardPlan {
        /// The `cargo verus-mutants list --planted-only --json` invocation.
        list: Invocation,
        /// The workspace directory (its [`COSTS_FILE`] holds the measured costs).
        ws: String,
        /// `--listed FILE`: the output of `list`, made before ([`listed_here`]).
        listed: Option<String>,
        /// `--only FILE`: the ones to ask, of those ([`only`]).
        only: Option<String>,
        /// `--first FILE`: the ones whose shards come first ([`first`]).
        first: Option<String>,
    },
    /// Print the cost table [`COSTS_FILE`] measured from planted job logs
    /// ([`mutants_costs::table`]): each of `dirs` holds one coral-mutants run's logs; `budget` and
    /// `piece` come from `ws`'s current table.
    MutateMeasureCosts {
        /// One directory of job logs per run.
        dirs: Vec<String>,
        /// The workspace directory.
        ws: String,
    },
    /// Measure one package's per-function Verus rlimit at several seeds.
    Cost(cost::CostOpts),
    /// The merge bar's cost ratchet over its own Verus run's results.
    CostGate(cost_gate::GateOpts),
    /// The trusted code one binary links ([`tcb`]).
    Tcb(tcb::TcbOpts),
    /// Every op and codec plugin's meaning digest under `ws` ([`meanings`]); with `check`, fail on
    /// one whose `meaning_exec` returns anything else.
    Meanings {
        /// The workspace directory.
        ws: String,
        /// Fail on a plugin whose declared digest is not its meaning's.
        check: bool,
    },
    /// The functions that only have another name in the file `new` of `ws` than in `old` at the
    /// merge base of HEAD and `base` ([`renamed::renamed`]), a line each: old name, tab, new name.
    Renamed {
        /// The workspace directory.
        ws: String,
        /// The revision that the change is held against.
        base: String,
        /// The file's path at the merge base.
        old: String,
        /// The file's path now.
        new: String,
    },
}

/// A command line that names no valid action: clap's message (what is wrong, the usage line and a
/// pointer to `--help`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UsageError(pub String);

impl std::fmt::Display for UsageError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.0.trim_end())
    }
}

/// The `cargo coral` command line ([`USAGE`] is its help text).
#[derive(Parser, Debug)]
#[command(name = "cargo-coral", bin_name = "cargo coral", version, override_help = USAGE, subcommand_required = true)]
struct Cli {
    /// The Coral workspace (its Cargo.toml, strata.toml, verus-lint.toml).
    #[arg(long, value_name = "DIR", default_value = ".")]
    workspace: String,
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand, Debug)]
enum Command {
    /// Check crate layering and source gates.
    Lint,
    /// Every op and codec plugin's meaning digest.
    Meanings {
        /// Fail on a plugin whose `meaning_exec` does not return its meaning's digest.
        #[arg(long)]
        check: bool,
    },
    /// The functions of a file that the change only renames.
    Renamed {
        /// The revision that the change is held against.
        #[arg(long)]
        base: String,
        /// The file's path at the merge base.
        old: String,
        /// The file's path now.
        new: String,
    },
    /// Run the planted negative controls.
    Mutate(MutateArgs),
    /// The trusted code one binary links.
    Tcb {
        /// The binary target.
        #[arg(long, value_name = "NAME")]
        bin: String,
        /// Features for `cargo metadata`.
        #[arg(long, value_name = "F")]
        features: Option<String>,
        /// Print JSON.
        #[arg(long)]
        json: bool,
    },
    /// Every function's Verus rlimit in one package at several seeds.
    Cost {
        /// The package.
        #[arg(short = 'p', long = "package", value_name = "NAME")]
        package: String,
        /// The Z3 seeds.
        #[arg(
            long,
            value_delimiter = ',',
            default_value = "0,1,2,3",
            value_name = "N,.."
        )]
        seeds: Vec<u32>,
        /// How many functions to print.
        #[arg(long, default_value_t = 20, value_name = "N")]
        top: usize,
        /// Compare against this git revision.
        #[arg(long, value_name = "REF")]
        base: Option<String>,
        /// Accept the comparison's offenders, for this reason.
        #[arg(long, value_name = "REASON", requires = "base")]
        explained: Option<String>,
        /// Extra arguments for Verus.
        #[arg(last = true, value_name = "VERUS_ARGS")]
        verus_args: Vec<String>,
    },
    /// The merge bar's per-function cost ratchet.
    CostGate {
        /// The packages to judge.
        #[arg(short = 'p', long = "package", value_name = "NAME", required = true)]
        packages: Vec<String>,
        /// The bar's per-compiler-run results directory.
        #[arg(long, value_name = "DIR")]
        results: String,
        /// The cost cache directory.
        #[arg(long, value_name = "DIR")]
        cache: String,
        /// The Verus release (part of every cache key).
        #[arg(long, value_name = "V")]
        verus: String,
        /// Compare against this commit.
        #[arg(long, value_name = "REV")]
        base: Option<String>,
        /// Record the head's costs as this commit's.
        #[arg(long, value_name = "REV")]
        record: Option<String>,
        /// One `Cost-Explained:` trailer (repeatable): `<crate::path::fn>[, ...]: <reason>`.
        #[arg(long, value_name = "TRAILER")]
        explained: Vec<String>,
        /// The same, of the commits before the base: only for a package judged against its own
        /// older record.
        #[arg(long, value_name = "TRAILER", requires = "sweep")]
        explained_earlier: Vec<String>,
        /// The post-merge sweep's mode: a fresh package's head from the cache, never measure a
        /// base.
        #[arg(long, requires = "record")]
        sweep: bool,
        /// The pre-merge check: the head's functions against main's recorded costs at `--base`; no
        /// Verus run.
        #[arg(long, requires = "base", conflicts_with_all = ["record", "sweep"])]
        line: bool,
    },
}

#[derive(clap::Args, Debug)]
struct MutateArgs {
    /// Every planted control in the workspace (the default).
    #[arg(long, conflicts_with = "changed")]
    all: bool,
    /// Only packages a change since merge-base(REF, HEAD) can affect.
    #[arg(long, value_name = "REF")]
    changed: Option<String>,
    /// Only this package (repeatable).
    #[arg(short = 'p', long = "package", value_name = "NAME")]
    package: Vec<String>,
    /// Parallel workers.
    #[arg(long, value_name = "N")]
    jobs: Option<String>,
    /// Print the (package, feature) pairs; run nothing.
    #[arg(long, conflicts_with = "changed")]
    list: bool,
    /// Run only shard K of N (0-based) of the planted controls.
    #[arg(long, value_name = "K/N", value_parser = shard_arg, conflicts_with_all = ["list", "automatic"])]
    shard: Option<(usize, usize)>,
    /// With `--shard` or `--shard-plan`: the controls, as
    /// `cargo verus-mutants list --planted-only --json` printed them at this commit.
    #[arg(long, value_name = "FILE")]
    listed: Option<String>,
    /// With `--listed`: only the controls that FILE names, a list of ci/planted_run.py.
    #[arg(long, value_name = "FILE")]
    only: Option<String>,
    /// With `--shard-plan` and `--listed`: the shards of the controls that FILE names, a list of
    /// ci/planted_run.py, come first.
    #[arg(long, value_name = "FILE")]
    first: Option<String>,
    /// Plan the planted shards: the fewest whose predicted time (the measured costs in
    /// tools/cli/mutants-costs.tsv) stays within its budget, checked to hold every control exactly
    /// once; print `{"of": N, "shards": [0, .., N-1]}` for a CI matrix.
    #[arg(long, conflicts_with_all = ["list", "shard", "automatic"])]
    shard_plan: bool,
    /// Print tools/cli/mutants-costs.tsv measured from the planted job logs in DIR (one
    /// coral-mutants run a DIR; repeatable); run nothing.
    #[arg(long, value_name = "DIR", conflicts_with_all = ["list", "shard", "automatic", "shard_plan"])]
    measure_costs: Vec<String>,
    /// The automatic campaign instead of the planted controls.
    #[arg(long)]
    automatic: bool,
    /// Other arguments, passed to cargo verus-mutants unchanged (mutate's own options among them
    /// are still read, see [`absorb_options`]).
    #[arg(
        trailing_var_arg = true,
        allow_hyphen_values = true,
        value_name = "ARGS"
    )]
    rest: Vec<String>,
}

/// `--shard K/N` with `0 <= K < N`.
fn shard_arg(v: &str) -> Result<(usize, usize), String> {
    parse_shard(v).ok_or_else(|| format!("`--shard {v}`: expected K/N with 0 <= K < N"))
}

fn run(program: &str, args: &[&str], rest: &[String]) -> Invocation {
    let mut v: Vec<String> = args.iter().map(|a| (*a).to_string()).collect();
    v.extend(rest.iter().cloned());
    Invocation {
        program: program.to_string(),
        args: v,
    }
}

fn file(ws: &str, name: &str) -> String {
    if ws == "." {
        name.to_string()
    } else {
        format!("{}/{name}", ws.trim_end_matches('/'))
    }
}

/// `cargo coral mutate ARGS` as `cargo verus-mutants`: Coral's option names become verus-mutants'
/// (`--changed` is `--in-diff`, `--list` is the `list` command); everything else passes through.
/// `--shard K/N` runs only shard `K` of `N` of the planted controls ([`CargoAction::MutateShard`]),
/// so CI can spread a run over parallel jobs.
fn mutate(ws: &str, mut m: MutateArgs) -> Result<CargoAction, UsageError> {
    absorb_options(&mut m)?;
    for (on, a, b) in [
        (m.all && m.changed.is_some(), "--all", "--changed <REF>"),
        (
            !m.measure_costs.is_empty() && !m.rest.is_empty(),
            "--measure-costs <DIR>",
            "a DIR without the option before it",
        ),
        (m.list && m.changed.is_some(), "--list", "--changed <REF>"),
        (m.shard.is_some() && m.list, "--shard <K/N>", "--list"),
        (
            m.shard.is_some() && m.automatic,
            "--shard <K/N>",
            "--automatic",
        ),
        (
            m.listed.is_some() && m.shard.is_none() && !m.shard_plan,
            "--listed <FILE>",
            "a run without --shard <K/N>",
        ),
        (
            m.listed.is_some() && !m.package.is_empty(),
            "--listed <FILE>",
            "--package <NAME>",
        ),
        (
            m.only.is_some() && m.listed.is_none(),
            "--only <FILE>",
            "a run without --listed <FILE>",
        ),
        (
            m.first.is_some() && !(m.shard_plan && m.listed.is_some()),
            "--first <FILE>",
            "anything but --shard-plan --listed <FILE>",
        ),
    ] {
        if on {
            return Err(UsageError(format!(
                "error: the argument '{a}' cannot be used with '{b}'"
            )));
        }
    }
    if !m.measure_costs.is_empty() {
        return Ok(CargoAction::MutateMeasureCosts {
            dirs: m.measure_costs,
            ws: ws.to_string(),
        });
    }
    if m.shard_plan {
        let mut args: Vec<String> = [
            "verus-mutants",
            "list",
            "--manifest-path",
            ws,
            "--planted-only",
            "--json",
        ]
        .map(str::to_string)
        .into();
        for p in &m.package {
            args.extend(["-p".to_string(), p.clone()]);
        }
        let list = Invocation {
            program: "cargo".to_string(),
            args,
        };
        return Ok(CargoAction::MutateShardPlan {
            list,
            ws: ws.to_string(),
            listed: m.listed,
            only: m.only,
            first: m.first,
        });
    }
    let mut pass: Vec<String> = Vec::new();
    if let Some(base) = m.changed {
        pass.extend(["--in-diff".to_string(), base]);
    }
    for p in &m.package {
        pass.extend(["-p".to_string(), p.clone()]);
    }
    if let Some(n) = m.jobs {
        pass.extend(["--jobs".to_string(), n]);
    }
    pass.extend(m.rest);
    let (list, automatic) = (m.list, m.automatic);
    let head = |cmd: &str| {
        vec![
            "verus-mutants".to_string(),
            cmd.to_string(),
            "--manifest-path".to_string(),
            ws.to_string(),
        ]
    };
    let mut args = head(if list { "list" } else { "run" });
    match (automatic, list) {
        (false, _) => args.push("--planted-only".to_string()),
        (true, false) => args.push("--automatic-only".to_string()),
        (true, true) => {}
    }
    args.extend(pass.iter().cloned());
    let inv = Invocation {
        program: "cargo".to_string(),
        args,
    };
    match m.shard {
        None => Ok(CargoAction::Run(vec![inv])),
        Some((shard, of)) => {
            let mut largs = head("list");
            largs.extend(["--planted-only".to_string(), "--json".to_string()]);
            for p in &m.package {
                largs.extend(["-p".to_string(), p.clone()]);
            }
            Ok(CargoAction::MutateShard {
                list: Invocation {
                    program: "cargo".to_string(),
                    args: largs,
                },
                run: inv,
                shard,
                of,
                ws: ws.to_string(),
                listed: m.listed,
                only: m.only,
            })
        }
    }
}

/// **Read `mutate`'s own options wherever they stand.** clap hands every argument after the first
/// one it does not know to `rest`, so `--all`, `--list`, `--automatic`, `--changed REF`,
/// `--shard K/N`, `--jobs N` and `-p NAME` (`--package NAME`, `--package=NAME`, `-pNAME`) placed
/// there would otherwise reach cargo verus-mutants untranslated and skip the conflict checks; this
/// moves each into its field, as the options before the first unknown argument are.
fn absorb_options(m: &mut MutateArgs) -> Result<(), UsageError> {
    let mut out = Vec::with_capacity(m.rest.len());
    let mut it = std::mem::take(&mut m.rest).into_iter();
    let missing = |flag: &str| {
        UsageError(format!(
            "error: a value is required for '{flag}' but none was supplied"
        ))
    };
    while let Some(a) = it.next() {
        let (flag, attached) = match a.split_once('=') {
            Some((f, v)) if f.starts_with("--") => (f.to_string(), Some(v.to_string())),
            _ => (a.clone(), None),
        };
        let mut value = |shown: &str| {
            attached
                .clone()
                .or_else(|| it.next())
                .ok_or_else(|| missing(shown))
        };
        match flag.as_str() {
            "--all" => m.all = true,
            "--list" => m.list = true,
            "--automatic" => m.automatic = true,
            "--changed" => m.changed = Some(value("--changed <REF>")?),
            "--jobs" => m.jobs = Some(value("--jobs <N>")?),
            "--listed" => m.listed = Some(value("--listed <FILE>")?),
            "--only" => m.only = Some(value("--only <FILE>")?),
            "--first" => m.first = Some(value("--first <FILE>")?),
            "--shard" => {
                m.shard = Some(
                    shard_arg(&value("--shard <K/N>")?)
                        .map_err(|e| UsageError(format!("error: {e}")))?,
                )
            }
            "-p" | "--package" => m.package.push(value("--package <NAME>")?),
            _ => match a
                .strip_prefix("-p")
                .filter(|n| !n.is_empty() && !a.starts_with("--"))
            {
                Some(name) => m.package.push(name.to_string()),
                None => out.push(a),
            },
        }
    }
    m.rest = out;
    Ok(())
}

/// `K/N` with `0 <= K < N`.
fn parse_shard(v: &str) -> Option<(usize, usize)> {
    let (k, n) = v.split_once('/')?;
    let (k, n) = (k.parse::<usize>().ok()?, n.parse::<usize>().ok()?);
    (k < n).then_some((k, n))
}

/// One control of `cargo verus-mutants list --json` (its other members are not read).
#[derive(serde::Deserialize)]
struct ControlItem {
    id: String,
    /// The control's package; absent in older output, then read from the id
    /// (`PF-<package>.<name>`).
    #[serde(default)]
    package: Option<String>,
    /// The Verus run of its package that it shares with other controls (`list --together`); absent:
    /// it is asked alone.
    #[serde(default)]
    turn: Option<usize>,
}

/// What a run of several controls takes, over the slowest of them alone. Measured: 91 s against a
/// mean of 83 s in coral-runtime-execution, 28 s against 22 s in coral-plan-devices.
pub const TOGETHER: f64 = 1.3;

/// The most controls that one Verus run holds. The tool stops a run after 300 s, and then each of
/// its controls is asked again alone. Measured in coral-runtime-execution: 249 s with 67 of them,
/// 208 s with 37, 167 s with 13, 140 s with 3; and over 300 s with 71 and with 39 on the same
/// machine at twice the load.
pub const TOGETHER_MOST: usize = 12;

/// The measured planted-control costs, relative to the workspace: one
/// `<package> <baseline s> <control s>` row per package, plus `budget`, `setup`, `piece`,
/// `default`, `build:`, `control` and `apart` rows ([`ControlCosts`]).
pub const COSTS_FILE: &str = "tools/cli/mutants-costs.tsv";

/// **The measured cost of the planted controls**, from [`COSTS_FILE`]: per package, its baseline
/// (the package's clean verification, paid once a run, by the shard holding the package's first
/// piece) and its mean time per control (a control verifies its site's module, then the whole
/// package when the module alone misses it); a package with no row costs `default`. `budget` is the
/// predicted seconds a shard may hold, `setup` each shard's fixed time (checkout, image, listing),
/// `build:<package>` the fixed time of each later piece of that package (its build with no
/// verification, in place of the baseline), and `piece` that of a package without such a row. A
/// shard's predicted time is its setup plus each piece's controls and its baseline (a first piece)
/// or build (a later one). Each number is what the thing is expected to take; the margin for a
/// loaded host is the budget's distance from the job's limit, and nowhere else.
#[derive(Debug, Clone, PartialEq)]
pub struct ControlCosts {
    /// The predicted seconds one shard may hold, setup included.
    pub budget: f64,
    /// Each shard's fixed seconds.
    pub setup: f64,
    /// The fixed seconds of each later piece (no baseline) of a package without a `build:` row.
    pub piece: f64,
    /// A package with no row: (baseline, per control) seconds.
    pub default: (f64, f64),
    /// Each measured package: (baseline, per control) seconds.
    pub packages: std::collections::BTreeMap<String, (f64, f64)>,
    /// A control with seconds of its own (a `control <id> <s>` row).
    pub controls: std::collections::BTreeMap<String, f64>,
    /// The build that a later piece of a package begins with (a `build:<package> <s>` row).
    pub builds: std::collections::BTreeMap<String, f64>,
    /// The controls asked apart from the run that they could share (an `apart <id>` row): beside
    /// others such a one makes an error too many, or is missing, so that the run counts for nobody
    /// or it is asked again.
    pub apart: std::collections::BTreeSet<String>,
    /// The packages whose clean code was seen verified before this plan ([`only`]; no row says it):
    /// each piece of one is a later piece.
    pub seen: std::collections::BTreeSet<String>,
}

impl ControlCosts {
    /// Parse the table: tab- or space-separated rows, `#` comments, `budget S`, `setup S`,
    /// `piece S`, `default B C`, `control ID S`, `apart ID`, `build:PACKAGE S` and one
    /// `<package> B C` row per measured package, every number finite and positive.
    ///
    /// # Errors
    /// A malformed row, a repeated package, or a missing `budget`, `setup`, `piece` or `default`
    /// row.
    pub fn parse(text: &str) -> Result<ControlCosts, String> {
        let (mut budget, mut setup, mut piece, mut default) = (None, None, None, None);
        let mut builds = std::collections::BTreeMap::new();
        let mut packages = std::collections::BTreeMap::new();
        let mut controls = std::collections::BTreeMap::new();
        let mut apart = std::collections::BTreeSet::new();
        for (n, line) in text.lines().enumerate() {
            let line = line.split('#').next().unwrap_or("").trim();
            if line.is_empty() {
                continue;
            }
            let w: Vec<&str> = line.split_whitespace().collect();
            let num = |i: usize| -> Result<f64, String> {
                let v: f64 = w
                    .get(i)
                    .and_then(|x| x.parse().ok())
                    .ok_or(format!("line {}: `{line}`", n + 1))?;
                if v.is_finite() && v > 0.0 {
                    Ok(v)
                } else {
                    Err(format!("line {}: `{line}`: not positive", n + 1))
                }
            };
            match (w[0], w.len()) {
                ("budget", 2) => budget = Some(num(1)?),
                ("setup", 2) => setup = Some(num(1)?),
                ("piece", 2) => piece = Some(num(1)?),
                ("default", 3) => default = Some((num(1)?, num(2)?)),
                (p, 2) if p.starts_with("build:") => {
                    if builds
                        .insert(p["build:".len()..].to_string(), num(1)?)
                        .is_some()
                    {
                        return Err(format!("line {}: {p} listed twice", n + 1));
                    }
                }
                ("apart", 2) => {
                    if !apart.insert(w[1].to_string()) {
                        return Err(format!("line {}: apart {} listed twice", n + 1, w[1]));
                    }
                }
                ("control", 3) => {
                    if controls.insert(w[1].to_string(), num(2)?).is_some() {
                        return Err(format!("line {}: control {} listed twice", n + 1, w[1]));
                    }
                }
                (p, 3) => {
                    if packages.insert(p.to_string(), (num(1)?, num(2)?)).is_some() {
                        return Err(format!("line {}: package {p} listed twice", n + 1));
                    }
                }
                _ => {
                    return Err(format!(
                        "line {}: `{line}`: expected `<package> <baseline s> <control s>`",
                        n + 1
                    ))
                }
            }
        }
        let need = |v: Option<f64>, k: &str| v.ok_or(format!("no `{k}` row"));
        Ok(ControlCosts {
            budget: need(budget, "budget")?,
            setup: need(setup, "setup")?,
            piece: need(piece, "piece")?,
            default: default.ok_or("no `default` row")?,
            packages,
            controls,
            builds,
            apart,
            seen: std::collections::BTreeSet::new(),
        })
    }

    /// The table at `ws`'s [`COSTS_FILE`].
    ///
    /// # Errors
    /// It cannot be read, or [`ControlCosts::parse`] refuses it.
    pub fn load(ws: &str) -> Result<ControlCosts, String> {
        let path = std::path::Path::new(ws).join(COSTS_FILE);
        let text =
            std::fs::read_to_string(&path).map_err(|e| format!("{}: {e}", path.display()))?;
        ControlCosts::parse(&text).map_err(|e| format!("{}: {e}", path.display()))
    }

    /// Package `p`'s (baseline, per control) seconds.
    fn of(&self, p: &str) -> (f64, f64) {
        self.packages.get(p).copied().unwrap_or(self.default)
    }

    /// Control `id` of package `p`: its own row's seconds, else its package's mean per control.
    pub fn control(&self, p: &str, id: &str) -> f64 {
        self.controls.get(id).copied().unwrap_or(self.of(p).1)
    }

    /// What a later piece of package `p` costs before its first control.
    fn build(&self, p: &str) -> f64 {
        self.builds.get(p).copied().unwrap_or(self.piece)
    }

    /// Package `p`'s controls `ids` (in id order) cut into pieces, as (weight, start, end): the
    /// first piece holds as many as fit beside the baseline within the budget, then each later
    /// piece as many as fit beside its build. When not even one control fits beside the baseline,
    /// the first piece is the baseline alone and holds none; every other piece holds at least one
    /// control, so a control that alone overruns the budget gets a piece of its own.
    pub fn pieces(&self, p: &str, ids: &[String]) -> Vec<(f64, usize, usize)> {
        let room = self.budget - self.setup;
        let mut out = Vec::new();
        let mut start = 0;
        let baseline = self.of(p).0;
        let seen = self.seen.contains(p);
        let alone = !seen
            && ids
                .first()
                .is_some_and(|id| baseline + self.control(p, id) > room);
        if alone {
            out.push((baseline, 0, 0));
        }
        while start < ids.len() {
            let later = start > 0 || alone || seen;
            let mut weight = if later { self.build(p) } else { baseline };
            let mut end = start;
            while end < ids.len() {
                let c = self.control(p, &ids[end]);
                if end > start && weight + c > room {
                    break;
                }
                weight += c;
                end += 1;
            }
            out.push((weight, start, end));
            start = end;
        }
        out
    }
}

/// The planted controls split into shards ([`shard_plan`]).
#[derive(Debug, Clone, PartialEq)]
pub struct ShardPlan {
    /// Each control's shard, by its id.
    pub shard_of: std::collections::BTreeMap<String, usize>,
    /// The shard that verifies each package clean (its baseline), by the package's name: it holds
    /// the first piece.
    pub baseline_of: std::collections::BTreeMap<String, usize>,
    /// Each shard's predicted seconds.
    pub load: Vec<f64>,
    /// How many pieces each shard holds.
    pub pieces: Vec<usize>,
}

impl ShardPlan {
    /// Every shard is predicted within the budget, but for one whose only piece overruns it alone.
    pub fn fits(&self, costs: &ControlCosts) -> bool {
        fits(&self.load, &self.pieces, costs.budget)
    }

    /// The packages whose baseline shard `shard` runs.
    pub fn baselines(&self, shard: usize) -> std::collections::BTreeSet<String> {
        self.baseline_of
            .iter()
            .filter(|(_, k)| **k == shard)
            .map(|(p, _)| p.clone())
            .collect()
    }
}

/// [`ShardPlan::fits`], of the shards' seconds and how many pieces each holds.
fn fits(load: &[f64], pieces: &[usize], budget: f64) -> bool {
    load.iter()
        .zip(pieces)
        .all(|(load, pieces)| *load <= budget || *pieces <= 1)
}

/// A piece of a package: controls that one shard asks, behind the package's clean verification
/// (piece 0) or its build.
struct Piece {
    /// Its predicted seconds.
    weight: f64,
    package: String,
    index: usize,
    ids: Vec<String>,
}

/// The pieces dealt to `of` shards, each to the one with the least predicted time so far (ties: the
/// lower shard): each piece's shard, and the shards' seconds and numbers of pieces.
fn deal(pieces: &[Piece], of: usize, setup: f64) -> (Vec<usize>, Vec<f64>, Vec<usize>) {
    let (mut load, mut held) = (vec![setup; of], vec![0; of]);
    // The bits of numbers that are not negative stand in the numbers' own order.
    let mut least: std::collections::BinaryHeap<_> = (0..of)
        .map(|k| std::cmp::Reverse((setup.to_bits(), k)))
        .collect();
    let shard_of = pieces
        .iter()
        .map(|piece| {
            let k = least.pop().map_or(0, |std::cmp::Reverse((_, k))| k);
            load[k] += piece.weight;
            held[k] += 1;
            least.push(std::cmp::Reverse((load[k].to_bits(), k)));
            k
        })
        .collect();
    (shard_of, load, held)
}

/// **The planted controls split into `of` shards**, by measured cost ([`ControlCosts`]): every
/// control of `cargo verus-mutants list --json` grouped by its package; a package is cut into
/// pieces ([`ControlCosts::pieces`]: its controls in id order; the first piece pays the package's
/// baseline, so the package is verified clean once a run, and is that baseline alone when no
/// control fits beside it; each later piece pays only its build); the controls that share a Verus
/// run (`turn`), but for those that the table asks `apart`, are later pieces of at most
/// [`TOGETHER_MOST`], each of which takes [`TOGETHER`] times its slowest control; each of those is
/// a later piece of its own (in a list that shares no run they are as any other); each piece weighs
/// that plus its controls' time, and pieces go heaviest first (ties by package, then piece) into
/// the shard with the least predicted time so far (ties: the lower shard). Every control is in
/// exactly one shard, so is every package's baseline, and the split is the same on every host.
///
/// # Errors
/// The output is not a JSON array of objects with a string `id`, or `of` is 0.
pub fn shard_plan(list_json: &str, of: usize, costs: &ControlCosts) -> Result<ShardPlan, String> {
    if of == 0 {
        return Err("a shard plan needs at least one shard".into());
    }
    let pieces = cut_pieces(list_json, costs)?;
    let (shards, load, held) = deal(&pieces, of, costs.setup);
    let mut plan = ShardPlan {
        shard_of: std::collections::BTreeMap::new(),
        baseline_of: std::collections::BTreeMap::new(),
        load,
        pieces: held,
    };
    for (piece, k) in pieces.into_iter().zip(shards) {
        plan.shard_of
            .extend(piece.ids.into_iter().map(|id| (id, k)));
        if piece.index == 0 && !costs.seen.contains(&piece.package) {
            plan.baseline_of.insert(piece.package, k);
        }
    }
    Ok(plan)
}

/// The pieces that [`shard_plan`] deals out, heaviest first. They do not depend on the number of
/// shards, so a search for that number cuts them once.
fn cut_pieces(list_json: &str, costs: &ControlCosts) -> Result<Vec<Piece>, String> {
    let items: Vec<ControlItem> =
        serde_json::from_str(list_json).map_err(|e| format!("`verus-mutants list --json`: {e}"))?;
    // Of each package, the controls by the run that they share; `None`: those asked alone, there
    // though there be none, since the first piece is theirs.
    let mut by_package: std::collections::BTreeMap<
        String,
        std::collections::BTreeMap<Option<usize>, Vec<String>>,
    > = std::collections::BTreeMap::new();
    let mut apart: std::collections::BTreeMap<String, Vec<String>> =
        std::collections::BTreeMap::new();
    for item in items {
        let runs = by_package.entry(package_of(&item)).or_default();
        runs.entry(None).or_default();
        if item.turn.is_some() && costs.apart.contains(&item.id) {
            apart.entry(package_of(&item)).or_default().push(item.id);
        } else {
            runs.entry(item.turn).or_default().push(item.id);
        }
    }
    for ids in by_package
        .values_mut()
        .flat_map(|runs| runs.values_mut())
        .chain(apart.values_mut())
    {
        ids.sort();
    }
    let mut pieces: Vec<Piece> = Vec::new();
    for (package, runs) in &by_package {
        let mut cut: Vec<(f64, &[String])> = Vec::new();
        for (turn, ids) in runs {
            if turn.is_some() {
                cut.extend(ids.chunks(TOGETHER_MOST).map(|ids| {
                    let slowest = ids
                        .iter()
                        .map(|id| costs.control(package, id))
                        .fold(0.0, f64::max);
                    (costs.build(package) + TOGETHER * slowest, ids)
                }));
            } else if ids.is_empty() {
                if !costs.seen.contains(package) {
                    cut.push((costs.of(package).0, ids));
                }
            } else {
                cut.extend(
                    costs
                        .pieces(package, ids)
                        .into_iter()
                        .map(|(w, start, end)| (w, &ids[start..end])),
                );
            }
        }
        for id in apart.get(package).into_iter().flatten() {
            cut.push((
                costs.build(package) + costs.control(package, id),
                std::slice::from_ref(id),
            ));
        }
        pieces.extend(
            cut.into_iter()
                .enumerate()
                .map(|(index, (weight, ids))| Piece {
                    weight,
                    package: package.clone(),
                    index,
                    ids: ids.to_vec(),
                }),
        );
    }
    pieces.sort_by(|a, b| {
        b.weight
            .total_cmp(&a.weight)
            .then(a.package.cmp(&b.package))
            .then(a.index.cmp(&b.index))
    });
    Ok(pieces)
}

/// **How many planted shards**: the fewest, from the total predicted time over the budget up, whose
/// [`shard_plan`] fits ([`ShardPlan::fits`]: each shard within the cost table's budget, or one
/// piece that alone overruns it). A long piece does not raise what the other shards may hold: they
/// keep the budget's margin to the job's time limit. GitHub runs at most [`MATRIX_JOBS`] jobs from
/// one matrix and coral-mutants.yml has three planted matrices, so a plan needing more than
/// [`MAX_SHARDS`] is an error, never a silent drop of the shards past it.
///
/// # Errors
/// As [`shard_plan`], or the plan needs more than [`MAX_SHARDS`] shards.
pub fn shard_count(list_json: &str, costs: &ControlCosts) -> Result<usize, String> {
    let pieces = cut_pieces(list_json, costs)?;
    let room = (costs.budget - costs.setup).max(1.0);
    // With a shard for each piece every plan fits.
    let most = pieces.len().max(1);
    let work: f64 = pieces.iter().map(|piece| piece.weight).sum();
    let mut of = ((work / room).ceil() as usize).clamp(1, most);
    let enough = |of: usize| {
        let (_, load, held) = deal(&pieces, of, costs.setup);
        fits(&load, &held, costs.budget)
    };
    while of < most && !enough(of) {
        of += 1;
    }
    if of > MAX_SHARDS {
        return Err(format!(
            "the planted controls need {of} shards within the {:.0} s budget, more than the {MAX_SHARDS} jobs of \
             coral-mutants.yml's three planted matrices: shorten the controls or add a matrix",
            costs.budget
        ));
    }
    Ok(of)
}

/// The most that [`fitted`] lets a shard hold: two minutes less than the 10 at which its job is
/// cut.
pub const MOST_BUDGET: f64 = 480.0;

/// **The costs with the budget that this list is planned at**: the table's, or, where that needs
/// more shards than there are jobs ([`MAX_SHARDS`]), the first of 10 s, 20 s, .. more that does
/// not, up to [`MOST_BUDGET`]. A day's list, whose controls share runs, keeps the table's margin;
/// one that asks each control alone gives up as much of it as it must. The plan and each of its
/// shards ask this of the same list, so they cut it the same way.
///
/// # Errors
/// As [`shard_count`], at the largest budget.
pub fn fitted(list_json: &str, costs: &ControlCosts) -> Result<ControlCosts, String> {
    let mut costs = costs.clone();
    loop {
        match shard_count(list_json, &costs) {
            Ok(_) => return Ok(costs),
            Err(e) if costs.budget + 10.0 > MOST_BUDGET => return Err(e),
            Err(_) => costs.budget += 10.0,
        }
    }
}

/// The most jobs GitHub Actions runs from one matrix.
pub const MATRIX_JOBS: usize = 256;

/// The most planted shards: coral-mutants.yml's three planted matrices (`planted`, then `planted-2`
/// and `planted-3`).
pub const MAX_SHARDS: usize = 3 * MATRIX_JOBS;

/// **The ids of shard `shard` of `of`** ([`shard_plan`]).
///
/// # Errors
/// As [`shard_plan`]; `shard` past the plan is an error.
pub fn shard_ids(
    list_json: &str,
    shard: usize,
    of: usize,
    costs: &ControlCosts,
) -> Result<Vec<String>, String> {
    if shard >= of {
        return Err(format!("shard {shard} of {of} does not exist"));
    }
    Ok(shard_plan(list_json, of, costs)?
        .shard_of
        .into_iter()
        .filter(|(_, k)| *k == shard)
        .map(|(id, _)| id)
        .collect())
}

/// One `cargo verus-mutants run` of a shard ([`shard_commands`]).
#[derive(Debug, Clone, PartialEq)]
pub struct ShardCommand {
    /// Its controls.
    pub ids: Vec<String>,
    /// Whether it verifies their packages clean first; else it only builds them.
    pub first: bool,
    /// Whether the table asks them apart: such a command never runs with `--together`.
    pub apart: bool,
}

/// **The commands of a shard's controls `ids`**: those of a package that this shard verifies clean
/// (`with_baseline`), and those of a later piece. A control that the table asks `apart` gets a
/// command of its own kind, since beside `--together` it would join the others again; it verifies
/// its package clean only where no other command of the shard does. No command is empty, and each
/// control is in one.
pub fn shard_commands(
    ids: &[String],
    package_of: &std::collections::BTreeMap<String, String>,
    with_baseline: &std::collections::BTreeSet<String>,
    costs: &ControlCosts,
) -> Vec<ShardCommand> {
    let first = |id: &String| {
        package_of
            .get(id)
            .is_some_and(|p| with_baseline.contains(p))
    };
    let apart = |id: &String| costs.apart.contains(id);
    let verified: std::collections::BTreeSet<&String> = ids
        .iter()
        .filter(|id| first(id) && !apart(id))
        .filter_map(|id| package_of.get(id))
        .collect();
    let begins = |id: &String| {
        first(id) && !(apart(id) && package_of.get(id).is_some_and(|p| verified.contains(p)))
    };
    [(true, false), (true, true), (false, false), (false, true)]
        .into_iter()
        .map(|(f, a)| ShardCommand {
            ids: ids
                .iter()
                .filter(|id| begins(id) == f && apart(id) == a)
                .cloned()
                .collect(),
            first: f,
            apart: a,
        })
        .filter(|c| !c.ids.is_empty())
        .collect()
}

/// **The commands with no more than [`TOGETHER_MOST`] sharing controls each**: the tool puts all
/// that may share into one run, whatever pieces they were planned in. Those asked alone stay in the
/// first of a command's parts, and that one alone verifies the packages clean.
///
/// # Errors
/// The list is not a JSON array of objects with a string `id`.
pub fn split_shared(
    list_json: &str,
    commands: Vec<ShardCommand>,
) -> Result<Vec<ShardCommand>, String> {
    let items: Vec<ControlItem> =
        serde_json::from_str(list_json).map_err(|e| format!("`verus-mutants list --json`: {e}"))?;
    let sharing: std::collections::BTreeSet<String> = items
        .into_iter()
        .filter(|item| item.turn.is_some())
        .map(|item| item.id)
        .collect();
    let mut out = Vec::new();
    for command in commands {
        let (shared, alone): (Vec<String>, Vec<String>) = command
            .ids
            .iter()
            .cloned()
            .partition(|id| sharing.contains(id));
        if command.apart || shared.len() <= TOGETHER_MOST {
            out.push(command);
            continue;
        }
        for (n, some) in shared.chunks(TOGETHER_MOST).enumerate() {
            let own = if n == 0 { alone.clone() } else { Vec::new() };
            out.push(ShardCommand {
                ids: [own, some.to_vec()].concat(),
                first: command.first && n == 0,
                apart: false,
            });
        }
    }
    Ok(out)
}

/// **Whether any of `ids` shares a Verus run with others** in the list
/// (`cargo verus-mutants list --json --together`): the shard that holds them runs with
/// `--together`. Whether a run may plant several is decided once, by the list.
///
/// # Errors
/// The output is not a JSON array of objects with a string `id`.
pub fn shares(list_json: &str, ids: &[String]) -> Result<bool, String> {
    let items: Vec<ControlItem> =
        serde_json::from_str(list_json).map_err(|e| format!("`verus-mutants list --json`: {e}"))?;
    Ok(items
        .iter()
        .any(|item| item.turn.is_some() && ids.contains(&item.id)))
}

/// **Each listed control's package** (`cargo verus-mutants list --json`; an item without `package`
/// names it in its id, `PF-<package>.<name>`).
///
/// # Errors
/// The output is not a JSON array of objects with a string `id`.
pub fn control_packages(
    list_json: &str,
) -> Result<std::collections::BTreeMap<String, String>, String> {
    let items: Vec<ControlItem> =
        serde_json::from_str(list_json).map_err(|e| format!("`verus-mutants list --json`: {e}"))?;
    Ok(items
        .into_iter()
        .map(|item| (package_of(&item), item))
        .map(|(p, item)| (item.id, p))
        .collect())
}

/// The run `run` as one of the clean verification of `packages` alone, with no control: its `-p`
/// options name the packages the whole run is about, so they go.
pub fn baseline_only(run: &Invocation, packages: &[&String]) -> Invocation {
    let mut args = Vec::new();
    let mut given = run.args.iter();
    while let Some(a) = given.next() {
        if a == "-p" {
            given.next();
        } else {
            args.push(a.clone());
        }
    }
    args.push("--baseline-only".to_string());
    args.extend(
        packages
            .iter()
            .flat_map(|p| ["-p".to_string(), (*p).clone()]),
    );
    Invocation {
        program: run.program.clone(),
        args,
    }
}

/// A control's package: its `package` member, else the `<package>` of its id `PF-<package>.<name>`.
fn package_of(item: &ControlItem) -> String {
    item.package.clone().unwrap_or_else(|| {
        item.id
            .strip_prefix("PF-")
            .and_then(|r| r.split_once('.'))
            .map_or_else(|| item.id.clone(), |(p, _)| p.into())
    })
}

/// **A list made before is this commit's**: `list_json` names each control of `files`, the names of
/// the planted controls' files (one control a file, named after it), and no other. A list of
/// another commit would leave a control out of every shard.
///
/// # Errors
/// The list does not parse, names a control twice, or names others than `files`; each missing and
/// each extra one is named.
pub fn listed_here(list_json: &str, files: &[String]) -> Result<(), String> {
    let items: Vec<ControlItem> =
        serde_json::from_str(list_json).map_err(|e| format!("`verus-mutants list --json`: {e}"))?;
    let count = items.len();
    let listed: std::collections::BTreeSet<String> = items.into_iter().map(|i| i.id).collect();
    let here: std::collections::BTreeSet<String> = files
        .iter()
        .filter_map(|f| f.strip_suffix(".toml"))
        .map(str::to_string)
        .collect();
    if count == 0 || count != listed.len() {
        return Err(format!(
            "--listed: {count} controls, {} names",
            listed.len()
        ));
    }
    let named = |of: Vec<&String>| of.into_iter().cloned().collect::<Vec<_>>().join(" ");
    let (gone, extra) = (
        named(here.difference(&listed).collect()),
        named(listed.difference(&here).collect()),
    );
    if gone.is_empty() && extra.is_empty() {
        return Ok(());
    }
    Err(format!(
        "--listed is no list of this commit's config/planted-faults: not in it: [{gone}]; in it alone: [{extra}]"
    ))
}

/// A list of ci/planted_run.py (its other members are for its readers).
#[derive(serde::Deserialize)]
struct Asked {
    /// The controls to ask.
    left: Vec<ControlItem>,
    /// The packages whose clean code this run has to see verified, each with its expected seconds.
    clean: std::collections::BTreeMap<String, f64>,
    /// Each control in a shard of its own: a shard that held several was cut before.
    alone: bool,
    /// No Verus run of several: the one that these could share was stopped before, and would be
    /// again.
    #[serde(default)]
    apart: bool,
}

/// **Only the controls that `asked` names**: the list `list_json` without the others, and the costs
/// that a plan of them takes. A package that `asked` does not owe a clean verification had it
/// before, so none of its pieces pays it or runs it. The plan and each of its shards ask this of
/// the same two files.
///
/// # Errors
/// A file does not parse, `asked` names no control or one that the list has not, or owes a clean
/// verification to a package of which it names no control: no shard would run that.
pub fn only(
    list_json: &str,
    asked: &str,
    costs: &ControlCosts,
) -> Result<(String, ControlCosts), String> {
    let asked: Asked = serde_json::from_str(asked).map_err(|e| format!("--only: {e}"))?;
    let package_of = control_packages(list_json)?;
    let ids: std::collections::BTreeSet<String> =
        asked.left.into_iter().map(|item| item.id).collect();
    let strange: Vec<&String> = ids
        .iter()
        .filter(|id| !package_of.contains_key(*id))
        .collect();
    if ids.is_empty() || !strange.is_empty() {
        return Err(format!(
            "--only: {} controls, of which this commit's list has not {strange:?}",
            ids.len()
        ));
    }
    let packages: std::collections::BTreeSet<&String> =
        ids.iter().filter_map(|id| package_of.get(id)).collect();
    if let Some(p) = asked.clean.keys().find(|p| !packages.contains(p)) {
        return Err(format!(
            "--only: {p} is owed its clean verification and has no control here"
        ));
    }
    let mut costs = costs.clone();
    costs.seen = packages
        .into_iter()
        .filter(|p| !asked.clean.contains_key(*p))
        .cloned()
        .collect();
    if asked.alone {
        costs.budget = costs.setup;
    }
    if asked.alone || asked.apart {
        costs.apart.extend(ids.iter().cloned());
    }
    let items: Vec<serde_json::Value> =
        serde_json::from_str(list_json).map_err(|e| format!("`verus-mutants list --json`: {e}"))?;
    let kept: Vec<serde_json::Value> = items
        .into_iter()
        .filter(|item| item["id"].as_str().is_some_and(|id| ids.contains(id)))
        .collect();
    Ok((serde_json::Value::Array(kept).to_string(), costs))
}

/// **The shards `0..of` in the order that their jobs begin**: those that hold a control of `asked`
/// (a list of ci/planted_run.py) before all others, each group in its own order. A name that the
/// list has not says nothing here: the order leaves no shard out, whatever the file holds.
///
/// # Errors
/// As [`shard_plan`], or `asked` does not parse.
pub fn first(
    list_json: &str,
    of: usize,
    asked: &str,
    costs: &ControlCosts,
) -> Result<Vec<usize>, String> {
    let asked: Asked = serde_json::from_str(asked).map_err(|e| format!("--first: {e}"))?;
    let shard_of = shard_plan(list_json, of, costs)?.shard_of;
    let early: std::collections::BTreeSet<usize> = asked
        .left
        .iter()
        .filter_map(|item| shard_of.get(&item.id))
        .copied()
        .collect();
    let late = (0..of).filter(|k| !early.contains(k));
    Ok(early.iter().copied().chain(late).collect())
}

/// The number of controls in `cargo verus-mutants list --json` output.
///
/// # Errors
/// The output is not a JSON array of objects with a string `id`.
pub fn control_count(list_json: &str) -> Result<usize, String> {
    let items: Vec<ControlItem> =
        serde_json::from_str(list_json).map_err(|e| format!("`verus-mutants list --json`: {e}"))?;
    Ok(items.len())
}

/// **Every listed control is in exactly one of the `of` shards the matrix runs** (`run`: the shard
/// indexes the CI matrix holds): the union of those shards is the full list and no control is in
/// two. Returns one line per shard (controls, packages and baselines) for the log, or why the check
/// fails; a control missing from every shard fails it, and so does a package whose baseline no
/// shard run holds.
///
/// # Errors
/// The list does not parse, a shard index is out of range, or the shards do not cover the list
/// exactly once.
pub fn shard_cover(
    list_json: &str,
    of: usize,
    run: &[usize],
    costs: &ControlCosts,
) -> Result<Vec<String>, String> {
    if of == 0 {
        return Err("a shard plan needs at least one shard".into());
    }
    let items: Vec<ControlItem> =
        serde_json::from_str(list_json).map_err(|e| format!("`verus-mutants list --json`: {e}"))?;
    let listed: std::collections::BTreeSet<String> = items.into_iter().map(|i| i.id).collect();
    let mut seen: std::collections::BTreeMap<String, usize> = std::collections::BTreeMap::new();
    let mut lines = Vec::new();
    let plan = shard_plan(list_json, of, costs)?;
    for &k in run {
        if k >= of {
            return Err(format!("shard {k} is not one of 0..{of}"));
        }
        let ids: Vec<String> = plan
            .shard_of
            .iter()
            .filter(|(_, s)| **s == k)
            .map(|(id, _)| id.clone())
            .collect();
        let predicted = plan.load[k];
        let packages: std::collections::BTreeSet<&str> = ids
            .iter()
            .map(|id| {
                id.strip_prefix("PF-")
                    .and_then(|r| r.split_once('.'))
                    .map_or(id.as_str(), |(p, _)| p)
            })
            .collect();
        lines.push(format!(
            "shard {k}/{of}: {} controls in {} packages, {} baselines, predicted {predicted:.0} s of a {:.0} s budget",
            ids.len(),
            packages.len(),
            plan.baselines(k).len(),
            costs.budget
        ));
        for id in ids {
            *seen.entry(id).or_insert(0) += 1;
        }
    }
    let missing: Vec<&String> = listed
        .iter()
        .filter(|id| !seen.contains_key(id.as_str()))
        .collect();
    let twice: Vec<&String> = seen
        .iter()
        .filter(|(_, n)| **n > 1)
        .map(|(id, _)| id)
        .collect();
    if !missing.is_empty() || !twice.is_empty() {
        return Err(format!(
            "the shards do not cover the {} planted controls exactly once: {} in no shard {:?}, {} in two or more {:?}",
            listed.len(),
            missing.len(),
            missing.iter().take(10).collect::<Vec<_>>(),
            twice.len(),
            twice.iter().take(10).collect::<Vec<_>>()
        ));
    }
    let unverified: Vec<&String> = plan
        .baseline_of
        .iter()
        .filter(|(_, k)| !run.contains(k))
        .map(|(p, _)| p)
        .collect();
    if !unverified.is_empty() {
        return Err(format!(
            "no shard run verifies these packages clean: {unverified:?}"
        ));
    }
    lines.push(format!(
        "cover: the {} shards run hold all {} planted controls, each once",
        run.len(),
        listed.len()
    ));
    Ok(lines)
}

/// The action for `args`, the arguments after the program name. Cargo runs `cargo coral X` as
/// `cargo-coral coral X`, so a leading `coral` is skipped.
pub fn plan(args: &[String]) -> Result<CargoAction, UsageError> {
    let rest = match args.split_first() {
        Some((first, rest)) if first == "coral" => rest,
        _ => args,
    };
    let cli = match Cli::try_parse_from(
        std::iter::once("cargo-coral").chain(rest.iter().map(String::as_str)),
    ) {
        Ok(cli) => cli,
        Err(e) => {
            return match e.kind() {
                ErrorKind::DisplayHelp => Ok(CargoAction::Help),
                ErrorKind::DisplayVersion => Ok(CargoAction::Version),
                _ => Err(UsageError(e.to_string())),
            }
        }
    };
    let ws = cli.workspace;
    let manifest = file(&ws, "Cargo.toml");
    Ok(match cli.command {
        Command::Meanings { check } => CargoAction::Meanings { ws, check },
        Command::Renamed { base, old, new } => CargoAction::Renamed { ws, base, old, new },
        Command::Tcb {
            bin,
            features,
            json,
        } => CargoAction::Tcb(tcb::TcbOpts {
            ws,
            bin,
            features,
            json,
        }),
        Command::Lint => CargoAction::Run(vec![
            run(
                "cargo",
                &[
                    "strata",
                    "check",
                    "--manifest-path",
                    &manifest,
                    "--config",
                    &file(&ws, "strata.toml"),
                ],
                &[],
            ),
            run(
                "verus-lint-ast",
                &[
                    "--config",
                    &file(&ws, "verus-lint.toml"),
                    "--workspace",
                    &ws,
                ],
                &[],
            ),
        ]),
        Command::Mutate(m) => mutate(&ws, m)?,
        Command::Cost {
            package,
            seeds,
            top,
            base,
            explained,
            verus_args,
        } => {
            if verus_args.iter().any(|a| a.contains("smt.random_seed")) {
                return Err(UsageError(
                    "error: cost sets the seed itself; use --seeds, not smt.random_seed"
                        .to_string(),
                ));
            }
            CargoAction::Cost(cost::CostOpts {
                manifest: file(&ws, "Cargo.toml"),
                package,
                seeds,
                top,
                verus_args,
                target_dir: None,
                base,
                explained,
            })
        }
        Command::CostGate {
            packages,
            results,
            cache,
            verus,
            base,
            record,
            explained,
            explained_earlier,
            sweep,
            line,
        } => {
            if base.is_none() && record.is_none() {
                return Err(UsageError(
                    "error: cost-gate needs --base REV, --record REV, or both".to_string(),
                ));
            }
            if !(explained.is_empty() && explained_earlier.is_empty()) && base.is_none() {
                return Err(UsageError(
                    "error: --explained needs --base REV".to_string(),
                ));
            }
            CargoAction::CostGate(cost_gate::GateOpts {
                manifest: file(&ws, "Cargo.toml"),
                packages,
                results,
                cache,
                verus,
                base,
                record,
                explained,
                explained_earlier,
                sweep,
                line,
            })
        }
    })
}
