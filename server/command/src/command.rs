//! The `serve` and `pin` commands of the `coral` binary. The startup order is written here and
//! nowhere else: what happens between the command line and the first request. A target hands over
//! an [`ServeTarget`]. It makes choices only (devices, kernels, plan settings) and prints nothing
//! itself: it gives its lines to [`Say`].
use crate::behind_ready;
use crate::open_files;
use crate::output::{Lines, Output};
use crate::pins::{FileRead, HashOf, hex, pin, Pinned, TableFile, PINS};
use crate::unverified::{
    check_outside_plugins, test_build, Open, OutsidePlugin, PluginKind, Premises, PREMISES,
};
use coral_frontend_traits::{Listen, StopSignal, Stopped};
use std::convert::Infallible;
use std::io;
use std::path::Path;

/// The exit code after a clean stop.
pub const CLEAN: i32 = 0;
/// The exit code when nothing was served: a wrong command line, or a refusal.
pub const REFUSED: i32 = 2;
/// The exit code when the session stopped while serving.
pub const STOPPED: i32 = 3;
/// The exit code when the devices did not come to rest, whether it served before or not: work may
/// still run on them. [`end`] then ends the process without running the exit code of the libraries
/// it loaded.
pub const NOT_AT_REST: i32 = 4;

/// The usage of a build that takes `flag`.
fn usage(flag: Option<&str>) -> String {
    let flag = flag.map_or(String::new(), |flag| format!(" [{flag}]"));
    format!("usage: coral serve <target> <dir> <address>{flag} [--<option> <value>]... | coral pin <target> <dir>")
}

/// Prints one line. The banner always comes first. A line may be said from another thread, so that
/// news of a running server does not wait for its end. During startup the call returns once the
/// line is written; while the server serves it never waits for whoever reads the output
/// ([`Output`]).
pub type Say<'a> = dyn FnMut(&str) + Send + 'a;

/// A target that `coral serve` can serve: how its devices open, and what still stands between it
/// and being served.
pub trait ServeTarget: Sync {
    /// The name the command line selects the target by.
    fn name(&self) -> &'static str;
    /// Every stand-in of this target's build, the code that runs in place of a verified piece, and
    /// what else it lacks, one line each. A server for a trial alone has such a line.
    fn stand_ins(&self) -> &'static [&'static str];
    /// The registered ids of the decode rules that the target serves, each the one that its
    /// frontend looks for. An open premise about another rule does not keep the target from being
    /// served. A target without an id here is never served. An opened session with a rule that is
    /// not named here is refused, whether its frontend serves that rule or not
    /// ([`OpenedServer::rules`]).
    ///
    /// **This is where a target registers a rule of its own**, from a crate that this one has never
    /// seen: by the id that the rule's type registers (`Named::id_exec` of coral-plan-ir).
    /// Nothing in this crate changes for it. Its id must not begin with `coral/`: that prefix is
    /// for the rules of this repository, and an unknown id with it is refused.
    ///
    /// The ledger speaks only of the rules of `std/decode`, so a premise about one of them does not
    /// hold such a target back, and no premise says what the outside rule itself leaves open. The
    /// target must list that with [`ServeTarget::stand_ins`]; nothing here can see that it is
    /// missing. A server that is not started for tests names the outside rule in a line of its
    /// banner.
    fn rules(&self) -> Vec<&'static str>;
    /// Outside operator (`OpSpec`) and rewrite law (`LawSpec`) plugins that this target's plans
    /// bring in from outside this repository (`policy.ops`, `policy.laws`, and `policy.parts`).
    /// Every id must not begin with `coral/`. Without a matching builder-declared stamp
    /// (`CORAL_VERUS_STAMPS`), `coral serve` refuses the target before touching devices. Any
    /// non-built-in operator or law found in the opened session's plans that is not declared here
    /// is refused and closed ([`OpenedServer::outside_plugins`]). Outside codecs (`policy.codecs`)
    /// are not covered by this check.
    fn outside_plugins(&self) -> Vec<OutsidePlugin<'_>> {
        vec![]
    }
    /// The options the target takes, `--` included; each takes one value.
    fn options(&self) -> Vec<&'static str>;
    /// The options without a value, `--` included. Given, one has the value "" in [`Options`]. An
    /// option is a word of the command line and nothing else: no variable and no file gives one.
    fn flags(&self) -> Vec<&'static str> {
        vec![]
    }
    /// What a start with these options says before all else, the banner included. The error says
    /// why such a start is refused. It is asked before any file of the start is read.
    fn first_line(&self, _options: &Options<'_>) -> Result<Option<String>, String> {
        Ok(None)
    }
    /// What the environment switched on for this start, one line each, printed after the banner.
    /// What is off is not listed.
    fn switches(&self) -> Vec<String>;
    /// Looks for the devices, before any file is read. The error says why there is none.
    fn find_device(&self, options: &Options<'_>, say: &mut Say<'_>) -> Result<(), String>;
    /// The SHA-256 of the pins file, which names the checkpoint: the serving root's, which is
    /// proved.
    fn sha256(&self) -> HashOf;
    /// The digest that the pins are checked with: the serving root's, which is proved.
    fn file_digest(&self) -> HashOf;
    /// The files that the target writes into `dir` before it is pinned, such as the rotary table.
    fn tables(&self, dir: &Path) -> Result<Vec<TableFile>, String>;
    /// Opens the devices and the session over the pinned checkpoint. The error says which check
    /// failed and why, and whether the devices came to rest.
    fn open(
        &self,
        checkpoint: &Pinned,
        options: &Options<'_>,
        say: &mut Say<'_>,
    ) -> Result<Box<dyn OpenedServer>, NotServed>;
}

/// Gives back a piece of memory at each call. `false`: none was left.
pub type GiveBack = Box<dyn FnMut() -> bool + Send>;

/// An opened server that has not served yet.
pub trait OpenedServer {
    /// The registered id of each decode rule in the opened session's table, which includes the one
    /// that its frontend serves. A request names its rule by the position in that table, so any of
    /// them could run.
    fn rules(&self) -> Vec<&str>;
    /// Non-built-in operator and rewrite law plugin ids (including any unknown `coral/` ids)
    /// present in the opened session's plans (`policy.ops`, `policy.laws`, and `policy.parts`).
    /// Any id here that is not a built-in operator or law of this repository and not declared in
    /// [`ServeTarget::outside_plugins`] causes startup to refuse and close the session before
    /// listening. Outside codecs (`policy.codecs`) are not covered by this check.
    fn outside_plugins(&self) -> Vec<(PluginKind, &str)>;
    /// Closes it without serving, because of `why`. The answer gives that reason, then what went
    /// wrong at the close, and says whether the devices came to rest.
    fn refuse(self: Box<Self>, why: String) -> NotServed;
    /// What gives back the memory that the start is done with and the host still holds, such as the
    /// checkpoint's files. Whoever serves calls it beside the first requests. A second call gives
    /// nothing.
    fn spent(&mut self) -> GiveBack {
        Box::new(|| false)
    }
    /// Serves at `at` until told to stop.
    fn serve(self: Box<Self>, at: Listen, say: &mut Say<'_>) -> Result<Stopped, NotServed>;
    /// [`OpenedServer::serve`], which calls `stopped` once when serving ended without a fault: the
    /// command says its closing line there, and calls nothing but this. A server whose close takes
    /// long calls it as soon as nothing is served any more, or whoever told it to stop takes it for
    /// hung. The result still says how the close went. As given here it is called after the close.
    fn serve_telling(
        self: Box<Self>,
        at: Listen,
        say: &mut Say<'_>,
        stopped: &mut dyn FnMut(&Stopped, &mut Say<'_>),
    ) -> Result<Stopped, NotServed> {
        let why = self.serve(at, say)?;
        stopped(&why, say);
        Ok(why)
    }
}

/// Why an opened server does not serve, or stopped.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum NotServed {
    /// It never served: its address is taken, for example.
    Refused(String),
    /// The session stopped while it served.
    Stopped(String),
    /// Either of the two, and the devices did not come to rest when they were closed.
    NotAtRest(String),
}

impl From<String> for NotServed {
    fn from(why: String) -> Self {
        NotServed::Refused(why)
    }
}

impl From<&str> for NotServed {
    fn from(why: &str) -> Self {
        NotServed::Refused(why.to_string())
    }
}

/// The options given to a target, each at most once. The default is none.
#[derive(Default)]
pub struct Options<'a>(Vec<(&'a str, &'a str)>);

impl Options<'_> {
    /// The value of option `name` (`--` included), if it was given.
    pub fn get(&self, name: &str) -> Option<&str> {
        self.0.iter().find(|(n, _)| *n == name).map(|(_, v)| *v)
    }
}

/// Runs `serve` or `pin` from `args` (without the program name) on `targets` and returns the exit
/// code. Any other command is a wrong command line: it prints the usage. The error is a failed
/// write to `out`.
pub fn run(args: &[String], targets: &[&dyn ServeTarget], out: &mut dyn Output) -> io::Result<i32> {
    let test_build = test_build();
    run_with_premises(
        args,
        targets,
        Premises {
            test_build: &test_build,
            ..PREMISES
        },
        open_files::look,
        out,
    )
}

/// [`run`] for the program that serves. Once the server is ready and has given back the
/// checkpoint's files, `hints.keep_resident` asks to keep the whole process in host memory. A line
/// says whether it is kept or why not; it serves either way. This is a call of its own so that a
/// test need not ask it for its own process.
pub fn run_resident(
    args: &[String],
    targets: &[&dyn ServeTarget],
    hints: HostHints,
    out: &mut dyn Output,
) -> io::Result<i32> {
    let test_build = test_build();
    let premises = Premises {
        test_build: &test_build,
        ..PREMISES
    };
    run_with_process(
        args,
        targets,
        premises,
        Process {
            files: open_files::look,
            keep_resident: Some(hints.keep_resident),
            drop_page_cache: hints.drop_page_cache,
        },
        out,
    )
}

/// [`run`] as a build without the feature `unverified-test-build` does it: the flag is unknown. In
/// such a build the two are the same; in a build with the feature a test can compare both on one
/// target.
pub fn run_without_flag(
    args: &[String],
    targets: &[&dyn ServeTarget],
    out: &mut dyn Output,
) -> io::Result<i32> {
    let test_build = crate::unverified::without_flag();
    run_with_premises(
        args,
        targets,
        Premises {
            test_build: &test_build,
            flag: None,
            ..PREMISES
        },
        open_files::look,
        out,
    )
}

/// [`run_without_flag`] for a program over the fake driver, which also ignores that driver's own
/// test mark: such a start must pass every check that a served one must. Only a build with the fake
/// driver has this call, and such a build is never served (`tools/served_build_guard.sh`).
#[cfg(coral_fake_driver)]
pub fn run_as_served(
    args: &[String],
    targets: &[&dyn ServeTarget],
    out: &mut dyn Output,
) -> io::Result<i32> {
    let marks = crate::unverified::without_flag();
    let test_build: Vec<_> = marks
        .into_iter()
        .filter(|mark| !crate::unverified::FAKES_DEVICES.contains(mark))
        .collect();
    run_with_premises(
        args,
        targets,
        Premises {
            test_build: &test_build,
            flag: None,
            ..PREMISES
        },
        open_files::look,
        out,
    )
}

/// What the limit on open files allows: a line to print, nothing, or why the server cannot serve.
pub(crate) type LookAtFiles = fn() -> Result<Option<String>, String>;

/// Asks the machine to keep in host memory what the process has mapped now. The error says why it
/// is not kept.
pub type KeepInMemory = fn() -> Result<(), String>;

/// What the program that serves asks of its machine. Each is only a hint; nothing proved rests on
/// it.
#[derive(Clone, Copy)]
pub struct HostHints {
    /// Called once, when the server is ready and has given back what its start was done with.
    pub keep_resident: KeepInMemory,
    /// Called with each weight file of the checkpoint, once it was read whole.
    pub drop_page_cache: FileRead,
}

/// What a start asks of its own process.
#[derive(Clone, Copy)]
pub(crate) struct Process {
    pub(crate) files: LookAtFiles,
    pub(crate) keep_resident: Option<KeepInMemory>,
    pub(crate) drop_page_cache: FileRead,
}

/// [`run`] with the premises and the check of the open files given, and nothing asked of the
/// machine. Only the crate's tests give premises other than this build's.
pub(crate) fn run_with_premises(
    args: &[String],
    targets: &[&dyn ServeTarget],
    premises: Premises<'_>,
    files: LookAtFiles,
    out: &mut dyn Output,
) -> io::Result<i32> {
    run_with_process(
        args,
        targets,
        premises,
        Process {
            files,
            keep_resident: None,
            drop_page_cache: |_| (),
        },
        out,
    )
}

/// [`run_with_premises`] with everything that a start asks of its process.
pub(crate) fn run_with_process(
    args: &[String],
    targets: &[&dyn ServeTarget],
    premises: Premises<'_>,
    process: Process,
    out: &mut dyn Output,
) -> io::Result<i32> {
    let mut out = Lines::to(out);
    let code = run_command(args, targets, premises, process, &mut out)?;
    match (out.end(), code) {
        // Whoever ends the process has to know this, even when it cannot be printed.
        (_, NOT_AT_REST) => Ok(NOT_AT_REST),
        (written, code) => written.map(|()| code),
    }
}

/// **Ends the process with `code`, which [`run`] returned.** Normally by `exit`, as every program
/// ends. After [`NOT_AT_REST`] by `at_once`, which runs no exit code: a vendor library's exit code
/// may wait for the device for ever. Nothing is lost: every line was written as it was said, and
/// the session has flushed its log and let its clients read the ends of their streams.
pub fn end(code: i32, at_once: impl FnOnce(i32) -> Infallible) -> ! {
    if code == NOT_AT_REST {
        match at_once(code) {}
    }
    std::process::exit(code)
}

/// [`run_with_process`] with its lines given to `out`.
fn run_command(
    args: &[String],
    targets: &[&dyn ServeTarget],
    premises: Premises<'_>,
    process: Process,
    out: &mut Lines<'_>,
) -> io::Result<i32> {
    let arguments: Vec<&str> = args.iter().map(String::as_str).collect();
    let (command, name) = match arguments.as_slice() {
        ["serve", t, _, _, ..] | ["pin", t, _] => (arguments[0], *t),
        _ => {
            out.say(&usage(premises.flag))?;
            return Ok(REFUSED);
        }
    };
    let Some(target) = targets.iter().copied().find(|t| t.name() == name) else {
        let names: Vec<&str> = targets.iter().map(|t| t.name()).collect();
        out.say(&format!(
            "unknown target `{name}`; targets: [{}]",
            names.join(", ")
        ))?;
        return Ok(REFUSED);
    };
    let dir = Path::new(arguments[2]);
    let done = match command {
        "serve" => {
            let rules = target.rules();
            let outside_plugins = target.outside_plugins();
            let open = Open {
                stand_ins: target.stand_ins(),
                premises,
                rules: &rules,
                outside_plugins: &outside_plugins,
            };
            serve(
                target,
                dir,
                arguments[3],
                &arguments[4..],
                open,
                process,
                out,
            )
        }
        _ => target
            .tables(dir)
            .and_then(|t| pin(t, dir, target.file_digest()))
            .map_err(Ended::Refused),
    };
    match done {
        Ok(lines) => lines
            .lines()
            .try_for_each(|line| out.say(line))
            .map(|()| CLEAN),
        Err(Ended::Refused(why)) => out
            .say(&format!("coral {command} {name}: refused: {why}"))
            .map(|()| REFUSED),
        Err(Ended::Stopped(why)) => out
            .say(&format!("the session stopped: {why}"))
            .map(|()| STOPPED),
        Err(Ended::NotAtRest(why)) => {
            // The exit code says it too, in case the line cannot be written.
            let _written = out.say(&format!("the devices did not come to rest: {why}"));
            Ok(NOT_AT_REST)
        }
        Err(Ended::Unwritten(e)) => Err(e),
    }
}

/// How a command failed.
enum Ended {
    /// Before anything was served.
    Refused(String),
    /// While serving.
    Stopped(String),
    /// Before or while serving, and the devices did not come to rest.
    NotAtRest(String),
    /// A line could not be written.
    Unwritten(io::Error),
}

impl From<NotServed> for Ended {
    fn from(why: NotServed) -> Ended {
        match why {
            NotServed::Refused(why) => Ended::Refused(why),
            NotServed::Stopped(why) => Ended::Stopped(why),
            NotServed::NotAtRest(why) => Ended::NotAtRest(why),
        }
    }
}

impl From<io::Error> for Ended {
    fn from(e: io::Error) -> Ended {
        Ended::Unwritten(e)
    }
}

/// The startup order: the command line, whether this build may serve, the banner with the target's
/// switches, the limit on open files, the devices, the pins file, the target's startup, and
/// serving, with what is left to do beside it.
fn serve(
    target: &dyn ServeTarget,
    dir: &Path,
    address: &str,
    rest: &[&str],
    open: Open<'_>,
    process: Process,
    out: &mut Lines<'_>,
) -> Result<String, Ended> {
    let at = listen(address).map_err(Ended::Refused)?;
    let (for_tests, options) =
        options(rest, open.premises.flag, &target.options(), &target.flags())
            .map_err(Ended::Refused)?;
    if open.never() || (!open.is_empty() && !for_tests) {
        return Err(Ended::Refused(open.refusal()));
    }
    if let Some(line) = target.first_line(&options).map_err(Ended::Refused)? {
        out.say(&line)?;
    }
    for line in open.banner(for_tests).into_iter().chain(target.switches()) {
        out.say(&line)?;
    }
    if let Some(line) = (process.files)().map_err(Ended::Refused)? {
        out.say(&line)?;
    }
    out.of(|say| target.find_device(&options, say))?
        .map_err(Ended::Refused)?;
    let mut checkpoint =
        Pinned::read(dir, target.sha256(), target.file_digest()).map_err(Ended::Refused)?;
    checkpoint.drop_page_cache = process.drop_page_cache;
    let digest = hex(&checkpoint.digest);
    out.say(&format!(
        "serving {} ({PINS} sha256 {digest}): the weights are the files it lists",
        dir.display()
    ))?;
    let (opened, written) = out.during(|say| target.open(&checkpoint, &options, say));
    let opened = match (opened, &written) {
        // Closed here and not by its drop, which could not report devices that did not come to
        // rest.
        (Ok(ready), Err(e)) => {
            Err(ready.refuse(format!("a line of startup could not be written: {e}")))
        }
        (opened, _) => opened,
    };
    let ready = said(opened, written)?;
    // The target's own list of rules decided which premises hold it back, so its session may have
    // no rule beyond that list.
    let why = unnamed(&ready.rules(), open.rules);
    if let Some(why) = why {
        return Err(ready.refuse(why).into());
    }
    let why = check_outside_plugins(
        &ready.outside_plugins(),
        open.outside_plugins,
        open.premises.ops,
        open.premises.laws,
    );
    if let Some(why) = why {
        return Err(ready.refuse(why).into());
    }
    // From here on a stop signal is handled by the server, so an output that nobody reads must not
    // block the shutdown.
    out.apart();
    let (stopped, written) =
        out.during(|say| behind_ready::serve(ready, at, process.keep_resident, say));
    said(stopped, written)?;
    // The closing line was said when serving ended.
    Ok(String::new())
}

/// What a start prints about `done`, the result of asking to keep the process in host memory.
pub(crate) fn kept(done: Result<(), String>) -> String {
    match done {
        Ok(()) => "the process stays in the host's memory: none of it is swapped out".to_string(),
        Err(why) => format!(
            "the process may be swapped out in part, and a GPU that reaches such a part stands until it is back: {why}"
        ),
    }
}

/// Why a session with the rules `held` is not served for a target that names `rules`: it has none,
/// or one that the target does not name. `None`: it may be served.
fn unnamed(held: &[&str], rules: &[&str]) -> Option<String> {
    let other: Vec<&str> = held
        .iter()
        .filter(|rule| !rules.contains(rule))
        .copied()
        .collect();
    match (held, &other[..]) {
        ([], _) => Some("the opened session has no decode rule".to_string()),
        (_, []) => None,
        _ => Some(format!(
            "the opened session has the decode rule {}, and the target names [{}]",
            other.join(", "),
            rules.join(", ")
        )),
    }
}

/// The result of a step, given what it returned (`done`) and whether its lines were written. A line
/// that could not be written ends the command, except when the devices did not come to rest: that
/// is reported first, since the way the process ends depends on it. If a line was lost, a session
/// in `done` is dropped, so the caller must close it before.
fn said<T>(done: Result<T, NotServed>, written: io::Result<()>) -> Result<T, Ended> {
    match done {
        Err(NotServed::NotAtRest(why)) => Err(Ended::NotAtRest(why)),
        done => {
            written?;
            Ok(done?)
        }
    }
}

/// The line printed when serving stops, by why the frontend stopped.
pub(crate) fn closing_line(why: &Stopped) -> String {
    match why {
        Stopped::Signal(StopSignal::Terminate) => {
            "coral-server: received SIGTERM, closing".to_string()
        }
        Stopped::Signal(StopSignal::Interrupt) => {
            "coral-server: received SIGINT, closing".to_string()
        }
        Stopped::Finished => "coral-server: nothing more to serve, closing".to_string(),
    }
}

/// Whether `flag` is in `rest`, and the target's options. Refused: a word that is neither the flag
/// nor in `known` or `flags`, an option of `known` without a value (a word that starts with `--` is
/// not a value), and anything given twice.
fn options<'a>(
    rest: &[&'a str],
    flag: Option<&str>,
    known: &[&str],
    flags: &[&str],
) -> Result<(bool, Options<'a>), String> {
    let (mut for_tests, mut found, mut arguments) =
        (false, Options(Vec::new()), rest.iter().copied());
    while let Some(argument) = arguments.next() {
        if flag == Some(argument) {
            if for_tests {
                return Err(format!("{argument}: given twice"));
            }
            for_tests = true;
        } else if flags.contains(&argument) {
            if found.get(argument).is_some() {
                return Err(format!("{argument}: given twice"));
            }
            found.0.push((argument, ""));
        } else if known.contains(&argument) {
            let value = arguments
                .next()
                .filter(|v| !v.starts_with("--"))
                .ok_or_else(|| format!("{argument}: no value"))?;
            if found.get(argument).is_some() {
                return Err(format!("{argument}: given twice"));
            }
            found.0.push((argument, value));
        } else {
            return Err(format!(
                "unknown option `{argument}`; options: [{}]",
                [flag.as_slice(), known, flags].concat().join(", ")
            ));
        }
    }
    Ok((for_tests, found))
}

/// `a.b.c.d:port`.
fn listen(address: &str) -> Result<Listen, String> {
    let digits = |s: &str| !s.is_empty() && s.bytes().all(|c| c.is_ascii_digit());
    let parsed = || {
        let (host, port) = address.rsplit_once(':')?;
        let bytes: Vec<u8> = host
            .split('.')
            .map(|b| b.parse().ok().filter(|_| digits(b)))
            .collect::<Option<_>>()?;
        Some(Listen {
            host: bytes.try_into().ok()?,
            port: port.parse().ok().filter(|_| digits(port))?,
        })
    };
    parsed().ok_or_else(|| format!("address `{address}` is not <IPv4>:<port>"))
}
