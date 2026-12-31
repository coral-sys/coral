//! **What the host costs a step, as a table** ([`table`]): a server on the fake H100, which takes
//! its time for each step, and clients beside it. The fake says what the server did between two
//! steps (`coral_ffi_fakes::host_time`), so the server has no line for this. By hand, never in a
//! suite: `RUSTFLAGS="--cfg coral_fake_driver" cargo test --release -p coral-fake-driver --features
//! only-by-run-sh --test fake_serve_h100 -- --host-table [steady:8 | long:1 | busy:40 ..]`.
//!
//! Two trees are compared only in one job on one host, by turns. Numbers of two hosts, or of a host
//! that others work on, say nothing beside each other.
use crate::busy_load::{busy, kinds, Kind};
use crate::fake_server::{ask, Running};
use coral_ffi_fakes::host_time::{begin, steps, Step};
use std::io::Error;
use std::time::Duration;

/// How long a step takes on the fake GPU, in microseconds: the server reads it here, and without it
/// the fake takes no time.
const STEP_US: &str = "CORAL_HOST_STEP_US";
/// What stands before the numbers in the line of [`told`].
const HEAD: &str = "between the steps: ";

/// In the server: the fake takes its time from now on, if this start was asked to.
pub fn watch() {
    if let Some(us) = std::env::var(STEP_US).ok().and_then(|us| us.parse().ok()) {
        begin(Duration::from_micros(us), crate::heap_at_steps::asked);
    }
}

/// In the server, at its end: the numbers of all steps, on one line. `None`: it was not asked for
/// them.
pub fn told() -> Option<String> {
    std::env::var_os(STEP_US)?;
    let one = |s: &Step| {
        format!(
            "{},{},{},{},{},{}",
            s.first.as_nanos(),
            s.graph.as_nanos(),
            s.whole.as_nanos(),
            s.worked.as_nanos(),
            s.asked,
            s.calls
        )
    };
    Some(format!(
        "{HEAD}{}",
        steps().iter().map(one).collect::<Vec<_>>().join(" ")
    ))
}

/// The numbers of one step: microseconds, but for the last two.
type Row = [f64; 6];

/// The numbers in what a server printed, a row for each step but the first.
fn read(written: &str) -> Result<Vec<Row>, Error> {
    let line = written
        .lines()
        .find_map(|l| l.strip_prefix(HEAD))
        .ok_or(Error::other("no numbers"))?;
    let one = |s: &str| -> Result<Row, Error> {
        let n: Vec<f64> = s
            .split(',')
            .map(|x| x.parse().map_err(Error::other))
            .collect::<Result<_, _>>()?;
        let [first, graph, whole, worked, asked, calls] = n[..] else {
            return Err(Error::other(s.to_string()));
        };
        Ok([
            first / 1e3,
            graph / 1e3,
            whole / 1e3,
            worked / 1e3,
            asked,
            calls,
        ])
    };
    line.split(' ').filter(|s| !s.is_empty()).map(one).collect()
}

/// Starts this program as a server with these variables.
type Start = fn(&[(&str, &str)]) -> Result<Running, Error>;

/// **No step is shorter than the fake GPU's**: a server that did not wait for it would launch into
/// work that still runs, and the GPU would never stand idle in the table. 40 tokens, on a GPU that
/// takes 2 ms for each.
///
/// # Errors
/// A server that does not start or answer, or one that did not wait.
pub fn waits(start: Start) -> Result<(), Error> {
    let running = start(&[(STEP_US, "2000")])?;
    let body = r#"{"prompt":[1,2,3],"max_tokens":40,"temperature":0,"ignore_eos":true}"#;
    let got = ask(&running.at, body)?;
    let (last, code, written) = running.stop()?;
    let rows = read(&written)?;
    let [_, idle, whole, _, _, calls] = rows.iter().fold([f64::MAX; 6], |a, b| {
        std::array::from_fn(|i| a[i].min(b[i]))
    });
    match got.starts_with("HTTP/1.1 200") && code == Some(0) {
        _ if rows.len() < 39 => Err(Error::other(format!("{} steps: {last}", rows.len()))),
        true if whole >= 2000.0 && idle > 0.0 && calls >= 1.0 => Ok(()),
        _ => Err(Error::other(format!(
            "{code:?}, the shortest step {whole} us, idle {idle} us: {got}"
        ))),
    }
}

/// How many requests a record has.
fn requests(rec: &str) -> usize {
    rec.split(' ').skip(3).count()
}

/// Prints one line of the table: of each number the middle, the mean and the 99th of a hundred.
fn say(load: &str, clients: usize, kind: &str, rows: &[Row]) {
    let mut line = format!("| {load} | {clients} | {kind} | {} |", rows.len());
    for i in 0..6 {
        let mut of: Vec<f64> = rows.iter().map(|r| r[i]).collect();
        of.sort_by(f64::total_cmp);
        let at = |hundredths: usize| {
            of.get((of.len().saturating_sub(1) * hundredths + 50) / 100)
                .copied()
                .unwrap_or_default()
        };
        let mean = of.iter().sum::<f64>() / of.len().max(1) as f64;
        line += &format!(" {:.1} / {mean:.1} / {:.1} |", at(50), at(99));
    }
    println!("{line}");
}

/// The loads of the table when none is named: 40 clients are more than the 32 request slots.
const LOADS: [&str; 7] = [
    "steady:1",
    "steady:8",
    "steady:32",
    "long:1",
    "busy:1",
    "busy:8",
    "busy:40",
];

/// Prints the table for the loads in `tokens`, or for [`LOADS`]: `steady:8` is eight clients that
/// ask at once and get 600 tokens each behind 600, `long:1` one after 30,000, `busy:40` the load of
/// `busy_load.rs`. A step of the fake GPU takes [`STEP_US`] microseconds, or 3,000; with 0 it is
/// over as it is launched.
///
/// # Errors
/// A load that is none, a server that does not start, a client that is not answered, numbers that
/// are not one for each step.
pub fn table(words: &[String], (page, pool): (u32, u64), start: Start) -> Result<(), Error> {
    let load = std::fs::read_to_string("/proc/loadavg").unwrap_or_default();
    let cores = std::thread::available_parallelism().map_or(0, usize::from);
    let step = std::env::var(STEP_US).unwrap_or_else(|_| "3000".into());
    println!(
        "{cores} processors, load {}, a step of the fake GPU takes {step} us",
        load.split(' ').take(3).collect::<Vec<_>>().join(" ")
    );
    println!("Of each number the middle / the mean / the 99th of a hundred. The kind is the later step's: what the host prepares.");
    println!("| load | clients | the next step has | how many | the GPU idle until the first call, us | until the step's launch, us | from launch to launch, us | the thread's work, us | heap requests | driver calls |");
    println!("|---|---|---|---|---|---|---|---|---|---|");
    let named: Vec<&str> = if words.is_empty() {
        LOADS.to_vec()
    } else {
        words.iter().map(String::as_str).collect()
    };
    for of in named {
        let (load, clients) = of
            .split_once(':')
            .ok_or_else(|| Error::other(of.to_string()))?;
        let clients: usize = clients.parse().map_err(Error::other)?;
        let running = start(&[(STEP_US, &step), ("CORAL_FAKE_LAYERS", "32")])?;
        let filled = match load {
            "steady" => at_once(&running.at, clients, 600)?,
            "long" => at_once(&running.at, clients, 30_000)?,
            "busy" => busy(&running.at, pool, clients, 1)?.filled,
            _ => return Err(Error::other(of.to_string())),
        };
        let (last, code, written) = running.stop()?;
        if code != Some(0) {
            return Err(Error::other(format!("{code:?}: {last}")));
        }
        let recs: Vec<usize> = written
            .lines()
            .filter(|l| l.starts_with("REC "))
            .map(requests)
            .collect();
        let kinds = kinds(&written, page, filled)?;
        let rows = read(&written)?;
        if rows.len() + 1 != recs.len() || kinds.len() != recs.len() {
            return Err(Error::other(format!(
                "{} numbers between {} steps",
                rows.len(),
                recs.len()
            )));
        }
        // A steady load is all clients at once, a token each; what stands before and after it is
        // left out.
        let counts = |k: usize| {
            let whole = recs[k] == clients && kinds[k] > Kind::Prompt;
            kinds[k] != Kind::Fill && (load == "busy" || whole)
        };
        let of = |kind: Option<Kind>| -> Vec<Row> {
            let k = (0..rows.len()).filter(|k| counts(*k) && counts(*k + 1));
            k.filter(|k| kind.is_none_or(|kind| kinds[*k + 1] == kind))
                .map(|k| rows[k])
                .collect()
        };
        say(load, clients, "all", &of(None));
        for (kind, name) in [
            (Kind::Words, "words alone"),
            (Kind::Page, "new pages"),
            (Kind::Prompt, "a prompt"),
        ] {
            let these = of(Some(kind));
            if !these.is_empty() {
                say(load, clients, name, &these);
            }
        }
    }
    Ok(())
}

/// `clients` ask at once for 600 tokens behind `tokens` of their own each. The requests before
/// them: none.
fn at_once(at: &str, clients: usize, tokens: usize) -> Result<usize, Error> {
    let all: Vec<Result<String, Error>> = std::thread::scope(|s| {
        let sent: Vec<_> = (0..clients)
            .map(|c| s.spawn(move || ask(at, &steady(c, tokens))))
            .collect();
        sent.into_iter()
            .map(|t| t.join().unwrap_or_else(|_| Err(Error::other("a panic"))))
            .collect()
    });
    for got in all {
        let got = got?;
        if !got.starts_with("HTTP/1.1 200") || !got.contains("[DONE]") {
            return Err(Error::other(got.chars().take(600).collect::<String>()));
        }
    }
    Ok(0)
}

/// What client `c` asks: a prompt of its own of `tokens` tokens, and 600 more.
fn steady(c: usize, tokens: usize) -> String {
    let prompt: Vec<String> = (0..tokens)
        .map(|i| (1 + (i + c * 7) % 800).to_string())
        .collect();
    format!(
        r#"{{"prompt":[{}],"max_tokens":600,"temperature":0,"seed":3,"ignore_eos":true,"stream":true}}"#,
        prompt.join(",")
    )
}
