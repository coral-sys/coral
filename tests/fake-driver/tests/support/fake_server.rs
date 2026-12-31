//! **`fake-serve` as a test runs it** ([`Running`]): its command line, its output and its record
//! log, and requests to it over HTTP.
#![allow(dead_code, reason = "each test file uses part of it")]
use std::io::{BufRead, BufReader, Error, Lines, Read, Write};
use std::net::TcpStream;
use std::process::{Child, ChildStdout, Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{mpsc, Arc};
use std::thread::JoinHandle;

/// The server that `args` ask for.
pub fn command(args: &[&str]) -> Command {
    let mut c = Command::new(env!("CARGO_BIN_EXE_fake-serve"));
    // cargo test sets this one for its children; the target refuses a library path of the
    // environment's, as it should.
    c.args(args).env_remove("LD_LIBRARY_PATH");
    c
}

pub fn fake_serve(args: &[&str]) -> Result<(Option<i32>, String, String), Error> {
    let out = command(args).output()?;
    let text = |b: &[u8]| String::from_utf8_lossy(b).into_owned();
    Ok((out.status.code(), text(&out.stdout), text(&out.stderr)))
}

/// The requests that the server at `at` has, those that run and those that wait.
pub fn inside(at: &str) -> Result<usize, Error> {
    let (mut to, mut got) = (TcpStream::connect(at)?, String::new());
    to.write_all(b"GET /metrics HTTP/1.1\r\nHost: coral\r\nConnection: close\r\n\r\n")?;
    to.read_to_string(&mut got)?;
    let of = |name: &str| {
        let line = got.lines().find(|l| l.starts_with(name))?;
        line.split_once("} ")?.1.parse::<usize>().ok()
    };
    let both = of("vllm:num_requests_running{").zip(of("vllm:num_requests_waiting{"));
    both.map(|(run, wait)| run + wait).ok_or(Error::other(got))
}

/// Ended with the test, however it ends.
pub struct Server(pub Child);

impl Drop for Server {
    fn drop(&mut self) {
        // It has ended already, but for a test that failed.
        let _ended = self.0.kill();
        let _waited = self.0.wait();
    }
}

/// `body` posted to the server at `at`: its whole answer.
pub fn ask(at: &str, body: &str) -> Result<String, Error> {
    asked_of(TcpStream::connect(at)?, body)
}

/// `body` posted to `path` of the server at `at`: its whole answer.
pub fn ask_at(at: &str, path: &str, body: &str) -> Result<String, Error> {
    posted(TcpStream::connect(at)?, path, body)
}

/// The same over the connection `to`.
pub fn asked_of(to: TcpStream, body: &str) -> Result<String, Error> {
    posted(to, "/v1/completions", body)
}

fn posted(mut to: TcpStream, path: &str, body: &str) -> Result<String, Error> {
    let head = format!("POST {path} HTTP/1.1\r\nHost: coral\r\nConnection: close");
    write!(to, "{head}\r\nContent-Length: {}\r\n\r\n{body}", body.len())?;
    let mut got = String::new();
    to.read_to_string(&mut got)?;
    Ok(got)
}

/// `body` posted to the server at `at` by a client who is gone after the first token: what it got
/// until then.
fn asked_until_a_token(at: &str, body: &str) -> Result<String, Error> {
    let mut to = TcpStream::connect(at)?;
    let head = "POST /v1/completions HTTP/1.1\r\nHost: coral\r\nConnection: close";
    write!(to, "{head}\r\nContent-Length: {}\r\n\r\n{body}", body.len())?;
    let (mut got, mut part) = (String::new(), [0; 4096]);
    while !got.contains("data: ") {
        match to.read(&mut part)? {
            0 => break,
            n => got.push_str(&String::from_utf8_lossy(&part[..n])),
        }
    }
    Ok(got)
}

/// **A request that leaves its length to the server is taken, and so is one that is as long as the
/// server says that one may be.** With a token more it is refused, with the same number. A server
/// with draft tokens keeps places for those after a request's last token: were they not told to the
/// frontend, it would give the first of these requests more than the session takes, and every such
/// request were refused.
pub fn takes_the_longest(server: &Running) -> Result<(), Error> {
    let said = |l: &String| {
        l.strip_prefix("coral-server: a request takes up to ")?
            .split_once(" tokens, ")?
            .0
            .parse()
            .ok()
    };
    let longest: u64 = server
        .said
        .iter()
        .find_map(said)
        .ok_or(Error::other("the start names no longest request"))?;
    let prompt = [1, 2, 3];
    let rest = longest - prompt.len() as u64;
    let body = |length: &str| {
        format!(
            r#"{{"prompt":{prompt:?},"max_tokens":{length},"stream":true,"temperature":0,"ignore_eos":true}}"#
        )
    };
    for length in ["null".to_string(), rest.to_string()] {
        let got = asked_until_a_token(&server.at, &body(&length))?;
        let taken =
            got.starts_with("HTTP/1.1 200") && got.contains("data: {") && !got.contains("error");
        if !taken {
            return Err(Error::other(format!(
                "a request of at most {longest} tokens, max_tokens {length}: {got}"
            )));
        }
    }
    let got = ask(&server.at, &body(&(rest + 1).to_string()))?;
    let why = format!(
        "need {} positions and this server serves {longest} a request",
        longest + 1
    );
    if got.starts_with("HTTP/1.1 400") && got.contains(&why) {
        return Ok(());
    }
    Err(Error::other(format!(
        "{} tokens, one more than the server takes: {got}",
        longest + 1
    )))
}

/// A server that listens, and what it says from its start on.
pub struct Running {
    pub server: Server,
    pub lines: Lines<BufReader<ChildStdout>>,
    /// Its record log, read from when `reads` says so.
    pub log: JoinHandle<Result<String, Error>>,
    pub reads: mpsc::Sender<()>,
    /// How many requests its log has so far, as far as it was read.
    pub requests: Arc<AtomicU64>,
    /// How many records its log has so far, as far as it was read.
    pub records: Arc<AtomicU64>,
    /// Behind how many of its words the farthest prompt was read, by the records of its log so far.
    pub farthest: Arc<AtomicU64>,
    /// What it said until it listened, and where it does.
    pub said: Vec<String>,
    pub at: String,
}

impl Running {
    /// Starts one with the record log.
    pub fn start(args: &[&str]) -> Result<Self, Error> {
        Self::start_with("1", args)
    }

    /// Starts one with `CORAL_RECORD_LOG` as given, and reads its standard error.
    pub fn start_with(record_log: &str, args: &[&str]) -> Result<Self, Error> {
        let running = Self::start_unread(record_log, args)?;
        running
            .reads
            .send(())
            .map_err(|_| Error::other("the log's reader is gone"))?;
        Ok(running)
    }

    /// The same, but nobody reads its standard error before it has ended.
    pub fn start_unread(record_log: &str, args: &[&str]) -> Result<Self, Error> {
        Self::of(command(args), record_log)
    }

    /// The server that `command` starts, with `CORAL_RECORD_LOG` as given. Nobody reads its
    /// standard error before `reads` says so.
    pub fn of(mut command: Command, record_log: &str) -> Result<Self, Error> {
        let to = command
            .env("CORAL_RECORD_LOG", record_log)
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()?;
        let mut server = Server(to);
        let none = || Error::other("no output");
        let mut lines = BufReader::new(server.0.stdout.take().ok_or_else(none)?).lines();
        let mut errors = BufReader::new(server.0.stderr.take().ok_or_else(none)?);
        let (reads, begins) = mpsc::channel();
        let requests = Arc::new(AtomicU64::new(0));
        let came = Arc::clone(&requests);
        let records = Arc::new(AtomicU64::new(0));
        let read = Arc::clone(&records);
        let farthest = Arc::new(AtomicU64::new(0));
        let far = Arc::clone(&farthest);
        let log = std::thread::spawn(move || {
            // Its sender is dropped with a test that failed.
            let _begun = begins.recv();
            let mut written = String::new();
            loop {
                let from = written.len();
                if errors.read_line(&mut written)? == 0 {
                    return Ok(written);
                }
                if written[from..].starts_with("REQ ") {
                    came.fetch_add(1, Ordering::Relaxed);
                }
                if written[from..].starts_with("REC ") {
                    read.fetch_add(1, Ordering::Relaxed);
                    // `request:first:steps`; a row that goes on from a word names no first one.
                    let end = |row: &str| {
                        let mut parts = row.trim_end().split(':').skip(1);
                        Some(
                            parts.next()?.parse::<u64>().ok()?
                                + parts.next()?.parse::<u64>().ok()?,
                        )
                    };
                    far.fetch_max(
                        written[from..]
                            .split(' ')
                            .skip(3)
                            .filter_map(end)
                            .max()
                            .unwrap_or(0),
                        Ordering::Relaxed,
                    );
                }
            }
        });
        let mut said = Vec::new();
        loop {
            let Some(line) = lines.next() else {
                // Why is on its standard error.
                drop(reads);
                let log = log.join().ok().and_then(Result::ok).unwrap_or_default();
                let last = log.len()
                    - log
                        .lines()
                        .rev()
                        .take(20)
                        .map(|l| l.len() + 1)
                        .sum::<usize>()
                        .min(log.len());
                let last = log.get(last..).unwrap_or_default();
                return Err(Error::other(format!(
                    "it ended before it was ready: {said:#?}\n{last}"
                )));
            };
            let line = line?;
            println!("{line}");
            said.push(line.clone());
            if let Some(at) = line.strip_prefix("coral-server: ready, listening on ") {
                return Ok(Running {
                    server,
                    lines,
                    log,
                    reads,
                    requests,
                    records,
                    farthest,
                    said,
                    at: at.to_string(),
                });
            }
        }
    }

    /// Ends it by SIGTERM: its last line, its exit code, and the record log.
    pub fn stop(self) -> Result<(String, Option<i32>, String), Error> {
        let (mut last, code, log) = self.ended()?;
        Ok((last.pop().ok_or(Error::other("no last line"))?, code, log))
    }

    /// The same with every line that it says after the one that it is ready.
    pub fn ended(mut self) -> Result<(Vec<String>, Option<i32>, String), Error> {
        assert!(Command::new("kill")
            .args(["-TERM", &self.server.0.id().to_string()])
            .status()?
            .success());
        let last: Vec<String> = self.lines.by_ref().collect::<Result<_, _>>()?;
        // A step that does not meet its plan is refused by the writer of its block. No served run
        // may ask for one.
        assert!(
            !last
                .iter()
                .any(|l| l.contains("records_refused[BadBinding]")),
            "a step that no plan has: {last:?}"
        );
        let code = self.server.0.wait()?.code();
        // One that reads already needs no word.
        let _reads = self.reads.send(());
        let written = self
            .log
            .join()
            .map_err(|_| Error::other("the log's reader panicked"))??;
        Ok((last, code, written))
    }
}
