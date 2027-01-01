//! **The small server as a client meets it** ([`Running`]): started by the words of its command
//! line, and asked over HTTP.
use crate::chips::{planted, said, Programs, SimulatedMesh};
use crate::published::{self, Files, Gives, Served};
use crate::server::{open, pin, target, Folder};
use crate::small::SmallModel;
use crate::sure::Sure;
use crate::telling::{Held, StepSeen};
use coral_server_command::{Output, ServeTarget};
use std::io::{Read, Write};
use std::net::TcpStream;
use std::process::Command;
use std::sync::mpsc::{self, Receiver, Sender};
use std::sync::Mutex;
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

/// Longer than any answer takes.
const LONG: Duration = Duration::from_secs(300);

/// The longest that requests take to come while the chips hold, which is no longer than 45 s.
const ARRIVE: Duration = Duration::from_secs(40);

/// Between two looks at what the server or the chips say.
const LOOK: Duration = Duration::from_millis(5);

/// What the server says, line by line, for whoever listens.
#[derive(Clone)]
struct Lines(Sender<String>, Vec<u8>);

impl Write for Lines {
    fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
        self.1.extend(bytes);
        while let Some(end) = self.1.iter().position(|b| *b == b'\n') {
            let line: Vec<u8> = self.1.drain(..=end).collect();
            // Nobody listens once the test is over.
            let _gone = self
                .0
                .send(String::from_utf8_lossy(&line).trim_end().to_string());
        }
        Ok(bytes.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

impl Output for Lines {
    fn own(&self) -> Option<Box<dyn Write + Send>> {
        Some(Box::new(self.clone()))
    }
}

/// A server that listens.
pub struct Running {
    /// Where.
    at: String,
    said: Mutex<Receiver<String>>,
    runs: JoinHandle<i32>,
}

/// **Starts the server of the model `M` on chips with the programs `P`**, in a thread of this
/// process, which serves until the process ends or the session stops.
///
/// # Errors
/// It did not get to serve: all its lines.
pub fn start_for<M: SmallModel, P: Programs>(name: &'static str) -> Result<Running, Vec<String>> {
    start_with::<M, P>(name, &[])
}

/// The same with the words `more` in the line of the start.
///
/// # Errors
/// It did not get to serve: all its lines.
pub fn start_with<M: SmallModel, P: Programs>(
    name: &'static str,
    more: &'static [&'static str],
) -> Result<Running, Vec<String>> {
    serving(move |lines| {
        let folder = Folder::new::<M, P>(name);
        let target = target::<M, SimulatedMesh<P, M>>(open::<M, P>);
        pin(&folder, &target);
        let targets: [&dyn ServeTarget; 1] = [&target];
        let mut words = folder.words();
        // A reply says how many words of its prompt the server had already.
        words.extend(["--enable-prompt-tokens-details", "on"].map(str::to_string));
        words.extend(more.iter().map(|w| (*w).to_string()));
        coral_server_command::run(&words, &targets, lines).expect("lines in memory")
    })
}

/// **Starts the served target `F` over chips that compute nothing and give `G`**
/// ([`crate::published`]), in a thread of this process.
///
/// # Errors
/// It did not get to serve: all its lines.
pub fn start_served<F: Served, G: Gives>(name: &'static str) -> Result<Running, Vec<String>> {
    serving(move |lines| {
        let files = Files::<F>::new(name);
        let target = published::target::<F, G>();
        let targets: [&dyn ServeTarget; 1] = [&target];
        let pins = coral_server_command::run(&files.pin(), &targets, lines);
        if let Some(code) = pins.ok().filter(|code| *code != 0) {
            return code;
        }
        coral_server_command::run(&files.words(), &targets, lines).expect("lines in memory")
    })
}

/// What `runs` starts, in a thread of its own, once it listens.
fn serving(runs: impl FnOnce(&mut Lines) -> i32 + Send + 'static) -> Result<Running, Vec<String>> {
    let (says, said) = mpsc::channel();
    let runs = std::thread::spawn(move || runs(&mut Lines(says, vec![])));
    let mut all = vec![];
    while let Ok(line) = said.recv_timeout(LONG) {
        if let Some(at) = line.strip_prefix("coral-server: ready, listening on ") {
            return Ok(Running {
                at: at.to_string(),
                said: Mutex::new(said),
                runs,
            });
        }
        all.push(line);
    }
    Err(all)
}

/// Holds that the chips ran a program with the planted fault `P`, and says how many.
///
/// # Panics
/// None has it, or none of them ran.
pub fn reached<M: SmallModel, P: Programs>() {
    let (programs, runs) = planted::<M, P>();
    println!("the fault is in {programs} programs, which had {runs} runs");
    assert!(programs > 0 && runs > 0, "the fault was never reached");
}

/// Holds that two steps were under way at once on chips with the programs `P`, in their steps since
/// the first `from`: one took a token from the picks of the step before, which the host had not
/// read. A start may have one step alone and give every answer all the same.
///
/// # Panics
/// Each step waited for the one before.
pub fn two_at_once<P: Programs>(from: usize) {
    let steps = said::<P>().steps().split_off(from);
    let fed = |s: &&StepSeen| s.fed.is_some_and(|rows| rows > 0);
    let ahead = steps.iter().filter(fed).count();
    println!(
        "{ahead} of {} steps were sent before the words of the one before were read",
        steps.len()
    );
    assert!(ahead > 0, "no step was sent ahead");
}

/// Says how many steps the target of `M` may have under way. A test of what happens with two of
/// them asks nothing of a target that has one, and says that too.
pub fn says_steps_under_way<M: SmallModel>() {
    match crate::server::steps_under_way::<M>() {
        n if n < 2 => println!("NOT ASKED: the target has one step under way"),
        n => println!("ASKED: the target has {n} steps under way"),
    }
}

/// A whole reply.
#[derive(Debug)]
pub struct WebReply(pub String);

impl WebReply {
    fn part(&self, from: &str, to: &str) -> Option<&str> {
        let rest = self.0.split_once(from)?.1;
        Some(rest.split_once(to)?.0)
    }

    /// The words of the answer. `None`: it is no answer.
    #[must_use]
    pub fn words(&self) -> Option<Vec<u32>> {
        let words = self
            .part(r#""token_ids":["#, "]")
            .filter(|_| self.0.starts_with("HTTP/1.1 200"))?;
        words.split(',').map(|w| w.trim().parse().ok()).collect()
    }

    /// How many words of the prompt the server had already.
    #[must_use]
    pub fn had(&self) -> u64 {
        let digit = |c: &char| c.is_ascii_digit();
        let had = self.0.split_once(r#""cached_tokens":"#);
        let had = had.map(|(_, n)| n.chars().take_while(digit).collect::<String>());
        had.and_then(|n| n.parse().ok()).unwrap_or(0)
    }
}

impl Running {
    /// The reply to `prompt`, for `n` words, each the likeliest.
    #[must_use]
    pub fn ask(&self, prompt: &[u32], n: usize) -> WebReply {
        self.ask_by(prompt, n, r#""temperature":0"#)
    }

    /// The reply to `prompt`, for `n` words, chosen by `settings`, keys of the request as JSON has
    /// them.
    #[must_use]
    pub fn ask_by(&self, prompt: &[u32], n: usize, settings: &str) -> WebReply {
        let body = format!(
            r#"{{"prompt":{prompt:?},"max_tokens":{n},{settings},"ignore_eos":true,"return_token_ids":true}}"#
        );
        self.post("/v1/completions", &body)
    }

    /// **Sends `body` to `path` and leaves**, without a look at the reply.
    ///
    /// # Panics
    /// The server does not listen.
    pub fn leaves(&self, path: &str, body: &str) {
        let mut to = TcpStream::connect(&self.at).expect("the server listens");
        let head = format!("POST {path} HTTP/1.1\r\nHost: t\r\nConnection: close");
        write!(to, "{head}\r\nContent-Length: {}\r\n\r\n{body}", body.len()).expect("it reads");
        to.shutdown(std::net::Shutdown::Both).expect("a connection");
    }

    /// The whole reply to `body` at `path`.
    ///
    /// # Panics
    /// The server does not listen, or does not answer in time.
    #[must_use]
    pub fn post(&self, path: &str, body: &str) -> WebReply {
        let mut to = TcpStream::connect(&self.at).expect("the server listens");
        to.set_read_timeout(Some(LONG)).expect("a time limit");
        let head = format!("POST {path} HTTP/1.1\r\nHost: t\r\nConnection: close");
        write!(to, "{head}\r\nContent-Length: {}\r\n\r\n{body}", body.len()).expect("it reads");
        let mut reply = String::new();
        to.read_to_string(&mut reply).expect("a whole reply");
        WebReply(reply)
    }

    /// A request for `n` words behind `prompt`, sent, whose answer nobody reads: **who drops the
    /// stream has hung up**, wherever the answer is by then.
    ///
    /// # Panics
    /// The server does not listen.
    #[must_use]
    pub fn sent(&self, prompt: &[u32], n: usize) -> TcpStream {
        let mut to = TcpStream::connect(&self.at).expect("the server listens");
        let body = format!(
            r#"{{"prompt":{prompt:?},"max_tokens":{n},"temperature":0,"ignore_eos":true,"stream":true}}"#
        );
        let head = "POST /v1/completions HTTP/1.1\r\nHost: t\r\nConnection: close";
        write!(to, "{head}\r\nContent-Length: {}\r\n\r\n{body}", body.len()).expect("it reads");
        to
    }

    /// **Asks for all of `of` at once, and holds each answer to the words of the separate
    /// program.** Gives the replies in that order, and says how many requests and words it held.
    ///
    /// # Panics
    /// An answer is another one, or nothing was asked.
    pub fn right(&self, of: &[Sure]) -> Vec<WebReply> {
        let replies = self.asked(of);
        Self::held_to(of, &replies);
        replies
    }

    /// The replies to all of `of`, asked at once, in that order and with whatever words.
    #[must_use]
    pub fn asked(&self, of: &[Sure]) -> Vec<WebReply> {
        std::thread::scope(|s| {
            let ask = |one| s.spawn(move || self.ask_for(one));
            let asked: Vec<_> = of.iter().map(ask).collect();
            let got = asked.into_iter().map(|t| t.join().expect("a reply"));
            got.collect()
        })
    }

    /// The whole reply to `GET <path>`.
    fn told(&self, path: &str) -> String {
        let mut to = TcpStream::connect(&self.at).expect("the server listens");
        to.set_read_timeout(Some(LONG)).expect("a time limit");
        write!(
            to,
            "GET {path} HTTP/1.1\r\nHost: t\r\nConnection: close\r\n\r\n"
        )
        .expect("it reads");
        let mut reply = String::new();
        to.read_to_string(&mut reply).expect("a whole reply");
        assert!(reply.starts_with("HTTP/1.1 200"), "{reply}");
        reply
    }

    /// What the server says of the model that it serves (`GET /v1/models`).
    #[must_use]
    pub fn model(&self) -> String {
        self.told("/v1/models")
    }

    /// The server's own counts, each with its name, whose names have one of `names` in them.
    #[must_use]
    pub fn counts(&self, names: &[&str]) -> Vec<String> {
        let reply = self.told("/metrics");
        let is = |line: &&str| !line.starts_with('#') && names.iter().any(|n| line.contains(n));
        reply.lines().filter(is).map(str::to_string).collect()
    }

    /// The requests that the server counts itself: those that run, and those that wait, the ones
    /// that it has not let in yet among them.
    ///
    /// # Panics
    /// It does not say.
    #[must_use]
    pub fn counted(&self) -> [usize; 2] {
        let mut to = TcpStream::connect(&self.at).expect("the server listens");
        to.set_read_timeout(Some(LONG)).expect("a time limit");
        let head = "GET /metrics HTTP/1.1\r\nHost: t\r\nConnection: close\r\n\r\n";
        to.write_all(head.as_bytes()).expect("it reads");
        let mut reply = String::new();
        to.read_to_string(&mut reply).expect("a whole reply");
        ["vllm:num_requests_running{", "vllm:num_requests_waiting{"].map(|name| {
            let line = reply.lines().find(|l| l.starts_with(name));
            let n = line.and_then(|l| l.rsplit(' ').next()?.parse().ok());
            n.unwrap_or_else(|| panic!("no {name}..}}: {reply}"))
        })
    }

    /// Waits until a run waits by `held`; `over`: whether what was to make one has ended.
    fn wait_for(held: &Held, over: impl Fn() -> bool) {
        while !held.waits() {
            assert!(!over(), "the load is over and no such step came");
            std::thread::sleep(LOOK);
        }
    }

    /// Runs `ask`, which asks for `n` requests, while the chips are `held`, and lets them go on
    /// once the server counts all `n` beside those that it had. So what they meet does not depend
    /// on how fast anybody is.
    fn ask_while<T: Send>(&self, held: Held, n: usize, ask: impl FnOnce() -> T + Send) -> T {
        let all = || self.counted().iter().sum::<usize>();
        // Nothing goes on while a run waits, so the count is what it had and who comes.
        let (want, began) = (all() + n, Instant::now());
        std::thread::scope(|s| {
            let asked = s.spawn(ask);
            while all() < want && began.elapsed() < ARRIVE {
                std::thread::sleep(LOOK);
            }
            let now = all();
            assert!(now >= want, "{now} of {want} have come");
            drop(held);
            asked.join().expect("the replies")
        })
    }

    /// **What `ask` gives, whose `n` requests wait for one step together**: a short prompt is held
    /// on this server's chips, which have the programs `P`, until the server counts all `n`. So the
    /// next step takes as many of them as it has room for, however slow the clients are.
    ///
    /// # Panics
    /// They do not come.
    pub fn together_by<P: Programs, T: Send>(&self, n: usize, ask: impl FnOnce() -> T + Send) -> T {
        let held = said::<P>().held();
        std::thread::scope(|s| {
            let first = s.spawn(|| self.ask(&[5, 6], 1));
            Self::wait_for(&held, || first.is_finished());
            self.ask_while(held, n, ask)
        })
    }

    /// The replies to all of `of`, which wait for one step [together](Self::together_by).
    ///
    /// # Panics
    /// They do not come.
    #[must_use]
    pub fn together<P: Programs>(&self, of: &[Sure]) -> Vec<WebReply> {
        self.together_by::<P, _>(of.len(), || self.asked(of))
    }

    /// The replies to `first`, asked [together](Self::together_by), and to `late`, which comes
    /// while `n` of them run ([`beside_by`](Self::beside_by)).
    ///
    /// # Panics
    /// No step has `n` requests, or `late` does not come.
    #[must_use]
    pub fn beside<P: Programs>(
        &self,
        first: &[Sure],
        n: usize,
        late: &[Sure],
    ) -> [Vec<WebReply>; 2] {
        let (first, late) = self.beside_by::<P, _>(|| self.together::<P>(first), n, late);
        [first, late]
    }

    /// **What `load` gives, and the replies to `late`, which comes while `n` requests of `load`
    /// run**: the chips hold behind the first step that has `n` requests, where the next begins.
    /// Then the server's own count has to say that as many run; `late` is asked, and the chips go
    /// on once the server counts all of it. So it is in the step behind the one that was held.
    ///
    /// # Panics
    /// No step has `n` requests, or `late` does not come.
    pub fn beside_by<P: Programs, T: Send>(
        &self,
        load: impl FnOnce() -> T + Send,
        n: usize,
        late: &[Sure],
    ) -> (T, Vec<WebReply>) {
        self.behind::<P, _>(load, n, move |s| s.requests.len() >= n, late)
    }

    /// The same behind the first step that is as `wanted` says, while `n` requests of `load` run.
    ///
    /// # Panics
    /// There is no such step, fewer run behind it, or `late` does not come.
    pub fn behind<P: Programs, T: Send>(
        &self,
        load: impl FnOnce() -> T + Send,
        n: usize,
        wanted: impl Fn(&StepSeen) -> bool + Send + 'static,
        late: &[Sure],
    ) -> (T, Vec<WebReply>) {
        let held = said::<P>().held_behind(wanted);
        std::thread::scope(|s| {
            let load = s.spawn(load);
            Self::wait_for(&held, || load.is_finished());
            let [run, _] = self.counted();
            println!(
                "by the server's count {run} run as {} more come",
                late.len()
            );
            assert!(run >= n, "{run} run, not {n}");
            let late = self.ask_while(held, late.len(), || self.asked(late));
            (load.join().expect("the replies"), late)
        })
    }

    /// Holds each of `replies` to the words of the separate program, and says how many it held.
    ///
    /// # Panics
    /// An answer is another one, or there is none.
    pub fn held_to(of: &[Sure], replies: &[WebReply]) {
        assert_eq!(of.len(), replies.len(), "a reply for each");
        let mut held = 0;
        for (one, reply) in of.iter().zip(replies) {
            let words = reply.words();
            assert_eq!(words.as_ref(), Some(&one.words), "{one:?}: {}", reply.0);
            held += one.words.len();
        }
        let want: usize = of.iter().map(|s| s.words.len()).sum();
        println!(
            "held {} of {} requests, {held} of {want} words",
            replies.len(),
            of.len()
        );
        assert!(held > 0 && held == want, "nothing was asked");
    }

    fn ask_for(&self, one: &Sure) -> WebReply {
        self.ask(&one.prompt, one.words.len())
    }

    /// **Asks `of` of chips with the planted fault `P`, whose answer has to be another one**: as
    /// many words and not the right ones, or an end of the request alone, which is what the server
    /// makes of a row without a likeliest word. Then the chips refused nothing and the session goes
    /// on. A server that is out of order for another reason stops, and shows nothing here. It is
    /// for a test that has the process for itself: every server of the process ends.
    ///
    /// # Panics
    /// The words are right, or there are none for another reason, or no program with the fault ran.
    pub fn wrong<M: SmallModel, P: Programs>(self, of: &Sure) {
        let reply = self.ask_for(of);
        reached::<M, P>();
        let words = reply.words();
        println!("right {:?}, with the fault {words:?}", of.words);
        if let Some(words) = words {
            assert_eq!(words.len(), of.words.len(), "{}", reply.0);
            assert_ne!(words, of.words, "the fault is not seen");
        } else {
            let ended = "the engine faulted: the request was not finished";
            assert!(reply.0.contains(ended), "{}", reply.0);
            assert_eq!(crate::chips::said::<P>().all(), Vec::<String>::new());
        }
        let (code, said) = self.ended();
        assert_eq!(code, 0, "the session goes on: {said:#?}");
    }

    /// Tells the process to end its servers, as an operator does, and gives this one's exit code
    /// and what it said since it was ready. It is for a test that has the process for itself: every
    /// server of the process ends.
    #[must_use]
    pub fn ended(self) -> (i32, Vec<String>) {
        let own = std::process::id().to_string();
        let told = Command::new("kill").args(["-TERM", &own]).status();
        assert!(told.expect("kill runs").success());
        let code = self.runs.join().expect("the server's thread");
        let said = self.said.into_inner().expect("its lines");
        (code, said.try_iter().collect())
    }

    /// Everything that is known of a request without words: the reply, what the chips `P` said, and
    /// what the server says as it ends.
    #[must_use]
    pub fn why<P: Programs>(self, reply: &WebReply) -> String {
        let (code, said) = self.ended();
        format!(
            "{}\nthe chips: {:#?}\nthe server, exit {code}: {said:#?}",
            reply.0,
            crate::chips::said::<P>().all()
        )
    }
}
