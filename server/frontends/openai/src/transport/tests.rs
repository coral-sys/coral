//! The transport over a real socket, against a mock engine whose streams count themselves while
//! they live: a stream the transport drops is a request the engine frees.

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Arc;
use std::task::Waker;
use std::time::{Duration, Instant};

use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpStream;
use coral_frontend_traits::{EngineClient, Health, Listen, Metrics, OutputStream, WakeOn};
use coral_runtime_requests::{
    ChunkWire, EndWire, ModelInfo, RequestWire, RuleInfo, StreamItemWire, SubmitErrorWire,
};

use super::*;
use crate::admit::tests::{tensor, RED};
use crate::admit::served::tests::{RULE, TOKENIZER, TOKENIZER_CONFIG};
use crate::admit::TextFiles;

/// An engine that answers every request with `max_new` tokens of id 0 (`hello`) and then `Done`,
/// all ready at once, one a chunk. After `shutdown` every live stream ends with `Shutdown`. Some
/// prompts of one token get something else:
/// - 84 to 90: refused, since the auxiliary inputs do not fit ([`AUX_INPUT_REFUSALS`]);
/// - 91: the stream reports 5 cached tokens;
/// - 92: refused as invalid;
/// - 93 and 94: the stream ends with a fault, after one token and before any;
/// - 95: the submit waits at the gate;
/// - 96: refused as out of range at position 3;
/// - 97: refused as too large (10 steps, 5 places);
/// - 98: a stream that never yields;
/// - 99: refused as busy.
struct Mock {
    live: Arc<AtomicUsize>,
    closing: Arc<AtomicBool>,
    /// Closed (false) until the test opens it. A submit of prompt [95] waits for it, as a submit
    /// waits for an engine that is busy with a device step.
    gate: Arc<(std::sync::Mutex<bool>, std::sync::Condvar)>,
    /// How many submits have reached the gate.
    at_gate: Arc<AtomicUsize>,
}

struct MockStream {
    next: u32,
    max_new: u32,
    ended: bool,
    hang: bool,
    /// The stream ends with `EndWire::Fault` after this many tokens.
    fault_after: Option<u32>,
    cached: Option<u32>,
    live: Arc<AtomicUsize>,
    closing: Arc<AtomicBool>,
}

impl Drop for MockStream {
    fn drop(&mut self) {
        self.live.fetch_sub(1, Ordering::SeqCst);
    }
}

impl OutputStream for MockStream {
    fn try_next(&mut self) -> Option<StreamItemWire> {
        if self.hang {
            return None;
        }
        if self.closing.load(Ordering::SeqCst) && !self.ended {
            self.ended = true;
            return Some(StreamItemWire::End(EndWire::Shutdown));
        }
        if self.fault_after == Some(self.next) && !self.ended {
            self.ended = true;
            return Some(StreamItemWire::End(EndWire::Fault));
        }
        if self.next < self.max_new {
            let at = self.next;
            self.next += 1;
            Some(StreamItemWire::Chunk(ChunkWire {
                at: at.into(),
                data: coral_runtime_requests::tensor::of_u32s(&[0]),
                settled: true,
            }))
        } else if !self.ended {
            self.ended = true;
            Some(StreamItemWire::End(EndWire::Done))
        } else {
            None
        }
    }

    fn stop(self, _k: u32) {}

    /// Known once there was an output, as for a real engine.
    fn cached(&self) -> Option<u32> {
        self.cached.filter(|_| self.next > 0)
    }
}

impl WakeOn<Waker> for MockStream {
    fn wake_on(&mut self, _w: Waker) {}
}

/// Why an engine refuses the auxiliary inputs of a request, and what the client is told.
const AUX_INPUT_REFUSALS: [(AuxiliaryInputRefusalWire, &str); 7] = [
    (AuxiliaryInputRefusalWire::NoPrompt, "no prompt of tokens"),
    (
        AuxiliaryInputRefusalWire::UnknownName,
        "takes no input of the kind of input 7",
    ),
    (
        AuxiliaryInputRefusalWire::OtherForm,
        "input 7 has another format or other dimensions",
    ),
    (AuxiliaryInputRefusalWire::NoWords, "no prompt of tokens"),
    (
        AuxiliaryInputRefusalWire::BrokenRun,
        "broken off at position 7",
    ),
    (
        AuxiliaryInputRefusalWire::OtherCount,
        "more or fewer places for inputs",
    ),
    (
        AuxiliaryInputRefusalWire::NoNumber,
        "no new input like input 7 until it is started again",
    ),
];

impl EngineClient for Mock {
    type Stream = MockStream;

    fn submit(&self, r: RequestWire) -> Result<MockStream, SubmitErrorWire> {
        let first = |list, name| {
            tensor(list, name)
                .and_then(|t| coral_runtime_requests::tensor::words(t)?.next())
                .unwrap_or(-1)
        };
        let (prompt, max_new) = (first(&r.inputs, "prompt"), first(&r.params, "max_new"));
        match prompt {
            99 => return Err(SubmitErrorWire::Busy),
            97 => {
                return Err(SubmitErrorWire::TooLarge {
                    asked: 10,
                    limit: 5,
                })
            }
            96 => return Err(SubmitErrorWire::OutOfRange { position: 3 }),
            92 => return Err(SubmitErrorWire::Invalid),
            84..=90 => {
                let why = AUX_INPUT_REFUSALS[usize::try_from(prompt - 84).expect("one of seven")].0;
                return Err(SubmitErrorWire::AuxiliaryInputRefused { why, at: 7 });
            }
            95 => {
                self.at_gate.fetch_add(1, Ordering::SeqCst);
                let (open, cv) = &*self.gate;
                let mut g = open.lock().expect("the gate");
                while !*g {
                    g = cv.wait(g).expect("the gate");
                }
            }
            _ => {}
        }
        self.live.fetch_add(1, Ordering::SeqCst);
        Ok(MockStream {
            next: 0,
            max_new: u32::try_from(max_new).expect("a budget"),
            ended: false,
            hang: prompt == 98,
            fault_after: match prompt {
                94 => Some(0),
                93 => Some(1),
                _ => None,
            },
            cached: (prompt == 91).then_some(5),
            live: self.live.clone(),
            closing: self.closing.clone(),
        })
    }

    fn model_info(&self) -> ModelInfo {
        ModelInfo {
            name: b"m".to_vec(),
            rules: vec![RuleInfo {
                id: "coral/sample-one".into(),
                words: vec![100],
            }],
            max_request_tokens: 1 << 30,
            width: 1,
        }
    }

    fn health(&self) -> Health {
        if self.closing.load(Ordering::SeqCst) {
            Health::Draining
        } else {
            Health::Serving
        }
    }

    fn metrics(&self) -> Metrics {
        Metrics {
            running: u64::try_from(self.live.load(Ordering::SeqCst)).unwrap_or(0),
            waiting: 0,
        }
    }

    fn shutdown(&self) {
        self.closing.store(true, Ordering::SeqCst);
    }
}

/// A running server: its runtime (dropping it stops the server), address, live-stream count, and
/// where `run` sends why it stopped.
struct Server {
    rt: tokio::runtime::Runtime,
    addr: String,
    live: Arc<AtomicUsize>,
    gate: Arc<(std::sync::Mutex<bool>, std::sync::Condvar)>,
    at_gate: Arc<AtomicUsize>,
    served: Arc<ServedModel>,
    stopped: std::sync::mpsc::Receiver<&'static str>,
}

impl Drop for Server {
    /// Opens the gate. Dropping the runtime waits for the threads that wait there, so without this
    /// a test whose check fails would hang instead of reporting it.
    fn drop(&mut self) {
        *self
            .gate
            .0
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = true;
        self.gate.1.notify_all();
    }
}

/// A server that never gets a stop signal.
fn start(cfg: ServeLimits) -> Server {
    start_until(cfg, std::future::pending())
}

/// The mock engine and its served model, with tokenizer `tokenizer`.
fn model(tokenizer: &str) -> (Arc<Mock>, Arc<ServedModel>) {
    let live = Arc::new(AtomicUsize::new(0));
    let gate = Arc::new((std::sync::Mutex::new(false), std::sync::Condvar::new()));
    let at_gate = Arc::new(AtomicUsize::new(0));
    let closing = Arc::new(AtomicBool::new(false));
    let engine = Arc::new(Mock {
        live,
        closing,
        gate,
        at_gate,
    });
    let files = TextFiles {
        tokenizer: Some(tokenizer.as_bytes().to_vec()),
        tokenizer_config: Some(TOKENIZER_CONFIG.as_bytes().to_vec()),
        config: br#"{"vocab_size":100,"max_position_embeddings":1073741824,"eos_token_id":2}"#
            .to_vec(),
        ..TextFiles::default()
    };
    let served = Arc::new(ServedModel::load(&engine.model_info(), &files, RULE).expect("loads"));
    (engine, served)
}

/// A server whose stop signal, named `test`, comes when `stop` is done.
fn start_until(cfg: ServeLimits, stop: impl Future<Output = ()> + Send + 'static) -> Server {
    start_model(cfg, TOKENIZER, stop)
}

/// [`start_until`], with tokenizer `tokenizer`.
fn start_model(
    cfg: ServeLimits,
    tokenizer: &str,
    stop: impl Future<Output = ()> + Send + 'static,
) -> Server {
    start_served(cfg, model(tokenizer), stop)
}

/// Starts the server over this engine and served model.
fn start_served(
    cfg: ServeLimits,
    model: Model,
    stop: impl Future<Output = ()> + Send + 'static,
) -> Server {
    start_room(
        cfg,
        model,
        PictureRoom::new(&cfg, PICTURES_AT_ONCE, BODIES),
        512,
        stop,
    )
}

/// A mock engine and its served model.
type Model = (Arc<Mock>, Arc<ServedModel>);

/// [`start_served`], with this room for pictures and at most `threads` blocking threads.
fn start_room(
    cfg: ServeLimits,
    (engine, served): Model,
    pictures: PictureRoom,
    threads: usize,
    stop: impl Future<Output = ()> + Send + 'static,
) -> Server {
    let mut rt = tokio::runtime::Builder::new_multi_thread();
    let rt = rt
        .worker_threads(2)
        .max_blocking_threads(threads)
        .enable_all()
        .build()
        .expect("runtime");
    let (live, gate, at_gate) = (
        engine.live.clone(),
        engine.gate.clone(),
        engine.at_gate.clone(),
    );
    let listener = rt
        .block_on(async { listening::bind("127.0.0.1:0") })
        .expect("bind");
    let addr = listener.local_addr().expect("address").to_string();
    let stop = async move {
        stop.await;
        "test"
    };
    let (tx, stopped) = std::sync::mpsc::channel();
    let of_run = served.clone();
    rt.spawn(async move {
        let why = run_with(listener, engine, of_run, cfg, pictures, stop).await;
        tx.send(why).expect("the test waits");
    });
    Server {
        rt,
        addr,
        live,
        gate,
        at_gate,
        served,
        stopped,
    }
}

impl Server {
    /// Opens a connection and sends `raw`.
    fn open(&self, raw: &str) -> TcpStream {
        self.rt.block_on(async {
            let mut s = TcpStream::connect(self.addr.as_str())
                .await
                .expect("connect");
            s.write_all(raw.as_bytes()).await.expect("send");
            s
        })
    }

    /// Reads what has arrived on `s` (waiting for at least one byte, at most 10 s): how many bytes.
    fn read_some(&self, s: &mut TcpStream) -> usize {
        self.read_first(s).len()
    }

    /// [`Server::read_some`], with the bytes: on a slow host they can be the reply's end already.
    fn read_first(&self, s: &mut TcpStream) -> Vec<u8> {
        let mut buf = [0u8; 4096];
        let n = self
            .rt
            .block_on(async {
                tokio::time::timeout(Duration::from_secs(10), s.read(&mut buf)).await
            })
            .expect("bytes in time")
            .expect("read");
        buf[..n].to_vec()
    }

    /// Reads `s` to its end (at most 30 s).
    fn read_rest(&self, s: &mut TcpStream) -> Vec<u8> {
        let mut out = Vec::new();
        self.rt
            .block_on(async {
                tokio::time::timeout(Duration::from_secs(30), s.read_to_end(&mut out)).await
            })
            .expect("the end in time")
            .expect("read");
        out
    }

    /// Closes `s`.
    fn close(&self, s: TcpStream) {
        self.rt.block_on(async move { drop(s) });
    }

    /// The whole response to `raw` on a new connection.
    fn ask(&self, raw: &str) -> String {
        let mut s = self.open(raw);
        String::from_utf8_lossy(&self.read_rest(&mut s)).into_owned()
    }

    /// [`Server::ask`], again as long as no byte comes back (for 10 s): a full server may close a
    /// client whose request has not arrived yet, which is a quiet one till then, and an HTTP client
    /// asks again. `again` counts those.
    fn ask_until_heard(&self, raw: &str, again: &mut usize) -> String {
        let t = Instant::now();
        loop {
            let out = self.rt.block_on(async {
                let mut s = TcpStream::connect(self.addr.as_str())
                    .await
                    .expect("connect");
                let mut out = Vec::new();
                // A closed connection fails the send or the read; what came before that is in
                // `out`.
                let _sent = s.write_all(raw.as_bytes()).await;
                let _read = tokio::time::timeout(Duration::from_secs(30), s.read_to_end(&mut out))
                    .await
                    .expect("the end in time");
                out
            });
            if !out.is_empty() || t.elapsed() > Duration::from_secs(10) {
                return String::from_utf8_lossy(&out).into_owned();
            }
            *again += 1;
        }
    }
}

fn post(path: &str, body: &str) -> String {
    format!(
        "POST {path} HTTP/1.1\r\nHost: t\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    )
}

/// A request with an empty body. It is answered (with 400) only once it has a place, and its
/// connection stays open.
const NEEDS_A_PLACE: &str = "POST /v1/completions HTTP/1.1\r\nHost: t\r\nContent-Length: 0\r\n\r\n";

fn get(method: &str, path: &str) -> String {
    format!("{method} {path} HTTP/1.1\r\nHost: t\r\nConnection: close\r\n\r\n")
}

/// Waits up to 10 s for `cond`.
pub(super) fn eventually(cond: impl Fn() -> bool) -> bool {
    let t = Instant::now();
    while t.elapsed() < Duration::from_secs(10) {
        if cond() {
            return true;
        }
        std::thread::sleep(Duration::from_millis(20));
    }
    cond()
}

/// **Routes and limits**: health, models, metrics; 404 for another path, 405 for another method,
/// 501 for embeddings; 413 for a body past the cap (declared or sent); another model's name 404; a
/// busy engine 503 with `Retry-After`; a whole completion 200 with its finish.
#[test]
fn routes_and_limits() {
    let srv = start(ServeLimits {
        max_body: 1024,
        ..ServeLimits::default()
    });
    let r = srv.ask(&get("GET", "/health"));
    assert!(
        r.starts_with("HTTP/1.1 200") && r.ends_with(r#"{"status":"ok"}"#),
        "{r}"
    );
    assert!(srv.ask(&get("GET", "/v1/models")).contains(r#""id":"m""#));
    let m = srv.ask(&get("GET", "/metrics"));
    assert!(
        m.contains("text/plain") && m.contains(r#"vllm:num_requests_running{model_name="m"} 0"#),
        "{m}"
    );
    assert!(srv.ask(&get("GET", "/nope")).starts_with("HTTP/1.1 404"));
    assert!(srv
        .ask(&get("DELETE", "/health"))
        .starts_with("HTTP/1.1 405"));
    assert!(srv
        .ask(&post("/v1/embeddings", "{}"))
        .starts_with("HTTP/1.1 501"));
    let big = format!(r#"{{"prompt":"{}"}}"#, "x".repeat(2000));
    assert!(srv
        .ask(&post("/v1/completions", &big))
        .starts_with("HTTP/1.1 413"));
    let lying = "POST /v1/completions HTTP/1.1\r\nHost: t\r\nContent-Length: 999999\r\nConnection: close\r\n\r\n{}";
    assert!(srv.ask(lying).starts_with("HTTP/1.1 413"));
    let r = srv.ask(&post(
        "/v1/completions",
        r#"{"prompt":[1],"model":"other"}"#,
    ));
    assert!(
        r.starts_with("HTTP/1.1 404") && r.contains(r#""param":"model""#),
        "{r}"
    );
    let r = srv.ask(&post("/v1/completions", r#"{"prompt":[97]}"#));
    assert!(
        r.starts_with("HTTP/1.1 400")
            && r.contains("may take 10 steps and the deployment has 5 places"),
        "{r}"
    );
    let r = srv.ask(&post("/v1/completions", r#"{"prompt":[96]}"#));
    assert!(
        r.starts_with("HTTP/1.1 400")
            && r.contains("token at position 3 (counted from 0) does not fit"),
        "{r}"
    );
    assert!(r.contains(r#""param":"prompt""#), "{r}");
    let r = srv.ask(&post("/v1/completions", r#"{"prompt":[92]}"#));
    assert!(
        r.starts_with("HTTP/1.1 400") && r.contains("decode rule does not serve this request"),
        "{r}"
    );
    for (i, (why, says)) in AUX_INPUT_REFUSALS.iter().enumerate() {
        let r = srv.ask(&post(
            "/v1/completions",
            &format!(r#"{{"prompt":[{}]}}"#, 84 + i),
        ));
        // No other request would succeed either, so it is the server's fault (503), and the client
        // is not told to retry.
        let status = if *why == AuxiliaryInputRefusalWire::NoNumber {
            "HTTP/1.1 503"
        } else {
            "HTTP/1.1 400"
        };
        assert!(
            r.starts_with(status) && r.contains(says) && r.contains(r#""param":"prompt""#),
            "{why:?}: {r}"
        );
        assert!(
            !r.to_ascii_lowercase().contains("retry-after"),
            "{why:?}: {r}"
        );
    }
    let r = srv.ask(&post("/v1/completions", r#"{"prompt":[99]}"#));
    assert!(
        r.starts_with("HTTP/1.1 503") && r.to_ascii_lowercase().contains("retry-after: 1"),
        "{r}"
    );
    let r = srv.ask(&post("/v1/completions", r#"{"prompt":[1],"max_tokens":3}"#));
    assert!(
        r.starts_with("HTTP/1.1 200") && r.contains(r#""text":"hellohellohello""#),
        "{r}"
    );
    assert!(r.contains(r#""finish_reason":"length""#), "{r}");
    assert!(eventually(|| srv.live.load(Ordering::SeqCst) == 0));
}

/// **What a client sent of its chat is encoded once, and reused for that client alone**: its next
/// turn takes the tokens of the turn before. The same text from the same address reuses nothing if
/// it comes with another authorization, with a forwarded address, or with neither. Once each of
/// these clients has sent the text, each reuses its own.
#[test]
fn a_chat_is_used_again_for_its_own_client_alone() {
    let srv = start(ServeLimits::default());
    let ask = |head: &str, turns: usize| {
        let mut said = vec![r#"{"role":"user","content":"hello <eos> world"}"#; turns];
        said.push(r#"{"role":"user","content":"hello"}"#);
        let body = format!(r#"{{"messages":[{}],"max_tokens":1}}"#, said.join(","));
        let before = srv.served.chats().again();
        let r = srv.ask(
            &post("/v1/chat/completions", &body)
                .replace("Host: t\r\n", &format!("Host: t\r\n{head}")),
        );
        assert!(r.starts_with("HTTP/1.1 200"), "{r}");
        srv.served.chats().again() - before
    };
    let heads = [
        "",
        "Authorization: Bearer a\r\n",
        "Authorization: Bearer b\r\n",
        "X-Forwarded-For: 192.0.2.1\r\n",
    ];
    for head in heads {
        assert_eq!(ask(head, 1), 0, "{head}: another client's text");
    }
    for head in heads {
        assert!(ask(head, 2) > 0, "{head}: its own");
    }
    assert_eq!(
        srv.served.chats().size().0,
        heads.len(),
        "a turn takes the place of the one before"
    );
}

/// **A submit that waits does not hold up the server**: two submits wait at a closed gate, as many
/// as the runtime has threads, and the server answers `/health` while the gate is still closed.
/// Once it opens, both replies come. If submit ran on the runtime's threads, the two would take
/// both (and the timer with them), and `/health` would come only after the watchdog thread opened
/// the gate: the check that the gate is still closed would fail.
#[test]
fn a_waiting_submit_does_not_hold_up_the_server() {
    /// Opens the gate when dropped, so a failing check below ends the test instead of leaving the
    /// submits waiting.
    struct OpenOnDrop(Arc<(std::sync::Mutex<bool>, std::sync::Condvar)>);
    impl Drop for OpenOnDrop {
        fn drop(&mut self) {
            let (open, cv) = &*self.0;
            *open
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner) = true;
            cv.notify_all();
        }
    }
    let srv = start(ServeLimits::default());
    let opener = OpenOnDrop(srv.gate.clone());
    let watchdog = OpenOnDrop(srv.gate.clone());
    std::thread::spawn(move || {
        std::thread::sleep(Duration::from_secs(20));
        drop(watchdog);
    });
    let mut held: Vec<TcpStream> = (0..2)
        .map(|_| {
            srv.open(&post(
                "/v1/completions",
                r#"{"prompt":[95],"max_tokens":2}"#,
            ))
        })
        .collect();
    assert!(
        eventually(|| srv.at_gate.load(Ordering::SeqCst) == 2),
        "both submits wait at the gate"
    );
    let r = srv.ask(&get("GET", "/health"));
    assert!(r.starts_with("HTTP/1.1 200"), "{r}");
    let closed = !*srv
        .gate
        .0
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    assert!(
        closed,
        "/health came only after the gate opened: the waiting submits held up the runtime"
    );
    drop(opener);
    for s in &mut held {
        assert!(srv.read_some(s) > 0);
    }
    assert!(eventually(|| srv.live.load(Ordering::SeqCst) == 0));
}

/// **A request whose stream ends with a fault gets an error with a body, never a reply that looks
/// finished**: before any token, a whole 500 with the error; after a token, streamed: the token's
/// event, then an error event and no finish reason; whole: a 500 (the tokens are not sent as if
/// finished).
#[test]
fn a_faulted_stream_is_an_error_with_a_body() {
    let srv = start(ServeLimits::default());
    let r = srv.ask(&post(
        "/v1/completions",
        r#"{"prompt":[94],"max_tokens":3}"#,
    ));
    assert!(
        r.starts_with("HTTP/1.1 500") && r.contains("the engine faulted"),
        "{r}"
    );
    let r = srv.ask(&post(
        "/v1/completions",
        r#"{"prompt":[93],"max_tokens":3}"#,
    ));
    assert!(
        r.starts_with("HTTP/1.1 500") && r.contains("the engine faulted"),
        "{r}"
    );
    let r = srv.ask(&post(
        "/v1/completions",
        r#"{"prompt":[93],"max_tokens":3,"stream":true}"#,
    ));
    assert!(
        r.starts_with("HTTP/1.1 200") && r.contains(r#""text":"hello""#),
        "{r}"
    );
    assert!(
        r.contains("the engine faulted") && !r.contains(r#""finish_reason":"length""#),
        "{r}"
    );
    assert!(!r.contains(r#""finish_reason":"stop""#), "{r}");
    assert!(eventually(|| srv.live.load(Ordering::SeqCst) == 0));
}

/// **A streaming reply is server-sent events ending in `[DONE]`**, chat included (role event
/// first).
#[test]
fn streaming_replies_are_events() {
    let srv = start(ServeLimits::default());
    let r = srv.ask(&post(
        "/v1/completions",
        r#"{"prompt":[1],"max_tokens":2,"stream":true}"#,
    ));
    assert!(
        r.contains("text/event-stream") && r.matches(r#""text":"hello""#).count() == 2,
        "{r}"
    );
    assert!(
        r.contains(r#""finish_reason":"length""#) && r.contains("data: [DONE]"),
        "{r}"
    );
    let r = srv.ask(&post(
        "/v1/chat/completions",
        r#"{"messages":[{"role":"user","content":"hello"}],"max_tokens":1,"stream":true}"#,
    ));
    assert!(
        r.contains(r#""role":"assistant""#) && r.contains("data: [DONE]"),
        "{r}"
    );
}

/// **The usage has the number of cached tokens that the stream reports at its end**, in a whole
/// reply and in a stream's usage event. It has no such details where the stream reports none.
#[test]
fn usage_says_what_the_stream_says_of_the_cache() {
    let s = start(ServeLimits::default());
    let ask = |prompt: u32, more: &str| {
        s.ask(&post(
            "/v1/completions",
            &format!(r#"{{"prompt":[{prompt}],"max_tokens":2,"ignore_eos":true{more}}}"#),
        ))
    };
    let stream = r#","stream":true,"stream_options":{"include_usage":true}"#;
    let (whole, last) = (ask(91, ""), ask(91, stream));
    let said = r#""total_tokens":3,"prompt_tokens_details":{"cached_tokens":5"#;
    assert!(
        whole.contains(&format!(
            r#"{said},"created_cache_tokens":null,"multimodal_tokens":null}}}}"#
        )),
        "{whole}"
    );
    assert!(last.contains(&format!("{said}}}}}}}")), "{last}");
    for quiet in [ask(1, ""), ask(1, stream), ask(91, r#","stream":true"#)] {
        assert!(!quiet.contains("prompt_tokens_details"), "{quiet}");
    }
}

/// **Every reply says when it was created**: a whole one, and each event of a stream the same
/// second.
#[test]
fn replies_carry_when_they_were_created() {
    let srv = start(ServeLimits::default());
    let created = |r: &str| -> Vec<u64> {
        r.split(r#""created":"#)
            .skip(1)
            .map(|s| {
                s.split(',')
                    .next()
                    .and_then(|n| n.parse().ok())
                    .expect("a number")
            })
            .collect()
    };
    let chat = r#""messages":[{"role":"user","content":"hello"}],"max_tokens":2"#;
    let before = now();
    for (path, body) in [
        ("/v1/completions", r#""prompt":[1],"max_tokens":2"#),
        ("/v1/chat/completions", chat),
    ] {
        let whole = created(&srv.ask(&post(path, &format!("{{{body}}}"))));
        let r = srv.ask(&post(
            path,
            &format!(r#"{{{body},"stream":true,"stream_options":{{"include_usage":true}}}}"#),
        ));
        let events = created(&r);
        assert_eq!(
            (whole.len(), events.len()),
            (1, r.matches("data: {").count()),
            "{r}"
        );
        assert!(
            events.len() >= 4 && events.iter().all(|&c| c == events[0]),
            "{events:?}"
        );
        assert!(
            [whole[0], events[0]]
                .iter()
                .all(|c| (before..=now()).contains(c)),
            "{whole:?} {events:?}"
        );
    }
}

/// **A value that is not served is a 400 naming its key**: `stream_options` without `stream`, an
/// option not served, and an image `detail` outside OpenAI's three; a valid `detail` meets the
/// refusal of the image itself.
#[test]
fn unserved_options_are_refused_by_name() {
    let srv = start(ServeLimits::default());
    let image = |detail: &str| {
        let part =
            format!(r#"{{"type":"image_url","image_url":{{"url":"u","detail":"{detail}"}}}}"#);
        post(
            "/v1/chat/completions",
            &format!(r#"{{"messages":[{{"role":"user","content":[{part}]}}]}}"#),
        )
    };
    let options = |rest: &str| {
        post(
            "/v1/completions",
            &format!(r#"{{"prompt":[1],"stream_options":{rest}}}"#),
        )
    };
    for (raw, param, message) in [
        (
            options(r#"{"include_usage":true}"#),
            "stream_options",
            "only allowed when stream is true",
        ),
        (
            options(r#"{"include_obfuscation":true},"stream":true"#),
            "stream_options",
            "only include_usage is served",
        ),
        (
            image("blurry"),
            "messages",
            "image_url.detail must be auto, low or high",
        ),
        (image("low"), "messages", "this model takes no image input"),
    ] {
        let r = srv.ask(&raw);
        assert!(r.starts_with("HTTP/1.1 400") && r.contains(message), "{r}");
        assert!(r.contains(&format!(r#""param":"{param}""#)), "{r}");
    }
}

/// The mock engine with a model that takes pictures.
fn picture_model() -> Model {
    use crate::admit::tests::{picture_files, FORM};
    // The same number of places as the mock engine's.
    let config = br#"{"vocab_size":100,"max_position_embeddings":1073741824}"#.to_vec();
    let info = crate::admit::served::tests::info_of(100, 1 << 30);
    let served = ServedModel::load(
        &info,
        &TextFiles {
            config,
            ..picture_files()
        },
        RULE,
    )
    .expect("loads");
    (
        model(TOKENIZER).0,
        Arc::new(
            served
                .with_pictures(Some(FORM))
                .expect("the words are tokens"),
        ),
    )
}

/// A chat with the picture `url` and a word.
fn picture_chat(url: &str) -> String {
    post(
        "/v1/chat/completions",
        &crate::admit::tests::chat_of(&[Ok(url), Err("hello")]),
    )
}

/// **Where the model takes pictures, a chat with one is answered over the socket**, and one that is
/// refused gets a 400 that says which picture and why. More chats at once than may have their
/// pictures read at once are all answered: a place for reading comes back, also after a picture
/// that turns out to be damaged.
#[test]
fn a_chat_with_a_picture_is_answered() {
    let srv = start_served(
        ServeLimits::default(),
        picture_model(),
        std::future::pending(),
    );
    // The same file cut off in its pixels. Its header is right, so only reading it finds the fault.
    let cut = &RED[..RED.len() - 32];
    // Every request is sent before the first answer is read.
    let kinds = [
        (RED, "HTTP/1.1 200", r#""prompt_tokens":6"#),
        (
            "http://a.b/c.png",
            "HTTP/1.1 400",
            "picture 1 of the chat: image_url.url must be a data URL",
        ),
        (
            cut,
            "HTTP/1.1 400",
            "picture 1 of the chat: the picture's file is damaged or cut off",
        ),
    ];
    let all = || (0..3 * PICTURES_AT_ONCE).map(|i| kinds[i % 3]);
    let sent: Vec<TcpStream> = all()
        .map(|(url, ..)| srv.open(&picture_chat(url)))
        .collect();
    for ((_, status, says), mut s) in all().zip(sent) {
        let r = String::from_utf8_lossy(&srv.read_rest(&mut s)).into_owned();
        assert!(r.starts_with(status) && r.contains(says), "{r}");
    }
}

/// A chat of text, with `more` letters beside its word.
fn text_chat(more: usize) -> String {
    let body = format!(
        r#"{{"messages":[{{"role":"user","content":"hello {}"}}],"max_tokens":2}}"#,
        " ".repeat(more)
    );
    post("/v1/chat/completions", &body)
}

/// Asserts that chats of text are answered: a short one, and one long enough for a blocking thread.
fn text_is_answered(srv: &Server) {
    for more in [0, 2 * INLINE_BODY] {
        assert!(
            srv.ask(&text_chat(more)).starts_with("HTTP/1.1 200"),
            "{more}"
        );
    }
}

/// How much of the room's `kib` KiB of memory is taken, in KiB.
fn taken(room: &PictureRoom, kib: usize) -> usize {
    kib - room.memory.available_permits()
}

/// What a chat with one picture takes of a room while it waits or is read, in KiB: the pixels and a
/// little text.
const ONE: usize = crate::admit::tests::FORM.size.bytes() / 1024 + 1;

/// **Neither pictures that wait nor bodies that come slowly hold up a chat of text, and no more
/// pictures are read at once than allowed.** The server serves two requests at once and has two
/// blocking threads. The one place for reading is taken, six chats with a picture wait for it, and
/// 64 clients send their body at a byte a second. Chats of text, short and long, are answered, and
/// a chat whose picture is refused is told so. The six are answered only once the place is free.
#[test]
fn waiting_pictures_hold_nobody_up() {
    let cfg = ServeLimits {
        max_requests: 2,
        ..ServeLimits::default()
    };
    let room = PictureRoom::new(&cfg, 1, BODIES);
    let srv = start_room(
        cfg,
        picture_model(),
        room.clone(),
        2,
        std::future::pending(),
    );
    let place = room.reading.clone().try_acquire_owned().expect("the place");
    let slow = picture_chat(RED);
    let (head, body) = slow.split_at(slow.find("\r\n\r\n").expect("a head") + 4);
    for _ in 0..64 {
        let (mut s, body) = (srv.open(head), body.as_bytes().to_vec());
        srv.rt.spawn(async move {
            for byte in body {
                if s.write_all(&[byte]).await.is_err() {
                    return;
                }
                tokio::time::sleep(Duration::from_secs(1)).await;
            }
        });
    }
    let mut waiting: Vec<TcpStream> = (0..6).map(|_| srv.open(&picture_chat(RED))).collect();
    assert!(
        eventually(|| taken(&room, BODIES) >= 6 * ONE),
        "six chats wait"
    );
    text_is_answered(&srv);
    assert!(srv
        .ask(&picture_chat("http://a.b/c.png"))
        .starts_with("HTTP/1.1 400"));
    for s in &mut waiting {
        let mut one = [0u8; 1];
        let early = srv.rt.block_on(async {
            tokio::time::timeout(Duration::from_millis(100), s.read(&mut one)).await
        });
        assert!(
            early.is_err(),
            "a picture was read while the one place was taken"
        );
    }
    drop(place);
    for mut s in waiting {
        assert!(srv.read_rest(&mut s).starts_with(b"HTTP/1.1 200"));
    }
    assert!(
        eventually(|| taken(&room, BODIES) == 0 && room.reading.available_permits() == 1),
        "all came back"
    );
}

/// **A picture waits only so long**: while the place for reading stays taken, the chat is refused
/// by name (503) after `place_timeout`, and the memory counted for it comes back.
#[test]
fn a_picture_does_not_wait_for_ever() {
    let cfg = ServeLimits {
        place_timeout: Duration::from_millis(300),
        ..ServeLimits::default()
    };
    let room = PictureRoom::new(&cfg, 1, BODIES);
    let srv = start_room(
        cfg,
        picture_model(),
        room.clone(),
        2,
        std::future::pending(),
    );
    let _place = room.reading.clone().try_acquire_owned().expect("the place");
    let r = srv.ask(&picture_chat(RED));
    assert!(
        r.starts_with("HTTP/1.1 503") && r.contains("too many pictures wait to be read; try again"),
        "{r}"
    );
    assert!(eventually(|| taken(&room, BODIES) == 0), "all came back");
}

/// **A chat whose client leaves stops waiting for its picture at once**, not when the
/// `place_timeout` of an hour is over: its counted memory and its place among the requests come
/// back.
#[test]
fn a_picture_whose_client_left_does_not_wait() {
    let cfg = ServeLimits {
        place_timeout: Duration::from_secs(3600),
        ..ServeLimits::default()
    };
    let room = PictureRoom::new(&cfg, 1, BODIES);
    let srv = start_room(
        cfg,
        picture_model(),
        room.clone(),
        2,
        std::future::pending(),
    );
    let _place = room.reading.clone().try_acquire_owned().expect("the place");
    let all = room.inside.available_permits();
    let left = srv.open(&picture_chat(RED));
    assert!(eventually(|| taken(&room, BODIES) >= ONE), "the chat waits");
    assert_eq!(room.inside.available_permits(), all - 1);
    srv.close(left);
    assert!(
        eventually(|| taken(&room, BODIES) == 0 && room.inside.available_permits() == all),
        "all came back"
    );
}

/// **The number of requests that wait for a blocking thread is bounded, even if their clients have
/// left**: both blocking threads wait at the engine, and clients send a request and hang up. The
/// request is a chat of about [`FREE`] bytes, none of which is counted, or one with a picture. Each
/// stays one of the 14 that may be inside, so after 12 of them the server is full and says so,
/// however many come. Once the threads go on, everything comes back and a small chat is answered.
#[test]
fn clients_that_leave_leave_no_line_behind() {
    for raw in [text_chat(FREE - 1024), picture_chat(RED)] {
        let cfg = ServeLimits {
            max_connections: 16,
            ..ServeLimits::default()
        };
        let room = PictureRoom::new(&cfg, 64, BODIES);
        let srv = start_room(
            cfg,
            picture_model(),
            room.clone(),
            2,
            std::future::pending(),
        );
        assert_eq!(room.inside.available_permits(), 14);
        let at_gate = post("/v1/completions", r#"{"prompt":[95],"max_tokens":2}"#);
        let mut busy = [srv.open(&at_gate), srv.open(&at_gate)];
        assert!(
            eventually(|| srv.at_gate.load(Ordering::SeqCst) == 2),
            "both threads wait"
        );
        let mut came = 0;
        while room.inside.available_permits() > 0 {
            assert!(
                came < 60,
                "{came} clients left, and {} may still come",
                room.inside.available_permits()
            );
            let client = srv.open(&raw);
            std::thread::sleep(Duration::from_millis(50));
            srv.close(client);
            // A request that was not read to its end before its client left takes no place.
            std::thread::sleep(Duration::from_millis(20));
            came += 1;
        }
        let r = srv.ask(&text_chat(0));
        assert!(r.starts_with("HTTP/1.1 503") && r.contains(BUSY), "{r}");
        *srv.gate.0.lock().expect("the gate") = true;
        srv.gate.1.notify_all();
        for s in &mut busy {
            assert!(srv.read_rest(s).starts_with(b"HTTP/1.1 200"));
        }
        assert!(
            eventually(|| room.inside.available_permits() == 14 && taken(&room, BODIES) == 0),
            "all came back"
        );
        text_is_answered(&srv);
    }
}

/// **What bodies and read pictures hold is counted before it is taken, and a request that finds no
/// room is refused by name (503)**: here a second picture, and a chat of more than [`FREE`] bytes.
/// A chat of text up to that size is answered all the same. Once there is room, both are answered.
/// A chat that would need more than the whole room is refused at once (413), and not told to try
/// again.
#[test]
fn bodies_and_pictures_are_counted() {
    let room = PictureRoom::new(&ServeLimits::default(), 1, BODIES);
    let srv = start_room(
        ServeLimits::default(),
        picture_model(),
        room.clone(),
        2,
        std::future::pending(),
    );
    let others = u32::try_from(BODIES - ONE - ONE / 2).expect("it fits");
    let others = room
        .memory
        .clone()
        .try_acquire_many_owned(others)
        .expect("the room is empty");
    let place = room.reading.clone().try_acquire_owned().expect("the place");
    let mut first = srv.open(&picture_chat(RED));
    assert!(
        eventually(|| room.memory.available_permits() <= ONE / 2),
        "the first chat waits"
    );
    for raw in [picture_chat(RED), text_chat(3 * FREE)] {
        let r = srv.ask(&raw);
        assert!(
            r.starts_with("HTTP/1.1 503")
                && r.contains("too many long bodies and pictures; try again"),
            "{r}"
        );
    }
    assert!(srv.ask(&text_chat(FREE - 1024)).starts_with("HTTP/1.1 200"));
    text_is_answered(&srv);
    drop((place, others));
    assert!(srv.read_rest(&mut first).starts_with(b"HTTP/1.1 200"));
    assert!(eventually(|| taken(&room, BODIES) == 0), "all came back");
    for raw in [picture_chat(RED), text_chat(3 * FREE)] {
        assert!(srv.ask(&raw).starts_with("HTTP/1.1 200"));
    }
    let r = srv.ask(&text_chat(BODIES * 1024 / ENCODING + 2 * FREE));
    assert!(
        r.starts_with("HTTP/1.1 413")
            && r.contains("reads at most about 3841283 bytes of text a request"),
        "{r}"
    );
    assert!(eventually(|| taken(&room, BODIES) == 0), "all came back");
}

/// **The longest prompt of a model of 131,072 places is never too long for the count**: as token
/// ids written with seven bytes each, as a text whose every letter is escaped, and as words of 16
/// bytes.
#[test]
fn the_longest_prompt_is_not_too_long_for_the_count() {
    const PLACES: usize = 131_072;
    let room = PictureRoom::new(&ServeLimits::default(), 1, BODIES);
    let srv = start_room(
        ServeLimits::default(),
        picture_model(),
        room.clone(),
        2,
        std::future::pending(),
    );
    let ids = format!("[{}     1]", "     1,".repeat(PLACES - 1));
    let texts = ["\\u4f60".repeat(PLACES), "of 16 bytes each".repeat(PLACES)]
        .map(|text| format!("\"hello {text}\""));
    for prompt in [ids].into_iter().chain(texts) {
        let r = srv.ask(&post(
            "/v1/completions",
            &format!(r#"{{"prompt":{prompt},"max_tokens":2}}"#),
        ));
        assert!(
            r.starts_with("HTTP/1.1 200"),
            "{} letters: {}",
            prompt.len(),
            &r[..r.len().min(400)]
        );
    }
    assert!(eventually(|| taken(&room, BODIES) == 0), "all came back");
}

/// **What a reply keeps of its prompt is counted until the reply is over**, streamed or not: here
/// 300,000 token ids whose reply never comes. When the client leaves, the memory comes back.
#[test]
fn a_replys_prompt_stays_counted() {
    for stream in [false, true] {
        let room = PictureRoom::new(&ServeLimits::default(), 1, BODIES);
        let srv = start_room(
            ServeLimits::default(),
            picture_model(),
            room.clone(),
            2,
            std::future::pending(),
        );
        let ids = 300_000;
        let body = format!(
            r#"{{"prompt":[98{}],"max_tokens":2,"stream":{stream}}}"#,
            ",1".repeat(ids - 1)
        );
        let client = srv.open(&post("/v1/completions", &body));
        let of_reply = (REPLY * beyond(ids)).div_ceil(1024);
        assert!(
            of_reply > 0 && eventually(|| srv.live.load(Ordering::SeqCst) == 1),
            "it runs"
        );
        assert!(
            eventually(|| taken(&room, BODIES) == of_reply),
            "{} KiB, not {of_reply}",
            taken(&room, BODIES)
        );
        std::thread::sleep(Duration::from_millis(200));
        assert_eq!(
            taken(&room, BODIES),
            of_reply,
            "while the reply is there, streamed {stream}"
        );
        srv.close(client);
        assert!(eventually(|| taken(&room, BODIES) == 0), "all came back");
    }
}

/// **A chat whose picture waits when the server closes is answered 503 at once.**
#[test]
fn closing_ends_the_wait_for_a_picture() {
    let (stop, stopped) = tokio::sync::oneshot::channel::<()>();
    let room = PictureRoom::new(&ServeLimits::default(), 1, BODIES);
    let srv = start_room(
        ServeLimits::default(),
        picture_model(),
        room.clone(),
        2,
        async { stopped.await.expect("the signal") },
    );
    let _place = room.reading.clone().try_acquire_owned().expect("the place");
    let mut waiting = srv.open(&picture_chat(RED));
    assert!(eventually(|| taken(&room, BODIES) >= ONE), "the chat waits");
    stop.send(()).expect("the server runs");
    let r = String::from_utf8_lossy(&srv.read_rest(&mut waiting)).into_owned();
    assert!(
        r.starts_with("HTTP/1.1 503") && r.contains(SHUTTING_DOWN),
        "{r}"
    );
}

/// **Requests never have all connections, also where the model takes pictures**: with 16
/// connections, clients that send their body slowly fill all but the two that are kept free. A
/// further request is refused by name, and `GET /health` is answered.
#[test]
fn slow_bodies_leave_connections() {
    let cfg = ServeLimits {
        max_connections: 16,
        max_requests: 2,
        ..ServeLimits::default()
    };
    let room = PictureRoom::new(&cfg, 1, BODIES);
    let srv = start_room(
        cfg,
        picture_model(),
        room.clone(),
        2,
        std::future::pending(),
    );
    let half = text_chat(100);
    let slow: Vec<TcpStream> = (0..14)
        .map(|_| srv.open(&half[..half.len() - 50]))
        .collect();
    // All must be in before anything is asked. A request that comes between them could take the
    // place of a slow one, which would then be refused, and the server would never be full.
    assert!(
        eventually(|| room.inside.available_permits() == 0),
        "all that are slow are in"
    );
    assert!(
        srv.ask(&text_chat(0)).starts_with("HTTP/1.1 503"),
        "the server is full"
    );
    assert!(srv
        .ask("GET /health HTTP/1.1\r\nHost: x\r\nConnection: close\r\n\r\n")
        .starts_with("HTTP/1.1 200"));
    drop(slow);
}

/// **A model with a Metaspace decoder is served, and a reply's text continues its prompt's**: token
/// 0 is `▁hello`; after a prompt with text both of the reply's tokens keep their space, after
/// `<bos>` alone the first loses it, streamed too.
#[test]
fn a_metaspace_reply_continues_its_prompt() {
    let decoder =
        r#"{"type":"Metaspace","replacement":"▁","prepend_scheme":"always","split":true}"#;
    let old =
        r#"{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":false,"use_regex":false}"#;
    assert!(TOKENIZER.contains(old) && TOKENIZER.contains(r#""hello":0"#));
    let tokenizer = TOKENIZER
        .replace(old, decoder)
        .replace(r#""hello":0"#, r#""▁hello":0"#);
    let srv = start_model(ServeLimits::default(), &tokenizer, std::future::pending());
    let ask = |prompt: u32, rest: &str| {
        srv.ask(&post(
            "/v1/completions",
            &format!(r#"{{"prompt":[{prompt}],"max_tokens":2{rest}}}"#),
        ))
    };
    let r = ask(1, "");
    assert!(r.contains(r#""text":" hello hello""#), "{r}");
    let r = ask(3, "");
    assert!(r.contains(r#""text":"hello hello""#), "{r}");
    let r = ask(3, r#","stream":true"#);
    assert!(
        r.contains(r#""text":"hello""#) && r.contains(r#""text":" hello""#),
        "{r}"
    );
}

/// **A long body is parsed and admitted off the connection's worker** and answered like a short
/// one: a text prompt of 12,000 bytes (2,000 tokens) past the inline limit.
#[test]
fn a_long_prompt_is_admitted_off_the_worker() {
    let srv = start(ServeLimits::default());
    let body = format!(
        r#"{{"prompt":"{}","max_tokens":2}}"#,
        "hello ".repeat(2_000)
    );
    assert!(body.len() > INLINE_BODY);
    let r = srv.ask(&post("/v1/completions", &body));
    assert!(
        r.starts_with("HTTP/1.1 200") && r.contains(r#""prompt_tokens":2000"#),
        "{}",
        &r[..r.len().min(400)]
    );
}

/// The request for an endless stream (budget 10^9).
const ENDLESS: &str = r#"{"prompt":[1],"max_tokens":1000000000,"stream":true}"#;

/// **A client that disconnects mid-stream frees its request**: the endless stream is dropped once
/// the connection closes.
#[test]
fn a_client_that_disconnects_frees_its_request() {
    let srv = start(ServeLimits::default());
    let mut c = srv.open(&post("/v1/completions", ENDLESS));
    assert!(srv.read_some(&mut c) > 0);
    assert_eq!(srv.live.load(Ordering::SeqCst), 1);
    srv.close(c);
    assert!(
        eventually(|| srv.live.load(Ordering::SeqCst) == 0),
        "the stream outlived its connection"
    );
}

/// **A slow client cannot hold up another stream**: one client asks for an endless stream and never
/// reads; another client's request is answered while the first stream is still alive (the order is
/// the evidence: a server that served one connection at a time would never answer it, since the
/// first stream does not end).
#[test]
fn a_slow_client_cannot_hold_up_another_stream() {
    let srv = start(ServeLimits {
        max_unsent: 64 << 10,
        ..ServeLimits::default()
    });
    let slow = srv.open(&post("/v1/completions", ENDLESS));
    assert!(eventually(|| srv.live.load(Ordering::SeqCst) == 1));
    let r = srv.ask(&post("/v1/completions", r#"{"prompt":[1],"max_tokens":3}"#));
    assert!(
        r.starts_with("HTTP/1.1 200") && r.contains(r#""text":"hellohellohello""#),
        "{r}"
    );
    assert!(
        eventually(|| srv.live.load(Ordering::SeqCst) == 1),
        "the slow client's stream should still be alive"
    );
    srv.close(slow);
    assert!(eventually(|| srv.live.load(Ordering::SeqCst) == 0));
}

/// **A reader that stops reading is cut by the write timeout**: its stream is freed though its
/// connection stays open. Control: with the timeout disabled, this test fails with "never freed".
#[test]
fn a_stalled_reader_is_cut_by_the_write_timeout() {
    let srv = start(ServeLimits {
        write_timeout: Duration::from_millis(500),
        max_unsent: 64 << 10,
        ..ServeLimits::default()
    });
    let held = srv.open(&post("/v1/completions", ENDLESS));
    assert!(eventually(|| srv.live.load(Ordering::SeqCst) == 1));
    assert!(
        eventually(|| srv.live.load(Ordering::SeqCst) == 0),
        "the stalled reader's stream was never freed"
    );
    srv.close(held);
}

/// **At most `max_requests` requests are served at once; a further one waits, and `/health`,
/// `/metrics` and `/v1/models` are answered**: with one place, held by a generation that never
/// ends, another client's request gets no reply, while those three are answered (one that needed a
/// place would get 503); once the first client leaves, the waiting request is answered. Without the
/// cap the request is answered at once and the first check fails.
#[test]
fn a_client_past_the_cap_waits_and_health_is_answered() {
    let srv = start(ServeLimits {
        max_requests: 1,
        ..ServeLimits::default()
    });
    let holder = srv.open(&post(
        "/v1/completions",
        r#"{"prompt":[98],"max_tokens":5}"#,
    ));
    assert!(eventually(|| srv.live.load(Ordering::SeqCst) == 1));
    let mut waiting = srv.open(&post("/v1/completions", r#"{"prompt":[1],"max_tokens":3}"#));
    let early = srv.rt.block_on(async {
        let mut buf = [0u8; 64];
        tokio::time::timeout(Duration::from_millis(500), waiting.read(&mut buf))
            .await
            .is_ok()
    });
    assert!(!early, "answered past the cap");
    for path in ["/health", "/metrics", "/v1/models"] {
        let r = srv.ask(&get("GET", path));
        assert!(r.starts_with("HTTP/1.1 200"), "{path}: {r}");
    }
    srv.close(holder);
    let r = String::from_utf8_lossy(&srv.read_rest(&mut waiting)).into_owned();
    assert!(
        r.starts_with("HTTP/1.1 200") && r.contains(r#""text":"hellohellohello""#),
        "{r}"
    );
}

/// **A request that waits too long for a place gets 503**, with `Retry-After` and `Connection:
/// close` (its body was not read).
#[test]
fn a_request_that_waits_too_long_gets_503() {
    let place_timeout = Duration::from_millis(500);
    let srv = start(ServeLimits {
        max_requests: 1,
        place_timeout,
        ..ServeLimits::default()
    });
    let holder = srv.open(&post(
        "/v1/completions",
        r#"{"prompt":[98],"max_tokens":5}"#,
    ));
    assert!(eventually(|| srv.live.load(Ordering::SeqCst) == 1));
    let mut waiting = srv.open(NEEDS_A_PLACE);
    let r = String::from_utf8_lossy(&srv.read_rest(&mut waiting)).to_ascii_lowercase();
    assert!(
        r.starts_with("http/1.1 503")
            && r.contains("retry-after: 1")
            && r.contains("connection: close"),
        "{r}"
    );
    srv.close(holder);
}

/// **Past `max_waiting` a request is refused at once**, with 503 and `Retry-After`, also when its
/// body is long. The one that waits goes on waiting, and is served. Without the limit the third
/// request would wait too, and be refused only after `place_timeout`, an hour here.
#[test]
fn past_the_waiting_ones_a_request_is_refused_at_once() {
    let place_timeout = Duration::from_secs(3600);
    let srv = start(ServeLimits {
        max_requests: 1,
        max_waiting: 1,
        place_timeout,
        ..ServeLimits::default()
    });
    let holder = srv.open(&post(
        "/v1/completions",
        r#"{"prompt":[98],"max_tokens":5}"#,
    ));
    assert!(eventually(|| srv.live.load(Ordering::SeqCst) == 1));
    let mut waiting = srv.open(&post("/v1/completions", r#"{"prompt":[1],"max_tokens":3}"#));
    let early = srv.rt.block_on(async {
        let mut buf = [0u8; 64];
        tokio::time::timeout(Duration::from_millis(500), waiting.read(&mut buf))
            .await
            .is_ok()
    });
    assert!(!early, "the first one past the cap waits");
    let long = format!(
        r#"{{"prompt":[1{}],"max_tokens":3}}"#,
        ",1".repeat(30 << 10)
    );
    for body in [r#"{"prompt":[1],"max_tokens":3}"#, &long] {
        let r = srv.ask(&post("/v1/completions", body)).to_ascii_lowercase();
        assert!(
            r.starts_with("http/1.1 503")
                && r.contains("retry-after: 1")
                && r.contains("try again"),
            "{r}"
        );
    }
    srv.close(holder);
    let r = String::from_utf8_lossy(&srv.read_rest(&mut waiting)).into_owned();
    assert!(
        r.starts_with("HTTP/1.1 200") && r.contains(r#""text":"hellohellohello""#),
        "{r}"
    );
}

/// **A request for what is not served takes no place**: with every place taken and as many waiting
/// as may, a wrong path, a wrong method and `/v1/embeddings` are answered at once, however many
/// come, with their bodies unread. With one waiting place free they leave it to a request that is
/// served. If they asked for a place, they would get 503, and one that waited would keep a real
/// request out.
#[test]
fn a_stray_request_takes_no_place() {
    let place_timeout = Duration::from_secs(3600);
    let srv = start(ServeLimits {
        max_requests: 1,
        max_waiting: 1,
        place_timeout,
        ..ServeLimits::default()
    });
    let holder = srv.open(&post(
        "/v1/completions",
        r#"{"prompt":[98],"max_tokens":5}"#,
    ));
    assert!(eventually(|| srv.live.load(Ordering::SeqCst) == 1));
    let strays = [
        (get("GET", "/favicon.ico"), 404),
        (post("/v1/complete", r#"{"prompt":[1]}"#), 404),
        (get("GET", "/v1/completions"), 405),
        (post("/health", ""), 405),
        (post("/v1/embeddings", r#"{"input":"a"}"#), 501),
    ];
    let answered = || {
        for (raw, status) in &strays {
            let r = srv.ask(raw);
            assert!(r.starts_with(&format!("HTTP/1.1 {status}")), "{raw}: {r}");
        }
    };
    // If one of these took the one waiting place, the real request would be refused.
    let open: Vec<_> = (0..40)
        .map(|i| srv.open(&strays[i % strays.len()].0))
        .collect();
    let mut waiting = srv.open(&post("/v1/completions", r#"{"prompt":[1],"max_tokens":3}"#));
    let early = srv.rt.block_on(async {
        let mut buf = [0u8; 64];
        tokio::time::timeout(Duration::from_millis(500), waiting.read(&mut buf))
            .await
            .is_ok()
    });
    assert!(!early, "the real one waits, and is not refused");
    answered();
    srv.close(holder);
    let r = String::from_utf8_lossy(&srv.read_rest(&mut waiting)).into_owned();
    assert!(r.starts_with("HTTP/1.1 200"), "{r}");
    answered();
    drop(open);
}

/// **As many idle connections close as new clients need, the longest idle first, and none that has
/// a request in hand.** Of 40 connections 5 are kept free. The others are 32 idle ones, one that is
/// served, one whose request waits, and the slot kept ready for the next client. Then 10 clients
/// come and stay. The first ten of the idle connections close, and no more do later. The one whose
/// request waits gets its answer, stays open, and is used for another request.
#[test]
fn as_many_give_way_as_clients_come() {
    const KEEP: &str = "GET /health HTTP/1.1\r\nHost: t\r\n\r\n";
    let hour = Duration::from_secs(3600);
    let limits = ServeLimits {
        max_connections: 40,
        max_requests: 1,
        head_timeout: hour,
        place_timeout: hour,
        ..ServeLimits::default()
    };
    let srv = start(limits);
    let holder = srv.open(&post(
        "/v1/completions",
        r#"{"prompt":[98],"max_tokens":5}"#,
    ));
    assert!(eventually(|| srv.live.load(Ordering::SeqCst) == 1));
    let mut busy = srv.open(NEEDS_A_PLACE);
    let idle = |n: usize| -> Vec<TcpStream> {
        (0..n)
            .map(|_| {
                let mut s = srv.open(KEEP);
                assert!(srv.read_some(&mut s) > 0);
                // So that it is certain which of them has been idle longest.
                std::thread::sleep(Duration::from_millis(5));
                s
            })
            .collect()
    };
    // With these, the holder, the one that waits and the slot that the accept loop holds for the
    // next client, 5 are free.
    let mut first = idle(32);
    std::thread::sleep(QUIET * 3);
    let closed = |of: &mut [TcpStream]| -> Vec<bool> {
        let ended = |s: &mut TcpStream| {
            let read = srv.rt.block_on(async {
                tokio::time::timeout(Duration::from_millis(5), s.read(&mut [0u8; 8])).await
            });
            matches!(read, Ok(Ok(0) | Err(_)))
        };
        of.iter_mut().map(ended).collect()
    };
    assert!(
        closed(&mut first).iter().all(|c| !c),
        "there was room for all"
    );
    let mut then = idle(10);
    for _ in 0..3 {
        std::thread::sleep(QUIET * 2);
        assert_eq!(
            closed(&mut first),
            (0..32).map(|i| i < 10).collect::<Vec<_>>(),
            "as many as came, the longest idle first"
        );
        assert!(closed(&mut then).iter().all(|c| !c), "those that came stay");
    }
    srv.close(holder);
    for _ in 0..2 {
        let mut buf = [0u8; 4096];
        let n = srv.rt.block_on(async {
            tokio::time::timeout(Duration::from_secs(10), busy.read(&mut buf)).await
        });
        let r = String::from_utf8_lossy(&buf[..n.expect("an answer").expect("read")])
            .to_ascii_lowercase();
        assert!(
            r.starts_with("http/1.1 400") && !r.contains("connection: close"),
            "{r}"
        );
        srv.rt
            .block_on(busy.write_all(NEEDS_A_PLACE.as_bytes()))
            .expect("its connection is open");
    }
}

/// **A connection that is asked to close sends its last bytes first**: a client that asked for 5 MB
/// and does not read them yet has been idle longest when others need its connection. It still gets
/// the whole reply, though the engine was done with it long before.
#[test]
fn a_connection_that_gives_way_sends_its_last_bytes() {
    // The size comes from a long token, not from many of them, which would take a build without
    // optimizations far too long.
    const TOKENS: usize = 2_000;
    let word = "hello".repeat(512);
    assert!(TOKENIZER.contains(r#""hello":0"#));
    let tokenizer = TOKENIZER.replace(r#""hello":0"#, &format!(r#""{word}":0"#));
    let limits = ServeLimits {
        max_connections: 8,
        ..ServeLimits::default()
    };
    let srv = start_model(limits, &tokenizer, std::future::pending());
    let body = format!(r#"{{"prompt":[1],"max_tokens":{TOKENS}}}"#);
    let ask = format!(
        "POST /v1/completions HTTP/1.1\r\nHost: t\r\nContent-Length: {}\r\n\r\n{body}",
        body.len()
    );
    let mut slow = srv.open(&ask);
    // Its first bytes have arrived, so the reply is complete and being sent.
    assert_eq!(
        srv.rt.block_on(slow.peek(&mut [0u8; 1])).expect("a reply"),
        1
    );
    std::thread::sleep(QUIET * 2);
    // More clients than there are connections, each of which gets its answer and stays.
    let others: Vec<_> = (0..12)
        .map(|_| {
            let mut s = srv.open("GET /health HTTP/1.1\r\nHost: t\r\n\r\n");
            assert!(srv.read_some(&mut s) > 0);
            s
        })
        .collect();
    std::thread::sleep(QUIET * 3);
    let mut raw = Vec::new();
    // It ends, so the connection was asked to close: otherwise it would stay open.
    let ends = srv.rt.block_on(async {
        tokio::time::timeout(Duration::from_secs(10), slow.read_to_end(&mut raw)).await
    });
    ends.expect("its connection was not called").expect("read");
    let raw = String::from_utf8(raw).expect("text");
    let (head, reply) = raw.split_once("\r\n\r\n").expect("a head");
    let head = head.to_ascii_lowercase();
    let length = head
        .split_once("content-length: ")
        .and_then(|(_, n)| n.lines().next()?.parse().ok());
    assert_eq!(
        (length, reply.matches("hello").count()),
        (Some(reply.len()), TOKENS * 512),
        "{head}"
    );
    drop(others);
}

/// A server with 5 of 40 connections kept free, and as many requests at once as connections.
fn forty() -> Server {
    let hour = Duration::from_secs(3600);
    start(ServeLimits {
        max_connections: 40,
        max_requests: 40,
        head_timeout: hour,
        ..ServeLimits::default()
    })
}

/// Which of `of` the server has closed. Their replies were read before.
fn closed(srv: &Server, of: &mut [TcpStream]) -> Vec<usize> {
    let ended = |s: &mut TcpStream| {
        let read = srv.rt.block_on(async {
            tokio::time::timeout(Duration::from_millis(5), s.read(&mut [0u8; 8])).await
        });
        matches!(read, Ok(Ok(0) | Err(_)))
    };
    (0..of.len()).filter(|i| ended(&mut of[*i])).collect()
}

/// **Replies that end together close only one connection, if one is missing**: 35 clients on
/// connections that stay open are answered at the same moment. With the slot kept ready for the
/// next client, one more is in use than should be. If each connection checked for itself, several
/// would see that one is missing, and all of those would close.
#[test]
fn replies_that_end_together_let_one_connection_go() {
    for _ in 0..4 {
        let srv = forty();
        let body = r#"{"prompt":[95],"max_tokens":2}"#;
        let ask = format!(
            "POST /v1/completions HTTP/1.1\r\nHost: t\r\nContent-Length: {}\r\n\r\n{body}",
            body.len()
        );
        let mut all: Vec<_> = (0..35).map(|_| srv.open(&ask)).collect();
        assert!(eventually(|| srv.at_gate.load(Ordering::SeqCst) == 35));
        *srv.gate.0.lock().expect("the gate") = true;
        srv.gate.1.notify_all();
        all.iter_mut().for_each(|s| assert!(srv.read_some(s) > 0));
        std::thread::sleep(QUIET * 4);
        assert_eq!(closed(&srv, &mut all).len(), 1);
    }
}

/// **`GET /health` on an idle connection counts as use**: the connection that was idle longest asks
/// once more, and the next one closes in its stead.
#[test]
fn a_short_request_on_an_idle_connection_counts_as_use() {
    const KEEP: &str = "GET /health HTTP/1.1\r\nHost: t\r\n\r\n";
    let srv = forty();
    let mut idle: Vec<_> = (0..34)
        .map(|_| {
            let mut s = srv.open(KEEP);
            assert!(srv.read_some(&mut s) > 0);
            std::thread::sleep(Duration::from_millis(3));
            s
        })
        .collect();
    std::thread::sleep(QUIET * 2);
    srv.rt
        .block_on(idle[0].write_all(KEEP.as_bytes()))
        .expect("its connection is open");
    assert!(srv.read_some(&mut idle[0]) > 0);
    std::thread::sleep(QUIET * 2);
    assert_eq!(closed(&srv, &mut idle), [0; 0], "there is room for all");
    let mut next = srv.open(KEEP);
    assert!(srv.read_some(&mut next) > 0);
    std::thread::sleep(QUIET * 2);
    assert_eq!(closed(&srv, &mut idle), [1]);
}

/// **A request that arrives together with a new client is answered on a connection that stays open,
/// or not at all**: the connection that has been idle longest sends a request at the moment when a
/// client comes and one connection has to close. It is never answered and told to close. There are
/// 16 connections with 2 kept free; with none free, every reply would close its connection.
#[test]
fn a_request_beside_a_new_client_keeps_its_connection() {
    let mut served = 0;
    for round in 0..12 {
        let srv = start(ServeLimits {
            max_connections: 16,
            head_timeout: Duration::from_secs(3600),
            ..ServeLimits::default()
        });
        let mut idle: Vec<_> = (0..13)
            .map(|_| {
                let mut s = srv.open(NEEDS_A_PLACE);
                assert!(srv.read_some(&mut s) > 0);
                s
            })
            .collect();
        std::thread::sleep(QUIET * 2);
        let first = &mut idle[0];
        let mut buf = [0u8; 4096];
        let n = srv.rt.block_on(async {
            let comes = async {
                TcpStream::connect(srv.addr.as_str())
                    .await
                    .expect("connect")
            };
            let asks = async { first.write_all(NEEDS_A_PLACE.as_bytes()).await };
            // They take turns at being first.
            let _new = if round % 2 == 0 {
                tokio::join!(comes, asks).0
            } else {
                tokio::join!(asks, comes).1
            };
            let read = tokio::time::timeout(Duration::from_secs(10), first.read(&mut buf)).await;
            tokio::time::sleep(QUIET / 2).await;
            read.expect("an answer or an end").unwrap_or(0)
        });
        if n > 0 {
            served += 1;
            let r = String::from_utf8_lossy(&buf[..n]).to_ascii_lowercase();
            assert!(
                r.starts_with("http/1.1 400") && !r.contains("connection: close"),
                "round {round}: {r}"
            );
            srv.rt
                .block_on(first.write_all(NEEDS_A_PLACE.as_bytes()))
                .expect("its connection is open");
            assert!(srv.read_some(first) > 0, "round {round}: it stays open");
        }
    }
    println!("{served} of 12 were served");
}

/// Requests that are served or wait leave connections free, whatever limits are asked for.
#[test]
fn requests_never_have_all_connections() {
    let all = |max_connections, max_requests, max_waiting| {
        let l = ServeLimits {
            max_connections,
            max_requests,
            max_waiting,
            ..ServeLimits::default()
        };
        (l.waiting(), l.kept())
    };
    assert_eq!(all(5120, 256, 256), (256, 64), "the server's own");
    assert_eq!(all(5120, 4096, 4096), (960, 64));
    assert_eq!(all(800, 700, 700), (36, 64), "lowered to the open files");
    assert_eq!(
        (all(2, 1, 8), all(1, 1, 8), all(3, 1, 8)),
        ((0, 1), (0, 1), (1, 1))
    );
}

/// **A full server with more clients than connections still answers `GET /health`, `/metrics` and
/// `/v1/models`**: every place is taken, more requests ask than may wait, each of their clients
/// leaves early and comes again, and more clients than there are connections open one and send
/// nothing, again and again. Each of the three is answered before ten times as many quiet
/// connections have closed as there are clients. Without the limit on waiting requests, or if quiet
/// connections did not close, one of them would not be answered for an hour. The test counts
/// connections, not time, since the server, its clients and this test share the machine's cores
/// with other tests.
#[test]
fn a_full_server_with_more_clients_than_connections_is_watched() {
    let hour = Duration::from_secs(3600);
    let limits = ServeLimits {
        max_connections: 256,
        max_requests: 4,
        max_waiting: 16,
        place_timeout: hour,
        head_timeout: hour,
        ..ServeLimits::default()
    };
    let srv = start(limits);
    let holders: Vec<_> = (0..4)
        .map(|_| {
            srv.open(&post(
                "/v1/completions",
                r#"{"prompt":[98],"max_tokens":5}"#,
            ))
        })
        .collect();
    assert!(eventually(|| srv.live.load(Ordering::SeqCst) == 4));
    let mut clients = Vec::new();
    let gave_way = Arc::new(AtomicUsize::new(0));
    for i in 0..320_u64 {
        let (at, gave_way) = (srv.addr.clone(), gave_way.clone());
        clients.push(srv.rt.spawn(async move {
            let asks = post(
                "/v1/completions",
                &format!(r#"{{"prompt":"{}"}}"#, "x".repeat(40 << 10)),
            );
            loop {
                let Ok(mut s) = TcpStream::connect(at.as_str()).await else {
                    continue;
                };
                if i < 40 {
                    // It asks, and leaves before it is served.
                    let _refused = s.write_all(asks.as_bytes()).await;
                    tokio::time::sleep(Duration::from_millis(10 + i)).await;
                } else {
                    // It sends nothing, until the server closes.
                    let mut buf = [0u8; 8];
                    let _closed = s.read(&mut buf).await;
                    gave_way.fetch_add(1, Ordering::SeqCst);
                }
            }
        }));
    }
    let (mut most, mut again) = (0, 0);
    for path in ["/health", "/metrics", "/v1/models"]
        .into_iter()
        .cycle()
        .take(45)
    {
        std::thread::sleep(Duration::from_millis(50));
        let before = gave_way.load(Ordering::SeqCst);
        let r = srv.ask_until_heard(&get("GET", path), &mut again);
        assert!(r.starts_with("HTTP/1.1 200"), "{path}: {r}");
        most = most.max(gave_way.load(Ordering::SeqCst) - before);
    }
    println!(
        "at most {most} connections gave way before an answer; {again} times one of those asking was closed unheard"
    );
    assert!(
        most <= 10 * clients.len(),
        "{most} connections gave way before an answer"
    );
    clients.iter().for_each(|c| c.abort());
    holders.into_iter().for_each(|h| srv.close(h));
}

/// **A client that left while it waited does not keep `/health` from being answered**: its body is
/// too long to have been read with its head, so the server has not noticed that it left, and it
/// still holds its connection. One connection is left beside it.
#[test]
fn a_waiting_client_that_left_does_not_block_health() {
    let limits = ServeLimits {
        max_connections: 3,
        max_requests: 1,
        ..ServeLimits::default()
    };
    let srv = start(limits);
    let holder = srv.open(&post(
        "/v1/completions",
        r#"{"prompt":[98],"max_tokens":5}"#,
    ));
    assert!(eventually(|| srv.live.load(Ordering::SeqCst) == 1));
    let gone = srv.open(&post(
        "/v1/completions",
        &format!(r#"{{"prompt":"{}"}}"#, "x".repeat(100 << 10)),
    ));
    srv.close(gone);
    assert!(srv.ask(&get("GET", "/health")).starts_with("HTTP/1.1 200"));
    srv.close(holder);
}

/// **A place is a request's, not its connection's**: with one place, a client that keeps its
/// connection open and asks again and again does not keep another client from being answered. If
/// its connection held the place, the other would get 503 once `place_timeout` is over.
#[test]
fn a_kept_connection_does_not_keep_a_place() {
    let srv = start(ServeLimits {
        max_requests: 1,
        ..ServeLimits::default()
    });
    let mut kept = srv.open("");
    for _ in 0..3 {
        srv.rt
            .block_on(kept.write_all(NEEDS_A_PLACE.as_bytes()))
            .expect("send");
        assert!(srv.read_some(&mut kept) > 0);
        let r = srv.ask(&post("/v1/completions", r#"{"prompt":[1],"max_tokens":3}"#));
        assert!(r.starts_with("HTTP/1.1 200"), "{r}");
    }
}

/// **A place is held while the engine takes the request, though its client left**: with one place,
/// five clients in turn send a request whose submit waits, and leave. The engine sees one submit at
/// a time. If the place came back when the connection closed, all five would be in the engine at
/// once.
#[test]
fn a_submit_whose_client_left_keeps_its_place() {
    let srv = start(ServeLimits {
        max_requests: 1,
        ..ServeLimits::default()
    });
    for _ in 0..5 {
        let c = srv.open(&post(
            "/v1/completions",
            r#"{"prompt":[95],"max_tokens":2}"#,
        ));
        assert!(eventually(|| srv.at_gate.load(Ordering::SeqCst) >= 1));
        std::thread::sleep(Duration::from_millis(100));
        srv.close(c);
        std::thread::sleep(Duration::from_millis(100));
    }
    let most = srv.at_gate.load(Ordering::SeqCst);
    *srv.gate.0.lock().expect("the gate") = true;
    srv.gate.1.notify_all();
    assert_eq!(most, 1, "submits in the engine at once");
    assert!(
        srv.ask(&post("/v1/completions", ""))
            .starts_with("HTTP/1.1 400"),
        "the place came back"
    );
    assert!(
        eventually(|| srv.live.load(Ordering::SeqCst) == 0),
        "the streams nobody took are dropped"
    );
}

/// **Clients that keep their connections busy do not shut out another**: two of them hold both
/// connections and ask again and again; a third client's `/health` is answered, since a reply sent
/// while no connection is left closes its own.
#[test]
fn busy_kept_connections_do_not_block_health() {
    const KEEP: &str = "GET /v1/models HTTP/1.1\r\nHost: t\r\n\r\n";
    let srv = start(ServeLimits {
        max_connections: 2,
        ..ServeLimits::default()
    });
    let mut kept = [srv.open(KEEP), srv.open(KEEP)];
    let mut health = srv.open(&get("GET", "/health"));
    let mut asked = 0;
    let answered = (0..50).any(|_| {
        for k in &mut kept {
            // Its connection may be closed by now; asking then fails, which is the point.
            asked += srv.rt.block_on(async {
                let mut buf = [0u8; 4096];
                let read = tokio::time::timeout(Duration::from_millis(50), k.read(&mut buf)).await;
                let sent = k.write_all(KEEP.as_bytes()).await;
                u32::from(matches!(read, Ok(Ok(n)) if n > 0) && sent.is_ok())
            });
        }
        srv.rt.block_on(async {
            let mut buf = [0u8; 64];
            matches!(tokio::time::timeout(Duration::from_millis(50), health.read(&mut buf)).await, Ok(Ok(n)) if n > 0)
        })
    });
    assert!(
        answered,
        "/health is not answered while two clients ask {asked} times on kept connections"
    );
}

/// **Connections past `max_connections` are not accepted, and a client that never sends is closed
/// when others need its connection**: with one connection in all, held by a client that sends
/// nothing, another client's request waits. The silent connection closes after [`QUIET`], long
/// before the head timeout, and the request is then answered. Without the cap the request would be
/// answered at once, and the check of the time would fail. An idle connection, whose request was
/// answered, closes for others too.
#[test]
fn a_silent_client_does_not_keep_the_last_connection() {
    let srv = start(ServeLimits {
        max_connections: 1,
        head_timeout: Duration::from_secs(3600),
        ..ServeLimits::default()
    });
    // The clock starts first: the silent one's quiet time runs from when the server takes it, so a
    // test that stalls here would see an answer sooner than that behind a clock of its own.
    let t = Instant::now();
    let mut silent = srv.open("");
    let r = srv.ask(&get("GET", "/health"));
    assert!(r.starts_with("HTTP/1.1 200"), "{r}");
    assert!(
        t.elapsed() > QUIET / 2,
        "answered after {:?}: the cap did not hold",
        t.elapsed()
    );
    assert_eq!(
        srv.read_rest(&mut silent),
        b"",
        "the silent connection is closed with nothing sent"
    );

    let srv = start(ServeLimits {
        max_connections: 4,
        head_timeout: Duration::from_secs(3600),
        ..ServeLimits::default()
    });
    let mut idle: Vec<_> = (0..3)
        .map(|_| srv.open("GET /health HTTP/1.1\r\nHost: t\r\n\r\n"))
        .collect();
    assert!(idle.iter_mut().all(|s| srv.read_some(s) > 0));
    let _silent = srv.open("");
    assert!(
        srv.ask(&get("GET", "/health")).starts_with("HTTP/1.1 200"),
        "one of the idle ones gave way"
    );
}

/// **With connections to spare a quiet one stays**, as long as the head timeout lets it: it is
/// closed only when others need it.
#[test]
fn a_quiet_client_stays_while_there_is_room() {
    let srv = start(ServeLimits::default());
    let mut quiet = srv.open("");
    std::thread::sleep(QUIET * 3);
    srv.rt
        .block_on(quiet.write_all(get("GET", "/health").as_bytes()))
        .expect("send");
    assert!(srv.read_rest(&mut quiet).starts_with(b"HTTP/1.1 200"));
}

/// **A connection kept open after a reply is closed once idle for the head timeout.**
#[test]
fn an_idle_connection_is_closed() {
    let srv = start(ServeLimits {
        head_timeout: Duration::from_millis(500),
        ..ServeLimits::default()
    });
    let mut idle = srv.open("GET /v1/models HTTP/1.1\r\nHost: t\r\n\r\n");
    let r = String::from_utf8_lossy(&srv.read_rest(&mut idle)).into_owned();
    assert!(
        r.starts_with("HTTP/1.1 200") && !r.to_ascii_lowercase().contains("connection: close"),
        "{r}"
    );
}

/// **Closing ends the streams in flight and reports why**: a stream that has sent tokens when the
/// stop signal comes ends with `abort` and `[DONE]` (followed only by the chunked encoding's last
/// frame); `run` returns the signal's name once it has drained.
#[test]
fn closing_ends_streams_and_returns_why() {
    // The test sends the stop itself, once the client has data of the stream: no clock says whether
    // there was one.
    let (stop, stopping) = tokio::sync::oneshot::channel::<()>();
    let srv = start_until(ServeLimits::default(), async move {
        stopping.await.expect("the test says stop")
    });
    let mut c = srv.open(&post("/v1/completions", ENDLESS));
    let mut rest = Vec::new();
    while !rest.windows(6).any(|w| w == b"data: ") {
        let more = srv.read_first(&mut c);
        assert!(!more.is_empty(), "closed before the stream began");
        rest.extend(more);
    }
    stop.send(()).expect("the server waits");
    // The client does not read for a while, so the stream waits on the full socket when the server
    // closes.
    std::thread::sleep(Duration::from_millis(600));
    rest.extend(srv.read_rest(&mut c));
    let tail = String::from_utf8_lossy(&rest[rest.len().saturating_sub(2000)..]).into_owned();
    assert!(
        tail.contains(r#""finish_reason":"abort""#) && tail.contains("data: [DONE]"),
        "{tail}"
    );
    assert_eq!(
        srv.stopped.recv_timeout(Duration::from_secs(10)),
        Ok("test")
    );
    assert!(eventually(|| srv.live.load(Ordering::SeqCst) == 0));
}

/// **A request that arrives while the server closes gets 503, not 500**, with `Connection: close`,
/// while a generation still drains (one whose stream never ends, so draining waits out its
/// timeout).
#[test]
fn a_request_while_closing_gets_503() {
    // The test sends the stop itself, once the server answers and the generation runs: a clock
    // would stop a slow host's server before that.
    let (stop, stopping) = tokio::sync::oneshot::channel::<()>();
    let cfg = ServeLimits {
        drain_timeout: Duration::from_secs(3),
        ..ServeLimits::default()
    };
    let srv = start_until(
        cfg,
        async move { stopping.await.expect("the test says stop") },
    );
    let held = srv.open(&post(
        "/v1/completions",
        r#"{"prompt":[98],"max_tokens":5}"#,
    ));
    assert!(srv.ask(&get("GET", "/health")).starts_with("HTTP/1.1 200"));
    assert!(
        eventually(|| srv.live.load(Ordering::SeqCst) == 1),
        "the generation runs"
    );
    stop.send(()).expect("the server waits");
    let drains =
        |r: String| r.starts_with("HTTP/1.1 503") && r.ends_with(r#"{"status":"draining"}"#);
    assert!(eventually(|| drains(srv.ask(&get("GET", "/health")))));
    let r = srv.ask(&post("/v1/completions", r#"{"prompt":[1],"max_tokens":3}"#));
    assert!(
        r.starts_with("HTTP/1.1 503") && r.contains("the server is shutting down"),
        "{r}"
    );
    assert!(r.to_ascii_lowercase().contains("connection: close"), "{r}");
    assert_eq!(
        srv.stopped.recv_timeout(Duration::from_secs(10)),
        Ok("test")
    );
    srv.close(held);
}

/// **Closing waits until a finished reply has been sent, not only generated**: a whole reply of 6
/// MB, more than the socket's buffers hold, whose client has not read it all when the stop signal
/// comes. `run` returns only after the client has read it, and every byte arrives. If closing
/// waited only for generations, `run` would return at once here, and the server's exit would cut
/// the reply.
#[test]
fn closing_waits_for_a_reply_to_be_sent() {
    // The size comes from a long token, not from many of them, since the first byte waits for the
    // whole generation.
    const TOKENS: usize = 2_400;
    let word = "hello".repeat(512);
    assert!(TOKENIZER.contains(r#""hello":0"#));
    let tokenizer = TOKENIZER.replace(r#""hello":0"#, &format!(r#""{word}":0"#));
    let (stop, stopped) = tokio::sync::oneshot::channel::<()>();
    let stop_signal = async move { stopped.await.expect("the test sends the signal") };
    let srv = start_model(ServeLimits::default(), &tokenizer, stop_signal);
    let mut c = srv.open(&post(
        "/v1/completions",
        &format!(r#"{{"prompt":[1],"max_tokens":{TOKENS}}}"#),
    ));
    // The first bytes come once the generation is over.
    let mut read = srv.read_some(&mut c);
    assert_eq!(srv.live.load(Ordering::SeqCst), 0, "the generation is over");
    stop.send(()).expect("the server waits for it");
    assert!(
        srv.stopped
            .recv_timeout(Duration::from_millis(500))
            .is_err(),
        "closed with the reply still unsent"
    );
    let rest = srv.read_rest(&mut c);
    read += rest.len();
    assert!(
        read > TOKENS * word.len() && rest.ends_with(b"}}"),
        "{read} bytes"
    );
    assert_eq!(
        srv.stopped.recv_timeout(Duration::from_secs(10)),
        Ok("test")
    );
}

/// **Closing does not wait for idle clients**: one connection that was answered and stays open, and
/// one that never sent anything, both far from their head timeout; the server closes the first and
/// returns.
#[test]
fn closing_does_not_wait_for_idle_connections() {
    let (stop, stopped) = tokio::sync::oneshot::channel::<()>();
    let srv = start_until(ServeLimits::default(), async move {
        stopped.await.expect("the test sends the signal")
    });
    let mut idle = srv.open("GET /health HTTP/1.1\r\nHost: t\r\n\r\n");
    let silent = srv.open("");
    assert!(srv.read_some(&mut idle) > 0);
    stop.send(()).expect("the server waits for it");
    assert_eq!(srv.stopped.recv_timeout(Duration::from_secs(5)), Ok("test"));
    assert_eq!(srv.read_rest(&mut idle), b"");
    srv.close(silent);
}

/// **A request that waits for a place when the server closes gets 503**, and does not wait for the
/// place.
#[test]
fn a_waiting_request_gets_503_when_the_server_closes() {
    let (stop, stopped) = tokio::sync::oneshot::channel::<()>();
    let limits = ServeLimits {
        max_requests: 1,
        drain_timeout: Duration::from_secs(3),
        ..ServeLimits::default()
    };
    let srv = start_until(limits, async move {
        stopped.await.expect("the test sends the signal")
    });
    let holder = srv.open(&post(
        "/v1/completions",
        r#"{"prompt":[98],"max_tokens":5}"#,
    ));
    assert!(eventually(|| srv.live.load(Ordering::SeqCst) == 1));
    let mut waiting = srv.open(NEEDS_A_PLACE);
    std::thread::sleep(Duration::from_millis(300));
    stop.send(()).expect("the server waits for it");
    let r = String::from_utf8_lossy(&srv.read_rest(&mut waiting)).to_ascii_lowercase();
    assert!(
        r.starts_with("http/1.1 503") && r.contains("connection: close"),
        "{r}"
    );
    assert_eq!(
        srv.live.load(Ordering::SeqCst),
        1,
        "the place was still held"
    );
    srv.close(holder);
}

/// **Closing answers a request that waits for a place, and one whose body has not arrived whole,
/// before the server ends**, both with 503 and without waiting for the rest of the body. The server
/// runs on one thread whose runtime ends when `run` returns, as in `serve`: a `run` that does not
/// count these requests returns before either is answered.
#[test]
fn requests_not_yet_served_are_answered_before_the_server_ends() {
    let (stop, stopped) = tokio::sync::oneshot::channel::<()>();
    let (tell, addr) = std::sync::mpsc::channel();
    let server = std::thread::spawn(move || {
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .expect("runtime");
        run_to_end(rt, async {
            let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
            tell.send(listener.local_addr().expect("address").to_string())
                .expect("the test waits");
            let (engine, served) = model(TOKENIZER);
            let stop = async {
                stopped.await.expect("the test sends the signal");
                "test"
            };
            run(
                listener,
                engine,
                served,
                ServeLimits {
                    max_requests: 1,
                    ..ServeLimits::default()
                },
                stop,
            )
            .await
        })
    });
    let addr = addr.recv().expect("the server's address");
    let clients = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("runtime");
    let connect = |raw: &'static str| {
        let s = clients.block_on(async {
            let mut s = TcpStream::connect(addr.as_str()).await.expect("connect");
            s.write_all(raw.as_bytes()).await.expect("send");
            s
        });
        std::thread::sleep(Duration::from_millis(200));
        s
    };
    let mut holder =
        connect("POST /v1/completions HTTP/1.1\r\nHost: t\r\nContent-Length: 100\r\n\r\n{");
    let mut waiting = connect(NEEDS_A_PLACE);
    stop.send(()).expect("the server waits for it");
    assert_eq!(server.join().expect("the server ends"), "test");
    for s in [&mut waiting, &mut holder] {
        let mut out = Vec::new();
        clients.block_on(s.read_to_end(&mut out)).expect("read");
        let r = String::from_utf8_lossy(&out);
        assert!(r.starts_with("HTTP/1.1 503"), "{r}");
    }
}

/// **The server's exit does not wait for a blocking thread without limit**: one that would run 30 s
/// more is still running when the runtime has ended (the order is the evidence, not a time).
#[test]
fn the_exit_is_bounded() {
    let rt = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(1)
        .build()
        .expect("runtime");
    let (release, released) = std::sync::mpsc::channel::<()>();
    let (tell, started) = std::sync::mpsc::channel();
    let over = Arc::new(AtomicBool::new(false));
    let done = over.clone();
    run_to_end(rt, async move {
        tokio::task::spawn_blocking(move || {
            tell.send(()).expect("the test waits");
            // Ends when the test lets go of `release`, or by itself after 30 s.
            let ended = released.recv_timeout(Duration::from_secs(30)).is_ok();
            assert!(!ended, "nothing is sent");
            done.store(true, Ordering::SeqCst);
        });
        started.recv().expect("the blocking thread runs");
    });
    assert!(
        !over.load(Ordering::SeqCst),
        "the exit waited for the blocking thread to end"
    );
    drop(release);
}

/// **A request whose body is not read to its end is answered with `Connection: close`** (what
/// follows on the connection is the rest of that body): a length past the cap, a chunked body past
/// the cap, a body that does not arrive in time, and one sent where nothing is served. The controls
/// are a refusal after a whole body and one without a body, which keep the connection.
#[test]
fn an_unread_body_closes_the_connection() {
    let body_timeout = Duration::from_millis(300);
    let srv = start(ServeLimits {
        max_body: 1024,
        body_timeout,
        ..ServeLimits::default()
    });
    let head = "POST /v1/completions HTTP/1.1\r\nHost: t\r\n";
    let first = |raw: &str| {
        let mut s = srv.open(raw);
        let mut buf = vec![0u8; 4096];
        let n = srv
            .rt
            .block_on(async {
                tokio::time::timeout(Duration::from_secs(10), s.read(&mut buf)).await
            })
            .expect("a reply in time")
            .expect("read");
        String::from_utf8_lossy(&buf[..n]).to_ascii_lowercase()
    };
    let chunk = "x".repeat(0x800);
    for (raw, status) in [
        (format!("{head}Content-Length: 999999\r\n\r\n{{}}"), "413"),
        (
            format!("{head}Transfer-Encoding: chunked\r\n\r\n800\r\n{chunk}\r\n"),
            "413",
        ),
        (format!("{head}Content-Length: 100\r\n\r\n{{"), "400"),
        (
            "POST /v1/other HTTP/1.1\r\nHost: t\r\nContent-Length: 999999\r\n\r\n{}".to_string(),
            "404",
        ),
        (
            "POST /health HTTP/1.1\r\nHost: t\r\nContent-Length: 999999\r\n\r\n{}".to_string(),
            "405",
        ),
        (
            "POST /v1/embeddings HTTP/1.1\r\nHost: t\r\nContent-Length: 999999\r\n\r\n{}"
                .to_string(),
            "501",
        ),
    ] {
        let r = first(&raw);
        assert!(
            r.starts_with(&format!("http/1.1 {status}")) && r.contains("\r\nconnection: close\r\n"),
            "{r}"
        );
    }
    let r = first(&format!("{head}Content-Length: 1\r\n\r\n{{"));
    assert!(
        r.starts_with("http/1.1 400") && !r.contains("connection: close"),
        "{r}"
    );
    let r = first("GET /v1/other HTTP/1.1\r\nHost: t\r\n\r\n");
    assert!(
        r.starts_with("http/1.1 404") && !r.contains("connection: close"),
        "{r}"
    );
}

/// **An address that is taken is refused with the reason**, before anything is served.
#[test]
fn a_taken_address_is_refused_by_name() {
    let first = listen(
        &Listen {
            host: [127, 0, 0, 1],
            port: 0,
        },
        ServeLimits::default(),
    )
    .expect("a free port");
    let port = first.port().expect("its port");
    let second = listen(
        &Listen {
            host: [127, 0, 0, 1],
            port,
        },
        ServeLimits::default(),
    );
    let why = second.err().expect("two servers on one port").to_string();
    assert!(
        why.starts_with(&format!("cannot listen on 127.0.0.1:{port}: ")),
        "{why}"
    );
}

/// **A client that connects between listening and serving is answered** once the server serves.
#[test]
fn a_client_that_connects_before_serving_is_answered() {
    let on = listen(
        &Listen {
            host: [127, 0, 0, 1],
            port: 0,
        },
        ServeLimits::default(),
    )
    .expect("a free port");
    let port = on.port().expect("its port");
    let Listening {
        rt,
        listener,
        limits,
        stops: _,
    } = on;
    let mut early = rt
        .block_on(TcpStream::connect(("127.0.0.1", port)))
        .expect("it listens");
    let ask = b"GET /health HTTP/1.1\r\nHost: m\r\nConnection: close\r\n\r\n";
    rt.block_on(early.write_all(ask)).expect("sent");
    let (engine, served) = model(TOKENIZER);
    let reply = run_to_end(rt, async move {
        let (told, tell) = tokio::sync::oneshot::channel::<()>();
        let server = tokio::spawn(run(listener, engine, served, limits, async move {
            tell.await.ok();
            "the test is over"
        }));
        let mut reply = String::new();
        early.read_to_string(&mut reply).await.expect("a reply");
        told.send(()).ok();
        assert_eq!(server.await.expect("no panic"), "the test is over");
        reply
    });
    assert!(reply.starts_with("HTTP/1.1 200"), "{reply}");
}

/// Set in the process that the test below starts: the signals that it sends itself.
const STOPS: &str = "CORAL_TEST_STOPS";

/// Listens, gets the signals `stops` before it serves, and then serves. Says how that ended.
fn stopped_before_it_serves(stops: &str) {
    let at = Listen {
        host: [127, 0, 0, 1],
        port: 0,
    };
    let on = listen(&at, ServeLimits::default()).expect("listens");
    for stop in stops.split(' ') {
        let sent = std::process::Command::new("kill")
            .args([stop, &std::process::id().to_string()])
            .status();
        assert!(sent.expect("kill runs").success());
    }
    // Time for the system to end the process, if the signals are still its own.
    std::thread::sleep(Duration::from_millis(200));
    let (engine, served) = model(TOKENIZER);
    let served = Arc::try_unwrap(served).unwrap_or_else(|_| panic!("one owner"));
    let engine = Arc::try_unwrap(engine).unwrap_or_else(|_| panic!("one owner"));
    println!("ended: {:?}", serve(engine, served, on));
}

/// **A signal that comes once the server listens closes it, even if it does not serve yet.** The
/// line that says the server is ready is printed between the two. A second signal changes nothing.
/// If the frontend took the signals over only when it begins to serve, the first one would kill the
/// process.
#[test]
fn a_stop_between_listening_and_serving_closes_the_server() {
    if let Ok(stops) = std::env::var(STOPS) {
        return stopped_before_it_serves(&stops);
    }
    for (stops, by) in [
        ("-TERM", "Terminate"),
        ("-INT", "Interrupt"),
        ("-TERM -TERM", "Terminate"),
    ] {
        let name = "transport::tests::a_stop_between_listening_and_serving_closes_the_server";
        let test = std::env::current_exe().expect("this test's program");
        let out = std::process::Command::new(test)
            .args(["--exact", name, "--nocapture"])
            .env(STOPS, stops)
            .output();
        let out = out.expect("a process");
        let said = String::from_utf8_lossy(&out.stdout);
        assert!(
            out.status.success() && said.contains(&format!("ended: Ok(Signal({by}))")),
            "{stops}: {:?}, {said}",
            out.status
        );
    }
}
