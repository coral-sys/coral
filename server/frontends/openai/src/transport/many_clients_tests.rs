//! **Many clients at once, and each gets its own reply**: whole ones and streams, completions and
//! chats, over real sockets. The engine's tokens depend on the whole request as it arrived: its
//! inputs, each parameter with its name, and its rule. So a token of another client, or a field
//! that was lost or mixed up on the way in, shows in the text of the reply.
use super::tests::eventually;
use super::*;
use crate::admit::served::tests::{RULE, TOKENIZER_CONFIG};
use crate::admit::TextFiles;
use coral_frontend_traits::{Health, Metrics, OutputStream};
use coral_runtime_requests::{
    ChunkWire, EndWire, ModelInfo, RequestWire, RuleInfo, StreamItemWire, SubmitErrorWire,
};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpStream;
use tokio::runtime::Runtime;
use tokio::sync::Barrier;

/// The ids of the tokens that have a text of their own, two letters each: `A0` to `I9`.
const TEXTS: std::ops::Range<u32> = 10..100;

fn text(token: u32) -> String {
    let n = (token - TEXTS.start) as u8;
    format!("{}{}", char::from(b'A' + n / 10), n % 10)
}

/// A tokenizer whose texts join without a space.
fn tokenizer() -> String {
    let vocab: String = TEXTS.map(|t| format!(r#","{}":{t}"#, text(t))).collect();
    format!(
        r#"{{"version":"1.0","truncation":null,"padding":null,"added_tokens":[{{"id":2,"content":"<eos>","single_word":false,"lstrip":false,
        "rstrip":false,"normalized":false,"special":true}}],"normalizer":null,"pre_tokenizer":{{"type":"WhitespaceSplit"}},"post_processor":null,
        "decoder":{{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":false,"use_regex":false}},
        "model":{{"type":"WordLevel","vocab":{{"<eos>":2,"<unk>":4{vocab}}},"unk_token":"<unk>"}}}}"#
    )
}

/// Token `k` of the answer to `r`. (FNV-1a over every field, then a step of a mixing function for
/// each place.)
fn token(r: &RequestWire, k: u32) -> u32 {
    let mut hash = 0xcbf2_9ce4_8422_2325_u64;
    let mut add = |bytes: &[u8]| {
        for b in bytes {
            hash = (hash ^ u64::from(*b)).wrapping_mul(0x0100_0000_01b3);
        }
    };
    for t in r.inputs.iter().chain(&r.params) {
        add(t.name.as_bytes());
        add(format!("{:?}{:?}", t.data.codec, t.data.shape).as_bytes());
        add(&t.data.bytes);
    }
    add(&r.rule.to_le_bytes());
    let mut x = hash.wrapping_add(u64::from(k + 1).wrapping_mul(0x9e37_79b9_7f4a_7c15));
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x ^= x >> 27;
    TEXTS.start + (x % u64::from(TEXTS.end - TEXTS.start)) as u32
}

/// An engine that answers each request with its own tokens. Only every third look at a stream finds
/// an item, so a reply waits before each one, and the replies are written in turns.
#[derive(Default)]
struct Own(Arc<Seen>);

/// What the engine saw of its requests, which it numbers in the order of their arrival: 0, 1, 2 ...
#[derive(Default)]
struct Seen {
    came: AtomicU64,
    live: AtomicU64,
    /// The most streams that were live at once.
    together: AtomicU64,
    /// The requests whose streams were dropped, in that order.
    over: std::sync::Mutex<Vec<u64>>,
    /// While it is set, a stream gives its first [`FIRST`] tokens and no more.
    held: AtomicBool,
    /// While it is set, every item of a stream is ready at once.
    ready: AtomicBool,
    /// While it is set, a look at a stream gives the last token that is ready, and those before it
    /// are lost.
    last_only: AtomicBool,
}

/// How many tokens a stream gives while it is held.
const FIRST: u32 = 3;

struct OwnStream {
    number: u64,
    request: RequestWire,
    next: u32,
    most: u32,
    looks: u32,
    seen: Arc<Seen>,
}

impl Drop for OwnStream {
    fn drop(&mut self) {
        self.seen
            .over
            .lock()
            .expect("no panic held it")
            .push(self.number);
        self.seen.live.fetch_sub(1, Ordering::SeqCst);
    }
}

impl OutputStream for OwnStream {
    fn try_next(&mut self) -> Option<StreamItemWire> {
        self.looks += 1;
        let held = self.next >= FIRST && self.seen.held.load(Ordering::SeqCst);
        let ready = self.seen.ready.load(Ordering::SeqCst) || self.looks.is_multiple_of(3);
        if !ready || self.next > self.most || held {
            return None;
        }
        if self.seen.last_only.load(Ordering::SeqCst) && self.next < self.most {
            self.next = self.most - 1;
        }
        let at = self.next;
        self.next += 1;
        if at == self.most {
            return Some(StreamItemWire::End(EndWire::Done));
        }
        let data = coral_runtime_requests::tensor::of_u32s(&[token(&self.request, at)]);
        Some(StreamItemWire::Chunk(ChunkWire {
            at: at.into(),
            data,
            settled: true,
        }))
    }

    fn stop(self, _: u32) {}
}

impl WakeOn<Waker> for OwnStream {
    fn wake_on(&mut self, w: Waker) {
        w.wake();
    }
}

impl EngineClient for Own {
    type Stream = OwnStream;

    fn submit(&self, request: RequestWire) -> Result<OwnStream, SubmitErrorWire> {
        let budget = request
            .params
            .iter()
            .find(|t| t.name == "max_new")
            .ok_or(SubmitErrorWire::Invalid)?;
        let most = coral_runtime_requests::tensor::words(&budget.data)
            .and_then(|mut w| w.next())
            .ok_or(SubmitErrorWire::Invalid)?;
        let live = self.0.live.fetch_add(1, Ordering::SeqCst) + 1;
        self.0.together.fetch_max(live, Ordering::SeqCst);
        let number = self.0.came.fetch_add(1, Ordering::SeqCst);
        let most = u32::try_from(most).expect("a budget");
        Ok(OwnStream {
            number,
            request,
            next: 0,
            most,
            looks: 0,
            seen: Arc::clone(&self.0),
        })
    }

    fn model_info(&self) -> ModelInfo {
        let rules = vec![RuleInfo {
            id: "coral/sample-one".into(),
            words: vec![100],
        }];
        ModelInfo {
            name: b"m".to_vec(),
            rules,
            max_request_tokens: 4096,
            width: 1,
        }
    }

    fn health(&self) -> Health {
        Health::Serving
    }

    fn metrics(&self) -> Metrics {
        Metrics {
            running: self.0.live.load(Ordering::SeqCst),
            waiting: 0,
        }
    }

    fn shutdown(&self) {}
}

/// What client `i` asks: the route, whether as a stream, and the body. The clients of an even
/// number and the next have the same prompt and differ only in their parameters.
fn asked(i: u32) -> (Kind, bool, String) {
    let (stream, chat) = (i.is_multiple_of(2), i % 4 > 1);
    let prompt: Vec<u32> = (0..3 + i / 2 % 5)
        .map(|k| TEXTS.start + (i / 2 * 7 + k * 11) % 90)
        .collect();
    let rest = format!(
        r#""max_tokens":{},"seed":{},"temperature":{},"top_k":{},"stream":{stream}"#,
        20 + i % 9,
        5_000_000_000_u64 + u64::from(i),
        0.5 + f64::from(i) / 128.0,
        1 + i % 7,
    );
    if chat {
        let said: Vec<String> = prompt.iter().map(|t| text(*t)).collect();
        let body = format!(
            r#"{{"messages":[{{"role":"user","content":"{}"}}],{rest}}}"#,
            said.join(" ")
        );
        (Kind::Chat, stream, body)
    } else {
        (
            Kind::Completion,
            stream,
            format!(r#"{{"prompt":{prompt:?},{rest}}}"#),
        )
    }
}

/// The body of the reply `raw`, or as much of it as came, without the chunk lengths if it was sent
/// in chunks; and whether it is complete by its own count: as many bytes as its head says, or the
/// empty chunk at its end and nothing after it. `None`: its head has not arrived yet.
fn body(raw: &[u8]) -> Option<(String, bool)> {
    let raw = String::from_utf8(raw.to_vec()).expect("ASCII");
    let (head, mut rest) = raw.split_once("\r\n\r\n")?;
    assert!(head.starts_with("HTTP/1.1 200"), "{raw}");
    let head = head.to_ascii_lowercase();
    if !head.contains("transfer-encoding: chunked") {
        let length = head
            .split_once("content-length: ")
            .and_then(|(_, n)| n.lines().next()?.parse().ok());
        return Some((rest.into(), length == Some(rest.len())));
    }
    let mut out = String::new();
    while let Some((length, more)) = rest.split_once("\r\n") {
        let n = usize::from_str_radix(length, 16).expect("a chunk's length");
        if n == 0 {
            return Some((out, more == "\r\n"));
        }
        let Some(after) = more.get(n + 2..) else {
            out.push_str(&more[..n.min(more.len())]);
            break;
        };
        out.push_str(&more[..n]);
        rest = after;
    }
    Some((out, false))
}

/// One event of a stream: whether it opens a chat's message, its text, and why the reply ended, if
/// it says so.
type Event = (bool, String, Option<String>);

/// The events in `events`, each ended by an empty line. `[DONE]` becomes one without text, with
/// `[DONE]` as its reason. All must be of one reply.
fn events(events: &str, kind: Kind) -> Vec<Event> {
    let value = |of: &str, key: &str| {
        of.split_once(key)
            .map(|(_, v)| v.split(['"', ',']).next().unwrap_or("").to_string())
    };
    let mut ids = std::collections::BTreeSet::new();
    let mut out = Vec::new();
    for e in events.split_terminator("\n\n") {
        let e = e
            .strip_prefix("data: ")
            .unwrap_or_else(|| panic!("not an event: {e:?}"));
        if e == "[DONE]" {
            out.push((false, String::new(), Some(e.into())));
            continue;
        }
        assert!(
            e.starts_with('{') && e.ends_with('}') && whole_json(e),
            "part of an event: {e}"
        );
        ids.extend(value(e, r#""id":""#));
        let text = value(
            e,
            if kind == Kind::Chat {
                r#""content":""#
            } else {
                r#""text":""#
            },
        );
        let reason = value(e, r#""finish_reason":""#);
        out.push((
            e.contains(r#""role":"assistant""#),
            text.unwrap_or_else(|| panic!("no text: {e}")),
            reason,
        ));
    }
    assert!(ids.len() <= 1, "events of several replies: {events}");
    out
}

/// Every brace and bracket of `json` is closed. (No text here has one in it.)
fn whole_json(json: &str) -> bool {
    let n = |c: char| json.matches(c).count();
    n('{') == n('}') && n('[') == n(']')
}

/// The events of the stream that answers with `own`: a chat's opening, one for each token, the end,
/// and `[DONE]`.
fn stream_of(own: &[u32], kind: Kind) -> Vec<Event> {
    let open = (kind == Kind::Chat).then(|| (true, String::new(), None));
    let tokens = own.iter().map(|t| (false, text(*t), None));
    let end = ["length", "[DONE]"].map(|why| (false, String::new(), Some(why.into())));
    open.into_iter().chain(tokens).chain(end).collect()
}

/// A server over an [`Own`]: what its engine sees, the model it serves, its address, and its
/// runtime, whose end is the server's.
fn serving() -> (Arc<Seen>, Arc<ServedModel>, String, Runtime) {
    let engine = Arc::new(Own::default());
    let files = TextFiles {
        tokenizer: Some(tokenizer().into_bytes()),
        tokenizer_config: Some(TOKENIZER_CONFIG.as_bytes().to_vec()),
        config: br#"{"vocab_size":100,"max_position_embeddings":4096,"eos_token_id":2}"#.to_vec(),
        ..TextFiles::default()
    };
    let served = Arc::new(ServedModel::load(&engine.model_info(), &files, RULE).expect("loads"));
    let rt = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(4)
        .enable_all()
        .build()
        .expect("a runtime");
    let listener = rt.block_on(TcpListener::bind("127.0.0.1:0")).expect("bind");
    let at = listener.local_addr().expect("an address").to_string();
    let seen = Arc::clone(&engine.0);
    rt.spawn(run(
        listener,
        engine,
        Arc::clone(&served),
        ServeLimits::default(),
        std::future::pending::<()>(),
    ));
    (seen, served, at, rt)
}

/// The tokens that the engine answers `body` with, from the request that the frontend makes of it
/// alone.
fn own_tokens(served: &ServedModel, kind: Kind, body: &str) -> Vec<u32> {
    let admitted = prepare(
        kind,
        served,
        body.as_bytes().to_vec(),
        None,
        &RequestRoom::new(&ServeLimits::default(), 1, false),
        &mut Share::default(),
    );
    let Ok((_, admitted)) = admitted else {
        panic!("{body} is refused")
    };
    (0..admitted.max_new)
        .map(|k| token(&admitted.request, k))
        .collect()
}

/// The HTTP request with `body`. `last`: the connection closes after the reply.
fn http(kind: Kind, body: &str, last: bool) -> String {
    let path = if kind == Kind::Chat {
        "/v1/chat/completions"
    } else {
        "/v1/completions"
    };
    let close = if last { "Connection: close\r\n" } else { "" };
    format!(
        "POST {path} HTTP/1.1\r\nHost: t\r\nContent-Length: {}\r\n{close}\r\n{body}",
        body.len()
    )
}

/// **Every client gets its own reply, whole, once and in order**: 64 at once, each on its own
/// connection, half of them streams, half of them chats. Some read slowly. Some hang up in the
/// middle, and what they had received by then must be theirs too.
#[test]
fn many_clients_get_their_own_replies() {
    const CLIENTS: u32 = 64;
    let (seen, served, at, rt) = serving();
    let own: Vec<Vec<u32>> = (0..CLIENTS)
        .map(asked)
        .map(|(kind, _, body)| own_tokens(&served, kind, &body))
        .collect();
    assert!(
        (0..own.len()).all(|i| own[..i].iter().all(|o| o[..8] != own[i][..8])),
        "two clients have the same tokens"
    );

    let all = Arc::new(Barrier::new(CLIENTS as usize));
    let clients: Vec<_> = (0..CLIENTS)
        .zip(own)
        .map(|(i, own)| rt.spawn(client(i, at.clone(), own, Arc::clone(&all))))
        .collect();
    for c in clients {
        rt.block_on(c).expect("a client got something else");
    }
    assert!(
        eventually(|| seen.live.load(Ordering::SeqCst) == 0),
        "a request outlived its client"
    );
}

/// Client `i`: asks at the same time as `all` others, reads its reply, and compares it with its
/// `own` tokens.
async fn client(i: u32, at: String, own: Vec<u32>, all: Arc<Barrier>) {
    let (kind, stream, asks) = asked(i);
    let mut s = TcpStream::connect(at).await.expect("connect");
    all.wait().await;
    s.write_all(http(kind, &asks, true).as_bytes())
        .await
        .expect("send");
    let (leaves, slow) = (stream && i.is_multiple_of(6), i.is_multiple_of(5));
    // The events that arrived whole, and the number of tokens in them.
    let had = |raw: &[u8]| -> Vec<Event> {
        let came = body(raw).and_then(|(b, _)| Some(events(b.rsplit_once("\n\n")?.0, kind)));
        came.unwrap_or_default()
    };
    let tokens = |events: &[Event]| events.iter().filter(|e| !e.1.is_empty()).count();
    let (mut raw, mut buf) = (Vec::new(), [0u8; 512]);
    loop {
        let read = tokio::time::timeout(Duration::from_secs(20), s.read(&mut buf)).await;
        let n = read.expect("bytes in time").expect("read");
        raw.extend(&buf[..n]);
        if n == 0 || leaves && tokens(&had(&raw)) >= 3 {
            break;
        }
        if slow {
            tokio::time::sleep(Duration::from_millis(2)).await;
        }
    }
    drop(s);
    if leaves {
        let (got, all) = (had(&raw), stream_of(&own, kind));
        assert!(
            (3..own.len()).contains(&tokens(&got)) && all.starts_with(&got),
            "client {i}, who left: {got:?}, not of {all:?}"
        );
        return;
    }
    is_reply(&format!("client {i}"), &raw, &own, kind, stream);
}

/// Asserts that `raw` is the whole reply that answers with `own`, and nothing after it.
fn is_reply(who: &str, raw: &[u8], own: &[u32], kind: Kind, stream: bool) {
    let (b, whole) = body(raw).expect("a head");
    assert!(
        whole,
        "{who}: a reply without its end: {}",
        String::from_utf8_lossy(raw)
    );
    if stream {
        assert!(b.ends_with("\n\n"), "{who}: {b}");
        assert_eq!(events(&b, kind), stream_of(own, kind), "{who}");
        return;
    }
    let field = if kind == Kind::Chat {
        r#""content":""#
    } else {
        r#""text":""#
    };
    let said: Vec<&str> = b
        .split(field)
        .skip(1)
        .map(|t| t.split('"').next().unwrap_or(""))
        .collect();
    assert_eq!(
        said,
        [own.iter().map(|t| text(*t)).collect::<String>()],
        "{who}: {b}"
    );
    let count = format!(r#""completion_tokens":{}"#, own.len());
    assert!(
        b.contains(r#""finish_reason":"length""#) && b.contains(&count),
        "{who}: {b}"
    );
    assert!(
        b.starts_with('{') && b.ends_with('}') && whole_json(&b),
        "{who}: a cut reply: {b}"
    );
}

/// The reply to client `i` alone, from an engine whose tokens are all ready at once; `last_only`:
/// only the last of them reaches the frontend.
fn all_at_once(i: u32, last_only: bool) -> (Vec<u8>, Vec<u32>, Kind, bool) {
    let (seen, served, at, rt) = serving();
    seen.ready.store(true, Ordering::SeqCst);
    seen.last_only.store(last_only, Ordering::SeqCst);
    let (kind, stream, asks) = asked(i);
    let own = own_tokens(&served, kind, &asks);
    let raw = rt.block_on(async {
        let mut s = TcpStream::connect(at).await.expect("connect");
        s.write_all(http(kind, &asks, true).as_bytes())
            .await
            .expect("send");
        let mut raw = Vec::new();
        let read = tokio::time::timeout(Duration::from_secs(20), s.read_to_end(&mut raw)).await;
        read.expect("the end in time").expect("read");
        raw
    });
    (raw, own, kind, stream)
}

/// **Tokens that are ready together all reach the client, in order.** Under load an engine is ahead
/// of its frontend, and several tokens of a stream are ready at one look. SGLang then passed on
/// only the last of them (sglang#19976). As a completion and as a chat, streamed and whole.
#[test]
fn tokens_that_are_ready_at_once_all_reach_the_client() {
    for i in 0..4 {
        let (raw, own, kind, stream) = all_at_once(i, false);
        is_reply(&format!("request {i}"), &raw, &own, kind, stream);
    }
}

/// Planted fault, sglang#19976: of the tokens that are ready, only the last reaches the reply. Each
/// token says its place, so that one waits for those before it, and the end comes with fewer tokens
/// than were asked for. The client is told of an error, and never gets a shorter text as if it were
/// complete.
#[test]
fn a_reply_that_lost_all_but_the_last_ready_token_ends_in_an_error() {
    for i in 0..4 {
        let (raw, own, _, stream) = all_at_once(i, true);
        let raw = String::from_utf8(raw).expect("ASCII");
        let what = format!("request {i}, which streams: {stream}: {raw}");
        assert!(
            raw.contains("the engine ended the request for no reason its stream shows"),
            "{what}"
        );
        assert_eq!(raw.starts_with("HTTP/1.1 500"), !stream, "{what}");
        assert!(
            !raw.contains(&format!(r#":"{}""#, text(*own.last().expect("a token")))),
            "{what}"
        );
        assert!(!raw.contains(r#""finish_reason":"length""#), "{what}");
    }
}

/// Reads more from `s` and appends it to `raw`.
async fn more(s: &mut TcpStream, raw: &mut Vec<u8>) {
    let mut buf = [0u8; 4096];
    let read = tokio::time::timeout(Duration::from_secs(20), s.read(&mut buf)).await;
    let n = read.expect("bytes in time").expect("read");
    assert!(
        n > 0,
        "the connection ended behind {}",
        String::from_utf8_lossy(raw)
    );
    raw.extend(&buf[..n]);
}

/// **On one connection each request gets its own reply**: 8 different ones, each sent once the
/// reply before it is there, and then 2 at once, which are answered in their order. The engine
/// never has two of them at once: the next one is taken when the reply before it is over.
#[test]
fn requests_on_one_connection_get_their_own_replies() {
    let (seen, served, at, rt) = serving();
    let own = |i: u32| {
        let (kind, stream, body) = asked(i);
        (
            kind,
            stream,
            own_tokens(&served, kind, &body),
            http(kind, &body, false),
        )
    };
    rt.block_on(async {
        let mut s = TcpStream::connect(at).await.expect("connect");
        for i in 0..8 {
            let (kind, stream, own, ask) = own(i);
            s.write_all(ask.as_bytes()).await.expect("send");
            let mut raw = Vec::new();
            while !body(&raw).is_some_and(|(_, whole)| whole) {
                more(&mut s, &mut raw).await;
            }
            is_reply(&format!("request {i}"), &raw, &own, kind, stream);
        }
        let (first, second) = (own(8), own(9));
        s.write_all((first.3 + &second.3).as_bytes())
            .await
            .expect("send");
        let mut raw = Vec::new();
        // Where the second reply begins, once it does.
        let split = |raw: &[u8]| (1..raw.len()).find(|k| raw[*k..].starts_with(b"HTTP/1.1 "));
        while !split(&raw).is_some_and(|k| body(&raw[k..]).is_some_and(|(_, whole)| whole)) {
            more(&mut s, &mut raw).await;
        }
        let k = split(&raw).expect("a second reply");
        is_reply("the first of two", &raw[..k], &first.2, first.0, first.1);
        is_reply(
            "the second of two",
            &raw[k..],
            &second.2,
            second.0,
            second.1,
        );
    });
    let n = |x: &AtomicU64| x.load(Ordering::SeqCst);
    assert_eq!(
        (n(&seen.came), n(&seen.together)),
        (10, 1),
        "the requests, and the most at once"
    );
}

/// **Of two equal requests, the one whose client leaves is the one that ends**, and the other
/// client gets its whole reply. The two replies have the same tokens, so only this test would
/// notice a reply that went to the wrong client. As streams and as whole replies, whichever client
/// leaves.
#[test]
fn of_two_equal_requests_the_right_one_ends() {
    const BODY: &str =
        r#"{"prompt":[11,12,13],"max_tokens":24,"seed":7,"temperature":0.5,"stream":"#;
    for (stream, leaves) in [(true, 0), (true, 1), (false, 0), (false, 1)] {
        let (seen, served, at, rt) = serving();
        let asks = format!("{BODY}{stream}}}");
        let own = own_tokens(&served, Kind::Completion, &asks);
        seen.held.store(true, Ordering::SeqCst);
        let what = format!("stream {stream}, client {leaves} leaves");
        // One after the other, so that client 0 has request 0. A stream's client reads its first
        // tokens.
        let mut clients = [0u64, 1].map(|i| {
            let s = rt.block_on(async {
                let mut s = TcpStream::connect(&at).await.expect("connect");
                s.write_all(http(Kind::Completion, &asks, true).as_bytes())
                    .await
                    .expect("send");
                s
            });
            assert!(
                eventually(|| seen.came.load(Ordering::SeqCst) == i + 1),
                "{what}: request {i} did not come"
            );
            Some((s, Vec::new()))
        });
        if stream {
            for (s, raw) in clients.iter_mut().flatten() {
                rt.block_on(async {
                    while !String::from_utf8_lossy(raw).contains(&text(own[0])) {
                        more(s, raw).await;
                    }
                });
            }
        }
        let over = || seen.over.lock().expect("no panic held it").clone();
        assert_eq!(
            over(),
            [0u64; 0],
            "{what}: a request ended before its client left"
        );
        rt.block_on(async { drop(clients[leaves].take()) });
        assert!(
            eventually(|| !over().is_empty()),
            "{what}: its request goes on"
        );
        assert_eq!(
            over(),
            [leaves as u64],
            "{what}: the other client's request ended"
        );

        seen.held.store(false, Ordering::SeqCst);
        let (mut s, mut raw) = clients[1 - leaves].take().expect("it stayed");
        rt.block_on(async {
            let rest = tokio::time::timeout(Duration::from_secs(20), s.read_to_end(&mut raw)).await;
            rest.expect("the end in time").expect("read");
        });
        is_reply(&what, &raw, &own, Kind::Completion, stream);
        assert!(
            eventually(|| over() == [leaves as u64, 1 - leaves as u64]),
            "{what}: {:?}",
            over()
        );
    }
}
