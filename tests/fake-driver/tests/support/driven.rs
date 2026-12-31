//! **A running session that a test drives in the wire's plain data** ([`Driven`]), as the serving
//! loop does: requests asked for and let in, records sent and taken back ([`batch_session`]). The
//! test says which requests share a record. It names no target: a test gives its own session and
//! [`Shares`] for it.
//!
//! The tokens are the fake sampler's, no model's tokens. Nothing here is proved.
#![allow(dead_code, reason = "each test uses part of it")]
#![allow(
    clippy::expect_used,
    clippy::panic,
    reason = "a test's harness: it fails loudly"
)]
use coral_ffi_fakes::recorder::take_calls;
use coral_plan_schema::kernel::BatchBucketWire;
use coral_server_worker::{PendingAdmission, RequestQueue, Executor, ItemStream};
use coral_runtime_requests::tensor::{of_u32s, words};
use coral_runtime_requests::*;
use std::fmt::Debug;

#[path = "driven_batch_session.rs"]
pub mod batch_session;

/// The call that the serving loop does not make.
pub trait Shares: Executor {
    fn claim_for_stream(&self, x: &StreamOf<Self>)
    where
        Self: Sized;
}

/// The stream of a session's client.
pub type StreamOf<S> =
    <<<S as Executor>::Client as RequestQueue>::Answer as PendingAdmission>::Stream;

/// The cells of a page.
pub const CELLS: u32 = 16;

/// A session, with every name that it gave out.
pub struct Driven<S: Executor> {
    pub s: S,
    /// What each plan takes.
    classes: Vec<Option<BatchBucketWire>>,
    /// The load plan, and one that writes the block table.
    load: u32,
    update: u32,
    requests: Vec<(ReqIdWire, StepIdWire)>,
}

/// A request that a test serves.
pub struct Client<S: Executor> {
    pub name: ReqIdWire,
    pub root: StepIdWire,
    pub stream: StreamOf<S>,
}

/// A greedy request for `prompt`, with at most `most` tokens.
pub fn request(prompt: &[u32], most: u32) -> RequestWire {
    let named = |name: &str, w: &[u32]| NamedTensorWire {
        name: name.into(),
        data: of_u32s(w),
    };
    let params = vec![
        named("max_new", &[most]),
        named("sampling", &[0, 0, 0x3f80_0000, 0]),
    ];
    RequestWire {
        inputs: vec![named("prompt", prompt)],
        params,
        rule: 0,
        label: 0,
    }
}

/// What a client has heard: its tokens, and its end.
pub fn heard(s: &mut impl ItemStream) -> (Vec<i128>, Option<EndWire>) {
    let mut out = vec![];
    while let Some(x) = s.try_next() {
        match x {
            StreamItemWire::Chunk(c) => out.extend(words(&c.data).expect("integer tokens")),
            StreamItemWire::End(e) => return (out, Some(e)),
        }
    }
    (out, None)
}

impl<S: Executor> Driven<S> {
    /// `s`, new, whose plans take `classes`; `load` loads the weights, and `update` writes the
    /// block table.
    pub fn new(s: S, classes: Vec<Option<BatchBucketWire>>, load: u64, update: u64) -> Self {
        let _startup_calls = take_calls();
        let plan = |n: u64| u32::try_from(n).expect("a plan's number");
        let (load, update) = (plan(load), plan(update));
        Driven {
            s,
            classes,
            load,
            update,
            requests: vec![],
        }
    }

    /// Asks for `r`, and gives the session a turn to answer.
    pub fn ask(&mut self, r: RequestWire) -> (Result<StreamOf<S>, SubmitErrorWire>, AdmittedWire) {
        let mut a = self.s.intake().expect("a queue").ask(r);
        let let_in = self.s.admit_waiting();
        (a.take().expect("an answer"), let_in)
    }

    /// Lets one request in.
    pub fn admit(&mut self, r: RequestWire) -> Client<S> {
        let (stream, let_in) = self.ask(r);
        let stream = stream.unwrap_or_else(|e| panic!("it was refused: {e:?}"));
        let root = let_in.requests[0].root;
        let name = self.s.request_of(root).expect("the root's request");
        self.requests.push((name, root));
        Client { name, root, stream }
    }

    /// The smallest plan for `rows` requests with `steps` steps. A plan of as many requests as
    /// steps takes one step a request.
    pub fn plan(&self, rows: u64, steps: u64) -> u32 {
        let fits = |c: &BatchBucketWire| {
            c.requests >= rows && c.tokens >= steps && (rows == steps || c.requests != c.tokens)
        };
        let of = self
            .classes
            .iter()
            .enumerate()
            .filter_map(|(q, c)| Some((q, c.filter(|c| fits(c))?)));
        let best = of
            .min_by_key(|(_, c)| (c.tokens, c.requests))
            .expect("a plan that takes them")
            .0;
        u32::try_from(best).expect("a plan's number")
    }

    /// **All that a reader can ask of the session**, about every name that it gave out.
    pub fn seen(&self) -> String {
        let s = &self.s;
        let of = |(q, root): &(ReqIdWire, StepIdWire)| {
            (
                s.request_of(*root),
                s.is_live(*q),
                s.can_reserve(*q),
                s.input_token_count(*root),
                s.max_places(*root),
            )
        };
        let requests: Vec<_> = self.requests.iter().map(of).collect();
        format!("{:?}", (requests, s.shape(), s.broken(), s.model_info()))
    }

    /// **`call` is refused as `why`**, no reader sees that it was made, and no GPU is asked for
    /// anything.
    pub fn refuses<A: Debug>(
        &mut self,
        what: &str,
        why: CallRefusalWire,
        call: impl FnOnce(&mut S) -> Result<A, CallErrWire>,
    ) {
        let _before = take_calls();
        let seen = self.seen();
        let got = call(&mut self.s);
        assert!(
            matches!(&got, Err(CallErrWire::Refused(w)) if *w == why),
            "{what}: {got:?}, not {why:?}"
        );
        assert_eq!(self.seen(), seen, "{what}: a reader sees that it was asked");
        assert!(take_calls().is_empty(), "{what}: a refusal asks no GPU");
    }
}

// ---------------------------------------------------------------- What a test runs, on any session
// with 6 pages
/// The token of step `.0`, row `.1`, that the sampler of rank 0 leaves.
pub type SampleToken = fn(u64, u64) -> i128;

/// `got` is every item of a request that ran to its end: the tokens `said`, and then the end.
pub fn holds_all(got: &[StreamItemWire], said: &[i128]) {
    let (end, chunks) = got.split_last().expect("its items");
    assert!(matches!(end, StreamItemWire::End(EndWire::Done)), "the end");
    let mut heard = vec![];
    for i in chunks {
        let StreamItemWire::Chunk(c) = i else {
            panic!("an end before the last item")
        };
        heard.extend(words(&c.data).expect("integer tokens"));
    }
    assert_eq!(heard, said);
}
