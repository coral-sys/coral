//! **The clients of a server of the tiny Gemma 3 with pictures** ([`serve`]): the session that a
//! server runs with the server's own scheduler over it, on the CPU ([`crate::cpu_server`]).
use crate::chats::Chat;
use crate::cpu_open;
use crate::cpu_server::{open, Running};
use crate::seen::Event;
use crate::server::{How, Server, Shares};
use coral_simulated_driver::device::KernelTable;
use coral_test_plans::libraries::{LmLibrary, LmRule};
use coral_planner_lm::plan::Plans;
use coral_plan_schema::kernel::BatchBucketWire;
use coral_plan_schema::token_step::PromptForm;
use coral_server_worker::{Executor, Clients, ItemStream, Scheduler, SchedulerCounts};
use coral_test_plans::authors::siglip::made_up_picture;
use coral_test_plans::made_up::Kernels;
use coral_test_plans::gemma3::TABLE;
use coral_test_plans::picture_cpu::{model, plans_of, stored, PICTURE, PLACES, VOCAB, WITH_PICTURES};
use coral_runtime_requests::{
    EndWire, IntKind, NamedTensorWire, ReqIdWire, RequestWire, ServerEndReason, StreamItemWire,
    TensorCodecWire, TensorDataWire,
};
use std::sync::atomic::Ordering;

/// The name under which a request brings a picture: that of the decode rule's first kind.
const KIND: &str = "value-0";

/// A server's sizes, and what a control changes of it.
#[derive(Clone, Copy)]
pub struct Small {
    /// The pages of the store that keeps every page, and of the one with a sliding window.
    pub pages: [u64; 2],
    /// The pictures whose rows it keeps.
    pub units: u64,
    /// The classes of a record with a picture's row.
    pub reads: &'static [BatchBucketWire],
    /// What later requests find of those before them.
    pub shares: Shares,
    /// The kernels.
    pub table: fn() -> KernelTable,
    /// Changes the plans that are opened.
    pub change: fn(&mut Plans),
}

impl Small {
    /// Pages for everybody, 16 pictures, no prefix cache, the right kernels and plans.
    pub const PLAIN: Small = Small {
        pages: [97, 97],
        units: 16,
        reads: WITH_PICTURES,
        shares: Shares::Nothing,
        table: cpu_open::table,
        change: |_| (),
    };
}

/// What the clients heard, and what the server did.
#[derive(Debug)]
pub struct ServeOutcome {
    /// Each client's tokens and its end.
    pub heard: Vec<(Vec<u32>, Option<EndWire>)>,
    /// What the scheduler counts.
    pub went: SchedulerCounts,
    /// Tokens of prompts that were found and not run again.
    pub found: u64,
    /// Records that went without a request which had begun, since others have its pages.
    pub short: u64,
    /// What the scheduler asked of the session.
    pub events: Vec<Event>,
    /// The number of the first chat's request; the others' follow in the chats' order.
    pub first: u64,
}

impl ServeOutcome {
    /// Those who did not hear the published tokens to their end, with what they heard.
    #[allow(
        clippy::type_complexity,
        reason = "a test: who, what was heard, what was published, and how it ended"
    )]
    pub fn wrong<'a>(
        &'a self,
        asked: &'a [Chat],
    ) -> Vec<(&'a str, &'a [u32], &'a [u32], Option<EndWire>)> {
        let all = self.heard.iter().zip(asked);
        let wrong =
            all.filter(|((tokens, end), c)| *tokens != c.tokens || *end != Some(EndWire::Done));
        wrong
            .map(|((tokens, end), c)| (&c.shape[..], &tokens[..], &c.tokens[..], *end))
            .collect()
    }

    /// The requests that began again after they had said a token, by their numbers: for each such
    /// time, how many tokens of their text they found.
    pub fn began_again(&self) -> std::collections::BTreeMap<u64, Vec<u32>> {
        let mut said = std::collections::BTreeSet::new();
        let mut again = std::collections::BTreeMap::<u64, Vec<u32>>::new();
        for e in &self.events {
            let Event::Sent { rows, .. } = e else {
                continue;
            };
            for (q, row) in rows {
                match row.input {
                    None => _ = said.insert(*q),
                    // The first piece of its text behind a word: the later run's.
                    Some((lo, _)) if said.remove(q) => again.entry(*q).or_default().push(lo),
                    Some(_) => (),
                }
            }
        }
        again
    }

    /// **No record cut a picture**: a row that takes one of its places takes them all.
    pub fn cuts_none(&self, asked: &[Chat]) {
        for e in &self.events {
            let Event::Sent { rows, .. } = e else {
                continue;
            };
            for (q, row) in rows {
                let Some((lo, hi)) = row.input else { continue };
                let prompt = &asked[(*q - self.first) as usize].prompt;
                let place = |i: u32| prompt.get(i as usize).and_then(|w| w.checked_sub(VOCAB));
                assert!(
                    place(lo).is_none_or(|p| p == 0),
                    "a record begins inside a picture: {row:?} of {q}"
                );
                assert!(
                    hi == lo || place(hi - 1).is_none_or(|p| p == PLACES - 1),
                    "a record ends inside one: {row:?}"
                );
            }
        }
    }
}

fn request(c: &Chat) -> RequestWire {
    let named = |name: &str, data| NamedTensorWire {
        name: name.into(),
        data,
    };
    let u32s = coral_runtime_requests::tensor::of_u32s;
    let picture = |j: &u64| {
        let bytes = made_up_picture(*j, PICTURE.iter().product());
        let codec = TensorCodecWire::Int(IntKind::U8);
        named(
            KIND,
            TensorDataWire {
                codec,
                shape: PICTURE.to_vec(),
                bytes,
            },
        )
    };
    let mut inputs = vec![named("prompt", u32s(&c.prompt))];
    inputs.extend(c.pictures.iter().map(picture));
    let params = vec![
        named("max_new", u32s(&[c.tokens.len() as u32])),
        named("sampling", u32s(&[0, 0, 1f32.to_bits(), 0])),
    ];
    RequestWire {
        inputs,
        params,
        rule: 0,
        label: 0,
    }
}

type Session = Running<LmLibrary<Kernels>, LmRule>;

/// A server of these sizes that nobody has asked yet.
pub fn opened(small: &Small) -> Server<Session> {
    let m = model().expect("a model");
    let mut plans = plans_of(&m, small.pages, small.units, small.reads, &|_| ()).expect("plans");
    (small.change)(&mut plans);
    let stored = stored(&m).expect("weights");
    let numbers = |name: &str| stored.get(name).expect("a weight").clone();
    let how = How {
        slots: TABLE.0 as u64,
        width: 1,
        piece: None,
        prompt: PromptForm::Pieces,
        drafts: false,
        shares: small.shares,
        values: Some(PLACES),
    };
    open::<LmLibrary<Kernels>, LmRule, _, _>(&plans, &m.reference.data, &numbers, small.table, &how)
}

/// **Serves `asked`**: client `c` comes in turn `comes(c)`, no client before the one in front of
/// it. `None`: once everybody in front of it is gone.
pub fn serve(
    small: &Small,
    asked: &[Chat],
    comes: impl Fn(usize) -> Option<usize>,
) -> ServeOutcome {
    let mut s = opened(small);
    run(&mut s, asked, comes)
}

/// [`serve`] by a server that may have served others.
pub fn run(
    s: &mut Server<Session>,
    asked: &[Chat],
    comes: impl Fn(usize) -> Option<usize>,
) -> ServeOutcome {
    let (wakers, queue) = (Clients::default(), s.session.intake().expect("a queue"));
    let mut heard: Vec<(Vec<u32>, Option<EndWire>)> = vec![(vec![], None); asked.len()];
    let mut streams: Vec<_> = vec![];
    let mut served: Vec<ReqIdWire> = vec![];
    let mut first = None;
    for turn in 0..10_000 {
        let mut new = vec![];
        while streams.len() < asked.len()
            && comes(streams.len()).map_or(served.is_empty(), |at| at <= turn)
        {
            let mut answer = queue.ask(request(&asked[streams.len()]));
            let roots = s.session.admit_waiting().roots();
            let mine: Vec<_> = roots
                .iter()
                .map(|r| s.session.request_of(*r).expect("the root's request"))
                .collect();
            first = first.or(mine.first().map(|q| q.number));
            served.extend(&mine);
            new.extend(roots);
            streams.push(answer.take().expect("an answer").expect("it is let in"));
        }
        let (on, gone): (Vec<_>, Vec<_>) = served.drain(..).partition(|q| s.session.is_live(*q));
        for q in &gone {
            let _nobody_sleeps = s.session.end_request(*q, ServerEndReason::Cancelled);
        }
        served = on;
        if let Err(why) = s.scheduler.schedule(&mut s.session, &wakers, new, &gone) {
            panic!(
                "turn {turn}: the session stopped: {why}, behind {:?}",
                s.session.events.last()
            );
        }
        for (stream, (tokens, end)) in streams.iter_mut().zip(&mut heard) {
            while let Some(x) = ItemStream::try_next(stream) {
                match x {
                    StreamItemWire::Chunk(x) => {
                        let new = coral_runtime_requests::tensor::words(&x.data).expect("words");
                        tokens.extend(new.map(|w| u32::try_from(w).expect("a word")));
                    }
                    StreamItemWire::End(e) => *end = Some(e),
                }
            }
        }
        if streams.len() == asked.len() && served.is_empty() {
            break;
        }
    }
    assert!(
        served.is_empty(),
        "some are still there behind the last turn"
    );
    let counts = Scheduler::counts(&s.scheduler).expect("it counts");
    let [found, short] = [&counts.cached_prompt_tokens, &counts.batches_short_of_pages]
        .map(|n| n.load(Ordering::Relaxed));
    let events = std::mem::take(&mut s.session.events);
    let ran = ServeOutcome {
        heard,
        went: s.scheduler.went(),
        found,
        short,
        events,
        first: first.expect("somebody came"),
    };
    ran.cuts_none(asked);
    ran
}
