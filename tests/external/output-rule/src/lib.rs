//! **A step rule from outside at work in a session**: `OneAnswer` of `../plugin`, whose calls
//! [`rule`] counts, with the model, the kernels and the device of `../session`.
#![forbid(unsafe_code)]
#![allow(clippy::expect_used, clippy::panic, reason = "an example fails loudly")]
pub mod rule;

use coral_server_scheduling_policy::Knobs;
use coral_runtime_execution::NoReuse;
use coral_format_tensor::numeric::{F32, I32, I64, U32};
use coral_format_tensor::safetensors::Safetensors;
use coral_graph_ir::list;
use coral_kernel_host::weights::{weight_kernels, WeightKernels};
use coral_plan_ir::plugin::Plugins;
use coral_plan_dataflow::std_stores::{KeptBufferParts, KeptPages, KeptPicks};
use coral_plan_schema::open::{OpenConfig, SessionConfig};
use coral_server_worker::wire::tensor::{of_u32s, words};
use coral_server_worker::wire::{
    EndWire, NamedTensorWire, PlanLimits, ReqIdWire, RequestWire, ServerEndReason, StreamItemWire,
};
use coral_graph_ir::plugin::list::Named;
use coral_server_worker::{BatchScheduler, Clients, Scheduler};
use coral_runtime_serving::{RequestStream, RunningSession, ServingSession};
use external_session::Operators;
use external_session_run::device::OneSmall;
use external_session_run::kernels::{Declared, Work, ROWS};
use external_session_run::model::{by_the_rule, LONGEST};
use external_session_run::{opens, Opens};
use rule::{Calls, Lie, Rule};
use std::sync::Mutex;

/// The session example's operators, formats and kinds of state, with the outside rule in the place
/// of Coral's.
type Library = Plugins<
    Operators,
    (),
    list![F32, I32, I64, U32],
    list![Rule],
    list![KeptPages, KeptBufferParts, KeptPicks],
    Declared,
>;
type Session = RunningSession<Library, Rule, Safetensors, OneSmall, WeightKernels, NoReuse>;

/// A request: its tokens.
pub type Prompt = Vec<u32>;

/// What one client read: the words of its chunks, in order, and how its stream ended.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct Read {
    /// The words.
    pub words: Vec<u32>,
    /// The end.
    pub end: Option<EndWire>,
}

/// What a run gave.
pub struct Ran {
    /// What each client read, in the order of the requests.
    pub read: Vec<Read>,
    /// The number of the loop's turn at which each stream ended.
    pub ended_at: Vec<usize>,
    /// The rule's calls.
    pub calls: Calls,
}

/// **The expected words, with nothing of Coral's or of the rule's**: the last token of the prompt.
pub fn expected(prompt: &Prompt) -> Vec<u32> {
    by_the_rule(prompt, 1)
}

/// How what the clients read can be wrong.
#[derive(Clone, PartialEq, Eq, Debug)]
pub enum Wrong {
    /// A stream did not end as a finished answer.
    NotDone(usize),
    /// This client read what another one should have.
    OthersAnswer {
        /// The client.
        client: usize,
        /// Whose answer it read.
        of: usize,
    },
    /// This word came more often than it was due.
    Twice(u32),
    /// This word did not come.
    LeftOut(u32),
    /// A word stands where another is due.
    OtherWord {
        /// The word due.
        due: u32,
        /// The word read.
        read: u32,
    },
}

/// Holds what the clients read against what is due.
///
/// # Errors
/// The first thing that is wrong.
pub fn judge(read: &[Read], due: &[Vec<u32>]) -> Result<(), Wrong> {
    assert_eq!(read.len(), due.len());
    let times = |w: &[u32], x: u32| w.iter().filter(|y| **y == x).count();
    for (client, (got, want)) in read.iter().zip(due).enumerate() {
        if got.end != Some(EndWire::Done) {
            return Err(Wrong::NotDone(client));
        }
        if got.words == *want {
            continue;
        }
        if let Some(of) = (0..due.len()).find(|of| *of != client && due[*of] == got.words) {
            return Err(Wrong::OthersAnswer { client, of });
        }
        if got.words.len() > want.len() {
            if let Some(x) = got
                .words
                .iter()
                .find(|x| times(&got.words, **x) > times(want, **x))
            {
                return Err(Wrong::Twice(*x));
            }
        }
        if got.words.len() < want.len() {
            if let Some(x) = want
                .iter()
                .find(|x| times(&got.words, **x) < times(want, **x))
            {
                return Err(Wrong::LeftOut(*x));
            }
        }
        let at = want
            .iter()
            .zip(&got.words)
            .position(|(a, b)| a != b)
            .unwrap_or(0);
        return Err(Wrong::OtherWord {
            due: want[at],
            read: got.words.get(at).copied().unwrap_or(0),
        });
    }
    Ok(())
}

/// The session example's model and plans, built for Coral's token rule, with the outside rule named
/// in that rule's place: its words are the same seventeen.
fn opens_with_the_rule() -> Opens {
    let mut opens = opens();
    let name = <Rule as Named>::id_exec().to_string();
    for row in opens
        .open
        .model
        .decode
        .iter_mut()
        .chain(&mut opens.open.plan.policy.decode)
    {
        row.id.clone_from(&name);
    }
    opens
}

fn start(open: OpenConfig, settings: SessionConfig, kernel: Work) -> Session {
    let opened = ServingSession::<Library, Rule, Safetensors, OneSmall, WeightKernels>::open::<_, _>(
        open,
        OneSmall { lookup: kernel },
        weight_kernels(),
    );
    let opened = opened.unwrap_or_else(|not| panic!("no session: {:?}", not.into_parts().0));
    opened
        .running_on_one::<NoReuse>(settings, ())
        .unwrap_or_else(|not| panic!("no session: {:?}", not.why))
}

fn scheduler(session: &mut Session, sizes: Vec<Option<PlanLimits>>) -> BatchScheduler<Session> {
    let (page, places, slots) = (4, LONGEST as u32, ROWS as u16);
    let knobs = Knobs {
        chunk: 1,
        page,
        grain: 1,
        steps_per_batch: 1,
        pages_at_once: 1,
        token_from_host: true,
        token_from_gpu: false,
        depth: 1,
        places,
        pages: u32::from(slots) * places.div_ceil(page),
        window: None,
    };
    let made = BatchScheduler::new(sizes, knobs, slots).and_then(|s| s.opened(session));
    made.unwrap_or_else(|e| panic!("the scheduler: {e}"))
}

fn request(prompt: &Prompt) -> RequestWire {
    let named = |name: &str, w: &[u32]| NamedTensorWire {
        name: name.into(),
        data: of_u32s(w),
    };
    // Five words asked for, the likeliest each time: Coral's own rule would give five, and this one
    // gives one and ends.
    let params = vec![
        named("max_new", &[5]),
        named("sampling", &[0, 0, 1f32.to_bits(), 0]),
    ];
    RequestWire {
        inputs: vec![named("prompt", prompt)],
        params,
        rule: 0,
        label: 0,
    }
}

struct Client {
    stream: RequestStream,
    read: Read,
    ended_at: usize,
}

/// One session at a time: the rule's count and fault are the process's.
static ONE_AT_A_TIME: Mutex<()> = Mutex::new(());

/// **Opens a session and answers `asked` side by side**, all of them asked before the first step,
/// with `kernel` for the device's work and `lie` in the rule.
///
/// # Panics
/// Where the session does not start, or refuses a request.
pub fn run(asked: &[Prompt], kernel: Work, lie: Lie) -> Ran {
    let _alone = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    Rule::begin(lie);
    let Opens {
        open,
        settings,
        sizes,
    } = opens_with_the_rule();
    let mut session = start(open, settings, kernel);
    let mut scheduler = scheduler(&mut session, sizes);
    let queue = session.intake().expect("a session that runs");
    let answers: Vec<_> = asked.iter().map(|a| queue.ask(request(a))).collect();
    let (nobody_sleeps, mut live) = (Clients::default(), Vec::<ReqIdWire>::new());
    let mut new = session.admit_waiting().roots();
    live.extend(
        new.iter()
            .map(|root| session.request_of(*root).expect("the root's request")),
    );
    let clients = answers.into_iter().map(|mut answer| {
        let stream = answer
            .take()
            .expect("an answer")
            .unwrap_or_else(|e| panic!("a request is refused: {e:?}"));
        Client {
            stream,
            read: Read {
                words: vec![],
                end: None,
            },
            ended_at: 0,
        }
    });
    let mut clients: Vec<Client> = clients.collect();
    for turn in 1..=4 * LONGEST as usize * asked.len() {
        let (on, gone): (Vec<_>, Vec<_>) = live.into_iter().partition(|q| session.is_live(*q));
        live = on;
        let roots = std::mem::take(&mut new);
        scheduler
            .schedule(&mut session, &nobody_sleeps, roots, &gone)
            .unwrap_or_else(|e| panic!("a step: {e}"));
        for c in &mut clients {
            while let Some(item) = c.stream.try_next() {
                match item {
                    StreamItemWire::Chunk(x) => {
                        let all = words(&x.data).expect("words");
                        c.read
                            .words
                            .extend(all.map(|w| u32::try_from(w).expect("a word")));
                    }
                    StreamItemWire::End(e) => (c.read.end, c.ended_at) = (Some(e), turn),
                }
            }
        }
        if clients.iter().all(|c| c.read.end.is_some()) {
            break;
        }
    }
    let calls = Rule::calls();
    session.shutdown(ServerEndReason::Stopped);
    assert!(session.close().is_ok(), "the device comes to rest");
    let ended_at = clients.iter().map(|c| c.ended_at).collect();
    Ran {
        read: clients.into_iter().map(|c| c.read).collect(),
        ended_at,
        calls,
    }
}
