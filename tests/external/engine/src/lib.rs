//! A third party's own server: Coral's session over this crate's own policy and frontend and the
//! external plugin's rule, operator and number format.
#![forbid(unsafe_code)]
#![cfg_attr(
    not(verus_keep_ghost),
    allow(unused_variables, reason = "ghost-only items erased by plain cargo")
)]

pub mod countdown;
pub mod own_executor;

use coral_runtime_execution::{NoMarks, OpList, Session, PageReusePolicy};
use coral_frontend_traits::{EngineClient, Frontend, Listen, OutputStream, ServeFault, Stopped, WakeOn};
use coral_graph_ir::{list, operators};
#[cfg(verus_keep_ghost)]
use coral_plan_ir::plugin::codec::CodecList;
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::list::{IdList, Named};
#[cfg(verus_keep_ghost)]
use coral_graph_ir::operator::{attr_words, OpSpec};
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::op::{At, PlaceIn};
use coral_plan_ir::plugin::Plugins;
use coral_plan_verifier::verify::VerifiedDeployment;
use coral_server_worker::ServedEngine;

#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::{Deliveries, StepRule};
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::{client_output_of, sent, steps_owned};
use coral_runtime_requests::{ChunkWire, EndWire, RequestWire, StreamItemWire};
#[cfg(verus_keep_ghost)]
use external_plugin::half::half_in;
use external_plugin::half::Half;
use external_plugin::leaky_relu::LeakyRelu;
use external_plugin::rule::EchoRule;
use std::sync::Arc;
use std::task::{Wake, Waker};
use std::thread::{self, Thread};
use vstd::prelude::*;
use vstd::resource::Loc;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::StepId;
#[cfg(verus_keep_ghost)]
use coral_spec::serving::session::output_tokens_in_order;
#[cfg(verus_keep_ghost)]
use coral_spec::serving::request::{ReqId, Served};
#[cfg(verus_keep_ghost)]
use coral_spec::model::value::TensorDataV;

operators! {
    /// The plugin's operator, as the only one of a list.
    type Ops = [LeakyRelu];
    /// Where the list holds it.
    pub struct Held;
}

/// The plugin's number format, as the only one of a list.
type Formats = list![Half];
/// The library this engine's deployments are checked against: the plugin's operator, format and
/// rule.
pub type Lib = Plugins<Ops, (), Formats, list![EchoRule]>;

verus! {

/// The policy: a session with no prefix cache, and nothing to configure. It is given no request and
/// orders none: who runs next is a `coral_server_worker::Scheduler`'s to say.
pub struct Fifo;

impl PageReusePolicy for Fifo {
    type Config = ();

    type CacheMarks = NoMarks;

    fn fresh(c: ()) -> (p: Self) {
        Fifo
    }

    fn marks(&self, page: usize, run: Ghost<Loc>) -> (t: Option<NoMarks>) {
        None
    }
}

/// What the plugin proves of its rule is usable from another crate, over the core's types: what was
/// delivered to a client is cut from outputs as the rule says.
proof fn lemma_rule(rule: EchoRule, w: Served, h: Deliveries<()>, q: ReqId) -> (r: (
    Seq<StepId>,
    Seq<TensorDataV>,
))
    requires
        <EchoRule as StepRule<Ops>>::log_ok(&rule, w, h),
        steps_owned(w.m, h),
        w.m.contains_key(q) ==> <EchoRule as StepRule<Ops>>::admits_ok(&rule, w.m[q].input),
        client_output_of(h, q).chunks.len() > 0 || client_output_of(h, q).done,
    ensures
        output_tokens_in_order(client_output_of(h, q), r.1),
        <EchoRule as StepRule<Ops>>::output_cut_ok(
            &rule,
            w.m[q].input,
            client_output_of(h, q),
            r.1,
        ),
{
    <EchoRule as StepRule<Ops>>::lemma_client_output_ok(&rule, w, h, q)
}

/// The library's check of an operator's words says what the plugin's operator means by them. The
/// list calls the operator through a type parameter, so this rests on what Verus proved of the
/// plugin's impl.
pub fn words_known(w: &[u64]) -> (ok: bool)
    ensures
        ok ==> LeakyRelu::wf(attr_words(w@)),
{
    <Ops as OpList>::check_at(0, w).is_some()
}

/// The operator is found in the list by its type, as a law finds the ones it needs.
proof fn lemma_held()
    ensures
        <Ops as IdList>::id_at(<Ops as At<LeakyRelu, PlaceIn<Held, LeakyRelu>>>::pos() as int)
            == LeakyRelu::id(),
{
    <Ops as At<LeakyRelu, PlaceIn<Held, LeakyRelu>>>::lemma_at();
}

/// The library reads a cell as the plugin's format does.
proof fn lemma_cell(b: Seq<u8>)
    ensures
        <Formats as CodecList>::decode_at(0, Seq::empty(), 0, seq![b]) == half_in(b),
{
}

} // verus!
/// Wakes the thread that reads a stream.
struct Reader(Thread);

impl Wake for Reader {
    fn wake(self: Arc<Self>) {
        self.0.unpark();
    }
}

/// Reads a stream to its end on this thread, which sleeps while nothing is there. Gives each chunk
/// to `each`, and returns the end.
pub fn whole_answer<S: OutputStream + WakeOn<Waker>>(
    mut stream: S,
    mut each: impl FnMut(ChunkWire),
) -> EndWire {
    let waker = Waker::from(Arc::new(Reader(thread::current())));
    loop {
        let mut item = stream.try_next();
        if item.is_none() {
            // An item that came before the waker was there wakes nobody: so look once more, and
            // only then sleep.
            stream.wake_on(waker.clone());
            item = stream.try_next();
        }
        match item {
            Some(StreamItemWire::Chunk(chunk)) => each(chunk),
            Some(StreamItemWire::End(end)) => return end,
            // A wake that comes before this call ends it at once. It may also return for no reason:
            // then the loop looks again.
            None => thread::park(),
        }
    }
}

/// The frontend: sends one request, gives each chunk of the whole answer to its function, and stops
/// the engine.
struct Console<F>(F);

impl<F: FnMut(ChunkWire)> Frontend for Console<F> {
    fn serve<E: EngineClient + 'static>(self, engine: E, _at: Listen) -> Result<Stopped, ServeFault>
    where
        E::Stream: WakeOn<Waker> + 'static,
    {
        if let Ok(stream) = engine.submit(RequestWire {
            inputs: Vec::new(),
            params: Vec::new(),
            rule: 0,
            label: 0,
        }) {
            let _end = whole_answer(stream, self.0);
        }
        engine.shutdown();
        Ok(Stopped::Finished)
    }
}

/// Writes a chunk to standard output.
fn print(chunk: ChunkWire) {
    println!("{}: {:?}", chunk.at, chunk.data.bytes);
}

/// What a session over one accepted deployment is opened from: Coral's, over this crate's policy
/// and the plugin's rule.
pub fn open(
    deployment: VerifiedDeployment<'static, Lib>,
) -> Result<Session<'static, Fifo, Lib, EchoRule>, ServeFault> {
    Session::<Fifo, Lib, EchoRule>::open::<_>(deployment, ()).map_err(|_| ServeFault)
}

/// Has Coral's server run an engine of this crate's own, behind the console, until the console
/// ends.
pub fn serve() -> Result<Stopped, String> {
    let engine =
        ServedEngine::start(1, |_| countdown::Countdown::new(3)).map_err(|not| not.to_string())?;
    engine.serve(
        Console(print),
        Listen {
            host: [127, 0, 0, 1],
            port: 0,
        },
    )
}

/// The same with Coral's standard engine over this crate's own executor and controller.
pub fn serve_runtime() -> Result<Stopped, String> {
    let engine =
        ServedEngine::start(1, |_| own_executor::numbered(7)).map_err(|not| not.to_string())?;
    engine.serve(
        Console(print),
        Listen {
            host: [127, 0, 0, 1],
            port: 0,
        },
    )
}

#[cfg(test)]
mod late_output_tests;
