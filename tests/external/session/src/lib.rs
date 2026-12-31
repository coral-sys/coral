//! **The smallest session of a user's own in Coral**: what the user picks ([`Library`], [`Rule`]),
//! and [`start`], which opens a session with it and gives the one that runs. Verus reads this
//! crate. The device, the kernels and the model are in `run/`, which is plain Rust.
#![forbid(unsafe_code)]
#![cfg_attr(
    not(verus_keep_ghost),
    allow(unused_variables, reason = "ghost-only items erased by plain cargo")
)]

use coral::author::library::{
    Attend, ClientWord, F32, FeedToken, I32, I64, KeptBufferParts, KeptPages, KeptPicks, Lookup,
    Plugins, Safetensors, Sample, SampleOne, SectionSlice, Slice, U32, Weight, WeightKernels, list,
    operators, weight_kernels,
};
use coral::author::session::{
    NoReuse, OpenConfig, OpenRefusedWire, RunningSession, ServingSession, SessionConfig,
};
use coral::author::kernel::KernelDeclarations;
use coral::author::device::ServedTarget;
#[cfg(verus_keep_ghost)]
use coral::spec::session::client_may_have_read;
#[cfg(verus_keep_ghost)]
use coral::spec::claim::release_claim;
#[cfg(verus_keep_ghost)]
use coral::spec::request::ReqId;
use vstd::prelude::*;

operators! {
    /// The operators. The model of one table names the first four, and the one with pages `Attend`
    /// too. The rule asks for `FeedToken`, and the host's kernel, which lays out the weights, for
    /// the two slices.
    pub type Operators = [
        ClientWord, Weight, Lookup, Sample, FeedToken, Slice, SectionSlice, Attend,
    ];
    /// Where the list holds each.
    pub struct Held;
}

/// The step rule: one token a step.
pub type Rule = SampleOne<Operators, Held>;

/// **All that the user picks for a plan**: a session's plan is checked against it. No law is in it,
/// for one device computes the graph as it stands. `D`: what the user's kernels are declared to do.
pub type Library<D> = Plugins<
    Operators,
    (),
    list![F32, I32, I64, U32],
    list![Rule],
    list![KeptPages, KeptBufferParts, KeptPicks],
    D,
>;

/// The session that runs, on the device `T`. No request reuses what another one computed.
pub type Running<T, D> = RunningSession<Library<D>, Rule, Safetensors, T, WeightKernels, NoReuse>;

verus! {

/// Why there is no session.
#[derive(Debug)]
pub struct Refused {
    /// What was refused.
    pub why: OpenRefusedWire,
    /// No device was open, or each that was came to rest.
    pub at_rest: bool,
}

/// **Opens a session on `target` for `c` and starts it.** The session that runs was opened for the
/// very `c` and on the very `target` that were given, has the settings that were given, and from
/// its first moment Coral's release claim stands behind all that it gives out (`all_claimed`).
#[allow(clippy::result_large_err, reason = "a refusal is built once, when the session starts, and ends it")]
pub fn start<T: ServedTarget, D: KernelDeclarations>(
    target: T,
    c: OpenConfig,
    settings: SessionConfig,
) -> (r: Result<Running<T, D>, Refused>)
    ensures
        r matches Ok(s) ==> s.whole(),
        r matches Ok(s) ==> s.opened_for(c),
        r matches Ok(s) ==> s.runs_as(settings) && s.target() == target && s.all_claimed(),
{
    let opened = match ServingSession::<Library<D>, Rule, Safetensors, T, WeightKernels>::open::<
        _,
        _,
    >(c, target, weight_kernels()) {
        Ok(opened) => opened,
        Err(not) => {
            let (why, closed) = not.into_parts();
            return Err(Refused { why, at_rest: closed.is_ok() });
        },
    };
    match opened.running_on_one::<NoReuse>(settings, ()) {
        Ok(running) => Ok(running),
        Err(not) => {
            let at_rest = not.closed.is_ok();
            Err(Refused { why: not.why, at_rest })
        },
    }
}

/// **What `all_claimed` says of the answers**, for whoever runs a session of [`start`]: the release
/// claim holds of the session's trace, and what any client was given is what that trace tells for
/// the question that this client asked. Each call of the session keeps `all_claimed`.
pub proof fn lemma_answers_are_claimed<T: ServedTarget, D: KernelDeclarations>(s: &Running<T, D>)
    requires
        s.all_claimed(),
    ensures
        release_claim(s.trace()),
        forall|q: ReqId| #[trigger]
            s.given(q).len() > 0 ==> s.trace().asked.contains_key(q) && client_may_have_read(
                s.trace(),
                q,
                s.given(q),
            ),
{
    s.lemma_all_claimed();
}

} // verus!
