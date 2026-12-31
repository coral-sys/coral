//! **How the tokens that Coral's record functions give are kept and lent.** Verus checks that each
//! holder lends the token it was given and no other. The device that uses them is plain Rust, so
//! nobody checks that it calls [`Token::given`] as that asks. In a plain build the tokens are types
//! that hold no value.
use coral_runtime_plugin::plugin::held::{HoldsDone, HoldsSubmitted, SharesCompletion, SeenEnd};
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::held::dones_held;
use coral_runtime_submission::tokens::{Done, Submitted};
use vstd::prelude::*;

verus! {

/// The token of a call that the device took, as the log's entry gave it.
pub struct Token {
    #[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "only proofs read it"))]
    of: Tracked<Submitted>,
}

impl Token {
    /// The token that `record_op` gave for a call whose ticket was asked for.
    pub fn given(t: Tracked<Option<Submitted>>) -> (r: Token)
        requires
            t@ is Some,
        ensures
            Some(r.submitted()) == t@,
    {
        let tracked of = t.get().tracked_unwrap();
        Token { of: Tracked(of) }
    }
}

impl HoldsSubmitted for Token {
    closed spec fn submitted(&self) -> Submitted {
        self.of@
    }

    fn held(&self) -> (r: Tracked<&Submitted>) {
        Tracked(self.of.borrow())
    }
}

/// The evidence that a ticket's work is done.
#[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "only proofs read it"))]
pub tracked struct Finished {
    tracked end: SeenEnd,
}

impl Finished {
    /// The evidence that `observe_done` gave.
    pub fn seen(d: Tracked<Done>) -> (r: Tracked<Finished>)
        ensures
            r@.done() == d@,
    {
        let tracked f = Finished { end: SeenEnd::of(d.get()) };
        Tracked(f)
    }
}

impl HoldsDone for Finished {
    closed spec fn done(&self) -> Done {
        self.end.done()
    }

    proof fn held_done(tracked &self) -> (tracked r: &Done) {
        self.end.held()
    }
}

impl SharesCompletion for Finished {
    proof fn end(tracked &self) -> (tracked e: SeenEnd) {
        self.end.again()
    }
}

/// No evidence: what a call holds that waits for nothing the host saw.
pub fn nothing_seen<'a>() -> (r: Tracked<Seq<&'a Done>>)
    ensures
        r@.len() == 0,
{
    Tracked(Seq::tracked_empty())
}

/// The same evidence, held once more: for a device that hands its waits on to one inside it.
pub fn held_again<'t>(host: &Tracked<Seq<&'t Done>>) -> (r: Tracked<Seq<&'t Done>>)
    ensures
        r@ == host@,
{
    let tracked same = dones_held(host.borrow(), host@.len());
    assert(same =~= host@);
    Tracked(same)
}

/// The `Done`s that the evidence `done` holds, in its order: what a device hands to `record_saw`.
pub fn lent(done: Tracked<Seq<&Finished>>) -> (r: Tracked<Seq<&Done>>)
    ensures
        r@.len() == done@.len(),
        forall|i: int| 0 <= i < r@.len() ==> *(#[trigger] r@[i]) == done@[i].done(),
{
    let tracked ds = dones_held(done.borrow(), done@.len());
    Tracked(ds)
}

} // verus!
