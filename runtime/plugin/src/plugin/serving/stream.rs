//! **How a client reads its answer.** An engine gives a stream for each request, and a stream gives
//! only tokens of the gate.
#[cfg(verus_keep_ghost)]
use super::gate::{entries_of, RecordedRequest, ReleasedToClient};
#[cfg(verus_keep_ghost)]
use vstd::resource::map::GhostPersistentPointsTo;
use super::gate::ReleasedToken;
#[cfg(verus_keep_ghost)]
use super::gate::Gate;
#[cfg(verus_keep_ghost)]
use crate::plugin::Request;
#[cfg(verus_keep_ghost)]
use coral_spec::serving::session::ItemV;
#[cfg(verus_keep_ghost)]
use coral_spec::serving::request::{ReqId, ReqInput};
use vstd::prelude::*;
#[cfg(verus_keep_ghost)]
use vstd::resource::Loc;

verus! {

/// **One client's stream**: what one gate gave for one request, from the first token on, in order,
/// none left out and none twice. An engine of any kind serves through it, and since
/// [`Gate::release_token`](super::gate::Gate::release_token) alone makes a [`ReleasedToken`], it
/// proves the claim or gives nothing.
pub trait TokenReader: Sized {
    /// The gate that it reads.
    spec fn gate(&self) -> Loc;

    /// Its request.
    spec fn req(&self) -> ReqId;

    /// The list of its gate in which its request was asked.
    spec fn asks(&self) -> Loc;

    /// What was asked there under its request's number.
    spec fn asked(&self) -> ReqInput;

    /// The gate's own note of that.
    proof fn note(tracked &self) -> (tracked a: &RecordedRequest)
        ensures
            a.asks() == self.asks() && a.req() == self.req() && a.asked() == self.asked(),
    ;

    /// What was read from it so far.
    spec fn read(&self) -> Seq<ItemV>;

    /// The gate's own entries of what was read.
    proof fn entries(tracked &self) -> (tracked m: &Map<
        nat,
        GhostPersistentPointsTo<(ReqId, nat), ItemV>,
    >)
        ensures
            entries_of(*m, self.gate(), self.req(), self.read()),
    ;

    /// The next token, without waiting. `None`: there is none yet, or the end was read.
    fn try_next(&mut self) -> (r: Option<ReleasedToken>)
        ensures
            final(self).gate() == old(self).gate() && final(self).req() == old(self).req(),
            final(self).asks() == old(self).asks() && final(self).asked() == old(self).asked(),
            match r {
                Some(w) => {
                    &&& ReleasedToken::gate(&w) == old(self).gate() && ReleasedToken::req(&w)
                        == old(self).req() && ReleasedToken::place(&w) == old(self).read().len()
                    &&& final(self).read() == old(self).read().push(ReleasedToken::said(&w))
                },
                None => final(self).read() == old(self).read(),
            },
    ;

    /// The client has read enough: the text completed its stop string `k`. The request ends.
    fn stop(self, k: u32);
}

/// **A stream as a client gets it**: of the server's one gate, for the number under which this
/// client's own request `r` was asked there, and nothing read from it yet. Whoever hands a stream
/// out owes this, and that `r` is what the client wrote. Two streams of one request cannot both
/// give its tokens: the gate makes each [`ReleasedToken`] once, and a token cannot be copied.
// verus-lint: allow(no-new-open-spec): what a client is owed of its stream, as a reader has to see it; whoever hands one out shows it as it stands
pub open spec fn handed_out<S: TokenReader>(s: &S, g: &Gate, q: ReqId, r: &Request) -> bool {
    &&& s.gate() == Gate::id(g) && s.req() == q && s.read() == Seq::<ItemV>::empty()
    &&& Gate::asked(g).contains_key(q) && Gate::asked(g)[q] == Request::den(r)
}

/// The two names of a gate: its own, and that of its list of what was asked.
// verus-lint: allow(no-new-open-spec): a pair of names
pub open spec fn names_of(g: &Gate) -> (Loc, Loc) {
    (Gate::id(g), Gate::asks(g))
}

/// **`handed_out`, for a client that does not have the gate**: the thread that serves owns the
/// gate, so a client compares names. `at`: the gate's names (`names_of`). `r`: what this client
/// asked.
// verus-lint: allow(no-new-open-spec): what a client is owed of its stream, as a reader has to see it
pub open spec fn handed_out_at<S: TokenReader>(s: &S, at: (Loc, Loc), r: ReqInput) -> bool {
    s.gate() == at.0 && s.asks() == at.1 && s.asked() == r && s.read() == Seq::<ItemV>::empty()
}

/// **It says no less**: beside the gate with those names it is [`handed_out`].
pub proof fn lemma_handed_out<S: TokenReader>(tracked s: &S, tracked g: &Gate, r: &Request)
    requires
        handed_out_at(s, names_of(g), Request::den(r)),
    ensures
        handed_out(s, g, s.req(), r),
{
    g.lemma_asked(s.note());
}

/// **All that was read from `s` was let out by its gate for its request, in order and from the
/// first item on, and this is what that request asked**, of a stream that nobody holds beside its
/// session. Nothing is asked.
pub proof fn let_out<S: TokenReader>(tracked s: &S) -> (tracked l: ReleasedToClient)
    ensures
        l.gate() == s.gate() && l.asks() == s.asks() && l.req() == s.req() && l.asked() == s.asked()
            && l.items() == s.read(),
{
    ReleasedToClient::of(s.entries(), s.note(), s.gate(), s.read())
}

/// **What a client reads is what its gate let out for it, from the first item on.** One step: what
/// was read from `s` is the start of what the gate has given for its request, and `w` is the next
/// token of `s`; then with `w` it is so again. A stream that was just handed out has read nothing,
/// which is the start of anything.
pub proof fn lemma_reads_on<S: TokenReader>(s: &S, tracked g: &Gate, tracked w: &ReleasedToken)
    requires
        s.gate() == Gate::id(g),
        s.read().is_prefix_of(Gate::given(g, s.req())),
        ReleasedToken::gate(w) == s.gate() && ReleasedToken::req(w) == s.req()
            && ReleasedToken::place(w) == s.read().len(),
    ensures
        s.read().push(ReleasedToken::said(w)).is_prefix_of(Gate::given(g, s.req())),
{
    g.lemma_given(w);
}

} // verus!
