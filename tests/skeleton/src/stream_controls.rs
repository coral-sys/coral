//! Whose stream it is, on two cases: an emitter knows a stream it made after it admitted three more
//! requests and ended one of them, and a stream of another emitter, for a request with the same id
//! and the same input, is not its own.
use crate::chain::OneByOne;
#[cfg(verus_keep_ghost)]
use coral_runtime_output_streams::emit::lemma_refuses_other_emitter;
use coral_runtime_output_streams::emit::Emitter;
use coral_runtime_output_streams::stream::Stream;
use coral_runtime_plugin::plugin::serving::gate::Gate;
use coral_runtime_plugin::plugin::{End, Request};
use vstd::prelude::*;

verus! {

/// Admits `r`, then three more requests, and ends the last of them: the stream of `r` is still
/// known as the emitter's own, from the emitter as it is then and the stream alone.
pub fn made_after_more<W>(
    e: &mut Emitter<(), W>,
    gate: &mut Gate,
    r: Request,
    more: (Request, Request, Request),
) -> (s: Option<Stream<W>>)
    requires
        old(e).inv::<(), OneByOne>(&OneByOne),
        Gate::id(old(gate)) == old(e).gate() && Gate::asked(old(gate)) == old(e).submitted(),
    ensures
        final(e).inv::<(), OneByOne>(&OneByOne),
        s matches Some(s) ==> final(e).made_stream(&s),
{
    let Ok((_, s, _released_items)) = e.admit::<(), OneByOne>(&OneByOne, r, gate) else {
        return None;
    };
    let ghost e1 = *e;
    proof {
        Emitter::lemma_extends_next(&*old(e), &e1);
    }
    let _more = e.admit::<(), OneByOne>(&OneByOne, more.0, gate);
    let ghost e2 = *e;
    proof {
        Emitter::lemma_extends_next(&e1, &e2);
    }
    let _more = e.admit::<(), OneByOne>(&OneByOne, more.1, gate);
    let ghost e3 = *e;
    proof {
        Emitter::lemma_extends_next(&e2, &e3);
    }
    let last = e.admit::<(), OneByOne>(&OneByOne, more.2, gate);
    let ghost e4 = *e;
    if let Ok((q, _, _)) = last {
        e.end::<(), OneByOne>(&OneByOne, &q, End::Shutdown);
    } else {
        proof {
            Emitter::lemma_extends_refl(&e4);
        }
    }
    proof {
        Emitter::lemma_extends_next(&e3, &e4);
        Emitter::lemma_extends_next(&e4, &*e);
    }
    let known = s.lasting_facts();
    e.lemma_made::<(), OneByOne>(&OneByOne, Ghost(s), &known);
    Some(s)
}

/// Control: emitter `b` admits a request under the id and with the input that a request of emitter
/// `a` has. The stream that `b` makes is not one of `a`'s.
pub fn refuses_other_emitter<W>(
    a: &Emitter<(), W>,
    b: &mut Emitter<(), W>,
    gate: &mut Gate,
    r: Request,
) -> (s: Option<Stream<W>>)
    requires
        old(b).inv::<(), OneByOne>(&OneByOne),
        Gate::id(old(gate)) == old(b).gate() && Gate::asked(old(gate)) == old(b).submitted(),
        a.emitter_id() != old(b).emitter_id(),
        forall|q: coral_spec::serving::request::ReqId|
            q.0 == old(b).next_id() ==> #[trigger] a.admitted().contains_key(q)
                && a.admitted()[q].input == r.den(),
    ensures
        s matches Some(s) ==> s.ident().session != a.emitter_id() && !a.made_stream(&s),
{
    let ghost (b0, asked) = (*b, r.den());
    let Ok((q, s, _released_items)) = b.admit::<(), OneByOne>(&OneByOne, r, gate) else {
        return None;
    };
    let known = s.lasting_facts();
    b.lemma_made::<(), OneByOne>(&OneByOne, Ghost(s), &known);
    proof {
        Emitter::lemma_extends_next(&b0, &*b);
        // What admission says of the stream: it is of the next number, and of what was asked. The
        // other emitter has both too.
        assert(q.0 == b0.next_id());
        assert(a.admitted().contains_key(q) && a.admitted()[q].input == asked);
        assert(s.req_of() == q && s.request_of() == asked);
        lemma_refuses_other_emitter(*a, *b, s);
    }
    Some(s)
}

} // verus!
