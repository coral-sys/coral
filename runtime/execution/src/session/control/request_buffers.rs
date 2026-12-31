//! Which part of the device's per-request buffers each request has, and what is in it
//! ([`RequestBuffers`]).
//!
//! Some plans leave data of a request on the device for its next record: its whole input, and the
//! output of its last step. Each such buffer has as many parts as requests may run at once, and a
//! record of a request reads and writes the part of that request. The engine assigns the buffer
//! part with the record that takes the input in. No policy names one, so no policy can point a
//! record at the part of another request.
//!
//! The table also keeps what the parts hold: how many rows of input, and which step wrote the rest.
//! A later record reads the input by that number and must go on from that step, since the output of
//! an earlier step was overwritten.
//!
//! **Whatever the table says is in a buffer part was written by a record that was submitted.** So a
//! caller first asks (`place_for`, `place_of`), which changes nothing. The table changes only when
//! the record joins the session's list (`took_in`, `gave`), that is, once some part of it was
//! submitted, even if it then failed. A record that is refused in between leaves the table
//! unchanged.
//!
//! For the proof alone, the table keeps every record that used a buffer part (`uses`). So what it
//! says about a buffer part is a fact about the run's records: which one took in the input that is
//! there, which one ran the last step, and that no record of another request came between
//! (`lemma_left`).
//!
//! A buffer part is not given back explicitly. Another request may have it once its request is not
//! served any more and the last record that used it has finished.
use super::CallRefusal;
use coral_runtime_output_streams::emit::Emitter;
use coral_spec::serving::request::ReqId;
use vstd::prelude::*;

verus! {

/// Which requests are being served.
pub trait ServedRequestLookup {
    /// Request `q` is served.
    spec fn serves(&self, q: ReqId) -> bool;

    /// Decides `serves`.
    fn is_served(&self, q: &ReqId) -> (b: bool)
        ensures
            b == self.serves(*q),
    ;
}

impl<S, W> ServedRequestLookup for Emitter<S, W> {
    closed spec fn serves(&self, q: ReqId) -> bool {
        self.request_is_served(q)
    }

    fn is_served(&self, q: &ReqId) -> (b: bool) {
        self.is_live(q)
    }
}

/// The assignment of one buffer part: its request, and the last record that used it.
pub struct BufferAssignment {
    /// The request that has or had the buffer part.
    pub req: ReqId,
    /// The last record that used it.
    pub last: u64,
    /// The number of rows of the request's input, all of which are in the buffer part.
    pub input_tokens: u32,
    /// The step whose output is there. `None`: the request has only taken in its input.
    pub step: Option<usize>,
}

/// The assignments of the parts of the per-request buffers.
pub struct RequestBuffers {
    held: Vec<Option<BufferAssignment>>,
    /// The submitted records that used a buffer part, in order.
    uses: Ghost<Seq<BufferUse>>,
}

/// One record's use of a buffer part: it took in the input of request `req`, or it ran step `step`.
pub ghost struct BufferUse {
    /// The buffer part that the record writes, the same index in each buffer.
    pub buffer_part: u32,
    /// The request.
    pub req: ReqId,
    /// The record.
    pub record: u64,
    /// The number of rows of the request's input.
    pub input_tokens: u32,
    /// The step that it ran. `None`: it took in the input.
    pub step: Option<usize>,
}

/// **What is in buffer part `s` if the table says `t`, in terms of the records that used it**: use
/// `a` took in the request's whole input, use `z` left what `t` says about the last step, and after
/// `a` only records of that request used the buffer part, each for a step, `z` being the last. So
/// the input rows are those of `a`, and the last output is that of `z`.
#[verifier::opaque]
pub open spec fn left_by(
    uses: Seq<BufferUse>,
    s: u32,
    t: BufferAssignment,
    a: int,
    z: int,
) -> bool {
    &&& 0 <= a <= z < uses.len()
    &&& uses[a] == BufferUse {
        buffer_part: s,
        req: t.req,
        record: uses[a].record,
        input_tokens: t.input_tokens,
        step: None,
    }
    &&& uses[z] == BufferUse {
        buffer_part: s,
        req: t.req,
        record: t.last,
        input_tokens: t.input_tokens,
        step: t.step,
    }
    &&& forall|i: int|
        a < i < uses.len() && (#[trigger] uses[i]).buffer_part == s ==> uses[i].req == t.req
            && uses[i].step is Some && i <= z
}

/// The table's entry for buffer part `s` is what the records left there: none if no record used it.
#[verifier::opaque]
pub(crate) closed spec fn buffer_part_matches_uses(
    h: Seq<Option<BufferAssignment>>,
    uses: Seq<BufferUse>,
    s: int,
) -> bool {
    match h[s] {
        None => forall|i: int| 0 <= i < uses.len() ==> (#[trigger] uses[i]).buffer_part != s,
        Some(t) => exists|a: int, z: int| #[trigger] left_by(uses, s as u32, t, a, z),
    }
}

/// No request has two of the buffer parts `h`. Two requests cannot share one, since an entry names
/// one request.
#[verifier::opaque]
pub(crate) closed spec fn one_each(h: Seq<Option<BufferAssignment>>) -> bool {
    forall|a: int, b: int|
        0 <= a < b < h.len() ==> !((#[trigger] h[a]) matches Some(x) && (
        #[trigger] h[b]) matches Some(y) && x.req == y.req)
}

impl RequestBuffers {
    /// The last assignment of buffer part `s`.
    pub closed spec fn assignment(&self, s: int) -> Option<BufferAssignment> {
        self.held@[s]
    }

    /// How many buffer parts there are.
    pub closed spec fn count(&self) -> nat {
        self.held@.len()
    }

    /// The records that used a buffer part so far, in order.
    pub closed spec fn uses(&self) -> Seq<BufferUse> {
        self.uses@
    }

    /// The table's invariant: no request has two buffer parts, and each entry is what the records
    /// left there.
    pub closed spec fn inv(&self) -> bool {
        &&& self.held@.len() <= u32::MAX && one_each(self.held@)
        &&& forall|s: int|
            0 <= s < self.held@.len() ==> #[trigger] buffer_part_matches_uses(
                self.held@,
                self.uses@,
                s,
            )
    }

    /// Request `q` has buffer part `s`.
    // verus-lint: allow(no-new-open-spec): one equation and a bound
    pub open spec fn has_buffer_part(&self, q: ReqId, s: u32) -> bool {
        s < self.count() && (self.assignment(s as int) matches Some(t) && t.req == q)
    }

    /// No one needs buffer part `s`: it was never assigned, or its request is not served and its
    /// last use is by a record before `done`. All records before `done` have finished.
    // verus-lint: allow(no-new-open-spec): two tests of one buffer part
    pub open spec fn is_free<L: ServedRequestLookup>(&self, on: &L, done: u64, s: int) -> bool {
        self.assignment(s) matches Some(t) ==> !on.serves(t.req) && t.last < done
    }

    /// `n` buffer parts, all free.
    pub fn new(n: u32) -> (s: RequestBuffers)
        ensures
            s.inv(),
            s.count() == n,
            s.uses() == Seq::<BufferUse>::empty(),
            forall|i: int| 0 <= i < n ==> (#[trigger] s.assignment(i)) is None,
    {
        let mut held: Vec<Option<BufferAssignment>> = Vec::new();
        let mut i: u32 = 0;
        while i < n
            invariant
                held@.len() == i <= n,
                forall|k: int| 0 <= k < i ==> (#[trigger] held@[k]) is None,
            decreases n - i,
        {
            held.push(None);
            i += 1;
        }
        proof {
            reveal(one_each);
            reveal(buffer_part_matches_uses);
        }
        RequestBuffers { held, uses: Ghost(Seq::empty()) }
    }

    /// The buffer part that request `q` has.
    fn of(&self, q: &ReqId) -> (r: Option<u32>)
        requires
            self.inv(),
        ensures
            match r {
                Some(s) => self.has_buffer_part(*q, s),
                None => forall|s: u32| !#[trigger] self.has_buffer_part(*q, s),
            },
    {
        let mut i: usize = 0;
        while i < self.held.len()
            invariant
                self.inv(),
                i <= self.held@.len(),
                forall|s: u32| s < i ==> !#[trigger] self.has_buffer_part(*q, s),
            decreases self.held@.len() - i,
        {
            if let Some(t) = &self.held[i] {
                if t.req.0 == q.0 {
                    return Some(i as u32);
                }
            }
            i += 1;
        }
        None
    }

    /// The first free buffer part.
    fn first_free<L: ServedRequestLookup>(&self, on: &L, done: u64) -> (r: Option<u32>)
        requires
            self.inv(),
        ensures
            match r {
                Some(s) => s < self.count() && self.is_free(on, done, s as int),
                None => forall|s: u32|
                    s < self.count() ==> !#[trigger] self.is_free(on, done, s as int),
            },
    {
        let mut i: usize = 0;
        while i < self.held.len()
            invariant
                self.inv(),
                i <= self.held@.len(),
                forall|s: u32| s < i ==> !#[trigger] self.is_free(on, done, s as int),
            decreases self.held@.len() - i,
        {
            let free = match &self.held[i] {
                Some(t) => t.last < done && !on.is_served(&t.req),
                None => true,
            };
            if free {
                return Some(i as u32);
            }
            i += 1;
        }
        None
    }

    /// Buffer part `s` has the assignment `t`, and no other buffer part changed.
    // verus-lint: allow(closed-by-default-owed): heavy, and each proof that uses it reads its body
    // verus-lint: allow(no-new-open-spec): what both functions below do
    pub open spec fn put(&self, old: &Self, s: int, t: BufferAssignment) -> bool {
        &&& self.count() == old.count() && 0 <= s < old.count()
        &&& self.assignment(s) == Some(t)
        &&& forall|i: int|
            0 <= i < old.count() && i != s ==> #[trigger] self.assignment(i) == old.assignment(i)
    }

    /// Request `q` may have buffer part `s`: it is `q`'s own, or it is free and `q` has none.
    // verus-lint: allow(closed-by-default-owed): heavy, and each proof that uses it reads its body
    // verus-lint: allow(no-new-open-spec): what a question answers and a change asks
    pub open spec fn may_have<L: ServedRequestLookup>(
        &self,
        on: &L,
        done: u64,
        q: ReqId,
        s: u32,
    ) -> bool {
        &&& s < self.count()
        &&& self.has_buffer_part(q, s) || self.is_free(on, done, s as int)
        &&& forall|t: u32| self.has_buffer_part(q, t) ==> t == s
    }

    /// Record `record` is later than every record that used a buffer part.
    // verus-lint: allow(closed-by-default-owed): heavy, and each proof that uses it reads its body
    // verus-lint: allow(no-new-open-spec): what a change asks of the record's number
    pub open spec fn is_after_all_uses(&self, record: u64) -> bool {
        forall|i: int| 0 <= i < self.uses().len() ==> (#[trigger] self.uses()[i]).record < record
    }

    /// Records that record `t.last` used buffer part `s`, and what it left there.
    fn set(&mut self, s: u32, t: BufferAssignment)
        requires
            old(self).inv(),
            s < old(self).count(),
            forall|i: u32| old(self).has_buffer_part(t.req, i) ==> i == s,
            t.step is Some ==> old(self).has_buffer_part(t.req, s) && old(self).assignment(
                s as int,
            )->0.input_tokens == t.input_tokens,
        ensures
            final(self).inv(),
            final(self).put(old(self), s as int, t),
            final(self).uses() == old(self).uses().push(buffer_use_of(s, t)),
    {
        let ghost before = self.held@;
        let ghost was = self.uses@;
        self.uses = Ghost(was.push(buffer_use_of(s, t)));
        self.held.set(s as usize, Some(t));
        proof {
            reveal(one_each);
            assert(self.held@ == before.update(s as int, Some(t)));
            assert forall|a: int, b: int| 0 <= a < b < self.held@.len() implies !((
            #[trigger] self.held@[a]) matches Some(x) && (#[trigger] self.held@[b]) matches Some(y)
                && x.req == y.req) by {
                if a == s {
                    assert(!old(self).has_buffer_part(t.req, b as u32) || b == s);
                } else if b == s {
                    assert(!old(self).has_buffer_part(t.req, a as u32) || a == s);
                }
            }
            assert forall|x: int|
                0 <= x < self.held@.len() implies #[trigger] buffer_part_matches_uses(
                self.held@,
                self.uses@,
                x,
            ) by {
                assert(buffer_part_matches_uses(before, was, x));
                lemma_entry_matches_after_use(before, was, s, t, x);
            }
        }
    }

    /// **The buffer part for a record that takes in request `q`'s whole input**: the one that `q`
    /// has, or else the first free one. Every record before `done` has finished. `None`: `q` has no
    /// buffer part and none is free.
    pub fn place_for<L: ServedRequestLookup>(&self, on: &L, done: u64, q: &ReqId) -> (r: Option<
        u32,
    >)
        requires
            self.inv(),
        ensures
            match r {
                Some(s) => self.may_have(on, done, *q, s),
                None => forall|i: u32|
                    i < self.count() ==> !#[trigger] self.has_buffer_part(*q, i) && !self.is_free(
                        on,
                        done,
                        i as int,
                    ),
            },
    {
        match self.of(q) {
            Some(s) => {
                proof {
                    self.lemma_one(*q, s);
                }
                Some(s)
            },
            None => self.first_free(on, done),
        }
    }

    /// Records that the submitted record `record` takes in request `q`'s whole input of
    /// `input_tokens` tokens in buffer part `s`. The buffer part is the answer of `place_for`, so
    /// no other request needs it.
    pub fn took_in(&mut self, q: ReqId, s: u32, input_tokens: u32, record: u64)
        requires
            old(self).inv(),
            s < old(self).count(),
            forall|t: u32| old(self).has_buffer_part(q, t) ==> t == s,
            old(self).is_after_all_uses(record),
        ensures
            final(self).inv(),
            final(self).uses() == old(self).uses().push(
                BufferUse { buffer_part: s, req: q, record, input_tokens, step: None },
            ),
            final(self).put(
                old(self),
                s as int,
                BufferAssignment { req: q, last: record, input_tokens, step: None },
            ),
    {
        self.set(s, BufferAssignment { req: q, last: record, input_tokens, step: None });
    }

    /// **The buffer part and the number of input rows for a step of request `q`** that goes on from
    /// the output of step `after`, or from the input alone (`None`). Refused (`NotStored`): the
    /// request has no buffer part, or the output there is not that of step `after`.
    pub fn place_of(&self, q: &ReqId, after: Option<usize>) -> (r: Result<(u32, u32), CallRefusal>)
        requires
            self.inv(),
        ensures
            match r {
                Ok((s, input_tokens)) => self.has_buffer_part(*q, s) && self.assignment(
                    s as int,
                )->0.input_tokens == input_tokens && (after is Some ==> self.assignment(
                    s as int,
                )->0.step == after),
                Err(why) => why == CallRefusal::NotStored && forall|s: u32| #[trigger]
                    self.has_buffer_part(*q, s) ==> after is Some && self.assignment(
                        s as int,
                    )->0.step != after,
            },
    {
        let Some(s) = self.of(q) else {
            return Err(CallRefusal::NotStored);
        };
        proof {
            self.lemma_one(*q, s);
        }
        let Some(t) = &self.held[s as usize] else {
            return Err(CallRefusal::NotStored);
        };
        if let Some(a) = after {
            let there = match t.step {
                Some(b) => a == b,
                None => false,
            };
            if !there {
                return Err(CallRefusal::NotStored);
            }
        }
        Ok((s, t.input_tokens))
    }

    /// Records that the submitted record `record` runs step `step` of request `q` and leaves the
    /// output in its buffer part `s`.
    pub fn note_output_in_part(&mut self, q: ReqId, s: u32, step: usize, record: u64)
        requires
            old(self).inv(),
            old(self).has_buffer_part(q, s),
            old(self).is_after_all_uses(record),
        ensures
            final(self).inv(),
            final(self).uses() == old(self).uses().push(
                BufferUse {
                    buffer_part: s,
                    req: q,
                    record,
                    input_tokens: old(self).assignment(s as int)->0.input_tokens,
                    step: Some(step),
                },
            ),
            final(self).put(
                old(self),
                s as int,
                BufferAssignment {
                    req: q,
                    last: record,
                    input_tokens: old(self).assignment(s as int)->0.input_tokens,
                    step: Some(step),
                },
            ),
    {
        proof {
            self.lemma_one(q, s);
        }
        if let Some(t) = &self.held[s as usize] {
            let input_tokens = t.input_tokens;
            self.set(s, BufferAssignment { req: q, last: record, input_tokens, step: Some(step) });
        }
    }

    /// **What is in the buffer part of request `q`, in terms of the records that wrote it**: its
    /// whole input, by the record of use `r.0`; what the table says about its last step, by the
    /// record of use `r.1`; and no record of another request used the buffer part since `r.0`.
    pub proof fn lemma_left(&self, q: ReqId, s: u32) -> (r: (int, int))
        requires
            self.inv(),
            self.has_buffer_part(q, s),
        ensures
            left_by(self.uses(), s, self.assignment(s as int)->0, r.0, r.1),
    {
        reveal(buffer_part_matches_uses);
        assert(buffer_part_matches_uses(self.held@, self.uses@, s as int));
        let t = self.assignment(s as int)->0;
        choose|a: int, z: int| #[trigger] left_by(self.uses@, s, t, a, z)
    }

    /// A request has at most one buffer part.
    proof fn lemma_one(&self, q: ReqId, s: u32)
        requires
            self.inv(),
            self.has_buffer_part(q, s),
        ensures
            forall|t: u32| self.has_buffer_part(q, t) ==> t == s,
    {
        reveal(one_each);
        assert forall|t: u32| self.has_buffer_part(q, t) implies t == s by {
            let (a, b) = (
                if t < s {
                    t as int
                } else {
                    s as int
                },
                if t < s {
                    s as int
                } else {
                    t as int
                },
            );
            if a < b {
                assert(self.held@[a] is Some && self.held@[b] is Some);
            }
        }
    }
}

/// The use that a record makes of buffer part `s` when it leaves `t` there.
// verus-lint: allow(no-new-open-spec): one record, field by field
pub open spec fn buffer_use_of(s: u32, t: BufferAssignment) -> BufferUse {
    BufferUse {
        buffer_part: s,
        req: t.req,
        record: t.last,
        input_tokens: t.input_tokens,
        step: t.step,
    }
}

/// After one more use, of buffer part `s`, the entry of buffer part `x` still is what the records
/// left there.
proof fn lemma_entry_matches_after_use(
    h: Seq<Option<BufferAssignment>>,
    uses: Seq<BufferUse>,
    s: u32,
    t: BufferAssignment,
    x: int,
)
    requires
        0 <= x < h.len() <= u32::MAX,
        s < h.len(),
        buffer_part_matches_uses(h, uses, x),
        t.step is Some ==> (h[s as int] matches Some(o) && o.req == t.req && o.input_tokens
            == t.input_tokens),
    ensures
        buffer_part_matches_uses(h.update(s as int, Some(t)), uses.push(buffer_use_of(s, t)), x),
{
    reveal(buffer_part_matches_uses);
    reveal(left_by);
    let (h2, u2, n) = (
        h.update(s as int, Some(t)),
        uses.push(buffer_use_of(s, t)),
        uses.len() as int,
    );
    if x == s {
        if t.step is None {
            assert(left_by(u2, s, t, n, n));
        } else {
            let o = h[x]->0;
            let (a, z) = choose|a: int, z: int| #[trigger] left_by(uses, s, o, a, z);
            assert(u2[a] == uses[a]);
            assert(left_by(u2, s, t, a, n)) by {
                assert forall|i: int|
                    a < i < u2.len() && (#[trigger] u2[i]).buffer_part == s implies u2[i].req
                    == t.req && u2[i].step is Some && i <= n by {
                    if i < n {
                        assert(u2[i] == uses[i]);
                    }
                }
            }
        }
    } else if let Some(o) = h[x] {
        let (a, z) = choose|a: int, z: int| #[trigger] left_by(uses, x as u32, o, a, z);
        assert(u2[a] == uses[a] && u2[z] == uses[z]);
        assert(left_by(u2, x as u32, o, a, z)) by {
            assert forall|i: int|
                a < i < u2.len() && (#[trigger] u2[i]).buffer_part == x implies u2[i].req == o.req
                && u2[i].step is Some && i <= z by {
                if i < n {
                    assert(u2[i] == uses[i]);
                }
            }
        }
        assert(h2[x] == Some(o));
    } else {
        assert forall|i: int| 0 <= i < u2.len() implies (#[trigger] u2[i]).buffer_part != x by {
            if i < n {
                assert(u2[i] == uses[i]);
            }
        }
    }
}

/// **The uses are the run's own.** `l` has, for each record of the session's list, its use of a
/// buffer part, or none. Each such use is in `uses`, under the record's own number, and `uses` has
/// no other, in the order of the records. A record is on the list once some part of it was
/// submitted, even if it then failed, since it may have written its buffer part.
#[verifier::opaque]
pub open spec fn uses_listed(uses: Seq<BufferUse>, l: Seq<Option<BufferUse>>) -> bool {
    &&& forall|r: int|
        0 <= r < l.len() && (#[trigger] l[r]) is Some ==> l[r]->0.record == r && uses.contains(
            l[r]->0,
        )
    &&& forall|i: int|
        0 <= i < uses.len() ==> (#[trigger] uses[i]).record < l.len() && l[uses[i].record as int]
            == Some(uses[i])
    &&& forall|i: int, j: int|
        0 <= i < j < uses.len() ==> (#[trigger] uses[i]).record < (#[trigger] uses[j]).record
}

/// **`RequestBuffers::inv`, from its clauses**: no request has two buffer parts, and the table's
/// entry for each buffer part is what the records left there.
pub(crate) proof fn lemma_request_buffers_inv_of(x: RequestBuffers)
    requires
        x.count() <= u32::MAX,
        forall|a: int, b: int|
            0 <= a < b < x.count() ==> !((#[trigger] x.assignment(a)) matches Some(t) && (
            #[trigger] x.assignment(b)) matches Some(u) && t.req == u.req),
        forall|s: int|
            0 <= s < x.count() ==> match #[trigger] x.assignment(s) {
                None => forall|i: int|
                    0 <= i < x.uses().len() ==> (#[trigger] x.uses()[i]).buffer_part != s,
                Some(t) => exists|a: int, z: int| #[trigger] left_by(x.uses(), s as u32, t, a, z),
            },
    ensures
        x.inv(),
{
    let h = x.held@;
    let uses = x.uses@;
    assert(x.uses() == uses && x.count() == h.len());
    assert(one_each(h)) by {
        reveal(one_each);
        assert forall|a: int, b: int| 0 <= a < b < h.len() implies !((#[trigger] h[a]) matches Some(
            t,
        ) && (#[trigger] h[b]) matches Some(u) && t.req == u.req) by {
            assert(x.assignment(a) == h[a] && x.assignment(b) == h[b]);
        }
    }
    assert forall|s: int| 0 <= s < h.len() implies #[trigger] buffer_part_matches_uses(
        h,
        uses,
        s,
    ) by {
        reveal(buffer_part_matches_uses);
        assert(x.assignment(s) == h[s]);
        match x.assignment(s) {
            None => {
                assert forall|i: int| 0 <= i < uses.len() implies (#[trigger] uses[i]).buffer_part
                    != s by {
                    assert(x.uses()[i].buffer_part != s);
                }
            },
            Some(t) => {
                let (a, z) = choose|a: int, z: int| #[trigger] left_by(x.uses(), s as u32, t, a, z);
                assert(left_by(uses, s as u32, t, a, z));
            },
        }
    }
}

/// Without records there are no uses.
pub proof fn lemma_listed_none()
    ensures
        uses_listed(Seq::empty(), Seq::empty()),
{
    reveal(uses_listed);
}

/// One more record joins the list. If it uses a buffer part, its use is added to `uses` (`took_in`,
/// `gave`), under its own number. Otherwise `uses` stays the same.
pub proof fn lemma_listed_push(
    uses: Seq<BufferUse>,
    l: Seq<Option<BufferUse>>,
    x: Option<BufferUse>,
)
    requires
        uses_listed(uses, l),
        x matches Some(u) ==> u.record == l.len(),
    ensures
        uses_listed(
            match x {
                Some(u) => uses.push(u),
                None => uses,
            },
            l.push(x),
        ),
        forall|i: int| 0 <= i < uses.len() ==> (#[trigger] uses[i]).record < l.len(),
{
    reveal(uses_listed);
    let l2 = l.push(x);
    let u2 = match x {
        Some(u) => uses.push(u),
        None => uses,
    };
    assert forall|r: int| 0 <= r < l2.len() && (#[trigger] l2[r]) is Some implies l2[r]->0.record
        == r && u2.contains(l2[r]->0) by {
        if r < l.len() {
            assert(l2[r] == l[r]);
            let i = choose|i: int| 0 <= i < uses.len() && uses[i] == l[r]->0;
            assert(u2[i] == uses[i]);
        } else {
            assert(u2[uses.len() as int] == x->0);
        }
    }
    assert forall|i: int| 0 <= i < u2.len() implies (#[trigger] u2[i]).record < l2.len()
        && l2[u2[i].record as int] == Some(u2[i]) by {
        if i < uses.len() {
            assert(u2[i] == uses[i]);
        }
    }
    assert forall|i: int, j: int| 0 <= i < j < u2.len() implies (#[trigger] u2[i]).record < (
    #[trigger] u2[j]).record by {
        assert(u2[i] == uses[i]);
        if j < uses.len() {
            assert(u2[j] == uses[j]);
        }
    }
}

/// **What is in a buffer part, in terms of the records of the list**: record `r` took in the
/// request's whole input, record `t.last` left what the table says about its last step, and every
/// record after `r` that uses the buffer part runs a step of that request, `t.last` being the last
/// of them.
pub(crate) proof fn lemma_left_by_records(
    uses: Seq<BufferUse>,
    l: Seq<Option<BufferUse>>,
    s: u32,
    t: BufferAssignment,
    a: int,
    z: int,
) -> (r: int)
    requires
        uses_listed(uses, l),
        left_by(uses, s, t, a, z),
    ensures
        0 <= r <= t.last < l.len(),
        l[r] == Some(
            BufferUse {
                buffer_part: s,
                req: t.req,
                record: r as u64,
                input_tokens: t.input_tokens,
                step: None,
            },
        ),
        l[t.last as int] == Some(
            BufferUse {
                buffer_part: s,
                req: t.req,
                record: t.last,
                input_tokens: t.input_tokens,
                step: t.step,
            },
        ),
        forall|k: int|
            r < k < l.len() && (#[trigger] l[k]) is Some && l[k]->0.buffer_part == s ==> l[k]->0.req
                == t.req && l[k]->0.step is Some && k <= t.last,
{
    reveal(uses_listed);
    reveal(left_by);
    let r = uses[a].record as int;
    if a < z {
        assert(uses[a].record < uses[z].record);
    }
    assert forall|k: int|
        r < k < l.len() && (#[trigger] l[k]) is Some && l[k]->0.buffer_part == s implies l[k]->0.req
        == t.req && l[k]->0.step is Some && k <= t.last by {
        let i = choose|i: int| 0 <= i < uses.len() && uses[i] == l[k]->0;
        if i < a {
            assert(uses[i].record < uses[a].record);
        }
        assert(a < i);
        if i < z {
            assert(uses[i].record < uses[z].record);
        }
    }
    r
}

/// **Two served requests never share a buffer part, and a served request keeps its buffer part.**
/// `asked` is a request and the buffer part that `took_in` or `gave` left it, as their
/// postconditions say. If the request of `kept` had that buffer part before and is still served, it
/// has it afterwards, and if it is another request than the asked one, the two buffer parts differ.
pub(crate) proof fn lemma_buffer_part_kept<L: ServedRequestLookup>(
    on: L,
    done: u64,
    a: RequestBuffers,
    b: RequestBuffers,
    asked: (ReqId, u32),
    kept: (ReqId, u32),
)
    requires
        a.inv(),
        a.count() == b.count(),
        b.has_buffer_part(asked.0, asked.1),
        a.has_buffer_part(asked.0, asked.1) || a.is_free(&on, done, asked.1 as int),
        forall|i: int|
            0 <= i < a.count() && i != asked.1 ==> #[trigger] b.assignment(i) == a.assignment(i),
        a.has_buffer_part(kept.0, kept.1),
        on.serves(kept.0),
    ensures
        b.has_buffer_part(kept.0, kept.1),
        asked.0 != kept.0 ==> asked.1 != kept.1,
{
    if asked.1 != kept.1 {
        assert(b.assignment(kept.1 as int) == a.assignment(kept.1 as int));
    }
}

} // verus!
#[cfg(test)]
mod tests {
    use super::*;

    /// The served requests, by ID.
    struct ServedIds(Vec<u64>);

    impl ServedRequestLookup for ServedIds {
        fn is_served(&self, q: &ReqId) -> bool {
            self.0.contains(&q.0)
        }
    }

    /// The buffer parts and what was submitted: a small model of a session.
    struct Session {
        buffer_parts: RequestBuffers,
        on: ServedIds,
        submitted: u64,
        done: u64,
    }

    impl Session {
        fn new(buffer_parts: u32, on: &[u64]) -> Session {
            Session {
                buffer_parts: RequestBuffers::new(buffer_parts),
                on: ServedIds(on.to_vec()),
                submitted: 1,
                done: 1,
            }
        }

        /// Submits a record that takes in the request's `input_tokens` tokens, and returns its
        /// buffer part.
        fn input(&mut self, q: u64, input_tokens: u32) -> Option<u32> {
            let s = self
                .buffer_parts
                .place_for(&self.on, self.done, &ReqId(q))?;
            self.submitted += 1;
            let now = self.submitted - 1;
            self.buffer_parts.took_in(ReqId(q), s, input_tokens, now);
            Some(s)
        }

        /// Submits a record that runs `step` after `after`, and returns the buffer part and the
        /// number of rows that it reads.
        fn step(
            &mut self,
            q: u64,
            after: Option<usize>,
            step: usize,
        ) -> Result<(u32, u32), CallRefusal> {
            let (s, input_tokens) = self.buffer_parts.place_of(&ReqId(q), after)?;
            self.submitted += 1;
            self.buffer_parts
                .note_output_in_part(ReqId(q), s, step, self.submitted - 1);
            Ok((s, input_tokens))
        }
    }

    #[test]
    fn requests_in_turn_keep_buffer_parts_of_their_own() {
        let mut s = Session::new(2, &[7, 8, 9]);
        assert_eq!((s.input(7, 5), s.input(8, 3)), (Some(0), Some(1)));
        // Steps 20 to 23 in turn: each request reads its own number of rows.
        assert_eq!(
            (s.step(7, None, 20), s.step(8, None, 21)),
            (Ok((0, 5)), Ok((1, 3)))
        );
        assert_eq!(
            (s.step(7, Some(20), 22), s.step(8, Some(21), 23)),
            (Ok((0, 5)), Ok((1, 3)))
        );
        // A third request gets no buffer part while two are served.
        s.done = s.submitted;
        assert_eq!(s.input(9, 1), None);
        assert_eq!(s.step(7, Some(22), 24), Ok((0, 5)));
    }

    #[test]
    fn a_step_goes_on_from_what_lies_in_the_buffer_part() {
        let mut s = Session::new(1, &[7, 8]);
        assert_eq!(
            s.step(7, None, 9),
            Err(CallRefusal::NotStored),
            "its input was never taken in"
        );
        assert_eq!(s.input(7, 5), Some(0));
        assert_eq!(
            s.step(7, Some(4), 10),
            Err(CallRefusal::NotStored),
            "after an input step there is no output"
        );
        assert_eq!(
            (s.step(7, None, 10), s.step(7, Some(10), 11)),
            (Ok((0, 5)), Ok((0, 5)))
        );
        // Step 11 overwrote the output of step 10.
        assert_eq!(s.step(7, Some(10), 12), Err(CallRefusal::NotStored));
        assert_eq!(s.step(7, Some(11), 12), Ok((0, 5)));
        // The step starts again from the input alone; afterwards the request can go on only from
        // there.
        assert_eq!(s.step(7, None, 13), Ok((0, 5)));
        assert_eq!(s.step(7, Some(12), 14), Err(CallRefusal::NotStored));
        assert_eq!(
            s.step(8, None, 14),
            Err(CallRefusal::NotStored),
            "another request"
        );
    }

    /// A record that is refused after it asked leaves the table unchanged.
    #[test]
    fn a_question_changes_nothing() {
        let mut s = Session::new(1, &[7, 8]);
        // Request 7 was offered a buffer part, but its record is not submitted: the buffer part is
        // still free and holds nothing.
        assert_eq!(s.buffer_parts.place_for(&s.on, 1, &ReqId(7)), Some(0));
        assert_eq!(s.step(7, None, 10), Err(CallRefusal::NotStored));
        assert_eq!(s.input(8, 2), Some(0));
        assert_eq!(s.step(8, None, 11), Ok((0, 2)));
        // Step 12 is asked for and refused. Its number goes to another step, and the output of step
        // 11 is still there.
        assert_eq!(s.buffer_parts.place_of(&ReqId(8), Some(11)), Ok((0, 2)));
        assert_eq!(s.step(8, Some(12), 13), Err(CallRefusal::NotStored));
        assert_eq!(s.step(8, Some(11), 13), Ok((0, 2)));
    }

    #[test]
    fn a_buffer_part_is_free_when_its_request_is_served_no_more_and_its_last_record_finished() {
        let mut s = Session::new(2, &[7, 8, 9]);
        // Records 1 to 3; request 7's last is 3.
        assert_eq!(
            (s.input(7, 5), s.input(8, 3), s.step(7, None, 20)),
            (Some(0), Some(1), Ok((0, 5)))
        );
        s.done = 4;
        assert_eq!(
            s.input(9, 2),
            None,
            "its last record finished, but the request is served"
        );
        s.on.0.retain(|q| *q != 7);
        s.done = 3;
        assert_eq!(
            s.input(9, 2),
            None,
            "the request is gone, but its last record is in flight"
        );
        s.done = 4;
        assert_eq!(s.input(9, 2), Some(0));
        // The new request has its own input and nothing of the old request.
        assert_eq!(s.step(9, Some(20), 30), Err(CallRefusal::NotStored));
        assert_eq!(s.step(9, None, 30), Ok((0, 2)));
        assert_eq!(
            s.step(8, None, 31),
            Ok((1, 3)),
            "the one that stays keeps its buffer part"
        );
    }

    #[test]
    fn a_deployment_without_buffer_parts_gives_none() {
        assert_eq!(Session::new(0, &[1]).input(1, 1), None);
    }
}
