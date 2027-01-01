//! **The number of a session** ([`SessionNumber`]): one that no other session has, which a proof
//! can use. All numbers that were ever given stand in one ghost list, at one place that is the same
//! for all code ([`place`]). Whoever opens a session takes a number that is not in the list, and
//! writes beside it which ghost table the session has. So two holders of one number have one table
//! (`lemma_same`).
//!
//! It is the usual way to take a fresh key of a ghost map, over vstd's resources: nothing here is
//! trusted. Ghost values alone, for [`crate::mark`].
use coral_spec::execution::run::SessionId;
use vstd::prelude::*;
use vstd::resource::algebra::ResourceAlgebra;
use vstd::resource::pcm::{Resource, PCM};
#[cfg(verus_keep_ghost)]
use vstd::resource::relations::frame_preserving_update_nondeterministic;
use vstd::resource::Loc;

verus! {

/// What the list says of one number.
#[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "ghost values, erased by plain cargo"))]
ghost enum Line {
    /// Nobody has it.
    Free,
    /// Its session has the table with this id.
    Table(Loc),
    /// Two sessions would have it: this never is.
    Clash,
}

/// What two holders say of one number together.
spec fn both(a: Line, b: Line) -> Line {
    match (a, b) {
        (Line::Free, x) => x,
        (x, Line::Free) => x,
        (Line::Table(x), Line::Table(y)) if x == y => Line::Table(x),
        _ => Line::Clash,
    }
}

/// A part of the list: of every number what its holder knows.
#[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "ghost values, erased by plain cargo"))]
ghost struct Numbers {
    of: spec_fn(nat) -> Line,
}

/// No number from `end` on is taken, and none has two sessions.
#[verifier::opaque]
spec fn ends_at(x: Numbers, end: nat) -> bool {
    forall|n: nat| !((#[trigger] (x.of)(n)) is Clash) && (n >= end ==> (x.of)(n) is Free)
}

impl ResourceAlgebra for Numbers {
    closed spec fn valid(self) -> bool {
        exists|end: nat| ends_at(self, end)
    }

    closed spec fn op(a: Self, b: Self) -> Self {
        Numbers { of: |n: nat| both((a.of)(n), (b.of)(n)) }
    }

    proof fn associative(a: Self, b: Self, c: Self) {
        let (left, right) = (Self::op(a, Self::op(b, c)), Self::op(Self::op(a, b), c));
        assert forall|n: nat| #[trigger] (left.of)(n) == (right.of)(n) by {}
        assert(left.of =~= right.of);
    }

    proof fn commutative(a: Self, b: Self) {
        let (left, right) = (Self::op(a, b), Self::op(b, a));
        assert forall|n: nat| #[trigger] (left.of)(n) == (right.of)(n) by {}
        assert(left.of =~= right.of);
    }

    proof fn valid_op(a: Self, b: Self) {
        reveal(ends_at);
        let all = Self::op(a, b);
        let end = choose|end: nat| ends_at(all, end);
        assert forall|n: nat|
            !((#[trigger] (a.of)(n)) is Clash) && (n >= end ==> (a.of)(n) is Free) by {
            assert((all.of)(n) == both((a.of)(n), (b.of)(n)));
        }
        assert(ends_at(a, end));
    }
}

impl PCM for Numbers {
    closed spec fn unit() -> Self {
        Numbers { of: |n: nat| Line::Free }
    }

    proof fn op_unit(self) {
        let all = Self::op(self, Self::unit());
        assert forall|n: nat| #[trigger] (all.of)(n) == (self.of)(n) by {}
        assert(all.of =~= self.of);
    }

    proof fn unit_valid() {
        reveal(ends_at);
        assert(ends_at(Self::unit(), 0));
    }
}

/// The list with the one number `n`, whose session has the table `table`.
spec fn one(n: nat, table: Loc) -> Numbers {
    Numbers {
        of: |k: nat|
            if k == n {
                Line::Table(table)
            } else {
                Line::Free
            },
    }
}

/// The one place of the list.
spec fn place() -> Loc {
    arbitrary()
}

/// Whoever has any part of the list, some number is free there.
proof fn lemma_one_is_free(table: Loc)
    ensures
        frame_preserving_update_nondeterministic(
            Numbers::unit(),
            ISet::new(|x: Numbers| exists|n: nat| x == #[trigger] one(n, table)),
        ),
{
    let new = ISet::new(|x: Numbers| exists|n: nat| x == #[trigger] one(n, table));
    assert forall|c: Numbers| (#[trigger] Numbers::op(Numbers::unit(), c)).valid() implies exists|
        x: Numbers,
    | #[trigger]
        new.contains(x) && Numbers::op(x, c).valid() by {
        Numbers::commutative(Numbers::unit(), c);
        c.op_unit();
        reveal(ends_at);
        let end = choose|end: nat| ends_at(c, end);
        let x = one(end, table);
        let all = Numbers::op(x, c);
        assert forall|n: nat|
            !((#[trigger] (all.of)(n)) is Clash) && (n >= end + 1 ==> (all.of)(n) is Free) by {
            assert((all.of)(n) == both((x.of)(n), (c.of)(n)));
            assert(!((c.of)(n) is Clash) && (n >= end ==> (c.of)(n) is Free));
        }
        assert(ends_at(all, end + 1));
        assert(new.contains(x));
    }
}

/// **A session's number, with the table of the session.** It can be held by many.
#[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "ghost fields, erased by plain cargo"))]
pub(crate) tracked struct SessionNumber {
    tracked own: Resource<Numbers>,
    ghost n: SessionId,
    ghost table: Loc,
}

impl SessionNumber {
    /// It stands in the one list.
    #[verifier::type_invariant]
    closed spec fn inv(&self) -> bool {
        self.own.loc() == place() && self.own.value() == one(self.n, self.table)
    }

    /// The number.
    pub(crate) closed spec fn sid(&self) -> SessionId {
        self.n
    }

    /// The id of the session's table.
    pub(crate) closed spec fn table(&self) -> Loc {
        self.table
    }

    /// A number that nobody has, for the session with the table `table`.
    pub(crate) proof fn fresh(table: Loc) -> (tracked s: SessionNumber)
        ensures
            s.table() == table,
    {
        let new = ISet::new(|x: Numbers| exists|n: nat| x == #[trigger] one(n, table));
        lemma_one_is_free(table);
        let tracked nothing = Resource::<Numbers>::create_unit(place());
        let tracked own = nothing.update_nondeterministic(new);
        let n = choose|n: nat| own.value() == #[trigger] one(n, table);
        SessionNumber { own, n, table }
    }

    /// The same, for one more holder.
    pub(crate) proof fn again(tracked &self) -> (tracked s: SessionNumber)
        ensures
            s.sid() == self.sid() && s.table() == self.table(),
    {
        use_type_invariant(self);
        let x = self.own.value();
        let twice = Numbers::op(x, x);
        assert forall|n: nat| #[trigger] (twice.of)(n) == (x.of)(n) by {}
        assert(twice.of =~= x.of);
        let tracked own = self.own.duplicate_previous(x);
        SessionNumber { own, n: self.n, table: self.table }
    }

    /// **One number has one table.**
    pub(crate) proof fn lemma_same(tracked &self, tracked other: &SessionNumber)
        requires
            self.sid() == other.sid(),
        ensures
            self.table() == other.table(),
    {
        use_type_invariant(self);
        use_type_invariant(other);
        let (a, b, n) = (self.own.value(), other.own.value(), self.n);
        let tracked all = self.own.join_shared(&other.own);
        all.validate();
        let x = all.value();
        let c = choose|c: Numbers| Numbers::op(a, c) == x;
        let d = choose|d: Numbers| Numbers::op(b, d) == x;
        assert((x.of)(n) == both(Line::Table(self.table), (c.of)(n)));
        assert((x.of)(n) == both(Line::Table(other.table), (d.of)(n)));
        reveal(ends_at);
        assert(!((x.of)(n) is Clash));
    }
}

} // verus!
