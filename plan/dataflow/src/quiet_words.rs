//! **A word that no unit writes has one value from one unit to a later one** (`lemma_word_kept`).
//! The check that units are disjoint from a view (`values_src::units_disjoint`) says that no event
//! writes its bytes; here the view is one 4-byte word, as a count of `lists_compared` is, and the
//! statement is of its bytes. So it is read forwards and backwards: what the host reads at the end
//! was there at the copy's end, and what the copy took was there when the count was made.
#[cfg(verus_keep_ghost)]
use crate::count_reaches_host::{count_view, word_arrives};
#[cfg(verus_keep_ghost)]
use crate::zero_means_same::word_is_cell;
#[cfg(verus_keep_ghost)]
use crate::reach_values::{lemma_miss_at, vals_quiet, writes_miss_at};
#[cfg(verus_keep_ghost)]
use crate::values_disjoint::{event_misses, lemma_event_misses};
#[cfg(verus_keep_ghost)]
use crate::values_src::{
    contracts_named, lemma_unit_den, lemma_units_disjoint, unit_contract, units_disjoint,
};
use coral_plan_ir::data::*;
use coral_spec::execution::plan_verifier::*;
use coral_spec::execution::kernel_contract::*;
use coral_spec::execution::memory::*;
use coral_spec::execution::memory::View;
use vstd::prelude::*;
use vstd::view::View as _; // the trait behind `@`, which `execution::memory::View` hides

verus! {

/// Record `st` ran, as far as its bytes go: each event kept to its contract, at arguments that fit.
#[verifier::opaque]
pub open spec fn bytes_ran(d: Deployment, st: PlanInvocation) -> bool {
    invocation_shape_ok(d, st) && invocation_args_ok(d, st) && events_physical_ok(d, st)
        && events_int_pre(d, st)
}

/// The word with the constant index `c`.
spec fn constant_word(z: Word, c: int) -> bool {
    z.index == (Linear { constant: c, terms: seq![], stride_terms: seq![] })
}

/// The bytes of a word are read by the view that has it alone, in every memory.
proof fn lemma_word_in_view(m: Mem, args: Args, z: Word, c: int, v: View, t: TargetName)
    requires
        v.rank == 0 && v.bounds.len() == 0 && v.guards.len() == 0 && v.cells.len() == 1,
        word_is_cell(z, v.cells[0]) && constant_word(z, c),
    ensures
        word_bytes(args, seq![], z).subset_of(
            footprint(m, args, MemAssert::Stores { view: v, target: t }),
        ),
{
    let (pt, cell) = (Seq::<int>::empty(), v.cells[0]);
    let l = cell.offset.linear;
    assert(in_box(args, pt, v.rank, v.bounds) && guards_hold(m, args, pt, v.guards));
    assert(l.terms =~= seq![] && l.stride_terms =~= seq![] && l.constant == 4 * c);
    assert(sum_terms(args, pt, l.terms, 0) == Some(0int) && sum_strides(args, pt, l.stride_terms, 0)
        == Some(0int));
    assert(eval_linear(args, pt, z.index) == Some(c) && eval_linear(args, pt, l) == Some(4 * c));
    assert(sum_words(m, args, pt, cell.offset.words, 0) == Some(0int));
    assert(eval_affine(m, args, pt, cell.offset) == Some(4 * c));
    assert(word_width(z.kind) == 4);
    assert(cell_bytes(m, args, pt, cell) == word_bytes(args, pt, z));
    assert forall|x: Addr| #[trigger] word_bytes(args, pt, z).contains(x) implies footprint(
        m,
        args,
        MemAssert::Stores { view: v, target: t },
    ).contains(x) by {
        assert(cell_bytes(m, args, pt, v.cells[0]).contains(x));
        assert(cells_bytes(m, args, pt, v.cells).contains(x));
    }
}

/// Bytes `s`, all of them read by `a` in every memory, are the same behind an event that writes
/// nothing of `a`.
proof fn lemma_event_spares(
    e: AtomicEvent,
    args: Args,
    ev: EventExecution,
    a: MemAssert,
    s: ISet<Addr>,
)
    requires
        event_ok(e, args, ev) && ints_hold(e.int_pre, ev.m0, args),
        writes_miss_at(e, args, a),
        s.subset_of(footprint(ev.m0, args, a)),
    ensures
        agree_on(ev.m0, ev.m1, s),
{
    reveal(writes_miss_at);
    assert(views_write_bytes(ev.m0, args, e.writes).disjoint(footprint(ev.m0, args, a)));
    assert forall|x: Addr| #[trigger] s.contains(x) implies (ev.m0.bytes.contains_key(x)
        <==> ev.m1.bytes.contains_key(x)) && (ev.m0.bytes.contains_key(x) ==> ev.m0.bytes[x]
        == ev.m1.bytes[x]) by {
        assert(!ev.stores.contains(x));
        assert(ev.stores.complement().contains(x));
    }
}

/// The bytes `s` are read by `a` in every memory.
#[verifier::opaque]
spec fn always_read(args: Args, a: MemAssert, s: ISet<Addr>) -> bool {
    forall|m: Mem| s.subset_of(#[trigger] footprint(m, args, a))
}

/// They are the same behind the first `n` events of a quiet unit.
proof fn lemma_events_spare(
    d: Deployment,
    st: PlanInvocation,
    span: (int, int),
    u: int,
    n: int,
    a: MemAssert,
    s: ISet<Addr>,
)
    requires
        bytes_ran(d, st) && vals_quiet(d, st.plan, st.args, span.0, span.1, a) && always_read(
            st.args,
            a,
            s,
        ),
        0 <= span.0 <= u < span.1 && u < st.units.len() && 1 <= n <= st.units[u].events.len(),
    ensures
        agree_on(entry(st.units[u]), st.units[u].events[n - 1].m1, s),
    decreases n,
{
    let (e, ev) = (contract_of(d, st.plan, u).events[n - 1], st.units[u].events[n - 1]);
    assert(event_ok(e, st.args, ev) && ints_hold(e.int_pre, ev.m0, st.args) && event_chain_ok(
        st.units[u],
    ) && st.units[u].events.len() == contract_of(d, st.plan, u).events.len()) by {
        reveal(bytes_ran);
    }
    assert(writes_miss_at(e, st.args, a)) by {
        reveal(vals_quiet);
    }
    assert(s.subset_of(footprint(ev.m0, st.args, a))) by {
        reveal(always_read);
    }
    lemma_event_spares(e, st.args, ev, a, s);
    if n > 1 {
        lemma_events_spare(d, st, span, u, n - 1, a, s);
        assert(st.units[u].events[n - 2].m1 == ev.m0);
    }
}

/// They are the same from the start of unit `span.0` to the start of unit `c`.
proof fn lemma_units_spare(
    d: Deployment,
    st: PlanInvocation,
    span: (int, int),
    c: int,
    a: MemAssert,
    s: ISet<Addr>,
)
    requires
        bytes_ran(d, st) && vals_quiet(d, st.plan, st.args, span.0, span.1, a) && always_read(
            st.args,
            a,
            s,
        ),
        0 <= span.0 <= c <= span.1 && c < st.units.len(),
    ensures
        agree_on(entry(st.units[span.0]), entry(st.units[c]), s),
    decreases c,
{
    if c > span.0 {
        let u = c - 1;
        lemma_units_spare(d, st, span, u, a, s);
        assert(st.units[u].events.len() >= 1 && exit(st.units[u]) == entry(st.units[u + 1])) by {
            reveal(bytes_ran);
        }
        lemma_events_spare(d, st, span, u, st.units[u].events.len() as int, a, s);
        assert(exit(st.units[u]) == st.units[u].events[st.units[u].events.len() - 1].m1);
    }
}

/// A word reads its own bytes alone.
proof fn lemma_same_word(m0: Mem, m1: Mem, args: Args, z: Word)
    requires
        agree_on(m0, m1, word_bytes(args, seq![], z)),
    ensures
        word_value(m0, args, seq![], z) == word_value(m1, args, seq![], z),
{
    if let Some(a) = word_addr(args, seq![], z) {
        let n = word_width(z.kind);
        assert forall|k: int|
            #![trigger m0.bytes.contains_key(addr_plus(a, k))]
            #![trigger m1.bytes.contains_key(addr_plus(a, k))]
            #![trigger m0.bytes[addr_plus(a, k)]]
            0 <= k < n implies (m0.bytes.contains_key(addr_plus(a, k)) <==> m1.bytes.contains_key(
            addr_plus(a, k),
        )) && (m0.bytes.contains_key(addr_plus(a, k)) ==> m0.bytes[addr_plus(a, k)]
            == m1.bytes[addr_plus(a, k)]) by {
            assert(byte_range(a, n).contains(addr_plus(a, k)));
        }
        let (r0, r1) = (read_bytes(m0, a, n), read_bytes(m1, a, n));
        assert(r0 is Some <==> r1 is Some);
        if r0 is Some {
            assert forall|k: int| 0 <= k < n implies r0->0[k] == r1->0[k] by {
                assert(m0.bytes.contains_key(addr_plus(a, k)));
            }
            assert(r0->0 =~= r1->0);
        }
    }
}

/// The word's bytes are read by its view in every memory.
proof fn lemma_view_reads(args: Args, z: WordData, c: int, v: ViewData, t: TargetData)
    requires
        count_view(z, v, t) && z.index.den() == (Linear {
            constant: c,
            terms: seq![],
            stride_terms: seq![],
        }),
    ensures
        always_read(
            args,
            MemAssert::Stores { view: v.den(), target: t.den() },
            word_bytes(args, seq![], z.den()),
        ),
{
    let (w, a, s) = (
        v.den(),
        MemAssert::Stores { view: v.den(), target: t.den() },
        word_bytes(args, seq![], z.den()),
    );
    assert(w.rank == 0 && w.bounds.len() == 0 && w.guards.len() == 0 && w.cells.len() == 1
        && w.cells[0] == v.cells@[0].den()) by {
        reveal(ViewData::den);
    }
    reveal(always_read);
    assert forall|m: Mem| s.subset_of(#[trigger] footprint(m, args, a)) by {
        lemma_word_in_view(m, args, z.den(), c, w, t.den());
    }
}

/// **The word `z` has one value at the start of unit `span.0` and at the start of unit `span.1`**,
/// where no unit from the one to the other writes it.
pub proof fn lemma_word_kept(
    d: DeploymentData,
    st: PlanInvocation,
    span: (int, int),
    z: WordData,
    c: int,
    v: ViewData,
    t: TargetData,
)
    requires
        st.plan < d.plans@.len() && contracts_named(d, st.plan as int),
        bytes_ran(d.den(), st),
        0 <= span.0 <= span.1 < st.units.len() && span.1 <= d.plans@[st.plan as int].units@.len(),
        units_disjoint(d, st.plan as int, span.0, span.1, v, t),
        count_view(z, v, t) && z.index.den() == (Linear {
            constant: c,
            terms: seq![],
            stride_terms: seq![],
        }),
    ensures
        word_value(entry(st.units[span.0]), st.args, seq![], z.den()) == word_value(
            entry(st.units[span.1]),
            st.args,
            seq![],
            z.den(),
        ),
{
    let a = MemAssert::Stores { view: v.den(), target: t.den() };
    let s = word_bytes(st.args, seq![], z.den());
    assert(args_ok(d.den(), st.plan, st.args)) by {
        reveal(bytes_ran);
    }
    lemma_units_disjoint(d, st.plan, span.0, span.1, v, t);
    assert(vals_quiet(d.den(), st.plan, st.args, span.0, span.1, a));
    lemma_view_reads(st.args, z, c, v, t);
    lemma_units_spare(d.den(), st, span, span.1, a, s);
    lemma_same_word(entry(st.units[span.0]), entry(st.units[span.1]), st.args, z.den());
}

/// The bytes `s` are the same from the end of event `j` of unit `u` to the end of event `n`, where
/// none of the events behind `j` writes what `a` reads.
proof fn lemma_behind_spares(
    d: Deployment,
    st: PlanInvocation,
    u: int,
    j: int,
    n: int,
    a: MemAssert,
    s: ISet<Addr>,
)
    requires
        bytes_ran(d, st) && always_read(st.args, a, s),
        0 <= u < st.units.len() && 0 <= j <= n < st.units[u].events.len(),
        forall|i: int|
            j < i <= n ==> writes_miss_at(
                #[trigger] contract_of(d, st.plan, u).events[i],
                st.args,
                a,
            ),
    ensures
        agree_on(st.units[u].events[j].m1, st.units[u].events[n].m1, s),
    decreases n - j,
{
    if j < n {
        lemma_behind_spares(d, st, u, j, n - 1, a, s);
        let (e, ev) = (contract_of(d, st.plan, u).events[n], st.units[u].events[n]);
        assert(event_ok(e, st.args, ev) && ints_hold(e.int_pre, ev.m0, st.args) && event_chain_ok(
            st.units[u],
        )) by {
            reveal(bytes_ran);
        }
        assert(s.subset_of(footprint(ev.m0, st.args, a))) by {
            reveal(always_read);
        }
        lemma_event_spares(e, st.args, ev, a, s);
        assert(st.units[u].events[n - 1].m1 == st.units[u].events[n - 1 + 1].m0);
    }
}

/// **The word `z` has one value behind event `j` of unit `u` and at the unit's end**, where no
/// event behind `j` writes it.
proof fn lemma_word_behind(
    d: DeploymentData,
    st: PlanInvocation,
    at: (int, int),
    z: WordData,
    c: int,
    v: ViewData,
    t: TargetData,
)
    requires
        st.plan < d.plans@.len() && contracts_named(d, st.plan as int),
        bytes_ran(d.den(), st),
        0 <= at.0 < st.units.len() && at.0 < d.plans@[st.plan as int].units@.len() && 0 <= at.1
            < st.units[at.0].events.len(),
        forall|i: int|
            at.1 < i < unit_contract(d, st.plan as int, at.0).events@.len()
                ==> #[trigger] event_misses(
                d.plans@[st.plan as int].frame,
                unit_contract(d, st.plan as int, at.0).events@[i],
                v,
                t,
            ),
        count_view(z, v, t) && z.index.den() == (Linear {
            constant: c,
            terms: seq![],
            stride_terms: seq![],
        }),
    ensures
        word_value(st.units[at.0].events[at.1].m1, st.args, seq![], z.den()) == word_value(
            exit(st.units[at.0]),
            st.args,
            seq![],
            z.den(),
        ),
{
    let (dd, q, u, j) = (d.den(), st.plan, at.0, at.1);
    let (a, s) = (
        MemAssert::Stores { view: v.den(), target: t.den() },
        word_bytes(st.args, seq![], z.den()),
    );
    let k = unit_contract(d, q as int, u);
    let n = st.units[u].events.len() - 1;
    lemma_unit_den(d, q, u);
    assert(args_ok(dd, q, st.args) && st.units[u].events.len() == contract_of(
        dd,
        q,
        u,
    ).events.len()) by {
        reveal(bytes_ran);
    }
    assert forall|i: int| j < i <= n implies writes_miss_at(
        #[trigger] contract_of(dd, q, u).events[i],
        st.args,
        a,
    ) by {
        assert(contract_of(dd, q, u).events[i] == k.events@[i].den() && k.events@.len()
            == contract_of(dd, q, u).events.len()) by {
            reveal(ContractData::den);
        }
        assert(event_misses(d.plans@[q as int].frame, k.events@[i], v, t));
        lemma_event_misses(dd, q, st.args, d.plans@[q as int].frame, k.events@[i], v, t);
        lemma_miss_at(k.events@[i].den(), st.args, a);
    }
    lemma_view_reads(st.args, z, c, v, t);
    lemma_behind_spares(dd, st, u, j, n, a, s);
    lemma_same_word(st.units[u].events[j].m1, st.units[u].events[n].m1, st.args, z.den());
}

/// The one event of a unit that copies, as the core has it.
proof fn lemma_copy_event(d: DeploymentData, q: nat, c: int)
    requires
        q < d.plans@.len() && contracts_named(d, q as int) && 0 <= c
            < d.plans@[q as int].units@.len(),
        unit_contract(d, q as int, c).events@.len() == 1,
    ensures
        contract_of(d.den(), q, c).events.len() == 1,
        contract_of(d.den(), q, c).events[0].int_post == asserts_den(
            unit_contract(d, q as int, c).events@[0].int_post@,
        ),
{
    lemma_unit_den(d, q, c);
    let e = unit_contract(d, q as int, c).events@[0];
    assert(contract_of(d.den(), q, c).events.len() == 1 && contract_of(d.den(), q, c).events[0]
        == e.den()) by {
        reveal(ContractData::den);
    }
    reveal(EventData::den);
}

/// **Behind the copy the host's word is the word that was copied**, as the copy's own fact says.
proof fn lemma_over_copy(d: DeploymentData, st: PlanInvocation, c: int, x: Word, y: Word)
    requires
        st.plan < d.plans@.len() && contracts_named(d, st.plan as int),
        bytes_ran(d.den(), st),
        0 <= c < st.units.len() - 1 && c < d.plans@[st.plan as int].units@.len(),
        unit_contract(d, st.plan as int, c).events@.len() == 1,
        word_arrives(
            st.args,
            asserts_den(unit_contract(d, st.plan as int, c).events@[0].int_post@),
            y,
            x,
        ),
    ensures
        word_value(entry(st.units[c + 1]), st.args, seq![], x) == word_value(
            entry(st.units[c + 1]),
            st.args,
            seq![],
            y,
        ),
{
    let (q, m) = (st.plan, entry(st.units[c + 1]));
    lemma_copy_event(d, q, c);
    let (e, ev) = (contract_of(d.den(), q, c).events[0], st.units[c].events[0]);
    assert(m == ev.m1 && event_ok(e, st.args, ev) && ints_hold(e.int_pre, ev.m0, st.args)) by {
        reveal(bytes_ran);
        assert(st.units[c].events.len() == contract_of(d.den(), q, c).events.len());
        assert(exit(st.units[c]) == entry(st.units[c + 1]));
    }
    assert(ints_hold(e.int_post, m, st.args));
    reveal(word_arrives);
}

/// Where a word is read at the end, and where it was made: `made` is the unit and the event that
/// made it, `copy` the unit that brings it to the host, `read` the unit that reads it there, and
/// `at` its place in both buffers.
pub ghost struct WordWay {
    /// The unit and the event.
    pub made: (int, int),
    /// The unit that copies.
    pub copy: int,
    /// The unit that reads.
    pub read: int,
    /// The word's place.
    pub at: int,
}

/// **The word that the host reads is the word that was made**: `x` on a GPU, `y` at the host.
/// Nothing writes `x` from its event to the end of the copy, nor `y` from there to the read, and
/// the copy says that the word arrives.
pub proof fn lemma_word_came(
    d: DeploymentData,
    st: PlanInvocation,
    w: WordWay,
    x: (WordData, ViewData, TargetData),
    y: (WordData, ViewData, TargetData),
)
    requires
        st.plan < d.plans@.len() && contracts_named(d, st.plan as int),
        bytes_ran(d.den(), st),
        0 <= w.made.0 < w.copy < w.read < st.units.len() && st.units.len()
            == d.plans@[st.plan as int].units@.len(),
        0 <= w.made.1 < st.units[w.made.0].events.len(),
        count_view(x.0, x.1, x.2) && x.0.index.den() == (Linear {
            constant: w.at,
            terms: seq![],
            stride_terms: seq![],
        }),
        count_view(y.0, y.1, y.2) && y.0.index.den() == (Linear {
            constant: w.at,
            terms: seq![],
            stride_terms: seq![],
        }),
        forall|i: int|
            w.made.1 < i < unit_contract(d, st.plan as int, w.made.0).events@.len()
                ==> #[trigger] event_misses(
                d.plans@[st.plan as int].frame,
                unit_contract(d, st.plan as int, w.made.0).events@[i],
                x.1,
                x.2,
            ),
        units_disjoint(d, st.plan as int, w.made.0 + 1, w.copy + 1, x.1, x.2),
        units_disjoint(d, st.plan as int, w.copy + 1, w.read, y.1, y.2),
        unit_contract(d, st.plan as int, w.copy).events@.len() == 1,
        word_arrives(
            st.args,
            asserts_den(unit_contract(d, st.plan as int, w.copy).events@[0].int_post@),
            y.0.den(),
            x.0.den(),
        ),
    ensures
        word_value(st.units[w.made.0].events[w.made.1].m1, st.args, seq![], x.0.den())
            == word_value(entry(st.units[w.read]), st.args, seq![], y.0.den()),
{
    let c = w.copy;
    lemma_word_behind(d, st, w.made, x.0, w.at, x.1, x.2);
    lemma_word_kept(d, st, (w.made.0 + 1, c + 1), x.0, w.at, x.1, x.2);
    lemma_word_kept(d, st, (c + 1, w.read), y.0, w.at, y.1, y.2);
    assert(exit(st.units[w.made.0]) == entry(st.units[w.made.0 + 1])) by {
        reveal(bytes_ran);
    }
    lemma_over_copy(d, st, c, x.0.den(), y.0.den());
}

} // verus!
