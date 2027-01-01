//! **What the contract's tables and views say is what the call has**, launch by launch. The program
//! takes the four tables that the contract speaks of (`states_there`), so the kernel's call may
//! rest on all that they say (`lemma_call_right`); a row goes on from the one before it just where
//! that is of the same request (`lemma_goes_on_there`); and at a request's first row the port shows
//! the state that the call starts from (`lemma_port_starts`).
//!
//! The first two are said of every live row of a launch, whether its inputs are numbers or not:
//! they speak of the tables alone. The first holds in both readings of a program.
#[cfg(verus_keep_ghost)]
use super::super::attended::step::rows_stand;
#[cfg(verus_keep_ghost)]
use super::super::attended::tables::{
    lemma_flat_two, lemma_has_request, lemma_rise, lemma_row_ends, lemma_table_word, table_there,
};
use super::super::attended::tables::TableIn;
#[cfg(verus_keep_ghost)]
use super::super::pool::flat::{lemma_param, param_sum};
#[cfg(verus_keep_ghost)]
use super::facts::{has_or_not, states_fit, units_named};
use super::facts::StatesSeen;
#[cfg(verus_keep_ghost)]
use super::tables::*;
#[cfg(verus_keep_ghost)]
use super::view::{goes_on, in_rows, shows_state, stands, StoreSeen};
#[cfg(verus_keep_ghost)]
use crate::ir::Element;
#[cfg(verus_keep_ghost)]
use crate::meaning::{border::*, num::*, ops::*, unit::*, HloMeaning, RunStart, RunsOwn};
use crate::proofs::recurrent_nodes::InStep;
#[cfg(verus_keep_ghost)]
use crate::proofs::{
    array_places::*, compose::*, module::input, recurrent_call::*, ports::lemma_one_cell,
    recurrent_nodes::*, recurrent_step::*, rows::*, stored::*,
};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::{kernel_contract::*, memory::*};
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::Scalar;
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::{
    div_mod::{
        lemma_div_pos_is_pos, lemma_fundamental_div_mod, lemma_mod_bound, lemma_multiply_divide_lt,
    },
    mul::{
        lemma_mul_is_associative, lemma_mul_is_commutative,
        lemma_mul_is_distributive_add_other_way, lemma_mul_strictly_positive,
    },
};
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- The program's tables
/// The tables of a step, as the contract speaks of them and as the program takes them.
#[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "read by proofs alone"))]
pub(crate) ghost struct StateTables {
    /// As the contract does.
    pub t: StatesSeen,
    /// The unit that each request starts from.
    pub from: TableIn,
    /// The one that it leaves its state in.
    pub to: TableIn,
    /// Whether it has a state.
    pub has: TableIn,
    /// Its first row.
    pub starts: TableIn,
    /// Rows that the call takes.
    pub rows: int,
    /// The chip.
    pub chip: int,
}

/// **The program takes the tables there, and the contract asks of them all that the kernel may rest
/// on.** Its items are the launch's live rows.
#[verifier::opaque]
pub(crate) open spec fn states_there(p: Program, k: KernelContract, x: StateTables) -> bool {
    let (t, one) = (x.t, seq![x.t.requests]);
    &&& table_there(p, k, x.from, x.chip) && x.from.at == t.from.array() && x.from.shape == one
    &&& table_there(p, k, x.to, x.chip) && x.to.at == t.to.array() && x.to.shape == one
    &&& table_there(p, k, x.has, x.chip) && x.has.at == t.has.array() && x.has.shape == one
    &&& table_there(p, k, x.starts, x.chip) && x.starts.at == t.starts.array() && x.starts.shape
        == seq![(t.requests + 1) as u64]
    &&& 0 < t.requests < i64::MAX && 0 < t.units < i64::MAX
    &&& forall|m: Mem, args: Args| #[trigger]
        ints_hold(k.events[0].int_pre, m, args) ==> stands(t, m, args) && t.live(args) <= x.rows
    &&& k.items.words.len() == 0 && k.items.linear == param_sum(t.rows)
}

/// **The call is handed these tables**, and its sizes are theirs.
#[verifier::opaque]
pub(crate) open spec fn takes_tables(x: StateTables, z: StepKernelSizes, a: StepArrays) -> bool {
    &&& z.requests == x.t.requests && z.units == x.t.units && z.rows == x.rows
    &&& a.from == x.from.m() && a.to == x.to.m() && a.has == x.has.m() && a.starts == x.starts.m()
}

/// The launch says it of this step, and its live rows are the contract's items.
pub(crate) proof fn lemma_launch(
    p: Program,
    k: KernelContract,
    x: StateTables,
    (args, m): (Args, Mem),
)
    requires
        states_there(p, k, x) && launched(p, k, args, m),
    ensures
        stands(x.t, m, args) && x.t.live(args) <= x.rows,
        live_rows(k, m, args) == x.t.live(args) && item_count(m, args, k) == x.t.live(args),
{
    reveal(states_there);
    assert(ints_hold(k.events[0].int_pre, m, args));
    assert(rows_stand(x.t.runs(), m, args)) by {
        reveal(states_fit);
    }
    lemma_row_ends(x.t.runs(), m, args);
    lemma_rise(x.t.runs(), m, args, 0, x.t.requests as int);
    lemma_param(x.t.rows, args, Seq::empty());
    reveal_with_fuel(sum_words, 1);
}

/// One table: what the call has at request `r` is memory's word.
proof fn lemma_one_table(
    p: Program,
    rd: ByteReading,
    k: KernelContract,
    run: (Args, Mem, bool, RunsOwn),
    (a, c): (TableIn, int),
    r: int,
)
    requires
        table_there(p, k, a, c) && launched(p, k, run.0, run.1),
        a.shape.len() == 1 && 0 <= r < a.shape[0],
        crate::checked::attended::said::word(a.at, run.1, run.0, r) is Some,
    ensures
        ((a.m())(world(p, rd, launch_of(k), run.0, run.1, run.2, run.3)).at)(c, seq![r])
            == HloNum::Int(crate::checked::attended::said::word(a.at, run.1, run.0, r)->0),
{
    assert(a.shape =~= seq![a.shape[0]]);
    lemma_flat_two(a.shape[0], 0, r, 0);
    assert(inside(a.shape, seq![r])) by {
        reveal(inside);
    }
    lemma_table_word(p, rd, k, run, (a, c), seq![r]);
}

/// **The call's tables have the numbers of memory**, in each launch and in both readings.
pub(crate) proof fn lemma_call_reads(
    (p, rd, k): (Program, ByteReading, KernelContract),
    x: StateTables,
    (z, a): (StepKernelSizes, StepArrays),
    run: (Args, Mem, bool, RunsOwn),
)
    requires
        states_there(p, k, x) && takes_tables(x, z, a) && launched(p, k, run.0, run.1),
    ensures
        call_reads(
            x.t,
            the_step(z, a, world(p, rd, launch_of(k), run.0, run.1, run.2, run.3), x.chip),
            run.1,
            run.0,
        ),
{
    let (t, args, m) = (x.t, run.0, run.1);
    let w = world(p, rd, launch_of(k), args, m, run.2, run.3);
    let c = the_step(z, a, w, x.chip);
    lemma_launch(p, k, x, (args, m));
    reveal(states_there);
    reveal(takes_tables);
    assert(c.xs[8] == (x.from.m())(w) && c.xs[9] == (x.to.m())(w) && c.xs[10] == (x.has.m())(w)
        && c.xs[11] == (x.starts.m())(w));
    assert forall|r: int| 0 <= r < t.requests implies t.source(m, args, r) is Some && t.target(
        m,
        args,
        r,
    ) is Some && #[trigger] t.state(m, args, r) is Some by {
        reveal(states_fit);
        reveal(units_named);
        reveal(has_or_not);
        assert(crate::checked::attended::said::word(t.from.array(), m, args, r) is Some);
        assert(crate::checked::attended::said::word(t.to.array(), m, args, r) is Some);
    }
    assert forall|r: int| 0 <= r < t.requests implies #[trigger] c.at1(8, r) == HloNum::Int(
        t.source(m, args, r)->0,
    ) by {
        assert(t.state(m, args, r) is Some);
        lemma_one_table(p, rd, k, run, (x.from, x.chip), r);
    }
    assert forall|r: int| 0 <= r < t.requests implies #[trigger] c.at1(9, r) == HloNum::Int(
        t.target(m, args, r)->0,
    ) by {
        assert(t.state(m, args, r) is Some);
        lemma_one_table(p, rd, k, run, (x.to, x.chip), r);
    }
    assert forall|r: int| 0 <= r < t.requests implies #[trigger] c.at1(10, r) == HloNum::Int(
        t.state(m, args, r)->0,
    ) by {
        lemma_one_table(p, rd, k, run, (x.has, x.chip), r);
    }
    assert forall|r: int| 0 <= r <= t.requests implies #[trigger] c.at1(11, r) == HloNum::Int(
        t.first(m, args, r)->0,
    ) by {
        assert(rows_stand(t.runs(), m, args)) by {
            reveal(states_fit);
        }
        lemma_rise(t.runs(), m, args, r, r);
        lemma_one_table(p, rd, k, run, (x.starts, x.chip), r);
    }
    reveal(call_reads);
}

/// **The kernel may rest on what the contract says**, in each launch with a live row: the call's
/// live rows are the contract's items.
pub(crate) proof fn lemma_call_right(
    (p, rd, k): (Program, ByteReading, KernelContract),
    x: StateTables,
    (z, a): (StepKernelSizes, StepArrays),
    run: (Args, Mem, bool, RunsOwn),
)
    requires
        states_there(p, k, x) && takes_tables(x, z, a) && launched(p, k, run.0, run.1),
        0 < item_count(run.1, run.0, k),
    ensures
        the_step(z, a, world(p, rd, launch_of(k), run.0, run.1, run.2, run.3), x.chip).tables_right(
            item_count(run.1, run.0, k),
            x.t.on(run.0),
        ),
{
    lemma_launch(p, k, x, (run.0, run.1));
    lemma_call_reads((p, rd, k), x, (z, a), run);
    reveal(takes_tables);
    lemma_tables_right(
        x.t,
        the_step(z, a, world(p, rd, launch_of(k), run.0, run.1, run.2, run.3), x.chip),
        run.1,
        run.0,
    );
}

// ---------------------------------------------------------------- A row and its request
/// Live row `i` is one of a live request, in memory and in the call, and the call's words for the
/// request are memory's.
proof fn lemma_row_there(
    u: Lowered,
    x: StateTables,
    (z, a): (StepKernelSizes, StepArrays),
    r: ProgramLaunch,
    i: int,
) -> (q: int)
    requires
        states_there(u.p, u.k, x) && takes_tables(x, z, a) && u.happened(r),
        0 <= i < item_count(r.m0, r.args, u.k),
    ensures
        ({
            let (t, m, args, c) = (x.t, r.m0, r.args, the_step(z, a, u.start(r), x.chip));
            &&& 0 <= q < t.on(args) <= t.requests && in_rows(t, m, args, i, q)
            &&& i < t.live(args) && stands(t, m, args)
            &&& request_of(c, i) == q && c.is_row_of(i, q)
            &&& c.start(q) == t.first(m, args, q)->0 && 0 <= c.start(q)
            &&& c.from(q) == t.source(m, args, q)->0 && 0 <= c.from(q) < z.units
            &&& c.at1(8, q) is Int
            &&& c.has(q) == (t.state(m, args, q) == Some(1int))
            &&& t.state(m, args, q) matches Some(h) && 0 <= h <= 1
        }),
{
    let (t, m, args, run) = (x.t, r.m0, r.args, (r.args, r.m0, true, r.own));
    let c = the_step(z, a, u.start(r), x.chip);
    assert(launched(u.p, u.k, args, m)) by {
        reveal(Lowered::happened);
    }
    lemma_launch(u.p, u.k, x, (args, m));
    lemma_call_reads((u.p, u.rd, u.k), x, (z, a), run);
    lemma_call_right((u.p, u.rd, u.k), x, (z, a), run);
    assert(rows_stand(t.runs(), m, args)) by {
        reveal(states_fit);
    }
    lemma_row_ends(t.runs(), m, args);
    assert(t.runs().first(m, args, t.on(args)) == Some(t.live(args)));
    let q = lemma_has_request(t.runs(), m, args, i, t.on(args));
    assert(t.first(m, args, q) == t.runs().first(m, args, q));
    assert(t.first(m, args, q + 1) == t.runs().first(m, args, q + 1));
    reveal(call_reads);
    assert(c.at1(11, q) == HloNum::Int(t.first(m, args, q)->0));
    assert(c.at1(11, q + 1) == HloNum::Int(t.first(m, args, q + 1)->0));
    assert(c.at1(8, q) == HloNum::Int(t.source(m, args, q)->0));
    assert(c.at1(10, q) == HloNum::Int(t.state(m, args, q)->0));
    assert(z.requests == t.requests && z.units == t.units);
    lemma_one_request(c, (item_count(m, args, u.k), t.on(args)), i, q);
    lemma_rise(t.runs(), m, args, 0, q);
    assert(0 <= t.source(m, args, q)->0 < t.units) by {
        reveal(states_fit);
        reveal(units_named);
        assert(crate::checked::attended::said::word(t.from.array(), m, args, q) is Some);
    }
    assert(t.state(m, args, q) is Some && 0 <= t.state(m, args, q)->0 <= 1) by {
        reveal(states_fit);
        reveal(has_or_not);
    }
    q
}

/// **A row goes on from the one before it just where that is of its request** (`goes_on_from`): the
/// contract's `cont` is 0 or more just there. Of every live row, whatever its inputs are.
pub(crate) proof fn lemma_goes_on_there(
    u: Lowered,
    (p, cont): (nat, Affine),
    x: StateTables,
    (z, a): (StepKernelSizes, StepArrays),
)
    requires
        states_there(u.p, u.k, x) && takes_tables(x, z, a) && goes_on(u.k, p, cont, x.t),
    ensures
        u.goes_on_from(p, cont, first_on(z, a, x.chip)),
{
    let first = first_on(z, a, x.chip);
    assert forall|r: ProgramLaunch, i: int|
        u.happened(r) && 0 <= i < item_count(r.m0, r.args, u.k) implies #[trigger] u.goes_on_at(
        (r, i),
        p,
        cont,
        first,
    ) by {
        let q = lemma_row_there(u, x, (z, a), r, i);
        assert(in_rows(x.t, r.m0, r.args, i, q));
        reveal(goes_on);
        let _ = carry_eval(r.m0, r.args, u.k, p, cont, i);
    }
    reveal(Lowered::goes_on_from);
}

// ---------------------------------------------------------------- The state in its store
impl InStep {
    /// Number `n` of the state that request `r` starts from, as the kernel is handed it: bits.
    pub(crate) open spec fn bits(self, x: RecurrentCall, r: int, n: int) -> HloNum {
        match self {
            InStep::Kept => x.element(3, seq![r, n / x.z.channels(), n % x.z.channels()]),
            _ => x.element(4, x.place(x.from(r), n)),
        }
    }

    /// The type that the bits have, and that of the numbers.
    pub(crate) open spec fn formats(self) -> (Element, Element) {
        match self {
            InStep::Kept => (Element::U16, Element::Bf16),
            _ => (Element::U32, Element::F32),
        }
    }
}

/// **What a request with a state starts from is its unit of the store**, number by number in their
/// order, in each run whose word for the unit is known.
#[verifier::opaque]
pub(crate) open spec fn starts_in(
    z: StepKernelSizes,
    a: StepArrays,
    part: InStep,
    (store, shape, chip): (HloMeaning, Seq<u64>, int),
) -> bool {
    forall|w: RunStart, r: int, n: int|
        #![trigger part.bits(the_step(z, a, w, chip), r, n)]
        ({
            let x = the_step(z, a, w, chip);
            0 <= r < z.requests && x.at1(8, r) is Int && x.has(r) && 0 <= x.from(r) < z.units && 0
                <= n < part.long(z)
        }) ==> in_unit(
            (store, shape, chip),
            w,
            the_step(z, a, w, chip).from(r) * part.long(z) + n,
            part.bits(the_step(z, a, w, chip), r, n),
        )
}

/// Number `at` of the store, counted through all its units, is `bits`.
pub(crate) open spec fn in_unit(
    (store, shape, chip): (HloMeaning, Seq<u64>, int),
    w: RunStart,
    at: int,
    bits: HloNum,
) -> bool {
    exists|i: HloIndex| #[trigger]
        inside(shape, i) && flat(shape, i) == at && (store(w).at)(chip, i) == bits
}

/// An index that is there says it.
pub(crate) proof fn lemma_is_in_unit(
    (store, shape, chip): (HloMeaning, Seq<u64>, int),
    w: RunStart,
    i: HloIndex,
    at: int,
    bits: HloNum,
)
    requires
        inside(shape, i),
        flat(shape, i) == at,
        (store(w).at)(chip, i) == bits,
    ensures
        in_unit((store, shape, chip), w, at, bits),
{
}

/// The place of number `n` of unit `u` among those of the store of memories.
pub(crate) proof fn lemma_place_of_memory(x: RecurrentCall, u: int, n: int)
    requires
        0 <= u < x.z.units <= u64::MAX && 0 <= n < x.memory_numbers(),
        0 < x.z.value_heads <= u64::MAX && 0 < x.z.value <= u64::MAX && 0 < x.z.key <= u64::MAX,
    ensures
        ({
            let z = x.z;
            let shape = seq![z.units as u64, z.value_heads as u64, z.value as u64, z.key as u64];
            inside(shape, x.place(u, n)) && flat(shape, x.place(u, n)) == u * x.memory_numbers() + n
        }),
{
    let z = x.z;
    let shape = seq![z.units as u64, z.value_heads as u64, z.value as u64, z.key as u64];
    let (big, i) = (z.matrix(), x.place(u, n));
    assert(big == z.value * z.key && 0 < big) by {
        lemma_mul_strictly_positive(z.value, z.key);
    }
    let (h, rest) = (n / big, n % big);
    let (v, k) = (rest / z.key, rest % z.key);
    lemma_fundamental_div_mod(n, big);
    lemma_mod_bound(n, big);
    lemma_div_pos_is_pos(n, big);
    lemma_mul_is_commutative(z.value_heads, big);
    lemma_multiply_divide_lt(n, big, z.value_heads);
    lemma_fundamental_div_mod(rest, z.key);
    lemma_mod_bound(rest, z.key);
    lemma_div_pos_is_pos(rest, z.key);
    lemma_mul_is_commutative(z.value, z.key);
    lemma_multiply_divide_lt(rest, z.key, z.value);
    assert(i == seq![u, h, v, k]);
    assert(inside(shape, i)) by {
        reveal(inside);
        assert forall|d: int| 0 <= d < 4 implies 0 <= #[trigger] i[d] < shape[d] by {
            assert(d == 0 || d == 1 || d == 2 || d == 3);
        }
    }
    let (a, b, c) = (z.value_heads, z.value, z.key);
    assert(flat(shape, i) == ((u * a + h) * b + v) * c + k) by {
        reveal_with_fuel(flat, 5);
        assert(shape.drop_last() =~= seq![z.units as u64, a as u64, b as u64]);
        assert(shape.drop_last().drop_last() =~= seq![z.units as u64, a as u64]);
        assert(shape.drop_last().drop_last().drop_last() =~= seq![z.units as u64]);
        assert(i.drop_last() =~= seq![u, h, v]);
        assert(i.drop_last().drop_last() =~= seq![u, h]);
        assert(i.drop_last().drop_last().drop_last() =~= seq![u]);
        assert(shape.drop_last().drop_last().drop_last().drop_last() =~= Seq::<u64>::empty());
        assert(i.drop_last().drop_last().drop_last().drop_last() =~= Seq::<int>::empty());
    }
    assert(((u * a + h) * b + v) * c + k == u * (a * (b * c)) + (b * c) * h + (c * v + k)) by {
        let s = b * c;
        lemma_mul_is_distributive_add_other_way(c, (u * a + h) * b, v);
        lemma_mul_is_associative(u * a + h, b, c);
        lemma_mul_is_distributive_add_other_way(s, u * a, h);
        lemma_mul_is_associative(u, a, s);
        lemma_mul_is_commutative(h, s);
        lemma_mul_is_commutative(v, c);
    }
}

/// **The memories are the call's operand itself.**
pub(crate) proof fn lemma_memory_starts_in(z: StepKernelSizes, a: StepArrays, chip: int)
    requires
        0 < z.units <= u64::MAX && 0 < z.value_heads <= u64::MAX && 0 < z.value <= u64::MAX && 0
            < z.key <= u64::MAX,
    ensures
        starts_in(
            z,
            a,
            InStep::Memory,
            (
                a.memories,
                seq![z.units as u64, z.value_heads as u64, z.value as u64, z.key as u64],
                chip,
            ),
        ),
{
    let shape = seq![z.units as u64, z.value_heads as u64, z.value as u64, z.key as u64];
    let part = InStep::Memory;
    assert forall|w: RunStart, r: int, n: int|
        #![trigger part.bits(the_step(z, a, w, chip), r, n)]
        ({
            let x = the_step(z, a, w, chip);
            0 <= r < z.requests && x.at1(8, r) is Int && x.has(r) && 0 <= x.from(r) < z.units && 0
                <= n < part.long(z)
        }) implies in_unit(
        (a.memories, shape, chip),
        w,
        the_step(z, a, w, chip).from(r) * part.long(z) + n,
        part.bits(the_step(z, a, w, chip), r, n),
    ) by {
        let x = the_step(z, a, w, chip);
        assert(x.memory_numbers() == part.long(z));
        lemma_place_of_memory(x, x.from(r), n);
        assert(x.xs[4] == (a.memories)(w));
        let at = x.from(r) * part.long(z) + n;
        lemma_is_in_unit(
            (a.memories, shape, chip),
            w,
            x.place(x.from(r), n),
            at,
            part.bits(x, r, n),
        );
    }
    reveal(starts_in);
}

// ---------------------------------------------------------------- What the port shows
/// The store as the program has it on the chip: the array that the contract reads.
#[verifier::opaque]
pub(crate) open spec fn holds_store(
    u: Lowered,
    s: StoreSeen,
    (store, shape, chip): (HloMeaning, Seq<u64>, int),
) -> bool {
    &&& numbers_of(store, u, s.at.array(), chip, shape, |i: HloIndex| flat(shape, i))
    &&& forall|r: ProgramLaunch| #[trigger]
        u.happened(r) ==> r.args.base.contains_key(s.at.array().buffer)
}

/// One number of the state that row `i` starts from: what the kernel is handed is what the port
/// shows.
proof fn lemma_one_state_number(
    u: Lowered,
    p: nat,
    (x, s): (StateTables, StoreSeen),
    (z, a, part): (StepKernelSizes, StepArrays, InStep),
    of: (HloMeaning, Seq<u64>, int),
    r: ProgramLaunch,
    (i, q, e): (int, int, int),
)
    requires
        p < u.k.inputs.len() && u.rd.codecs == u.sem.codecs && !(part is Mixed),
        shows_state(u.k.inputs[p as int], u.rd, x.t, s) && holds_store(u, s, of),
        starts_in(z, a, part, of) && of.2 == x.chip,
        s.at.element == part.formats().0 && s.format == part.formats().1,
        s.numbers == part.long(z) && z.requests == x.t.requests,
        u.happened(r) && stands(x.t, r.m0, r.args),
        0 <= i < x.t.live(r.args) && 0 <= q < x.t.on(r.args) && in_rows(x.t, r.m0, r.args, i, q),
        x.t.state(r.m0, r.args, q) == Some(1int),
        ({
            let c = the_step(z, a, u.start(r), x.chip);
            c.has(q) && c.at1(8, q) is Int && c.from(q) == x.t.source(r.m0, r.args, q)->0 && 0
                <= c.from(q) < z.units
        }),
        0 <= e < s.numbers,
        elem_at(u.sem.codecs, r.m0, r.args, u.k.inputs[p as int], i, 0, e) matches Some(
            Scalar::Finite(_),
        ),
    ensures
        ({
            let c = the_step(z, a, u.start(r), x.chip);
            rebitten(u.start(r).decode, part.bits(c, q, e), part.formats().0, part.formats().1)
                == HloNum::Real(
                finite_val(elem_at(u.sem.codecs, r.m0, r.args, u.k.inputs[p as int], i, 0, e)),
            )
        }),
{
    let (m, args, w, port) = (r.m0, r.args, u.start(r), u.k.inputs[p as int]);
    let c = the_step(z, a, w, x.chip);
    let (v, at) = (port.view, s.at.array());
    let n = c.from(q) * part.long(z) + e;
    let read = ArrayIn { buffer: at.buffer, start: at.start, element: s.format };
    // The program's side.
    assert(in_unit(of, w, n, part.bits(c, q, e))) by {
        reveal(starts_in);
    }
    let j = choose|j: HloIndex| #[trigger]
        inside(of.1, j) && flat(of.1, j) == n && ((of.0)(w).at)(of.2, j) == part.bits(c, q, e);
    assert(((of.0)(w).at)(of.2, j) == number_in(at, u, r, n)) by {
        reveal(holds_store);
        reveal(numbers_of);
    }
    assert(args.base.contains_key(at.buffer)) by {
        reveal(holds_store);
    }
    lemma_as_float(u, r, at, s.format, n);
    // The contract's.
    let pt = elem_point(m, args, v, i, 0, e)->0;
    assert(elem_point(m, args, v, i, 0, e) == Some(pt) && eval_affine(
        m,
        args,
        pt,
        v.cells[0].offset,
    ) == Some(at.start + n * width(s.format))) by {
        reveal(shows_state);
        assert(in_rows(x.t, m, args, i, q));
    }
    reveal(shows_state);
    let place = n * width(s.format);
    assert(cell_addr(m, args, pt, v.cells[0]) == Some(addr_plus(at.begins(args), place)));
    assert(eval_linear(args, pt, v.lane) == Some(0int) && !zero_at(m, args, port, pt));
    lemma_one_cell(u.rd.codecs, m, args, v, pt);
    assert(read.begins(args) == at.begins(args));
}

/// The state of a request that has one: the one list that the kernel is handed is the one member
/// that the port shows.
proof fn lemma_one_state(
    u: Lowered,
    p: nat,
    (x, s): (StateTables, StoreSeen),
    (z, a, part): (StepKernelSizes, StepArrays, InStep),
    of: (HloMeaning, Seq<u64>, int),
    r: ProgramLaunch,
    (i, q): (int, int),
)
    requires
        p < u.k.inputs.len() && u.rd.codecs == u.sem.codecs && !(part is Mixed),
        shows_state(u.k.inputs[p as int], u.rd, x.t, s) && holds_store(u, s, of),
        starts_in(z, a, part, of) && of.2 == x.chip,
        s.at.element == part.formats().0 && s.format == part.formats().1,
        s.numbers == part.long(z) && z.requests == x.t.requests,
        u.happened(r) && stands(x.t, r.m0, r.args),
        0 <= i < x.t.live(r.args) && 0 <= q < x.t.on(r.args) && in_rows(x.t, r.m0, r.args, i, q),
        x.t.state(r.m0, r.args, q) == Some(1int),
        ({
            let c = the_step(z, a, u.start(r), x.chip);
            c.has(q) && c.at1(8, q) is Int && c.from(q) == x.t.source(r.m0, r.args, q)->0 && 0
                <= c.from(q) < z.units
        }),
        member_count(r.m0, r.args, u.k.inputs[p as int], i) == 1,
        member_len(r.args, u.k.inputs[p as int].view, i, 0) == s.numbers,
        port_tensors(u.sem.codecs, r.m0, r.args, u.k.inputs[p as int], i) is Some,
    ensures
        ({
            let l = part.had(the_step(z, a, u.start(r), x.chip), u.start(r), q);
            is_list(Element::F32, seq![l]) && list_of(seq![l]) =~= port_tensors(
                u.sem.codecs,
                r.m0,
                r.args,
                u.k.inputs[p as int],
                i,
            )->0
        }),
{
    let (w, c) = (u.start(r), the_step(z, a, u.start(r), x.chip));
    let l = part.had(c, w, q);
    assert(l.len() == s.numbers);
    assert forall|e: int| 0 <= e < l.len() implies #[trigger] l.get(e) == rebitten(
        w.decode,
        part.bits(c, q, e),
        part.formats().0,
        part.formats().1,
    ) by {}
    let (m, args, cx, port) = (r.m0, r.args, u.sem.codecs, u.k.inputs[p as int]);
    let shown = port_tensors(cx, m, args, port, i);
    assert(member_tensor(cx, m, args, port, i, 0) is Some);
    assert forall|e: int| 0 <= e < s.numbers implies #[trigger] l.get(e) == HloNum::Real(
        shown->0[0][e],
    ) by {
        assert(elem_at(cx, m, args, port, i, 0, e) matches Some(Scalar::Finite(_)));
        lemma_one_state_number(u, p, (x, s), (z, a, part), of, r, (i, q, e));
    }
    reveal(is_list);
    reveal(list_of);
    assert(list_of(seq![l])[0] =~= shown->0[0]);
}

/// **At a request's first row the port shows the state that the call starts from**, one member or
/// none (`port_starts`).
pub(crate) proof fn lemma_port_starts(
    u: Lowered,
    p: nat,
    (x, s): (StateTables, StoreSeen),
    (z, a, part): (StepKernelSizes, StepArrays, InStep),
    of: (HloMeaning, Seq<u64>, int),
)
    requires
        p < u.k.inputs.len() && u.rd.codecs == u.sem.codecs && !(part is Mixed),
        states_there(u.p, u.k, x) && takes_tables(x, z, a),
        shows_state(u.k.inputs[p as int], u.rd, x.t, s) && holds_store(u, s, of),
        starts_in(z, a, part, of) && of.2 == x.chip,
        s.at.element == part.formats().0 && s.format == part.formats().1,
        s.numbers == part.long(z),
    ensures
        u.port_starts(
            p as int,
            x.chip,
            Element::F32,
            had_before(z, a, part),
            first_on(z, a, x.chip),
        ),
{
    reveal(Lowered::port_starts);
    let (port, cx, first) = (u.k.inputs[p as int], u.sem.codecs, first_on(z, a, x.chip));
    assert forall|r: ProgramLaunch, i: int|
        u.happened(r) && #[trigger] u.item(r, i) && first(u.start(r), i) == i implies {
        let l = had_before(z, a, part)(u.start(r), x.chip, i);
        is_list(Element::F32, l) && item_inputs(cx, r.m0, r.args, u.k, i)->0[p as int] == list_of(l)
    } by {
        let (w, m, args) = (u.start(r), r.m0, r.args);
        let q = lemma_row_there(u, x, (z, a), r, i);
        let c = the_step(z, a, w, x.chip);
        let l = had_before(z, a, part)(w, x.chip, i);
        assert(l == if c.has(q) {
            seq![part.had(c, w, q)]
        } else {
            Seq::empty()
        });
        let shown = port_tensors(cx, m, args, port, i);
        assert(shown is Some && item_inputs(cx, m, args, u.k, i)->0[p as int] == shown->0);
        assert(member_count(m, args, port, i) == x.t.state(m, args, q)->0 && member_len(
            args,
            port.view,
            i,
            0,
        ) == s.numbers) by {
            reveal(shows_state);
            assert(in_rows(x.t, m, args, i, q));
        }
        assert(z.requests == x.t.requests) by {
            reveal(takes_tables);
        }
        if c.has(q) {
            lemma_one_state(u, p, (x, s), (z, a, part), of, r, (i, q));
        } else {
            reveal(is_list);
            reveal(list_of);
        }
        assert(list_of(l) =~= shown->0);
    }
}

} // verus!
