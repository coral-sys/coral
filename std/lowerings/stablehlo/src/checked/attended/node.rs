//! **An attention node that the text has behind the step's own store owes nothing**
//! (`lemma_attention_owes`). What the check has found of the text and of the contract stands in
//! `AttentionAt`, by these words: the call that reads behind the step's store, whatever left the
//! pool so (`stands_there`), and that its rows are the operator's (`answers_there`); the pool and
//! the tables (`arrays_there`), what the contract asks of them (`tables_said`), and each of the two
//! operands that go on from a port's members with the step's own rows (`half_there`). For the
//! kernel that only reads, the first two follow from the call in the text (`text_there`).
//!
//! Nothing is asked of the numbers. The kernel speaks of a row only if all keys and values of its
//! request are numbers, those of later rows of this step too; that they are is shown here, from
//! what a node may rest on: the nodes before it, for every row of the request. Each later row takes
//! from the earlier ones, so all rows of a request stand together (`lemma_stand_together`).
#[cfg(verus_keep_ghost)]
use super::super::pool::flat::{lemma_param, param_sum};
#[cfg(verus_keep_ghost)]
use super::said::word;
#[cfg(verus_keep_ghost)]
use super::step::*;
#[cfg(verus_keep_ghost)]
use super::tables::*;
#[cfg(verus_keep_ghost)]
use crate::calls::believed::is_listed_with;
#[cfg(verus_keep_ghost)]
use crate::calls::PinnedCall;
#[cfg(verus_keep_ghost)]
use crate::ir::{float_format, Element, Ty};
#[cfg(verus_keep_ghost)]
use crate::meaning::{border::*, num::*, ops::*, requests::*, unit::*, HloMeaning};
#[cfg(verus_keep_ghost)]
use crate::proofs::{
    array_places::*, attended::*, attention::*, compose::*, listed_before::*, listed_place::*,
    lists::*, member_list::*, module::input, paged_port::*, paged_view::pool_view, rows::*,
    store::*, stored::*,
};
#[cfg(verus_keep_ghost)]
use super::super::paged::window::{all_see, lemma_window_sound};
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::op::OpSpec;
#[cfg(verus_keep_ghost)]
use coral_op_dense::attention::{attention_exact, Attend};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::{kernel_contract::*, memory::*};
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::Tensor;
use coral_spec::execution::memory::Affine;
use crate::checked::attended::step::TablesSeen;
use crate::checked::paged::PagedSeen;
#[cfg(verus_keep_ghost)]
use crate::checked::paged::WindowSeen;
use crate::meaning::RunStart;
use crate::proofs::attended::AttentionArrays;
use crate::proofs::attention::{PagedCall, PagedSizes};
use crate::proofs::stored::PoolStore;
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- What was found
/// An attention in a text and in its contract.
#[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "read by proofs alone"))]
pub(crate) ghost struct AttentionAt {
    /// The call's sizes.
    pub z: PagedSizes,
    /// **The reading call behind the store, in one run**: the reading kernel's own, or, where one
    /// kernel does both, that over the pool which it gives back.
    pub calls: spec_fn(RunStart) -> PagedCall,
    /// The operator's words.
    pub words: Seq<nat>,
    /// What the call is given.
    pub x: AttentionArrays,
    /// The chip.
    pub chip: int,
    /// The pool from before the step, and the tables.
    pub s: PagedSeen,
    /// The tables again, with the slots.
    pub t: TablesSeen,
    /// What the step stores, and by which table.
    pub store: PoolStore,
    /// The operand that the keys are: its port, its body node and its count.
    pub keys: (nat, nat, Affine),
    /// That of the values.
    pub values: (nat, nat, Affine),
}

/// Row `i` is between the first rows of request `q` and of the next, as the program has them.
pub(crate) open spec fn is_between(
    starts: HloMeaning,
    w: RunStart,
    c: int,
    i: int,
    q: int,
) -> bool {
    entry_of(starts, w, c, seq![q]) <= i < entry_of(starts, w, c, seq![q + 1])
}

/// The last request below `n` that row `i` is of; -1 where there is none.
pub(crate) open spec fn request_below(
    starts: HloMeaning,
    w: RunStart,
    c: int,
    i: int,
    n: int,
) -> int
    decreases n,
{
    if n <= 0 {
        -1
    } else if is_between(starts, w, c, i, n - 1) {
        n - 1
    } else {
        request_below(starts, w, c, i, n - 1)
    }
}

/// Where row `i` is of one of them, that is one that it is of.
pub(crate) proof fn lemma_request_below(
    starts: HloMeaning,
    w: RunStart,
    c: int,
    i: int,
    n: int,
    q: int,
)
    requires
        0 <= q < n && is_between(starts, w, c, i, q),
    ensures
        0 <= request_below(starts, w, c, i, n) < n,
        is_between(starts, w, c, i, request_below(starts, w, c, i, n)),
    decreases n,
{
    if !is_between(starts, w, c, i, n - 1) {
        lemma_request_below(starts, w, c, i, n - 1, q);
    }
}

/// The request that a row is of, by the program's own first rows. Those of a step that is asked for
/// do not fall, so a live row is between two of them once: the last such request is the only one
/// that has a row (`lemma_found_whose`).
pub(crate) open spec fn request_of(starts: HloMeaning, c: int, requests: int) -> RequestOf {
    |w: RunStart, i: int| request_below(starts, w, c, i, requests)
}

impl AttentionAt {
    /// One of the two operands.
    pub(crate) open spec fn operand(self, half: int) -> (nat, nat, Affine) {
        if half == 0 {
            self.keys
        } else {
            self.values
        }
    }

    /// The bits that the store is given of it.
    pub(crate) open spec fn bits(self, half: int) -> HloMeaning {
        half_of(self.store.kept, half)
    }

    /// The arrays from before the step.
    pub(crate) open spec fn before(self) -> PagedValues {
        PagedValues {
            pool: self.store.kept.pool,
            table: self.x.pages,
            lens: self.x.lens,
            starts: self.x.starts,
            of: request_of(self.x.starts, self.chip, self.s.requests as int),
        }
    }

    /// The call behind the store, in one run.
    pub(crate) open spec fn read(self, w: RunStart, args: Args) -> ReadAfterStore {
        ReadAfterStore {
            call: (self.calls)(w),
            t: self.store.at.t,
            from: self.store.kept,
            rows: self.store.at.rows,
            live: self.t.live(args),
            served: self.t.on(args),
        }
    }

    /// The first listed position that row `i` of request `q` sees.
    pub(crate) open spec fn sees_from(self, w: RunStart, args: Args, i: int, q: int) -> int {
        match self.s.window {
            Some(own) => window_from(self.read(w, args).call.position(i, q), own.size as int),
            None => 0,
        }
    }

    /// The request of row `i` in a run.
    pub(crate) open spec fn whose(self, w: RunStart, i: int) -> int {
        (self.before().of)(w, i)
    }

    /// The node's operands.
    pub(crate) open spec fn operands(self, u: Lowered) -> Seq<OperandMeaning> {
        let goes_on = |half: int|
            OperandMeaning::List(
                Element::Bf16,
                gone_on(
                    self.before().old_rows(self.s.rows(half)),
                    u.nodes[self.operand(half).1 as int].m,
                    self.before().first(self.chip),
                ),
            );
        seq![OperandMeaning::Rows(self.x.queries), goes_on(0), goes_on(1)]
    }
}

/// The call of a run has the node's sizes, its chip and its tables.
#[verifier::opaque]
pub(crate) open spec fn calls_so(g: AttentionAt, w: RunStart) -> bool {
    let c = (g.calls)(w);
    &&& c.z == g.z && c.chip == g.chip && c.xs.len() == 5
    &&& c.xs[2] == (g.x.pages)(w) && c.xs[3] == (g.x.lens)(w) && c.xs[4] == (g.x.starts)(w)
}

/// **The attention stands behind the step's store**: its sizes are those of the pool and of the
/// tables, and in each launch its call reads behind that store, whatever left the pool so.
#[verifier::opaque]
pub(crate) open spec fn stands_there(u: Lowered, b: int, g: AttentionAt) -> bool {
    let z = g.z;
    &&& u.nodes[b].chip == g.chip && 0 <= g.chip < u.p.chips && g.store.chip == g.chip
    &&& z.rows == g.store.at.rows && z.pages == g.s.pages && z.page == g.s.page && z.dim == g.s.dim
    &&& z.requests == g.s.requests && z.listed == g.s.listed && g.s.one_head()
    &&& g.s.format is Bf16 && g.s.powers is None && g.s.pool.element is U16
    &&& forall|r: ProgramLaunch| #[trigger]
        u.happened(r) ==> calls_so(g, u.start(r)) && stands_behind(
            g.read(u.start(r), r.args),
            u.start(r),
            g.x.pool,
        )
}

/// **The call reads what the step's store left**: its sizes are those of the pool and of the
/// tables, and in each run over the exact reals it is given the pool that the store of the step's
/// own rows leaves. What the slots and the tables are is not asked here: the contract says it.
#[verifier::opaque]
pub(crate) open spec fn reads_there(u: Lowered, b: int, g: AttentionAt) -> bool {
    let z = g.z;
    &&& u.nodes[b].chip == g.chip && 0 <= g.chip < u.p.chips && g.store.chip == g.chip
    &&& z.rows == g.store.at.rows && z.pages == g.s.pages && z.page == g.s.page && z.dim == g.s.dim
    &&& z.requests == g.s.requests && z.listed == g.s.listed && g.s.one_head()
    &&& g.s.format is Bf16 && g.s.powers is None && g.s.pool.element is U16
    &&& stores(g.store.at.t, g.store.at.rows, g.store.kept, g.x.pool)
    &&& forall|w: RunStart, args: Args|
        w.exact ==> calls_so(g, w) && (#[trigger] g.read(w, args)).reads(w, g.x.pool)
}

/// **The node's rows are the exact values of the operator `O`** over what each row sees of what the
/// call reads, for each row whose query and whose whole request are numbers.
#[verifier::opaque]
pub(crate) open spec fn answers_there<O: OpSpec>(u: Lowered, b: int, g: AttentionAt) -> bool {
    forall|r: ProgramLaunch, i: int, q: int|
        #![trigger u.happened(r), g.read(u.start(r), r.args).call.is_row_of(i, q)]
        ({
            let (w, y) = (u.start(r), g.read(u.start(r), r.args));
            u.happened(r) && y.call.is_row_of(i, q) && q < y.served && is_row(
                (g.x.queries)(w),
                g.chip,
                i,
            ) && y.call.request_whole(w, q) ==> {
                let out = (u.nodes[b].m)(w);
                let from = g.sees_from(w, r.args, i, q);
                O::exact(g.words, taken_from(y, w, g.x.queries, (i, q), from)) matches Some(v)
                    ==> is_row(out, g.chip, i) && row_of(out, g.chip, i) == v
            }
        })
}

/// **The text has the reading kernel's call there**, on the pool that the step's own store left,
/// and the kernel is one of the listed ones.
#[verifier::opaque]
pub(crate) open spec fn text_there(u: Lowered, b: int, g: AttentionAt, call: PinnedCall) -> bool {
    let z = g.z;
    &&& z == sizes_of(call) && is_listed_with(call.kernel(), z.dim)
    &&& forall|w: RunStart| #[trigger] (g.calls)(w) == the_call(call, g.x, w, g.chip)
    &&& calls_for(call, g.words, g.x, u.nodes[b].m)
    &&& u.nodes[b].chip == g.chip && 0 <= g.chip < u.p.chips && g.store.chip == g.chip
    &&& stores(g.store.at.t, g.store.at.rows, g.store.kept, g.x.pool)
    &&& g.store.at.t == pool_for(call) && g.store.at.rows == z.rows
    &&& z.pages == g.s.pages && z.page == g.s.page && z.dim == g.s.dim && g.s.one_head()
    &&& z.requests == g.s.requests && z.listed == g.s.listed
    &&& g.s.format is Bf16 && g.s.powers is None && g.s.pool.element is U16 && g.s.window is None
    &&& forall|w: RunStart|
        w.kernels == u.rd.kernels && w.decode == decoded_by(u.rd) ==> #[trigger] kernel_attends(
            w,
            call,
        )
}

/// **The arrays are the pool from before the step and the tables**, as they lie in memory.
#[verifier::opaque]
pub(crate) open spec fn arrays_there(u: Lowered, g: AttentionAt) -> bool {
    &&& g.s.has_half(0)
    &&& forall|half: int|
        g.s.has_half(half) ==> #[trigger] holds_pool(u, g.s.rows(half), g.before(), g.chip)
            && paged_types(g.s.rows(half))
    &&& forall|r: ProgramLaunch| #[trigger]
        u.happened(r) ==> r.args.base.contains_key(g.s.pool.array().buffer)
}

/// The two records name one set of tables.
pub(crate) open spec fn one_set(s: PagedSeen, t: TablesSeen) -> bool {
    &&& t.lens == s.lens && t.starts == s.starts && t.table == s.table
    &&& t.rows == s.rows && t.served == s.served
    &&& t.requests == s.requests && t.listed == s.listed && t.page == s.page
}

/// The tables by which a window's contract counts all positions of a request.
pub(crate) open spec fn front_of(w: WindowSeen) -> Front {
    Front { whole: w.whole, first: w.first }
}

/// Where a row sees through a window, the contract's facts say from where.
pub(crate) open spec fn window_right(s: PagedSeen, t: TablesSeen, m: Mem, args: Args) -> bool {
    s.window matches Some(w) ==> all_listed(t, Some(front_of(w)), m, args) && all_see(
        (t, front_of(w)),
        w,
        m,
        args,
    )
}

/// The numbers of a launch are in their ranges, and the contract's facts hold of its tables.
pub(crate) open spec fn launch_right(g: AttentionAt, m: Mem, args: Args) -> bool {
    &&& g.t.has_numbers(args) && step_fits(g.t, m, args)
    &&& 0 <= g.t.on(args) <= g.t.requests && g.t.live(args) <= g.store.at.rows
    &&& TablesSeen::number(g.t.pages, args) <= g.s.pages && window_right(g.s, g.t, m, args)
}

/// **What the contract asks of the tables.**
#[verifier::opaque]
pub(crate) open spec fn tables_said(u: Lowered, g: AttentionAt) -> bool {
    &&& one_set(g.s, g.t) && 0 < g.t.requests < u64::MAX && 0 < g.t.listed && 0 < g.t.page
    &&& forall|m: Mem, args: Args| #[trigger]
        ints_hold(u.k.events[0].int_pre, m, args) ==> launch_right(g, m, args)
    &&& u.k.items.words.len() == 0 && u.k.items.linear == param_sum(g.t.rows)
    &&& table_lies(u.p, u.k, g.store) && slots_said(u.k, g.store.at) && launch_fits(u.k, g.store.at)
    &&& g.store.at.table == g.t.slots.array()
}

/// **The operand of the keys (`half` 0) or of the values** begins with the port's members, the
/// pool's before the step, and goes on with the node whose numbers read back from what is stored.
#[verifier::opaque]
pub(crate) open spec fn half_there(u: Lowered, b: int, g: AttentionAt, half: int) -> bool {
    &&& goes_on_with(u, b, g.operand(half), (g.s, half), (g.store.at.rows, g.chip)) && sums_old(g.s)
    &&& forall|r: ProgramLaunch, h: int, q: int|
        #![trigger u.happened(r), g.read(u.start(r), r.args).call.is_row_of(h, q)]
        u.happened(r) && g.read(u.start(r), r.args).call.is_row_of(h, q) ==> reads_back(
            u.start(r),
            u.nodes[g.operand(half).1 as int].m,
            g.bits(half),
            (g.chip, h),
        )
}

/// The operand by its parts, but for what is stored of it.
#[verifier::opaque]
pub(crate) open spec fn goes_on_with(
    u: Lowered,
    b: int,
    (p, j, count): (nat, nat, Affine),
    (s, half): (PagedSeen, int),
    (rows, chip): (u64, int),
) -> bool {
    &&& half + 1 < u.k.body[b].args.len() && u.k.body[b].args[half + 1] == goes_on_up_to_reader(
        (p, j, count),
    )
    &&& p < u.k.inputs.len() && j < b && u.nodes[j as int].chip == chip
    &&& typed_as(u.nodes[j as int].m, Ty { element: Element::Bf16, shape: seq![rows, s.dim] })
    &&& pool_view(u.k.inputs[p as int], u.rd, s.rows(half))
    &&& shows_pool(u.k.inputs[p as int], u.rd, s.rows(half)) && counts_own_rows(
        u.k,
        p,
        count,
        s.rows(half),
    )
}

/// The same, where the store is given the bits of the node's numbers.
#[verifier::opaque]
pub(crate) open spec fn goes_on(
    u: Lowered,
    b: int,
    own: (nat, nat, Affine),
    s: (PagedSeen, int),
    at: (u64, int),
    bits: HloMeaning,
) -> bool {
    goes_on_with(u, b, own, s, at) && bits_of(u.nodes[own.1 as int].m, bits)
}

/// So it is an operand of the node.
pub(crate) proof fn lemma_half_there(u: Lowered, b: int, g: AttentionAt, half: int)
    requires
        goes_on(u, b, g.operand(half), (g.s, half), (g.store.at.rows, g.chip), g.bits(half)),
        sums_old(g.s),
    ensures
        half_there(u, b, g, half),
{
    reveal(reads_back);
    reveal(goes_on);
    assert forall|r: ProgramLaunch, h: int, q: int|
        #![trigger u.happened(r), g.read(u.start(r), r.args).call.is_row_of(h, q)]
        u.happened(r) && g.read(u.start(r), r.args).call.is_row_of(h, q) implies reads_back(
        u.start(r),
        u.nodes[g.operand(half).1 as int].m,
        g.bits(half),
        (g.chip, h),
    ) by {
        lemma_bits_read_back(
            u.start(r),
            u.nodes[g.operand(half).1 as int].m,
            g.bits(half),
            (g.chip, h),
        );
    }
    reveal(half_there);
}

// ---------------------------------------------------------------- The numbers of a launch
/// In a launch of the unit the contract's facts hold, and its items are the live rows.
pub(crate) proof fn lemma_launch(u: Lowered, g: AttentionAt, r: ProgramLaunch)
    requires
        tables_said(u, g) && u.happened(r),
    ensures
        launch_right(g, r.m0, r.args),
        item_count(r.m0, r.args, u.k) == g.t.live(r.args),
        launched(u.p, u.k, r.args, r.m0),
{
    reveal(tables_said);
    reveal(Lowered::happened);
    let args = r.args;
    assert(launch_right(g, r.m0, args));
    lemma_param(g.t.rows, args, Seq::empty());
    reveal_with_fuel(sum_words, 1);
}

/// An integer that memory has is the element of the array there.
proof fn lemma_element(u: Lowered, a: ArrayIn, r: ProgramLaunch, n: int)
    requires
        !float_format(a.element) && word(a, r.m0, r.args, n) is Some,
    ensures
        number_in(a, u, r, n) == HloNum::Int(word(a, r.m0, r.args, n)->0),
{
}

/// What chip `c` has of a table at row `q` and column `p`.
pub(crate) open spec fn entry_two(x: HloMeaning, w: RunStart, c: int, q: int, p: int) -> HloNum {
    (x(w).at)(c, seq![q, p])
}

/// **The program's tables are the words of memory.**
#[verifier::opaque]
pub(crate) open spec fn tables_are(g: AttentionAt, w: RunStart, m: Mem, args: Args) -> bool {
    let (t, x, c) = (g.t, g.x, g.chip);
    &&& (x.pages)(w).ty.shape == seq![t.requests, t.listed]
    &&& (x.lens)(w).ty.shape == seq![t.requests]
    &&& (x.starts)(w).ty.shape == seq![(t.requests + 1) as u64]
    &&& forall|q: int|
        0 <= q <= t.requests ==> (#[trigger] ((x.starts)(w).at)(c, seq![q])) == HloNum::Int(
            t.first(m, args, q)->0,
        )
    &&& forall|q: int|
        0 <= q < t.requests ==> (#[trigger] ((x.lens)(w).at)(c, seq![q])) == HloNum::Int(
            t.len(m, args, q)->0,
        )
    &&& forall|q: int, p: int|
        0 <= q < t.requests && 0 <= p < t.listed ==> (#[trigger] entry_two(x.pages, w, c, q, p))
            == HloNum::Int(t.listing(m, args, q * t.listed + p)->0)
}

/// The arrays are there and of integers.
proof fn lemma_tables_held(u: Lowered, g: AttentionAt)
    requires
        arrays_there(u, g) && tables_said(u, g),
    ensures
        holds_pool(u, g.s.rows(0), g.before(), g.chip),
        one_set(g.s, g.t) && 0 < g.t.requests < u64::MAX,
        !float_format(g.t.table.element) && !float_format(g.t.lens.element) && !float_format(
            g.t.starts.element,
        ),
{
    reveal(tables_said);
    reveal(arrays_there);
    let p = g.s.rows(0);
    assert(holds_pool(u, p, g.before(), g.chip) && paged_types(p));
    reveal(paged_types);
}

/// The first row of request `q` in the program is memory's.
proof fn lemma_start_is(u: Lowered, g: AttentionAt, r: ProgramLaunch, q: int)
    requires
        arrays_there(u, g) && tables_said(u, g) && u.happened(r) && 0 <= q <= g.t.requests,
        rows_stand(g.t, r.m0, r.args),
    ensures
        (g.x.starts)(u.start(r)).ty.shape == seq![(g.t.requests + 1) as u64],
        ((g.x.starts)(u.start(r)).at)(g.chip, seq![q]) == HloNum::Int(
            g.t.first(r.m0, r.args, q)->0,
        ),
{
    lemma_tables_held(u, g);
    let (p, shape) = (g.s.rows(0), seq![(g.t.requests + 1) as u64]);
    lemma_flat_two(shape[0], 0, q, 0);
    lemma_rise(g.t, r.m0, r.args, q, q);
    assert(inside(shape, seq![q])) by {
        reveal(inside);
    }
    lemma_element(u, p.starts, r, q);
    reveal(holds_pool);
    reveal(numbers_of);
}

/// So is its length.
proof fn lemma_length_is(u: Lowered, g: AttentionAt, r: ProgramLaunch, q: int)
    requires
        arrays_there(u, g) && tables_said(u, g) && u.happened(r) && 0 <= q < g.t.requests,
        lengths_stand(g.t, r.m0, r.args),
    ensures
        (g.x.lens)(u.start(r)).ty.shape == seq![g.t.requests],
        ((g.x.lens)(u.start(r)).at)(g.chip, seq![q]) == HloNum::Int(g.t.len(r.m0, r.args, q)->0),
{
    lemma_tables_held(u, g);
    let (p, shape) = (g.s.rows(0), seq![g.t.requests]);
    lemma_flat_two(shape[0], 0, q, 0);
    assert(g.t.len(r.m0, r.args, q) is Some) by {
        reveal(lengths_stand);
    }
    assert(inside(shape, seq![q])) by {
        reveal(inside);
    }
    lemma_element(u, p.lens, r, q);
    reveal(holds_pool);
    reveal(numbers_of);
}

/// And each entry of its list of pages.
proof fn lemma_page_is(u: Lowered, g: AttentionAt, r: ProgramLaunch, q: int, e: int)
    requires
        arrays_there(u, g) && tables_said(u, g) && u.happened(r),
        0 <= q < g.t.requests && 0 <= e < g.t.listed && pages_stand(g.t, r.m0, r.args),
    ensures
        (g.x.pages)(u.start(r)).ty.shape == seq![g.t.requests, g.t.listed],
        entry_two(g.x.pages, u.start(r), g.chip, q, e) == HloNum::Int(
            g.t.listing(r.m0, r.args, q * g.t.listed + e)->0,
        ),
{
    lemma_tables_held(u, g);
    let (p, shape) = (g.s.rows(0), seq![g.t.requests, g.t.listed]);
    lemma_flat_two(shape[0], shape[1], q, e);
    lemma_entry_below(g.t, q, e);
    assert(g.t.listing(r.m0, r.args, q * g.t.listed + e) is Some) by {
        reveal(pages_stand);
    }
    assert(inside(shape, seq![q, e])) by {
        reveal(inside);
    }
    lemma_element(u, p.table, r, q * g.t.listed + e);
    reveal(holds_pool);
    reveal(numbers_of);
}

pub(crate) proof fn lemma_tables_are(u: Lowered, g: AttentionAt, r: ProgramLaunch)
    requires
        arrays_there(u, g) && tables_said(u, g) && u.happened(r),
    ensures
        tables_are(g, u.start(r), r.m0, r.args),
{
    let (t, x, c, w, m, args) = (g.t, g.x, g.chip, u.start(r), r.m0, r.args);
    lemma_launch(u, g, r);
    assert(0 < t.requests && 0 < t.listed) by {
        reveal(tables_said);
    }
    lemma_start_is(u, g, r, 0);
    lemma_length_is(u, g, r, 0);
    lemma_page_is(u, g, r, 0, 0);
    assert forall|q: int| 0 <= q <= t.requests implies (#[trigger] ((x.starts)(w).at)(c, seq![q]))
        == HloNum::Int(t.first(m, args, q)->0) by {
        lemma_start_is(u, g, r, q);
    }
    assert forall|q: int| 0 <= q < t.requests implies (#[trigger] ((x.lens)(w).at)(c, seq![q]))
        == HloNum::Int(t.len(m, args, q)->0) by {
        lemma_length_is(u, g, r, q);
    }
    assert forall|q: int, e: int| 0 <= q < t.requests && 0 <= e < t.listed implies (
    #[trigger] entry_two(x.pages, w, c, q, e)) == HloNum::Int(
        t.listing(m, args, q * t.listed + e)->0,
    ) by {
        lemma_page_is(u, g, r, q, e);
    }
    reveal(tables_are);
}

// ---------------------------------------------------------------- What the kernel may rest on
proof fn lemma_call_has(g: AttentionAt, w: RunStart, m: Mem, args: Args)
    requires
        tables_are(g, w, m, args) && calls_so(g, w),
        ({
            let z = g.z;
            z.requests == g.t.requests && z.listed == g.t.listed && z.page == g.t.page
        }),
    ensures
        call_has(g.t, g.read(w, args).call, m, args),
{
    let (t, c) = (g.t, g.read(w, args).call);
    reveal(tables_are);
    reveal(calls_so);
    assert forall|q: int, p: int|
        0 <= q < t.requests && 0 <= p < t.listed implies #[trigger] c.listed(q, p) == t.listing(
        m,
        args,
        q * t.listed + p,
    )->0 by {
        assert(entry_two(g.x.pages, w, g.chip, q, p) is Int);
    }
    reveal(call_has);
}

/// They are integers.
proof fn lemma_call_known(g: AttentionAt, w: RunStart, m: Mem, args: Args)
    requires
        tables_are(g, w, m, args) && calls_so(g, w),
    ensures
        g.read(w, args).call.tables_known(),
{
    let c = g.read(w, args).call;
    reveal(PagedCall::tables_known);
    reveal(tables_are);
    reveal(calls_so);
    assert forall|k: int, i: HloIndex| 2 <= k < 5 && inside(c.xs[k].ty.shape, i) implies (
    #[trigger] (c.xs[k].at)(c.chip, i)) is Int by {
        reveal(inside);
        if k == 2 {
            assert(i =~= seq![i[0], i[1]]);
            assert(entry_two(g.x.pages, w, g.chip, i[0], i[1]) is Int);
        } else {
            assert(i =~= seq![i[0]]);
        }
    }
}

/// **The contract's facts about its tables are those that the call rests on.**
pub(crate) proof fn lemma_tables_right(g: AttentionAt, w: RunStart, m: Mem, args: Args)
    requires
        tables_are(g, w, m, args) && launch_right(g, m, args) && calls_so(g, w),
        ({
            let z = g.z;
            &&& z.requests == g.t.requests && z.listed == g.t.listed && z.page == g.t.page
            &&& z.pages == g.s.pages && z.rows == g.store.at.rows
        }),
    ensures
        g.read(w, args).call.tables_right(g.t.live(args)),
{
    let c = g.read(w, args).call;
    assert(c.z == g.z) by {
        reveal(calls_so);
    }
    lemma_call_has(g, w, m, args);
    lemma_call_known(g, w, m, args);
    lemma_call_rows(g.t, c, m, args);
    lemma_call_lengths(g.t, c, m, args);
    lemma_call_pages(g.t, c, m, args);
    reveal(PagedCall::tables_right);
}

/// **And its facts about the slots are those that the store and the read behind it rest on.**
pub(crate) proof fn lemma_store_right(u: Lowered, g: AttentionAt, r: ProgramLaunch)
    requires
        tables_said(u, g) && u.happened(r) && tables_are(g, u.start(r), r.m0, r.args),
        calls_so(g, u.start(r)),
        0 <= g.chip < u.p.chips && g.store.chip == g.chip,
        ({
            let z = g.z;
            &&& z.requests == g.t.requests && z.listed == g.t.listed && z.page == g.t.page
            &&& z.rows == g.store.at.rows
        }),
    ensures
        ({
            let (w, y) = (u.start(r), g.read(u.start(r), r.args));
            &&& y.one_step(w) && y.own_placed(w) && y.old_kept(w)
            &&& slots_asked((y.from.slots)(w), g.chip, y.live, y.t.shape[0] * y.t.shape[1])
        }),
{
    let (t, w, m, args) = (g.t, u.start(r), r.m0, r.args);
    let y = g.read(w, args);
    let run = (args, m, true, r.own);
    assert(y.call.z == g.z && y.call.chip == g.chip) by {
        reveal(calls_so);
    }
    lemma_launch(u, g, r);
    assert(table_lies(u.p, u.k, g.store) && slots_said(u.k, g.store.at) && launch_fits(
        u.k,
        g.store.at,
    ) && g.store.at.table == t.slots.array() && 0 < t.page) by {
        reveal(tables_said);
    }
    lemma_rise(t, m, args, 0, t.requests as int);
    assert(0 <= t.live(args)) by {
        lemma_row_ends(t, m, args);
    }
    assert(live_rows(u.k, m, args) == t.live(args));
    lemma_table_asked(u.p, u.rd, u.k, g.store, run);
    assert((y.from.slots)(w).ty.shape == seq![y.rows]) by {
        reveal(table_lies);
        lemma_first_words(g.store, w);
    }
    assert forall|x: int| 0 <= x < t.live(args) implies #[trigger] y.slot(w, x) == t.slot(
        m,
        args,
        x,
    )->0 && t.slot(m, args, x) is Some by {
        lemma_slots_are(u.p, u.rd, u.k, g.store, run, x);
        assert(t.slot(m, args, x) is Some) by {
            reveal(old_ones_stay);
        }
    }
    lemma_call_has(g, w, m, args);
    assert(slots_are(t, y, w, m, args)) by {
        reveal(slots_are);
    }
    lemma_own_placed(t, y, w, m, args);
    lemma_old_kept(t, y, w, m, args);
    reveal(ReadAfterStore::one_step);
}

// ---------------------------------------------------------------- The rows of a request
/// The request that the reading finds for a live row has it between its two starts, and no other
/// one has.
proof fn lemma_found_whose(g: AttentionAt, w: RunStart, m: Mem, args: Args, i: int)
    requires
        tables_are(g, w, m, args) && rows_stand(g.t, m, args) && one_set(g.s, g.t),
        0 <= g.t.on(args) <= g.t.requests && 0 <= i < g.t.live(args),
    ensures
        ({
            let q = g.whose(w, i);
            &&& 0 <= q < g.t.requests && g.t.first(m, args, q)->0 <= i < g.t.first(
                m,
                args,
                q + 1,
            )->0
            &&& forall|p: int|
                0 <= p < g.t.requests && (#[trigger] g.t.first(m, args, p))->0 <= i < g.t.first(
                    m,
                    args,
                    p + 1,
                )->0 ==> p == q
        }),
{
    let t = g.t;
    reveal(tables_are);
    assert(t.first(m, args, t.on(args)) == Some(t.live(args))) by {
        lemma_row_ends(t, m, args);
    }
    let known = lemma_has_request(t, m, args, i, t.on(args));
    let starts = g.x.starts;
    assert(entry_of(starts, w, g.chip, seq![known]) <= i < entry_of(
        starts,
        w,
        g.chip,
        seq![known + 1],
    ));
    lemma_request_below(starts, w, g.chip, i, g.s.requests as int, known);
    let q = g.whose(w, i);
    assert(0 <= q < t.requests && entry_of(starts, w, g.chip, seq![q]) <= i < entry_of(
        starts,
        w,
        g.chip,
        seq![q + 1],
    ));
    assert forall|p: int|
        0 <= p < t.requests && (#[trigger] t.first(m, args, p))->0 <= i < t.first(
            m,
            args,
            p + 1,
        )->0 implies p == q by {
        if p < q {
            lemma_rise(t, m, args, p + 1, q);
        } else if q < p {
            lemma_rise(t, m, args, q + 1, p);
        }
    }
}

/// The request of an item, by the program's tables and by the contract's.
pub(crate) proof fn lemma_whose(u: Lowered, g: AttentionAt, r: ProgramLaunch, i: int)
    requires
        tables_said(u, g) && u.happened(r) && tables_are(g, u.start(r), r.m0, r.args),
        0 <= i < item_count(r.m0, r.args, u.k),
    ensures
        ({
            let (q, t) = (g.whose(u.start(r), i), g.t);
            &&& 0 <= q < t.on(r.args) && t.first(r.m0, r.args, q)->0 <= i < t.first(
                r.m0,
                r.args,
                q + 1,
            )->0
            &&& t.first(r.m0, r.args, q + 1)->0 <= t.live(r.args)
            &&& 0 <= t.first(r.m0, r.args, q)->0 && 0 <= t.had(r.m0, r.args, q)
        }),
{
    let (t, w, m, args) = (g.t, u.start(r), r.m0, r.args);
    lemma_launch(u, g, r);
    assert(one_set(g.s, t)) by {
        reveal(tables_said);
    }
    assert(t.first(m, args, t.on(args)) == Some(t.live(args))) by {
        lemma_row_ends(t, m, args);
    }
    lemma_found_whose(g, w, m, args, i);
    let q = g.whose(w, i);
    if t.on(args) <= q {
        lemma_rise(t, m, args, t.on(args), q);
    }
    lemma_rise(t, m, args, q + 1, t.on(args));
    lemma_rise(t, m, args, q, q + 1);
    reveal(lengths_stand);
    assert(0 <= t.had(m, args, q));
}

/// A half's own words for how long each request was are the tables'.
proof fn lemma_sound_had(g: AttentionAt, half: int, m: Mem, args: Args)
    requires
        one_set(g.s, g.t) && launch_right(g, m, args),
    ensures
        forall|q: int|
            0 <= q < g.t.requests ==> #[trigger] g.s.rows(half).had(m, args, q) == g.t.had(
                m,
                args,
                q,
            ),
{
    let (t, x) = (g.t, g.s.rows(half));
    assert forall|q: int| 0 <= q < t.requests implies #[trigger] x.had(m, args, q) == t.had(
        m,
        args,
        q,
    ) by {
        lemma_rise(t, m, args, q, q + 1);
        reveal(lengths_stand);
        assert(t.len(m, args, q) is Some);
    }
}

/// And for whose a row is.
proof fn lemma_sound_rows(g: AttentionAt, half: int, m: Mem, args: Args)
    requires
        one_set(g.s, g.t) && launch_right(g, m, args),
    ensures
        forall|i: int, q: int|
            0 <= q < g.t.on(args) && g.t.first(m, args, q)->0 <= i < g.t.first(m, args, q + 1)->0
                ==> #[trigger] g.s.rows(half).is_row(m, args, i, q),
{
    let (t, x) = (g.t, g.s.rows(half));
    lemma_param(t.rows, args, Seq::empty());
    lemma_param(t.served, args, Seq::empty());
    assert forall|i: int, q: int|
        0 <= q < t.on(args) && t.first(m, args, q)->0 <= i < t.first(
            m,
            args,
            q + 1,
        )->0 implies #[trigger] x.is_row(m, args, i, q) by {
        lemma_rise(t, m, args, q, q + 1);
        lemma_rise(t, m, args, q + 1, t.on(args));
        assert(t.first(m, args, t.on(args)) == Some(t.live(args))) by {
            lemma_row_ends(t, m, args);
        }
    }
}

/// The contract's tables are whole, and row `i` is one of request `q`.
pub(crate) proof fn lemma_sound(g: AttentionAt, half: int, m: Mem, args: Args)
    requires
        one_set(g.s, g.t) && launch_right(g, m, args) && 0 < g.t.requests && 0 < g.t.listed,
        0 < g.t.live(args) && 0 < g.t.on(args),
    ensures
        g.s.rows(half).sound(m, args),
        forall|i: int, q: int| #[trigger]
            g.s.rows(half).is_row(m, args, i, q) ==> 0 <= g.s.rows(half).from(m, args, i, q)
                <= g.s.rows(half).had(m, args, q) && (sums_old(g.s) ==> g.s.rows(half).sees(
                m,
                args,
                i,
                q,
            ) <= g.s.rows(half).had(m, args, q)),
        forall|i: int, q: int|
            0 <= q < g.t.on(args) && g.t.first(m, args, q)->0 <= i < g.t.first(m, args, q + 1)->0
                ==> #[trigger] g.s.rows(half).is_row(m, args, i, q),
        forall|q: int|
            0 <= q < g.t.requests ==> #[trigger] g.s.rows(half).had(m, args, q) == g.t.had(
                m,
                args,
                q,
            ),
{
    let (t, x) = (g.t, g.s.rows(half));
    if let Some(own) = g.s.window {
        lemma_window_sound(g.s, (t, front_of(own)), own, half, m, args);
    }
    assert(x.sound(m, args)) by {
        reveal(PoolWithTables::sound);
        lemma_rise(t, m, args, 0, 0);
        assert(t.len(m, args, 0) is Some) by {
            reveal(lengths_stand);
        }
        assert(args.base.contains_key(x.starts.buffer) && args.base.contains_key(x.lens.buffer));
        lemma_listed_somewhere(t, m, args);
        assert forall|n: int| 0 <= n <= x.requests implies (#[trigger] element_bytes(
            m,
            x.starts.begins(args),
            x.starts.element,
            n,
        )) is Some by {
            lemma_rise(t, m, args, n, n);
        }
        assert forall|n: int| 0 <= n < x.requests implies (#[trigger] element_bytes(
            m,
            x.lens.begins(args),
            x.lens.element,
            n,
        )) is Some by {
            reveal(lengths_stand);
            assert(t.len(m, args, n) is Some);
        }
        assert forall|n: int| 0 <= n < x.requests * x.listed implies (#[trigger] element_bytes(
            m,
            x.table.begins(args),
            x.table.element,
            n,
        )) is Some by {
            reveal(pages_stand);
            assert(t.listing(m, args, n) is Some);
        }
        assert forall|q: int| 0 <= q < x.requests implies #[trigger] word_of(x.lens, m, args, q)
            <= x.listed * x.page by {
            reveal(lengths_stand);
            assert(t.len(m, args, q) is Some);
        }
        assert forall|q: int| 0 <= q < x.requests implies #[trigger] x.first(m, args, q) <= x.first(
            m,
            args,
            q + 1,
        ) by {
            lemma_rise(t, m, args, q, q + 1);
        }
    }
    lemma_sound_had(g, half, m, args);
    lemma_sound_rows(g, half, m, args);
    if g.s.window is None {
        assert forall|i: int, q: int| #[trigger] x.is_row(m, args, i, q) implies 0 <= x.from(
            m,
            args,
            i,
            q,
        ) <= x.had(m, args, q) by {
            lemma_param(t.served, args, Seq::empty());
            reveal(lengths_stand);
            assert(0 <= t.had(m, args, q));
        }
    }
}

/// The table of pages has a word, so the launch has its buffer.
proof fn lemma_listed_somewhere(t: TablesSeen, m: Mem, args: Args)
    requires
        pages_stand(t, m, args) && 0 < t.requests && 0 < t.listed,
    ensures
        args.base.contains_key(t.table.array().buffer),
{
    reveal(pages_stand);
    lemma_entry_below(t, 0, 0);
    assert(t.listing(m, args, 0) is Some);
}

/// The pool is one of keys and values, and the port counts the old positions by a sum, so no
/// window begins behind them.
pub(crate) open spec fn sums_old(s: PagedSeen) -> bool {
    s.line is None && (s.window matches Some(w) ==> w.had is None)
}

/// **The tables of each launch fit** ([`tables_fit`]), for the keys and for the values.
pub(crate) proof fn lemma_fit(u: Lowered, g: AttentionAt, half: int)
    requires
        arrays_there(u, g) && tables_said(u, g),
    ensures
        tables_fit(u, g.s.rows(half), g.before().of),
        sums_old(g.s) ==> none_behind(u, g.s.rows(half), g.before().of),
{
    let (t, x) = (g.t, g.s.rows(half));
    assert(one_set(g.s, t) && 0 < t.requests && 0 < t.page && 0 < t.listed) by {
        reveal(tables_said);
    }
    assert forall|r: ProgramLaunch, i: int| u.happened(r) && #[trigger] u.item(r, i) implies {
        let q = (g.before().of)(u.start(r), i);
        &&& r.args.base.contains_key(x.pool.buffer) && x.sound(r.m0, r.args)
        &&& x.is_row(r.m0, r.args, i, q)
        &&& 0 <= x.first(r.m0, r.args, q)
        &&& 0 <= x.from(r.m0, r.args, i, q) <= x.had(r.m0, r.args, q) <= x.listed * x.page
        &&& forall|j: int|
            0 <= j < x.had(r.m0, r.args, q) ==> 0 <= #[trigger] x.page_at(r.m0, r.args, q, j)
                < x.pages
        &&& sums_old(g.s) ==> x.sees(r.m0, r.args, i, q) <= x.had(r.m0, r.args, q)
    } by {
        let (m, args) = (r.m0, r.args);
        lemma_launch(u, g, r);
        lemma_tables_are(u, g, r);
        lemma_whose(u, g, r, i);
        lemma_sound(g, half, m, args);
        let q = g.whose(u.start(r), i);
        lemma_rise(t, m, args, q, q + 1);
        assert(x.is_row(m, args, i, q));
        assert(0 <= x.first(m, args, q) && 0 <= x.had(m, args, q));
        assert(r.args.base.contains_key(x.pool.buffer)) by {
            reveal(arrays_there);
        }
        assert(x.had(m, args, q) <= x.listed * x.page) by {
            reveal(lengths_stand);
            assert(t.len(m, args, q) is Some);
        }
        assert forall|j: int| 0 <= j < x.had(m, args, q) implies 0 <= #[trigger] x.page_at(
            m,
            args,
            q,
            j,
        ) < x.pages by {
            lemma_position(t, j);
            lemma_entry_below(t, q, j / t.page as int);
            reveal(pages_stand);
            assert(t.listing(m, args, q * t.listed + j / t.page as int) is Some);
        }
    }
    reveal(tables_fit);
    reveal(none_behind);
}

/// **All rows of a request of this step stand together**: a row takes from each one of its request
/// that is before it, so a set that holds together and has one of them has them all. Of a request
/// with one row there is nothing to show.
proof fn lemma_stand_together(
    u: Lowered,
    b: int,
    g: AttentionAt,
    r: ProgramLaunch,
    (i, h): (int, int),
)
    requires
        0 <= b < u.k.body.len() && tables_said(u, g) && half_there(u, b, g, 0) && u.happened(r),
        tables_are(g, u.start(r), r.m0, r.args),
        0 <= i < item_count(r.m0, r.args, u.k),
        ({
            let q = g.whose(u.start(r), i);
            g.t.first(r.m0, r.args, q)->0 <= h < g.t.first(r.m0, r.args, q + 1)->0
        }),
    ensures
        rows_with(u.k, u.unit(r), i, h),
{
    let (t, m, args, ev) = (g.t, r.m0, r.args, u.unit(r));
    let q = g.whose(u.start(r), i);
    lemma_launch(u, g, r);
    lemma_whose(u, g, r, i);
    assert(entry(ev) == m && ev.args == args);
    if i != h {
        let (low, high) = if i < h {
            (i, h)
        } else {
            (h, i)
        };
        let x = g.s.rows(0);
        assert(one_set(g.s, t) && 0 < t.requests && 0 < t.listed) by {
            reveal(tables_said);
        }
        lemma_sound(g, 0, m, args);
        lemma_rise(t, m, args, q, q + 1);
        assert(x.is_row(m, args, high, q));
        let from = t.first(m, args, q)->0;
        assert(x.first(m, args, q) == from);
        assert(sums_old(g.s)) by {
            reveal(half_there);
        }
        assert(x.sees(m, args, high, q) == x.from(m, args, high, q));
        assert(takes_from(u.k, ev, high, low)) by {
            reveal(half_there);
            reveal(goes_on_with);
            let own = g.operand(0);
            let shown = x.had(m, args, q) - x.from(m, args, high, q);
            assert(member_count(m, args, u.k.inputs[own.0 as int], high) == shown) by {
                reveal(shows_pool);
            }
            assert(carry_eval(m, args, u.k, own.0, own.2, high) == Some(
                shown + (high + 1 - x.first(m, args, q)),
            )) by {
                reveal(counts_own_rows);
            }
            lemma_takes_rows(u.k, ev, high, (b, 1), own, from);
        }
        reveal(rows_with);
        reveal(holds_together);
    } else {
        reveal(rows_with);
    }
}

/// **So the step's own keys (`half` 0) and values of the whole request are numbers**, by what a
/// node may rest on.
proof fn lemma_own_known(
    u: Lowered,
    b: int,
    g: AttentionAt,
    r: ProgramLaunch,
    (i, half): (int, int),
)
    requires
        0 <= b < u.k.body.len() && tables_said(u, g) && u.happened(r),
        half_there(u, b, g, 0) && half_there(u, b, g, half),
        tables_are(g, u.start(r), r.m0, r.args),
        u.item(r, i) && u.sources_known(r, i, b),
    ensures
        ({
            let (w, q) = (u.start(r), g.whose(u.start(r), i));
            forall|h: int|
                g.t.first(r.m0, r.args, q)->0 <= h < g.t.first(r.m0, r.args, q + 1)->0
                    ==> #[trigger] is_row((u.nodes[g.operand(half).1 as int].m)(w), g.chip, h)
        }),
{
    let (w, q, j) = (u.start(r), g.whose(u.start(r), i), g.operand(half).1 as int);
    assert(j < b && u.nodes[j].chip == g.chip) by {
        reveal(half_there);
        reveal(goes_on_with);
    }
    assert forall|h: int|
        g.t.first(r.m0, r.args, q)->0 <= h < g.t.first(
            r.m0,
            r.args,
            q + 1,
        )->0 implies #[trigger] is_row((u.nodes[j].m)(w), g.chip, h) by {
        lemma_stand_together(u, b, g, r, (i, h));
        reveal(Lowered::sources_known);
        reveal(Lowered::request_known);
        reveal(Lowered::nodes_known);
        assert(u.nodes_known(r, h, b));
        assert(u.node_known(r, h, j));
    }
}

// ---------------------------------------------------------------- The node
/// The rows of a list of numbers are numbers.
proof fn lemma_members_known(
    y: ReadAfterStore,
    w: RunStart,
    (q, half): (int, int),
    (from, n): (int, int),
)
    requires
        is_list(Element::Bf16, members_from(y, w, (q, half), (from, n))),
    ensures
        forall|j: int, e: int|
            from <= j < n && 0 <= e < y.call.z.dim ==> (#[trigger] y.member(
                w,
                q,
                half,
                j,
                e,
            )) is Real,
{
    reveal(ReadAfterStore::member);
    let l = members_from(y, w, (q, half), (from, n));
    assert forall|j: int, e: int| from <= j < n && 0 <= e < y.call.z.dim implies (
    #[trigger] y.member(w, q, half, j, e)) is Real by {
        reveal(is_list);
        let k = j - from;
        assert(0 <= k < l.len() && from + k == j);
        assert(l[k].get(e) == y.member(w, q, half, j, e));
        assert(is_known(Element::Bf16, l[k].get(e)));
    }
}

/// **The call of a launch**: its sizes, its chip and its tables are the node's.
proof fn lemma_call_of(u: Lowered, b: int, g: AttentionAt, r: ProgramLaunch)
    requires
        stands_there(u, b, g) && u.happened(r),
    ensures
        ({
            let (w, c) = (u.start(r), g.read(u.start(r), r.args).call);
            &&& c.z == g.z && c.chip == g.chip && c.xs.len() == 5 && g.z.dim == g.s.dim
            &&& c.xs[2] == (g.x.pages)(w) && c.xs[3] == (g.x.lens)(w) && c.xs[4] == (g.x.starts)(w)
        }),
{
    reveal(stands_there);
    reveal(calls_so);
}

/// The program's own tables say for an item what the call's say: how many positions its request
/// had, and from which one on the item sees them.
proof fn lemma_seen_from(
    u: Lowered,
    b: int,
    g: AttentionAt,
    r: ProgramLaunch,
    (i, half): (int, int),
)
    requires
        0 <= half < 2 && stands_there(u, b, g) && arrays_there(u, g) && tables_said(u, g),
        u.happened(r) && u.item(r, i) && sums_old(g.s),
    ensures
        ({
            let (w, q, x) = (u.start(r), g.whose(u.start(r), i), g.s.rows(half));
            let (y, from) = (g.read(w, r.args), g.sees_from(w, r.args, i, q));
            &&& one_set_of(y, w, x, g.before()) && y.call.chip == g.chip && x.half == half
            &&& holds_pool(u, x, g.before(), g.chip) && paged_types(x) && tables_fit(
                u,
                x,
                g.before().of,
            ) && none_behind(u, x, g.before().of)
            &&& g.before().from(x, w, g.chip, i) == from && x.from(r.m0, r.args, i, q) == from
            &&& 0 <= from <= y.had(q)
        }),
{
    let (w, x, v) = (u.start(r), g.s.rows(half), g.before());
    let (y, q) = (g.read(w, r.args), g.whose(w, i));
    assert(holds_pool(u, x, v, g.chip) && paged_types(x)) by {
        reveal(arrays_there);
    }
    lemma_fit(u, g, half);
    assert(y.call.z.page == x.page && y.call.z.dim == x.dim && x.pool.element is U16
        && x.format is Bf16 && x.powers is None && x.heads == 1 && x.head == x.dim) by {
        reveal(stands_there);
        reveal(calls_so);
    }
    lemma_call_of(u, b, g, r);
    assert(x.is_row(r.m0, r.args, i, q) && 0 <= x.from(r.m0, r.args, i, q) <= x.had(
        r.m0,
        r.args,
        q,
    )) by {
        reveal(tables_fit);
    }
    assert(x.sees(r.m0, r.args, i, q) <= x.had(r.m0, r.args, q)) by {
        reveal(none_behind);
    }
    lemma_tables(u, x, v, g.chip, r, q);
    assert(one_set_of(y, w, x, v)) by {
        reveal(one_set_of);
    }
    assert(v.had(w, g.chip, q) == y.had(q));
    assert(v.from(x, w, g.chip, i) == g.sees_from(w, r.args, i, q));
}

/// The old rows of the operand are those of the call that the item sees, and each is a number.
proof fn lemma_old_known(
    u: Lowered,
    b: int,
    g: AttentionAt,
    r: ProgramLaunch,
    (i, half): (int, int),
)
    requires
        0 <= half < 2 && stands_there(u, b, g) && arrays_there(u, g) && tables_said(u, g),
        half_there(u, b, g, half) && u.rd.codecs == u.sem.codecs,
        u.happened(r) && u.item(r, i),
    ensures
        ({
            let (w, q) = (u.start(r), g.whose(u.start(r), i));
            let (y, from) = (g.read(w, r.args), g.sees_from(w, r.args, i, q));
            let old = g.before().old_rows(g.s.rows(half));
            &&& 0 <= from <= y.had(q) && old_rows_are(old, y, w, i, q, half, from)
            &&& forall|j: int, e: int|
                from <= j < y.had(q) && 0 <= e < y.call.z.dim ==> (#[trigger] y.member(
                    w,
                    q,
                    half,
                    j,
                    e,
                )) is Real
        }),
{
    reveal(ReadAfterStore::member);
    let (w, x, v) = (u.start(r), g.s.rows(half), g.before());
    let (y, q) = (g.read(w, r.args), g.whose(w, i));
    let (old, from) = (v.old_rows(x), g.sees_from(w, r.args, i, q));
    assert(sums_old(g.s)) by {
        reveal(half_there);
    }
    lemma_seen_from(u, b, g, r, (i, half));
    lemma_old_rows_are(y, w, x, v, i);
    let p = g.operand(half).0;
    assert(p < u.k.inputs.len() && shows_pool(u.k.inputs[p as int], u.rd, x)) by {
        reveal(half_there);
        reveal(goes_on_with);
    }
    assert(x.powers is None) by {
        reveal(stands_there);
    }
    lemma_port_lists(u, p, x, v, g.chip);
    let l = old(w, g.chip, i);
    assert(is_list(Element::Bf16, l)) by {
        reveal(one_set_of);
        reveal(Lowered::port_lists);
    }
    assert(l == members_from(y, w, (q, half), (from, y.had(q)))) by {
        reveal(old_rows_are);
    }
    lemma_members_known(y, w, (q, half), (from, y.had(q)));
}

/// **A listed position before those that the item sees is a number too**, by what the unit's
/// promise asks of the item.
proof fn lemma_before_known(
    u: Lowered,
    b: int,
    g: AttentionAt,
    r: ProgramLaunch,
    (i, half): (int, int),
    (j, e): (int, int),
)
    requires
        0 <= half < 2 && 0 <= b < u.k.body.len(),
        stands_there(u, b, g) && arrays_there(u, g) && tables_said(u, g),
        half_there(u, b, g, half) && u.rd.codecs == u.sem.codecs,
        u.happened(r) && u.item(r, i) && u.sources_known(r, i, b),
        ({
            let (w, q) = (u.start(r), g.whose(u.start(r), i));
            0 <= j < g.sees_from(w, r.args, i, q) && 0 <= e < g.read(w, r.args).call.z.dim
        }),
    ensures
        ({
            let (w, q) = (u.start(r), g.whose(u.start(r), i));
            g.read(w, r.args).member(w, q, half, j, e) is Real
        }),
{
    reveal(ReadAfterStore::member);
    let (w, x, v) = (u.start(r), g.s.rows(half), g.before());
    let (y, q, p) = (g.read(w, r.args), g.whose(w, i), g.operand(half).0);
    assert(sums_old(g.s)) by {
        reveal(half_there);
    }
    lemma_seen_from(u, b, g, r, (i, half));
    assert(p < u.k.inputs.len() && pool_view(u.k.inputs[p as int], u.rd, x) && goes_on_from(
        u.k,
        p as int,
    )) by {
        reveal(half_there);
        reveal(goes_on_with);
        reveal(goes_on_from);
        assert(u.k.body[b].args[half + 1] is Extended);
    }
    assert(numbers_before_first(u.sem.codecs, u.k, u.unit(r), i)) by {
        reveal(Lowered::sources_known);
        reveal(Lowered::request_known);
        assert(rows_with(u.k, u.unit(r), i, i)) by {
            reveal(rows_with);
        }
    }
    assert(y.call.z.dim == x.dim) by {
        reveal(one_set_of);
    }
    lemma_before_the_window(u, p, x, v, g.chip, r, (i, j, e));
    lemma_one_old(y, w, x, v, (q, j, e));
}

/// The sizes of the call are those of the tables and of the pool.
proof fn lemma_sizes(u: Lowered, b: int, g: AttentionAt)
    requires
        stands_there(u, b, g) && tables_said(u, g),
    ensures
        ({
            let z = g.z;
            &&& z.requests == g.t.requests && z.listed == g.t.listed && z.page == g.t.page
            &&& z.pages == g.s.pages && z.rows == g.store.at.rows && z.dim == g.s.dim
        }),
        0 <= g.chip < u.p.chips && g.store.chip == g.chip,
        0 < g.t.requests < u64::MAX && 0 < g.t.page,
{
    reveal(stands_there);
    reveal(tables_said);
}

/// **The call of the text reads the pool that the store left.**
proof fn lemma_text_reads(u: Lowered, b: int, g: AttentionAt, call: PinnedCall)
    requires
        text_there(u, b, g, call),
    ensures
        reads_there(u, b, g),
{
    reveal(text_there);
    assert forall|w: RunStart, args: Args| w.exact implies calls_so(g, w) && (#[trigger] g.read(
        w,
        args,
    )).reads(w, g.x.pool) by {
        lemma_call_stands(call, g.words, g.x, u.nodes[b].m, w, g.chip);
        reveal(calls_so);
    }
    reveal(reads_there);
}

/// The slots are asked on every chip of the run, which all have the one table.
pub(crate) proof fn lemma_store_everywhere(u: Lowered, g: AttentionAt, r: ProgramLaunch)
    requires
        tables_said(u, g) && u.happened(r),
    ensures
        ({
            let (w, y) = (u.start(r), g.read(u.start(r), r.args));
            slots_asked_everywhere((y.from.slots)(w), w.chips, y.t.shape[0] * y.t.shape[1])
        }),
{
    let (w, run) = (u.start(r), (r.args, r.m0, true, r.own));
    lemma_launch(u, g, r);
    assert(table_lies(u.p, u.k, g.store) && slots_said(u.k, g.store.at) && launch_fits(
        u.k,
        g.store.at,
    )) by {
        reveal(tables_said);
    }
    lemma_table_asked_everywhere(u.p, u.rd, u.k, g.store, run);
    assert(w.chips == u.p.chips) by {
        reveal(world);
    }
}

/// **A call that reads what the step's store left stands behind that store.**
proof fn lemma_reads_stand(u: Lowered, b: int, g: AttentionAt)
    requires
        reads_there(u, b, g) && arrays_there(u, g) && tables_said(u, g),
    ensures
        stands_there(u, b, g),
{
    assert forall|r: ProgramLaunch| #[trigger] u.happened(r) implies calls_so(g, u.start(r))
        && stands_behind(g.read(u.start(r), r.args), u.start(r), g.x.pool) by {
        let (w, m, args) = (u.start(r), r.m0, r.args);
        lemma_launch(u, g, r);
        lemma_tables_are(u, g, r);
        assert(w.exact) by {
            reveal(world);
        }
        assert(calls_so(g, w) && stores(g.store.at.t, g.store.at.rows, g.store.kept, g.x.pool)
            && g.read(w, args).reads(w, g.x.pool)) by {
            reveal(reads_there);
        }
        assert(g.z.requests == g.t.requests && g.z.listed == g.t.listed && g.z.page == g.t.page
            && g.z.pages == g.s.pages && g.z.rows == g.store.at.rows && 0 <= g.chip < u.p.chips
            && g.store.chip == g.chip) by {
            reveal(reads_there);
            reveal(tables_said);
        }
        lemma_tables_right(g, w, m, args);
        lemma_store_right(u, g, r);
        lemma_store_everywhere(u, g, r);
        assert(g.read(w, args).call.chip == g.chip) by {
            reveal(calls_so);
        }
        reveal(stands_behind);
    }
    reveal(reads_there);
    reveal(stands_there);
}

/// **And its rows are the operator's exact values.**
proof fn lemma_text_answers(u: Lowered, b: int, g: AttentionAt, call: PinnedCall)
    requires
        text_there(u, b, g, call) && stands_there(u, b, g) && u.rd.codecs == u.sem.codecs,
    ensures
        answers_there::<Attend>(u, b, g),
{
    assert forall|r: ProgramLaunch, i: int, q: int|
        #![trigger u.happened(r), g.read(u.start(r), r.args).call.is_row_of(i, q)]
        ({
            let (w, y) = (u.start(r), g.read(u.start(r), r.args));
            u.happened(r) && y.call.is_row_of(i, q) && q < y.served && is_row(
                (g.x.queries)(w),
                g.chip,
                i,
            ) && y.call.request_whole(w, q)
        }) implies ({
        let (w, y) = (u.start(r), g.read(u.start(r), r.args));
        let out = (u.nodes[b].m)(w);
        let from = g.sees_from(w, r.args, i, q);
        attention_exact(g.words, taken_from(y, w, g.x.queries, (i, q), from)) matches Some(v)
            ==> is_row(out, g.chip, i) && row_of(out, g.chip, i) == v
    }) by {
        let (w, y) = (u.start(r), g.read(u.start(r), r.args));
        assert(stands_behind(y, w, g.x.pool) && y.call.chip == g.chip) by {
            reveal(stands_there);
            reveal(calls_so);
        }
        assert(w.exact && w.chips == u.p.chips) by {
            reveal(world);
        }
        lemma_decoded(u.p, u.rd, launch_of(u.k), (r.args, r.m0), true, r.own);
        assert(kernel_attends(w, call) && is_listed_with(call.kernel(), y.call.z.dim) && 0 <= g.chip
            < w.chips && calls_for(call, g.words, g.x, u.nodes[b].m) && y.call == the_call(
            call,
            g.x,
            w,
            g.chip,
        )) by {
            reveal(text_there);
        }
        lemma_call_stands(call, g.words, g.x, u.nodes[b].m, w, g.chip);
        lemma_row_attended(y, w, g.x.pool, call, g.words, (g.x.queries, u.nodes[b].m), (i, q));
        assert(g.sees_from(w, r.args, i, q) == 0) by {
            reveal(text_there);
        }
        lemma_taken_from_first(y, w, g.x.queries, (i, q));
    }
    reveal(answers_there);
}

/// **The call stands behind the step's own store**, and row `i` is one of its request there.
proof fn lemma_stands(u: Lowered, b: int, g: AttentionAt, r: ProgramLaunch, i: int)
    requires
        stands_there(u, b, g) && arrays_there(u, g) && tables_said(u, g),
        u.happened(r) && u.item(r, i),
    ensures
        ({
            let (w, q) = (u.start(r), g.whose(u.start(r), i));
            let y = g.read(w, r.args);
            &&& stands_behind(y, w, g.x.pool) && y.call.is_row_of(i, q) && 0 <= q < y.served
            &&& y.call.z == g.z && y.call.chip == g.chip
            &&& 0 <= y.had(q) && y.call.start(q) == g.before().first(g.chip)(w, i)
            &&& y.call.start(q) == g.t.first(r.m0, r.args, q)->0
            &&& y.call.start(q + 1) == g.t.first(r.m0, r.args, q + 1)->0
        }),
{
    let w = u.start(r);
    assert(calls_so(g, w) && stands_behind(g.read(w, r.args), w, g.x.pool)) by {
        reveal(stands_there);
    }
    lemma_launch(u, g, r);
    lemma_tables_are(u, g, r);
    lemma_whose(u, g, r, i);
    lemma_sizes(u, b, g);
    lemma_call_of(u, b, g, r);
    lemma_starts(g, w, r.m0, r.args, g.whose(w, i));
}

/// Request `q` in the call's tables.
pub(crate) proof fn lemma_starts(g: AttentionAt, w: RunStart, m: Mem, args: Args, q: int)
    requires
        tables_are(g, w, m, args) && launch_right(g, m, args) && 0 <= q < g.t.requests,
        calls_so(g, w),
        g.z.requests == g.t.requests,
    ensures
        ({
            let y = g.read(w, args);
            &&& y.call.start(q) == g.t.first(m, args, q)->0
            &&& y.call.start(q + 1) == g.t.first(m, args, q + 1)->0
            &&& y.had(q) == g.t.had(m, args, q)
        }),
{
    reveal(tables_are);
    reveal(calls_so);
}

/// One key or value that the request had is a number, whether the item sees it or not.
proof fn lemma_old_member_known(
    u: Lowered,
    b: int,
    g: AttentionAt,
    r: ProgramLaunch,
    (i, half): (int, int),
    (j, e): (int, int),
)
    requires
        0 <= b < u.k.body.len() && stands_there(u, b, g) && arrays_there(u, g) && tables_said(u, g),
        half_there(u, b, g, half) && u.rd.codecs == u.sem.codecs,
        u.happened(r) && u.item(r, i) && u.sources_known(r, i, b) && 0 <= half < 2,
        ({
            let y = g.read(u.start(r), r.args);
            0 <= j < y.had(g.whose(u.start(r), i)) && 0 <= e < y.call.z.dim
        }),
    ensures
        g.read(u.start(r), r.args).member(u.start(r), g.whose(u.start(r), i), half, j, e) is Real,
{
    reveal(ReadAfterStore::member);
    let (w, q) = (u.start(r), g.whose(u.start(r), i));
    if j < g.sees_from(w, r.args, i, q) {
        lemma_before_known(u, b, g, r, (i, half), (j, e));
    } else {
        lemma_old_known(u, b, g, r, (i, half));
    }
}

/// One key or value of the request, an old one or one of this step, is a number.
proof fn lemma_member_known(
    u: Lowered,
    b: int,
    g: AttentionAt,
    r: ProgramLaunch,
    (i, half): (int, int),
    (j, e): (int, int),
)
    requires
        0 <= b < u.k.body.len() && stands_there(u, b, g) && arrays_there(u, g) && tables_said(u, g),
        half_there(u, b, g, 0) && half_there(u, b, g, half) && u.rd.codecs == u.sem.codecs,
        u.happened(r) && u.item(r, i) && u.sources_known(r, i, b) && 0 <= half < 2,
        ({
            let (w, q) = (u.start(r), g.whose(u.start(r), i));
            let y = g.read(w, r.args);
            0 <= j < y.call.len(q) && 0 <= e < y.call.z.dim
        }),
    ensures
        ({
            let (w, q) = (u.start(r), g.whose(u.start(r), i));
            g.read(w, r.args).member(w, q, half, j, e) is Real
        }),
{
    reveal(ReadAfterStore::member);
    let (w, q) = (u.start(r), g.whose(u.start(r), i));
    let y = g.read(w, r.args);
    if j < y.had(q) {
        lemma_old_member_known(u, b, g, r, (i, half), (j, e));
    } else {
        lemma_stands(u, b, g, r, i);
        lemma_tables_are(u, g, r);
        let h = y.call.start(q) + (j - y.had(q));
        assert(y.call.is_row_of(h, q));
        lemma_own_real(u, b, g, r, (i, half), h, e);
    }
}

/// **One run and one item**: what the call and the store rest on, and that the request is whole.
proof fn lemma_behind(u: Lowered, b: int, g: AttentionAt, r: ProgramLaunch, i: int)
    requires
        0 <= b < u.k.body.len() && stands_there(u, b, g) && arrays_there(u, g) && tables_said(u, g),
        half_there(u, b, g, 0) && half_there(u, b, g, 1) && u.rd.codecs == u.sem.codecs,
        u.happened(r) && u.item(r, i) && u.sources_known(r, i, b),
    ensures
        ({
            let (w, q) = (u.start(r), g.whose(u.start(r), i));
            let y = g.read(w, r.args);
            &&& stands_behind(y, w, g.x.pool) && y.call.is_row_of(i, q) && 0 <= q < y.served
            &&& 0 <= y.had(q) && y.call.request_whole(w, q)
            &&& y.call.start(q) == g.before().first(g.chip)(w, i)
        }),
{
    reveal(ReadAfterStore::member);
    let (w, q) = (u.start(r), g.whose(u.start(r), i));
    let y = g.read(w, r.args);
    lemma_stands(u, b, g, r, i);
    lemma_reads_as_extended(y, w, g.x.pool);
    assert forall|half: int, j: int, e: int|
        0 <= half < 2 && 0 <= j < y.call.len(q) && 0 <= e < y.call.z.dim implies (
    #[trigger] y.call.kept(w, q, half, j, e)) is Real by {
        assert(y.call.kept(w, q, half, j, e) == y.member(w, q, half, j, e)) by {
            reveal(stands_behind);
            reveal(ReadAfterStore::reads_as_extended);
        }
        assert(half_there(u, b, g, half));
        lemma_member_known(u, b, g, r, (i, half), (j, e));
    }
    reveal(PagedCall::request_whole);
}

/// A number of a row of this step is the member of the request at the row's position.
proof fn lemma_own_real(
    u: Lowered,
    b: int,
    g: AttentionAt,
    r: ProgramLaunch,
    (i, half): (int, int),
    h: int,
    e: int,
)
    requires
        0 <= b < u.k.body.len() && tables_said(u, g) && stands_there(u, b, g) && u.happened(r),
        half_there(u, b, g, 0) && half_there(u, b, g, half) && 0 <= half < 2,
        tables_are(g, u.start(r), r.m0, r.args),
        u.item(r, i) && u.sources_known(r, i, b),
        0 <= e < g.z.dim,
        ({
            let q = g.whose(u.start(r), i);
            &&& g.t.first(r.m0, r.args, q)->0 <= h < g.t.first(r.m0, r.args, q + 1)->0
            &&& g.read(u.start(r), r.args).call.start(q) == g.t.first(r.m0, r.args, q)->0
            &&& g.read(u.start(r), r.args).had(q) >= 0
            &&& g.read(u.start(r), r.args).call.is_row_of(h, q)
        }),
    ensures
        ({
            let (w, q) = (u.start(r), g.whose(u.start(r), i));
            let y = g.read(w, r.args);
            let new = (u.nodes[g.operand(half).1 as int].m)(w);
            &&& cell(new, g.chip, h, e) is Real && new.ty.shape[1] == y.call.z.dim
            &&& y.member(w, q, half, y.had(q) + (h - y.call.start(q)), e) == cell(new, g.chip, h, e)
        }),
{
    reveal(ReadAfterStore::member);
    reveal(reads_back);
    let (w, q) = (u.start(r), g.whose(u.start(r), i));
    let y = g.read(w, r.args);
    let m = u.nodes[g.operand(half).1 as int].m;
    lemma_own_known(u, b, g, r, (i, half));
    assert(is_row(m(w), g.chip, h));
    assert(m(w).ty == (Ty { element: Element::Bf16, shape: seq![g.store.at.rows, g.s.dim] })
        && reads_back(w, m, g.bits(half), (g.chip, h))) by {
        reveal(half_there);
        reveal(goes_on_with);
        reveal(typed_as);
    }
    lemma_call_of(u, b, g, r);
    assert(cell(m(w), g.chip, h, e) is Real) by {
        reveal(is_row);
    }
    lemma_own_member(y, w, m, (q, half), h, e);
}

/// They are as many numbers a row as the call reads, and the bits of the store's half.
proof fn lemma_new_typed(u: Lowered, b: int, g: AttentionAt, half: int, w: RunStart)
    requires
        stands_there(u, b, g) && half_there(u, b, g, half),
    ensures
        ({
            let m = u.nodes[g.operand(half).1 as int].m;
            m(w).ty.shape[1] == g.z.dim
        }),
{
    reveal(half_there);
    reveal(goes_on_with);
    reveal(typed_as);
    reveal(stands_there);
}

/// The rows of this step that a list goes on with: numbers, in the store's own half.
proof fn lemma_new_known(
    u: Lowered,
    b: int,
    g: AttentionAt,
    r: ProgramLaunch,
    (i, half): (int, int),
)
    requires
        0 <= half < 2 && 0 <= b < u.k.body.len(),
        stands_there(u, b, g) && arrays_there(u, g) && tables_said(u, g),
        half_there(u, b, g, 0) && half_there(u, b, g, 1),
        u.happened(r) && u.item(r, i) && u.sources_known(r, i, b),
    ensures
        ({
            let (w, q) = (u.start(r), g.whose(u.start(r), i));
            let (y, m) = (g.read(w, r.args), u.nodes[g.operand(half).1 as int].m);
            &&& m(w).ty.shape[1] == y.call.z.dim
            &&& forall|h: int|
                y.call.start(q) <= h <= i ==> #[trigger] reads_back(w, m, g.bits(half), (g.chip, h))
            &&& forall|h: int, e: int|
                y.call.start(q) <= h <= i && 0 <= e < y.call.z.dim ==> (#[trigger] cell(
                    m(w),
                    g.chip,
                    h,
                    e,
                )) is Real
        }),
{
    reveal(reads_back);
    let (w, q) = (u.start(r), g.whose(u.start(r), i));
    let (y, m) = (g.read(w, r.args), u.nodes[g.operand(half).1 as int].m);
    lemma_stands(u, b, g, r, i);
    lemma_tables_are(u, g, r);
    lemma_sizes(u, b, g);
    assert(half_there(u, b, g, half));
    lemma_new_typed(u, b, g, half, w);
    assert forall|h: int| y.call.start(q) <= h <= i implies #[trigger] reads_back(
        w,
        m,
        g.bits(half),
        (g.chip, h),
    ) by {
        assert(y.call.is_row_of(h, q));
        reveal(half_there);
    }
    assert forall|h: int, e: int| y.call.start(q) <= h <= i && 0 <= e < y.call.z.dim implies (
    #[trigger] cell(m(w), g.chip, h, e)) is Real by {
        assert(y.call.is_row_of(h, q));
        lemma_own_real(u, b, g, r, (i, half), h, e);
    }
}

/// **The two operands that go on are the keys and the values that the call is to read.**
proof fn lemma_operand_list(
    u: Lowered,
    b: int,
    g: AttentionAt,
    r: ProgramLaunch,
    (i, half): (int, int),
)
    requires
        0 <= half < 2 && 0 <= b < u.k.body.len(),
        stands_there(u, b, g) && arrays_there(u, g) && tables_said(u, g),
        half_there(u, b, g, 0) && half_there(u, b, g, 1) && u.rd.codecs == u.sem.codecs,
        u.happened(r) && u.item(r, i) && u.sources_known(r, i, b),
    ensures
        ({
            let (w, q) = (u.start(r), g.whose(u.start(r), i));
            let (y, from) = (g.read(w, r.args), g.sees_from(w, r.args, i, q));
            gone_on(
                g.before().old_rows(g.s.rows(half)),
                u.nodes[g.operand(half).1 as int].m,
                g.before().first(g.chip),
            )(w, g.chip, i) == members_from(y, w, (q, half), (from, y.call.position(i, q) + 1))
        }),
{
    let (w, q) = (u.start(r), g.whose(u.start(r), i));
    let y = g.read(w, r.args);
    let (old, m) = (g.before().old_rows(g.s.rows(half)), u.nodes[g.operand(half).1 as int].m);
    lemma_stands(u, b, g, r, i);
    assert(half_there(u, b, g, half));
    lemma_old_known(u, b, g, r, (i, half));
    lemma_new_known(u, b, g, r, (i, half));
    lemma_call_of(u, b, g, r);
    assert(g.bits(half) == half_of(y.from, half));
    let from = g.sees_from(w, r.args, i, q);
    lemma_members_are_the_list(y, w, old, m, g.before().first(g.chip), (i, q, half), from);
}

/// Known operands whose lists are the request's rows are what the call reads.
proof fn lemma_taken(
    xs: Seq<OperandMeaning>,
    y: ReadAfterStore,
    w: RunStart,
    queries: HloMeaning,
    (i, q): (int, int),
    from: int,
)
    requires
        xs.len() == 3 && xs[0] == OperandMeaning::Rows(queries),
        xs[1] is List && xs[2] is List,
        (xs[1]->List_1)(w, y.call.chip, i) == members_from(
            y,
            w,
            (q, 0),
            (from, y.call.position(i, q) + 1),
        ),
        (xs[2]->List_1)(w, y.call.chip, i) == members_from(
            y,
            w,
            (q, 1),
            (from, y.call.position(i, q) + 1),
        ),
        all_known(xs, w, y.call.chip, i),
    ensures
        tensors_of(xs, w, y.call.chip, i) == taken_from(y, w, queries, (i, q), from),
        is_row(queries(w), y.call.chip, i),
{
    reveal(tensors_at);
    let c = y.call.chip;
    assert(tensors_at(xs[0], w, c, i) is Some && tensors_at(xs[1], w, c, i) is Some && tensors_at(
        xs[2],
        w,
        c,
        i,
    ) is Some) by {
        reveal(all_known);
    }
    reveal(tensor_of);
    assert(tensors_of(xs, w, c, i) =~= taken_from(y, w, queries, (i, q), from));
}

/// Operand `half + 1` of the node, by its half: the old rows, and the step's own behind them.
proof fn lemma_operand_of(u: Lowered, g: AttentionAt, half: int)
    requires
        0 <= half < 2,
    ensures
        g.operands(u)[half + 1] matches OperandMeaning::List(_, l) && l == gone_on(
            g.before().old_rows(g.s.rows(half)),
            u.nodes[g.operand(half).1 as int].m,
            g.before().first(g.chip),
        ),
{
    assert(half == 0 || half == 1);
}

/// The same of the node's own operand.
proof fn lemma_half_list(
    u: Lowered,
    b: int,
    g: AttentionAt,
    r: ProgramLaunch,
    (i, half): (int, int),
)
    requires
        0 <= half < 2 && 0 <= b < u.k.body.len(),
        stands_there(u, b, g) && arrays_there(u, g) && tables_said(u, g),
        half_there(u, b, g, 0) && half_there(u, b, g, 1) && u.rd.codecs == u.sem.codecs,
        u.happened(r) && u.item(r, i) && u.sources_known(r, i, b),
    ensures
        ({
            let (w, q, x) = (u.start(r), g.whose(u.start(r), i), g.operands(u)[half + 1]);
            let (y, from) = (g.read(w, r.args), g.sees_from(w, r.args, i, q));
            &&& x is List && y.call.chip == g.chip
            &&& (x->List_1)(w, g.chip, i) == members_from(
                y,
                w,
                (q, half),
                (from, y.call.position(i, q) + 1),
            )
        }),
{
    lemma_operand_of(u, g, half);
    lemma_operand_list(u, b, g, r, (i, half));
    lemma_call_of(u, b, g, r);
}

/// The node's operands to an item are what the call is to read for it, and its query is numbers.
proof fn lemma_operands_taken(u: Lowered, b: int, g: AttentionAt, r: ProgramLaunch, i: int)
    requires
        0 <= b < u.k.body.len(),
        stands_there(u, b, g) && arrays_there(u, g) && tables_said(u, g),
        half_there(u, b, g, 0) && half_there(u, b, g, 1) && u.rd.codecs == u.sem.codecs,
        u.happened(r) && u.item(r, i) && u.sources_known(r, i, b),
        all_known(g.operands(u), u.start(r), g.chip, i),
    ensures
        ({
            let (w, q) = (u.start(r), g.whose(u.start(r), i));
            &&& tensors_of(g.operands(u), w, g.chip, i) == taken_from(
                g.read(w, r.args),
                w,
                g.x.queries,
                (i, q),
                g.sees_from(w, r.args, i, q),
            )
            &&& is_row((g.x.queries)(w), g.chip, i)
        }),
{
    reveal(tensors_at);
    let (w, q, xs) = (u.start(r), g.whose(u.start(r), i), g.operands(u));
    lemma_half_list(u, b, g, r, (i, 0));
    lemma_half_list(u, b, g, r, (i, 1));
    assert(xs.len() == 3 && xs[0] == OperandMeaning::Rows(g.x.queries));
    let from = g.sees_from(w, r.args, i, q);
    lemma_taken(xs, g.read(w, r.args), w, g.x.queries, (i, q), from);
}

/// The item's row of the node's value is the operator's of the node's operands.
proof fn lemma_item_right<O: OpSpec>(u: Lowered, b: int, g: AttentionAt, r: ProgramLaunch, i: int)
    requires
        answers_there::<O>(u, b, g),
        0 <= b < u.k.body.len(),
        stands_there(u, b, g) && arrays_there(u, g) && tables_said(u, g),
        half_there(u, b, g, 0) && half_there(u, b, g, 1) && u.rd.codecs == u.sem.codecs,
        u.happened(r) && u.item(r, i) && u.sources_known(r, i, b),
    ensures
        lowers_at::<O>(g.words, g.operands(u), u.nodes[b].m, u.start(r), g.chip, i),
{
    let (w, q, xs) = (u.start(r), g.whose(u.start(r), i), g.operands(u));
    let y = g.read(w, r.args);
    reveal(lowers_at);
    if all_known(xs, w, g.chip, i) {
        lemma_behind(u, b, g, r, i);
        lemma_operands_taken(u, b, g, r, i);
        reveal(answers_there);
    }
}

/// Operand `half + 1` of the node is that list.
proof fn lemma_operand_there(u: Lowered, b: int, g: AttentionAt, half: int)
    requires
        0 <= half < 2 && 0 <= b < u.k.body.len(),
        stands_there(u, b, g) && arrays_there(u, g) && tables_said(u, g) && half_there(
            u,
            b,
            g,
            half,
        ),
        u.rd.codecs == u.sem.codecs,
    ensures
        u.operand_is(b, half + 1, g.operands(u)[half + 1]),
{
    let (x, v, own) = (g.s.rows(half), g.before(), g.operand(half));
    reveal(half_there);
    reveal(goes_on_with);
    assert(holds_pool(u, x, v, g.chip) && paged_types(x)) by {
        reveal(arrays_there);
    }
    assert(x.format == Element::Bf16 && x.powers is None && u.nodes[b].chip == g.chip) by {
        reveal(stands_there);
    }
    lemma_fit(u, g, half);
    lemma_port_lists(u, own.0, x, v, g.chip);
    lemma_counts_all(u, own.0, own.2, x, v, g.chip);
    assert forall|w: RunStart|
        (#[trigger] (u.nodes[own.1 as int].m)(w)).ty.element == Element::Bf16 by {
        reveal(typed_as);
    }
    lemma_extended_operand(u, b, half + 1, own, Element::Bf16, v.old_rows(x), v.first(g.chip));
}

/// **An attention node behind the step's own store owes nothing**, whichever attention `O` it is.
pub(crate) proof fn lemma_behind_owes<O: OpSpec>(u: Lowered, b: int, g: AttentionAt, rows: int)
    requires
        0 <= b < u.k.body.len() && u.k.body[b].args.len() == 3,
        is_operator::<O>(u.sem, u.k.body[b].op, g.words) && u.node_shaped(b, rows),
        u.rd.codecs == u.sem.codecs,
        u.operand_is(b, 0, OperandMeaning::Rows(g.x.queries)),
        stands_there(u, b, g) && answers_there::<O>(u, b, g) && arrays_there(u, g) && tables_said(
            u,
            g,
        ),
        half_there(u, b, g, 0) && half_there(u, b, g, 1),
    ensures
        u.node_owed(b),
{
    let xs = g.operands(u);
    assert(u.nodes[b].chip == g.chip) by {
        reveal(stands_there);
    }
    assert(lowers_in_runs::<O>(u, b, g.words, xs)) by {
        reveal(lowers_in_runs);
        assert forall|r: ProgramLaunch, i: int|
            u.happened(r) && u.item(r, i) && u.sources_known(r, i, b) && u.nodes_known(
                r,
                i,
                b,
            ) implies #[trigger] lowers_at::<O>(
            g.words,
            xs,
            u.nodes[b].m,
            u.start(r),
            u.nodes[b].chip,
            i,
        ) by {
            lemma_item_right::<O>(u, b, g, r, i);
        }
    }
    lemma_operand_there(u, b, g, 0);
    lemma_operand_there(u, b, g, 1);
    assert forall|a: int| 0 <= a < xs.len() implies #[trigger] u.operand_is(b, a, xs[a]) by {
        assert(a == 0 || a == 1 || a == 2);
    }
    lemma_node_in_runs::<O>(u, b, g.words, rows, xs);
}

/// **A call that reads what the step's store left and answers with the operator `O` is a node
/// that owes nothing.**
pub(crate) proof fn lemma_reading_owes<O: OpSpec>(u: Lowered, b: int, g: AttentionAt, rows: int)
    requires
        0 <= b < u.k.body.len() && u.k.body[b].args.len() == 3,
        is_operator::<O>(u.sem, u.k.body[b].op, g.words) && u.node_shaped(b, rows),
        u.rd.codecs == u.sem.codecs,
        u.operand_is(b, 0, OperandMeaning::Rows(g.x.queries)),
        reads_there(u, b, g) && arrays_there(u, g) && tables_said(u, g),
        stands_there(u, b, g) ==> answers_there::<O>(u, b, g),
        half_there(u, b, g, 0) && half_there(u, b, g, 1),
    ensures
        u.node_owed(b),
{
    lemma_reads_stand(u, b, g);
    lemma_behind_owes::<O>(u, b, g, rows);
}

/// **The attention that the text has behind the step's own store**, by the kernel that reads.
pub(crate) proof fn lemma_attention_owes(
    u: Lowered,
    b: int,
    g: AttentionAt,
    call: PinnedCall,
    rows: int,
)
    requires
        0 <= b < u.k.body.len() && u.k.body[b].args.len() == 3,
        is_operator::<Attend>(u.sem, u.k.body[b].op, g.words) && u.node_shaped(b, rows),
        u.rd.codecs == u.sem.codecs,
        u.operand_is(b, 0, OperandMeaning::Rows(g.x.queries)),
        text_there(u, b, g, call) && arrays_there(u, g) && tables_said(u, g),
        half_there(u, b, g, 0) && half_there(u, b, g, 1),
    ensures
        u.node_owed(b),
{
    lemma_text_reads(u, b, g, call);
    if stands_there(u, b, g) {
        lemma_text_answers(u, b, g, call);
    }
    lemma_reading_owes::<Attend>(u, b, g, rows);
}

} // verus!
