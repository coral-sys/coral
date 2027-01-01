//! **An attention with key heads, a window and a scale of its own whose kernel stores the step's
//! rows itself** ([`LoweringNote::StoredWindowed`]): its note ([`StoredWindowedNote`]), and the
//! check that the call which it names is the contract's node (`check_stored_windowed`).
//!
//! The text has no store of its own there, so the proof imagines one, as [`super::storing`] does:
//! of the rows as the kernel left them, over the pool as it came in. And a contract knows a key as
//! one row of numbers, so that store is looked at as one into a pool with a single key head, as
//! [`super::windowed`] does ([`crate::proofs::one_head`]). The node's proof is then the one of
//! [`super::node`]; what the call answers with is `lemma_stored_answers`.
//!
//! The step's tables and slots are found by `find_step`, one finding for this node and for the
//! pool that comes back. Where the rows see through a window, what the contract says of it is held
//! here against the port of the keys, as for the kernel that only reads.
#![allow(
    non_shorthand_field_patterns,
    reason = "the verus! macro writes a field pattern `x` out as `x: x`"
)]
use super::super::asked::{No, UNLISTED};
use super::super::held::*;
#[cfg(verus_keep_ghost)]
use super::super::held::node_right; // the contract's own word of that name is another
use super::super::nodes::{check_head, check_operand};
use super::super::note::{LoweringNote, ModuleValues};
#[cfg(verus_keep_ghost)]
use super::super::noted::*;
use super::super::paged::{window::check_window, PagedSeen};
#[cfg(verus_keep_ghost)]
use super::super::pool::itself::StoringVals;
#[cfg(verus_keep_ghost)]
use super::super::pool::{
    called::{given_in, halves_left},
    called_windowed::*,
    step::{is_step_of, lemma_step_found, step_found},
};
use super::super::pool::step::{find_step, StepSeen};
#[cfg(verus_keep_ghost)]
use super::super::unit::{kernels_keep, SeenAs, ValueSeen};
use super::step::{check_step, Front};
#[cfg(verus_keep_ghost)]
use super::{
    lemma_arrays_lie,
    node::*,
    sees_so,
    storing::{lemma_same_array, lemma_taken_lies},
    tables::*,
    windowed::lemma_array_as_one,
};
use super::{check_goes_on, window_seen};
use crate::calls::believed::sighted::sight;
#[cfg(verus_keep_ghost)]
use crate::calls::believed::sighted::sight_of;
use crate::calls::PinnedCall;
use crate::emit::OperatorInput;
use crate::ir::{Element, Val};
#[cfg(verus_keep_ghost)]
use crate::ir::float_format;
#[cfg(verus_keep_ghost)]
use crate::meaning::{border::*, means, ops::*, unit::*, wire::*, RunStart};
#[cfg(verus_keep_ghost)]
use crate::meaning::HloMeaning;
use crate::proofs::operators::ProvedOperator;
#[cfg(verus_keep_ghost)]
use crate::proofs::{
    attended::*,
    attention::*,
    attention_stores::*,
    attention_windowed_stores::*,
    compose::*,
    member_list::reads_back,
    one_head::*,
    operators::lemma_is_operator,
    rows::*,
    store::*,
    stored::*,
    storing_reads::{lemma_own_left, own_left},
    windowed_behind::*,
    windowed_stores::*,
    windowed_storing::*,
};
#[cfg(verus_keep_ghost)]
use crate::proofs::storing_call::StoringArrays;
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::op::{attr_words, OpSpec};
#[cfg(verus_keep_ghost)]
use coral_op_dense::attention_scaled::{attention_scaled_exact, AttendScaled};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::{kernel_contract::*, memory::*};
use coral_spec::execution::memory::Affine;
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::mul::{lemma_mul_basics, lemma_mul_strictly_positive};
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- The note
/// `value` is the attention of each row of `queries` over the pool `left`, and `left` is `pool`
/// with the step's `keys` and `values` stored, both by the one pinned kernel `call`, with the
/// window and the scale that the signed list has beside its digest. The pool goes in and comes back
/// as it lies, `[pages, page, 2, key heads, dim]`. The kernel finds each row's place by the three
/// tables and is given no slots.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct StoredWindowedNote {
    /// The operator's nine words.
    pub words: Vec<u64>,
    /// The kernel.
    pub call: PinnedCall,
    /// The rows that ask.
    pub queries: Val,
    /// Each row's key, in floats, all key heads.
    pub keys: Val,
    /// Each row's value, in floats, all key heads.
    pub values: Val,
    /// The pool as it was before the step.
    pub pool: Val,
    /// Each request's pages.
    pub pages: Val,
    /// Each request's length, the step's rows counted.
    pub lens: Val,
    /// Each request's first row.
    pub starts: Val,
    /// The table of the launch's slots, whole, an input of the program. **The kernel is not given
    /// it, and the note says nothing of it** but that it is a value.
    pub slots: Val,
    /// The rows that came back.
    pub value: Val,
    /// The pool that came back.
    pub left: Val,
}

impl StoredWindowedNote {
    /// What the note names, as the check of the pool reads it of every storing kernel.
    pub(crate) open spec fn vals(self) -> StoringVals {
        StoringVals {
            queries: self.queries,
            keys: self.keys,
            values: self.values,
            pool: self.pool,
            pages: self.pages,
            lens: self.lens,
            starts: self.starts,
            slots: self.slots,
            value: self.value,
            left: self.left,
        }
    }

    /// The note is true of a module with these values.
    pub(crate) open spec fn holds(self, b: ModuleValues) -> bool {
        let call = self.call;
        &&& b.has(self.queries) && b.has(self.keys) && b.has(self.values) && b.has(self.pool)
            && b.has(self.pages) && b.has(self.lens) && b.has(self.starts) && b.has(self.slots)
            && b.has(self.value) && b.has(self.left)
        &&& b.ty(self.queries) == rows_of(call) && b.ty(self.value) == rows_of(call)
        &&& b.ty(self.keys) == heads_of_rows(call) && b.ty(self.values) == heads_of_rows(call)
        &&& b.ty(self.pool) == call.inputs@[3].spec() && b.ty(self.left) == call.inputs@[3].spec()
        &&& stores_windowed(
            call,
            attr_words(self.words@),
            StoringArrays {
                queries: (b.m)(self.queries),
                keys: (b.m)(self.keys),
                values: (b.m)(self.values),
                pool: (b.m)(self.pool),
                pages: (b.m)(self.pages),
                lens: (b.m)(self.lens),
                starts: (b.m)(self.starts),
            },
            ((b.m)(self.value), (b.m)(self.left)),
        )
    }

    /// What it takes for granted of the kernel, in the runs that read bytes as `rd` does. Both
    /// readings ask the first: what a step leaves in the pool is said without numbers.
    pub(crate) open spec fn asks(self, rd: ByteReading) -> bool {
        &&& forall|w: RunStart|
            w.kernels == rd.kernels && w.decode == decoded_by(rd)
                ==> #[trigger] kernel_stores_windowed(w, self.call)
        &&& forall|w: RunStart|
            w.kernels == rd.kernels && w.decode == decoded_by(rd)
                ==> #[trigger] kernel_attends_windowed_behind(w, self.call)
    }
}

// ---------------------------------------------------------------- What is found
/// **What the check has found of the module and of the contract**, for the proof.
#[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "read by proofs alone"))]
ghost struct StoredStep {
    /// The note.
    n: StoredWindowedNote,
    /// The module's values.
    f: ModuleValues,
    /// The step's tables and slots.
    step: StepSeen,
    /// The pool and the tables again, for the ports.
    s: PagedSeen,
    /// The two operands.
    halves: ((nat, nat, Affine), (nat, nat, Affine)),
    /// The chip.
    chip: int,
}

impl StoredStep {
    /// The note.
    spec fn note(self) -> LoweringNote {
        LoweringNote::StoredWindowed(self.n)
    }

    /// What the kernel is given.
    spec fn x(self) -> StoringArrays {
        given_in(self.note(), self.f).1
    }

    /// **The store that is imagined**: of the rows as the kernel left them.
    spec fn store(self) -> PoolStore {
        self.step.store(self.f, (0, self.chip), halves_left(self.note(), self.f, self.chip))
    }

    /// The pool that it leaves.
    spec fn left(self) -> HloMeaning {
        own_left(self.step.pool_ty(), self.step.rows, self.store().kept)
    }

    /// The call in one run, as a read of that pool, by its key heads.
    spec fn behind(self, w: RunStart, args: Args) -> WindowedBehind {
        WindowedBehind {
            x: storing_in(self.n.call, self.x(), w, self.chip).behind(w, self.n.call.kernel()),
            y: left_read((self.n.call, self.x()), self.step, self.store(), (w, args)),
        }
    }

    /// The store looked at as one into a pool with one key head.
    spec fn one_store(self) -> PoolStore {
        let (s, t) = (self.store(), self.step.pool_ty());
        PoolStore {
            at: StoredRows { t: as_one_head(t), ..s.at },
            kept: kept_as_one(t, s.kept),
            ..s
        }
    }

    /// As the proof of a node takes it.
    spec fn at(self) -> AttentionAt {
        let (t, x, call) = (self.step.pool_ty(), self.x(), self.n.call);
        AttentionAt {
            z: PagedSizes { dim: self.step.dim as int, ..storing_sizes(call) },
            calls: |w: RunStart|
                one_view(
                    storing_in(call, x, w, self.chip).behind(w, call.kernel()),
                    t,
                    self.left(),
                    w,
                ),
            words: attr_words(self.n.words@),
            x: AttentionArrays {
                queries: x.queries,
                pool: means::reshape(self.left(), as_one_head(t)),
                pages: x.pages,
                lens: x.lens,
                starts: x.starts,
            },
            chip: self.chip,
            s: self.s,
            t: self.step.t,
            store: self.one_store(),
            keys: self.halves.0,
            values: self.halves.1,
        }
    }
}

/// The pool and the tables of the step, as the ports of the two operands are asked for them: a
/// contract knows a key as one head.
spec fn ports_of(x: StepSeen, s: PagedSeen) -> bool {
    s == PagedSeen {
        pool: x.pool.at,
        format: Element::Bf16,
        powers: None,
        table: x.t.table,
        lens: x.t.lens,
        starts: x.t.starts,
        rows: x.t.rows,
        served: x.t.served,
        requests: x.t.requests,
        listed: x.t.listed,
        pages: x.many,
        page: x.t.page,
        dim: x.dim,
        heads: 1,
        head: x.dim,
        line: None,
        window: s.window,
    }
}

/// Where a row sees through a window, the contract's facts say from where, of a step's launch.
#[verifier::opaque]
spec fn window_told(facts: Seq<MemAssert>, x: StepSeen, s: PagedSeen) -> bool {
    forall|m: Mem, args: Args| #[trigger]
        ints_hold(facts, m, args) && x.t.has_numbers(args) && x.t.live(args) <= x.rows && x.t.on(
            args,
        ) <= x.t.requests ==> window_right(s, x.t, m, args)
}

/// **The text has the storing kernel's call there, with the step's tables**: node `b` is its rows,
/// and the kernel keeps to what is believed of it.
#[verifier::opaque]
spec fn stored_there(u: Lowered, b: int, g: StoredStep) -> bool {
    &&& g.note().holds(g.f) && g.note().asks(u.rd) && is_step_of(g.step, g.note())
    &&& u.nodes[b].m == (g.f.m)(g.n.value)
    &&& u.nodes[b].chip == g.chip && 0 <= g.chip < u.p.chips
    &&& step_found(u.p, u.k, g.f, g.step, g.chip) && ports_of(g.step, g.s)
    &&& sight_of(g.n.call.kernel()) matches Some(own) && sees_so(g.s.window, own.window)
    &&& window_told(u.k.events[0].int_pre, g.step, g.s)
}

/// Operand `half + 1` goes on with the rows that the kernel is given.
spec fn half_given(u: Lowered, b: int, g: StoredStep, half: int) -> bool {
    let own = if half == 0 {
        g.halves.0
    } else {
        g.halves.1
    };
    &&& goes_on_with(u, b, own, (g.s, half), (g.step.rows, g.chip))
    &&& u.nodes[own.1 as int].m == new_rows(g.x(), half)
}

// ---------------------------------------------------------------- The store that is imagined
/// The step is the kernel's by its sizes, its pool is one, and the store that is imagined leaves
/// it.
proof fn lemma_stored_sized(u: Lowered, b: int, g: StoredStep)
    requires
        stored_there(u, b, g),
    ensures
        ({
            let (t, z, x) = (g.step.pool_ty(), storing_sizes(g.n.call), g.step);
            &&& is_pool(t) && t.element is U16 && t == g.n.call.inputs@[3].spec()
            &&& typed_as(g.store().kept.pool, t) && typed_as(g.left(), t)
            &&& stores(t, x.rows, g.store().kept, g.left())
            &&& x.rows == z.rows && x.many == z.pages && x.t.page == z.page && x.head == z.dim
            &&& x.t.requests == z.requests && x.t.listed == z.listed && x.dim == x.heads * x.head
            &&& 0 < z.page && 0 < z.dim && 0 < x.heads && x.dim == as_one_head(t).shape[4]
            &&& x.pool.at.element is U16 && 0 < x.dim
        }),
{
    let (note, f, x) = (g.note(), g.f, g.step);
    reveal(stored_there);
    lemma_windowed_sized(note, f, x);
    lemma_step_found(u.p, u.k, f, x, (0, g.chip), halves_left(note, f, g.chip));
    let s = g.store();
    assert(is_pool(x.pool_ty()) && x.pool.at.element is U16) by {
        reveal(StoredRows::typed);
    }
    assert(fits_storing(g.n.call, attr_words(g.n.words@)) && typed_as(
        s.kept.pool,
        g.n.call.inputs@[3].spec(),
    )) by {
        reveal(stores_windowed);
    }
    lemma_storing_shapes(g.n.call, attr_words(g.n.words@));
    assert(typed_as(g.left(), x.pool_ty())) by {
        reveal(typed_as);
    }
    assert forall|v: RunStart| (#[trigger] (s.kept.slots)(v)).ty.shape == seq![x.rows] by {
        lemma_first_words(s, v);
    }
    lemma_own_left(x.pool_ty(), x.rows, s.kept);
    lemma_mul_strictly_positive(x.heads as int, x.head as int);
    assert(x.heads * x.head <= u64::MAX) by {
        reveal(is_pool);
    }
}

/// The read is of the call: the pool that is stored into is the kernel's by its sizes.
proof fn lemma_one_call_of(u: Lowered, b: int, g: StoredStep, w: RunStart, args: Args)
    requires
        stored_there(u, b, g),
    ensures
        g.behind(w, args).one_call(),
        g.at().read(w, args) == one_read(g.behind(w, args), g.left(), w),
{
    lemma_stored_sized(u, b, g);
    reveal(WindowedBehind::one_call);
}

/// The same in one run.
proof fn lemma_stored_reads_in(u: Lowered, b: int, g: StoredStep, w: RunStart, args: Args)
    requires
        stored_there(u, b, g),
    ensures
        calls_so(g.at(), w) && g.at().read(w, args).reads(w, g.at().x.pool),
{
    lemma_stored_sized(u, b, g);
    lemma_one_call_of(u, b, g, w, args);
    lemma_one_view_reads(g.behind(w, args), g.left(), w);
    lemma_windowed_sized_call(u, b, g, w);
    reveal(calls_so);
}

/// **The node's read is of the pool that this store leaves.**
proof fn lemma_stored_reads(u: Lowered, b: int, g: StoredStep)
    requires
        stored_there(u, b, g),
    ensures
        reads_there(u, b, g.at()),
{
    let (at, t) = (g.at(), g.step.pool_ty());
    lemma_stored_sized(u, b, g);
    lemma_stores_as_one(t, g.step.rows, g.store().kept, g.left());
    assert forall|w: RunStart, args: Args| w.exact implies calls_so(at, w) && (#[trigger] at.read(
        w,
        args,
    )).reads(w, at.x.pool) by {
        lemma_stored_reads_in(u, b, g, w, args);
    }
    reveal(stored_there);
    reveal(reads_there);
}

/// The call's tables are the module's.
proof fn lemma_windowed_sized_call(u: Lowered, b: int, g: StoredStep, w: RunStart)
    requires
        stored_there(u, b, g),
    ensures
        ({
            let (s, x) = (storing_in(g.n.call, g.x(), w, g.chip), g.x());
            &&& s.call.xs.len() == 7 && s.call.xs[4] == (x.pages)(w) && s.call.xs[5] == (x.lens)(w)
            &&& s.call.xs[6] == (x.starts)(w) && s.kv_heads == g.step.heads
        }),
{
    lemma_stored_sized(u, b, g);
    reveal(stored_there);
    lemma_windowed_sized(g.note(), g.f, g.step);
    lemma_storing_typed(
        g.n.call,
        attr_words(g.n.words@),
        g.x(),
        ((g.f.m)(g.n.value), (g.f.m)(g.n.left)),
        w,
        g.chip,
    );
}

// ---------------------------------------------------------------- One run
/// **In a launch the call is of one step with the read**, and the kernel gives what is believed of
/// it.
proof fn lemma_stored_run(u: Lowered, b: int, g: StoredStep, r: ProgramLaunch)
    requires
        stored_there(u, b, g) && u.happened(r),
    ensures
        ({
            let (w, call) = (u.start(r), g.n.call);
            let (y, s) = (g.behind(w, r.args).y, storing_in(call, g.x(), w, g.chip));
            &&& w.exact && 0 <= g.chip < w.chips && launch_says(y, w)
            &&& reads_left(call, g.x(), (w, g.chip), y) && windowed_step(s, y, w, call)
            &&& kernel_stores_windowed(w, call) && kernel_attends_windowed_behind(w, call)
            &&& stores_windowed(
                call,
                attr_words(g.n.words@),
                g.x(),
                (u.nodes[b].m, (g.f.m)(g.n.left)),
            )
        }),
{
    let run = (r.args, r.m0, true, r.own);
    reveal(stored_there);
    assert(launched(u.p, u.k, r.args, r.m0)) by {
        reveal(Lowered::happened);
    }
    lemma_left_of_the_step((u.p, u.rd, u.k), g.f, (g.note(), g.step), (0, g.chip), run);
    lemma_windowed_sized(g.note(), g.f, g.step);
    lemma_decoded(u.p, u.rd, launch_of(u.k), (r.args, r.m0), true, r.own);
    assert(u.start(r).exact) by {
        reveal(world);
    }
}

/// **The rows of the node are the operator's exact values** over the pool as the kernel leaves it.
proof fn lemma_stored_answers(u: Lowered, b: int, g: StoredStep)
    requires
        stored_there(u, b, g) && stands_there(u, b, g.at()),
    ensures
        answers_there::<AttendScaled>(u, b, g.at()),
{
    let at = g.at();
    assert forall|r: ProgramLaunch, i: int, q: int|
        #![trigger u.happened(r), at.read(u.start(r), r.args).call.is_row_of(i, q)]
        ({
            let (w, y) = (u.start(r), at.read(u.start(r), r.args));
            u.happened(r) && y.call.is_row_of(i, q) && q < y.served && is_row(
                (at.x.queries)(w),
                at.chip,
                i,
            ) && y.call.request_whole(w, q)
        }) implies ({
        let (w, y) = (u.start(r), at.read(u.start(r), r.args));
        let out = (u.nodes[b].m)(w);
        let from = at.sees_from(w, r.args, i, q);
        AttendScaled::exact(at.words, taken_from(y, w, at.x.queries, (i, q), from)) matches Some(v)
            ==> is_row(out, at.chip, i) && row_of(out, at.chip, i) == v
    }) by {
        assert(stands_behind(at.read(u.start(r), r.args), u.start(r), at.x.pool)) by {
            reveal(stands_there);
        }
        lemma_stored_row(u, b, g, r, (i, q));
    }
    reveal(answers_there);
}

/// One row of it, in one launch.
proof fn lemma_stored_row(u: Lowered, b: int, g: StoredStep, r: ProgramLaunch, (i, q): (int, int))
    requires
        stored_there(u, b, g) && u.happened(r),
        ({
            let (at, w) = (g.at(), u.start(r));
            let y = at.read(w, r.args);
            &&& stands_behind(y, w, at.x.pool) && y.call.is_row_of(i, q) && q < y.served
            &&& is_row((at.x.queries)(w), at.chip, i) && y.call.request_whole(w, q)
        }),
    ensures
        ({
            let (at, w) = (g.at(), u.start(r));
            let (out, from) = ((u.nodes[b].m)(w), at.sees_from(w, r.args, i, q));
            attention_scaled_exact(
                at.words,
                taken_from(at.read(w, r.args), w, at.x.queries, (i, q), from),
            ) matches Some(v) ==> is_row(out, at.chip, i) && row_of(out, at.chip, i) == v
        }),
{
    let (w, call, words, left) = (u.start(r), g.n.call, attr_words(g.n.words@), g.left());
    let (n, s) = (g.behind(w, r.args), storing_in(call, g.x(), w, g.chip));
    lemma_stored_sized(u, b, g);
    lemma_stored_run(u, b, g, r);
    lemma_one_call_of(u, b, g, w, r.args);
    assert(n.reads(w, left)) by {
        reveal(WindowedBehind::reads);
        assert forall|e: PoolElement| inside(n.y.t.shape, e.index()) implies #[trigger] (left(
            w,
        ).at)(n.x.call.chip, e.index()) == (n.x.call.xs[1].at)(n.x.call.chip, e.index()) by {
            lemma_windowed_element(s, n.y, w, call, left, e);
        }
    }
    lemma_stands_by_heads(n, w, left);
    lemma_whole_by_heads(n, w, left, q);
    assert(0 <= n.x.window) by {
        reveal(windowed_step);
        reveal(is_windowed_storing);
    }
    lemma_taken_by_heads(n, w, left, g.x().queries, (i, q));
    assert(n.x.sees_from(i, q) == g.at().sees_from(w, r.args, i, q)) by {
        reveal(stored_there);
        reveal(windowed_step);
        reveal(is_windowed_storing);
    }
    lemma_windowed_storing_row(
        call,
        words,
        g.x(),
        (u.nodes[b].m, (g.f.m)(g.n.left)),
        (w, g.chip),
        (n, left),
        (i, q),
    );
}

/// Row `h` of the keys or of the values, a row of request `q`, is what the kernel left at its
/// place, in one launch.
proof fn lemma_stored_half_in(
    u: Lowered,
    b: int,
    g: StoredStep,
    r: ProgramLaunch,
    (h, q, half): (int, int, int),
)
    requires
        stored_there(u, b, g) && half_given(u, b, g, half) && 0 <= half < 2 && u.happened(r),
        g.at().read(u.start(r), r.args).call.is_row_of(h, q),
    ensures
        reads_back(
            u.start(r),
            u.nodes[g.at().operand(half).1 as int].m,
            g.at().bits(half),
            (g.chip, h),
        ),
{
    reveal(reads_back);
    let (at, w) = (g.at(), u.start(r));
    let y = g.behind(w, r.args).y;
    lemma_stored_run(u, b, g, r);
    lemma_one_call_of(u, b, g, w, r.args);
    assert(y.call.is_row_of(h, q)) by {
        reveal(WindowedBehind::one_call);
        assert(at.read(w, r.args).call.xs[4] == y.call.xs[4]);
    }
    lemma_windowed_left_back(
        g.n.call,
        attr_words(g.n.words@),
        g.x(),
        (u.nodes[b].m, (g.f.m)(g.n.left)),
        (w, g.chip),
        y,
        ((h, q), half),
    );
}

/// What is stored of an operand's own rows reads back as them.
proof fn lemma_stored_half(u: Lowered, b: int, g: StoredStep, half: int)
    requires
        stored_there(u, b, g) && half_given(u, b, g, half) && 0 <= half < 2,
    ensures
        half_there(u, b, g.at(), half),
{
    reveal(reads_back);
    let at = g.at();
    let new = u.nodes[at.operand(half).1 as int].m;
    assert forall|r: ProgramLaunch, h: int, q: int|
        #![trigger u.happened(r), at.read(u.start(r), r.args).call.is_row_of(h, q)]
        u.happened(r) && at.read(u.start(r), r.args).call.is_row_of(h, q) implies reads_back(
        u.start(r),
        new,
        at.bits(half),
        (at.chip, h),
    ) by {
        lemma_stored_half_in(u, b, g, r, (h, q, half));
    }
    assert(sums_old(at.s)) by {
        reveal(stored_there);
    }
    reveal(half_there);
}

// ---------------------------------------------------------------- The arrays and the contract
/// What is said of the slots of a store hangs on the pages of its pool and not on its heads.
proof fn lemma_store_as_one(p: Program, k: KernelContract, s: PoolStore)
    requires
        table_lies(p, k, s) && slots_said(k, s.at) && launch_fits(k, s.at),
    ensures
        ({
            let t = s.at.t;
            let one = PoolStore {
                at: StoredRows { t: as_one_head(t), ..s.at },
                kept: kept_as_one(t, s.kept),
                ..s
            };
            table_lies(p, k, one) && slots_said(k, one.at) && launch_fits(k, one.at)
        }),
{
    let one = StoredRows { t: as_one_head(s.at.t), ..s.at };
    assert(s.at.typed()) by {
        reveal(table_lies);
    }
    assert(one.typed()) by {
        reveal(StoredRows::typed);
        lemma_is_pool_as_one(s.at.t);
    }
    assert(one.places() == s.at.places());
    assert forall|m: Mem, args: Args, live: int| #[trigger]
        kv_rows_hold(s.at, m, args, live) implies kv_rows_hold(one, m, args, live) by {
        reveal(kv_rows_hold);
        assert(one.t.shape[1] == s.at.t.shape[1]);
        assert forall|r: int| #[trigger] one.slot(m, args, r) == s.at.slot(m, args, r) by {
            assert(one.said(m, args, r) == s.at.said(m, args, r));
        }
    }
    assert forall|args: Args, live: int| #[trigger] live_fits(s.at, args, live) implies live_fits(
        one,
        args,
        live,
    ) by {
        reveal(live_fits);
    }
    reveal(table_lies);
    reveal(slots_said);
    reveal(launch_fits);
}

/// The arrays, and what the contract asks of the tables.
proof fn lemma_stored_said(u: Lowered, b: int, g: StoredStep)
    requires
        stored_there(u, b, g),
    ensures
        arrays_there(u, g.at()) && tables_said(u, g.at()),
{
    let (at, step, s, f, t) = (g.at(), g.step, g.store(), g.f, g.step.pool_ty());
    lemma_stored_sized(u, b, g);
    reveal(stored_there);
    lemma_windowed_sized(g.note(), f, step);
    lemma_step_found(u.p, u.k, f, step, (0, g.chip), (s.kept.keys, s.kept.values));
    let tables = step.tables(f, s);
    assert(step_there(u.p, u.k, tables));
    reveal(step_found);
    lemma_taken_lies(u, f, step.pool, g.chip);
    lemma_taken_lies(u, f, step.pages, g.chip);
    lemma_taken_lies(u, f, step.lens, g.chip);
    lemma_taken_lies(u, f, step.starts, g.chip);
    assert(f.ty(step.pool.value) == t) by {
        reveal(is_step_of);
        super::super::pool::itself::lemma_storing_note(g.note(), f);
    }
    lemma_array_as_one(u, s.kept.pool, step.pool.at, g.chip, t);
    assert(f.ty(step.pages.value).shape == seq![step.t.requests, step.t.listed] && f.ty(
        step.lens.value,
    ).shape == seq![step.t.requests] && f.ty(step.starts.value).shape == seq![
        (step.t.requests + 1) as u64,
    ] && 0 < step.t.requests < u64::MAX && 0 < step.t.page) by {
        reveal(step_there);
    }
    assert(step.pages.at.array() == step.t.table.array() && step.lens.at.array()
        == step.t.lens.array() && step.starts.at.array() == step.t.starts.array() && !float_format(
        step.t.table.element,
    ) && !float_format(step.t.lens.element) && !float_format(step.t.starts.element)) by {
        reveal(step_there);
        reveal(table_there);
    }
    let (pages, lens, starts) = (step.pages, step.lens, step.starts);
    lemma_same_array(u, g.x().pages, (pages.at, step.t.table), g.chip, f.ty(pages.value).shape);
    lemma_same_array(u, g.x().lens, (lens.at, step.t.lens), g.chip, f.ty(lens.value).shape);
    lemma_same_array(u, g.x().starts, (starts.at, step.t.starts), g.chip, f.ty(starts.value).shape);
    lemma_mul_basics(step.dim as int);
    assert(at.s.window matches Some(w) ==> 0 < w.size);
    lemma_arrays_lie(u, at, as_one_head(t).shape);
    lemma_stored_tables(u, b, g);
}

/// What the contract asks of the tables.
proof fn lemma_stored_tables(u: Lowered, b: int, g: StoredStep)
    requires
        stored_there(u, b, g),
    ensures
        tables_said(u, g.at()),
{
    let (at, step, s) = (g.at(), g.step, g.store());
    reveal(stored_there);
    lemma_step_found(u.p, u.k, g.f, step, (0, g.chip), (s.kept.keys, s.kept.values));
    let tables = step.tables(g.f, s);
    assert(step_there(u.p, u.k, tables));
    assert(table_lies(u.p, u.k, s) && slots_said(u.k, s.at) && launch_fits(u.k, s.at)) by {
        reveal(step_there);
    }
    lemma_store_as_one(u.p, u.k, s);
    reveal(step_there);
    assert forall|m: Mem, args: Args| #[trigger]
        ints_hold(u.k.events[0].int_pre, m, args) implies launch_right(at, m, args) by {
        assert(step_is(tables, m, args));
        reveal(window_told);
    }
    reveal(tables_said);
}

/// **An attention whose windowed kernel stores the step's rows itself owes nothing.**
proof fn lemma_stored_owes(u: Lowered, b: int, g: StoredStep)
    requires
        0 <= b < u.k.body.len() && u.k.body[b].args.len() == 3,
        is_operator::<AttendScaled>(u.sem, u.k.body[b].op, attr_words(g.n.words@)),
        u.node_shaped(b, g.step.rows as int) && u.rd.codecs == u.sem.codecs,
        u.operand_is(b, 0, OperandMeaning::Rows(g.x().queries)),
        stored_there(u, b, g) && half_given(u, b, g, 0) && half_given(u, b, g, 1),
    ensures
        u.node_owed(b),
{
    lemma_stored_reads(u, b, g);
    lemma_stored_said(u, b, g);
    lemma_stored_half(u, b, g, 0);
    lemma_stored_half(u, b, g, 1);
    if stands_there(u, b, g.at()) {
        lemma_stored_answers(u, b, g);
    }
    lemma_reading_owes::<AttendScaled>(u, b, g.at(), g.step.rows as int);
}

// ---------------------------------------------------------------- The check
/// **Whether node `b` is the attention that its note says**, by the windowed kernel that stores the
/// step's rows: with the contract's nine words, of the query, the pool's old rows and the step's
/// own ones that the contract names.
///
/// # Errors
/// What of the node, of the text or of the contract is another, by its name.
pub(crate) fn check_stored_windowed(
    x: NodesAsked<'_>,
    b: usize,
    note: &LoweringNote,
    asks: &mut Vec<PortAsked>,
) -> (r: Result<(), No>)
    requires
        x.right() && b < x.who.nodes@.len(),
        x.who.nodes@[b as int].note < x.f.noted().len(),
        *note == x.f.noted()[x.who.nodes@[b as int].note as int],
        note.holds(x.f.values()) && note is StoredWindowed,
    ensures
        old(asks)@.is_prefix_of(final(asks)@),
        r is Ok ==> node_right(x.held(), final(asks)@, b as int),
{
    proof {
        reveal(ProvedOperator::stands);
    }
    let LoweringNote::StoredWindowed(n) = note else {
        return Err("a node whose note is no storing attention's");
    };
    let contract = x.asked.contract;
    let chip = x.who.nodes[b].chip;
    if contract.body[b].args.len() != 3 {
        return Err("an attention that has not a query, keys and values");
    }
    if x.who.nodes[b].at.bits_of.is_some() {
        return Err("numbers that were computed, marked as the bits of others");
    }
    let Some(own) = sight(&n.call) else {
        return Err(UNLISTED);
    };
    let of = (x.steps.whole(), x.steps);
    let step = find_step(x.asked, of, &contract.events[0].writes, note, chip)?;
    check_head(x, b, ProvedOperator::AttentionScaled, &n.words, step.rows, n.value)?;
    let all = PagedSeen {
        pool: step.pool.at,
        format: Element::Bf16,
        powers: None,
        table: step.t.table,
        lens: step.t.lens,
        starts: step.t.starts,
        rows: step.t.rows,
        served: step.t.served,
        requests: step.t.requests,
        listed: step.t.listed,
        pages: step.many,
        page: step.t.page,
        dim: step.dim,
        heads: 1,
        head: step.dim,
        line: None,
        window: None,
    };
    let window = window_seen(x, b, &all, own.window)?;
    let s = PagedSeen { window, ..all };
    if let Some(seen) = window {
        let front = Front { whole: seen.whole, first: seen.first };
        check_step(x.asked.facts, &step.t, Some(front))?;
        check_window(x.asked.facts, &step.t, front, &seen, step.rows)?;
    }
    proof {
        assert(window_told(read_asserts(x.asked.facts@), step, s)) by {
            reveal(window_told);
        }
    }
    let (new_keys, first) = check_goes_on(x, b, (&s, 0), step.rows)?;
    let (new_values, second) = check_goes_on(x, b, (&s, 1), step.rows)?;
    if new_keys.0 != n.keys.0 || new_values.0 != n.values.0 {
        return Err("a kernel that is given other rows than those which the contract names");
    }
    check_operand(x, (b, 0), OperatorInput::Rows(n.queries), (None, None), asks)?;
    proof {
        let h = x.held();
        let g = StoredStep {
            n: *n,
            f: x.f.values(),
            step,
            s,
            halves: (first@, second@),
            chip: chip as int,
        };
        assert forall|u: Lowered| #[trigger] h.given(u, asks@, b as int) implies u.node_owed(
            b as int,
        ) by {
            assert(h.is_unit(u)) by {
                reveal(HeldAgainst::given);
            }
            lemma_found_stored(x, u, b as int, g, asks@);
        }
        reveal(node_right);
    }
    Ok(())
}

/// **What was found is such a node**, in one unit.
proof fn lemma_found_stored(
    x: NodesAsked<'_>,
    u: Lowered,
    b: int,
    g: StoredStep,
    asks: Seq<PortAsked>,
)
    requires
        x.right() && 0 <= b < x.who.nodes@.len() && x.held().given(u, asks, b),
        x.held().is_unit(u) && x.who.nodes@[b].note < x.f.noted().len() && g.note()
            == x.f.noted()[x.who.nodes@[b].note as int],
        x.asked.contract.body@[b].args@.len() == 3 && x.who.nodes@[b].chip < x.f.it().chips,
        g.f == x.f.values() && g.note().holds(g.f) && is_step_of(g.step, g.note()),
        g.chip == x.who.nodes@[b].chip && ports_of(g.step, g.s),
        step_found(x.f.it().program(), read_contract(*x.asked.contract), g.f, g.step, g.chip),
        sight_of(g.n.call.kernel()) matches Some(own) && sees_so(g.s.window, own.window),
        window_told(read_asserts(x.asked.facts@), g.step, g.s),
        half_given(u, b, g, 0) && half_given(u, b, g, 1),
        x.who.nodes@[b].at == (ValueSeen { value: g.n.value, bits_of: None, of: SeenAs::Itself }),
        head_right(x.held(), b, ProvedOperator::AttentionScaled, g.n.words@, g.step.rows),
        operand_right(
            x.held(),
            asks,
            b,
            0,
            read_so(x.f.values(), OperatorInput::Rows(g.n.queries), None),
        ),
    ensures
        u.node_owed(b),
{
    reveal(read_operand);
    reveal(ProvedOperator::stands);
    let (h, f) = (x.held(), x.f.values());
    lemma_unit(h, u);
    x.asked.lemma_reads();
    assert(u.p == x.f.it().program() && u.rd.codecs == u.sem.codecs) by {
        reveal(HeldAgainst::is_unit);
    }
    assert(u.k.body[b] == read_body_node(h.c.body@[b]));
    assert(stored_there(u, b, g)) by {
        assert(g.note().asks(u.rd)) by {
            reveal(HeldAgainst::is_unit);
            reveal(kernels_keep);
        }
        reveal(stored_there);
    }
    assert(is_found(u, b, 0, OperandMeaning::Rows((f.m)(g.n.queries)))) by {
        reveal(operand_right);
    }
    lemma_found_one(u, b, 0, OperandMeaning::Rows((f.m)(g.n.queries)));
    reveal(head_right);
    lemma_is_operator::<AttendScaled>(u.sem, u.k.body[b].op, attr_words(g.n.words@));
    lemma_has_shape(u, b, g.step.rows as int, type_seen(f, x.who.nodes@[b].at));
    lemma_stored_owes(u, b, g);
}

} // verus!
