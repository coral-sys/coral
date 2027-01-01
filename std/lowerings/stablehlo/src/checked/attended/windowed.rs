//! **An attention with several key heads, a window and a scale of its own**
//! ([`LoweringNote::AttendedWindowed`]): its note ([`WindowedNote`]), and the check that the call
//! which it names is the contract's node (`check_windowed`).
//!
//! What such a node reads is found as for one key head (`check_reading`): a contract knows
//! a key as one row of numbers, and a pool with `G` heads of `D` numbers is a pool with one head of
//! `G * D` ([`crate::proofs::one_head`]). So the node's proof ([`super::node`]) is that of the
//! kernel with one key head, for the pool looked at so (`Windowed::at`); only what the call answers
//! with is the other operator's (`lemma_windowed_answers`).
//!
//! The window and the scale are those that the signed list has beside the kernel's digest. Where
//! there is a window, the operands' port begins at the first position that a row sees, and the
//! contract says by tables that no program is given which one that is
//! ([`crate::checked::paged`]). The kernel is believed only of a request whose listed positions all
//! hold numbers; those before the window are, by what the unit's promise asks of a row
//! ([`super::node`]).
#![allow(
    non_shorthand_field_patterns,
    reason = "the verus! macro writes a field pattern `x` out as `x: x`"
)]
use super::super::asked::{No, UNLISTED};
#[cfg(verus_keep_ghost)]
use super::super::blocks::{has_types, lemma_has_types};
use super::super::held::{NodesAsked, PortAsked};
#[cfg(verus_keep_ghost)]
use super::super::held::*;
#[cfg(verus_keep_ghost)]
use super::super::held::node_right; // the contract's own word of that name is another
use super::super::note::{LoweringNote, ModuleValues};
#[cfg(verus_keep_ghost)]
use super::super::noted::*;
#[cfg(verus_keep_ghost)]
use super::super::unit::{kernels_keep, SeenAs, ValueSeen};
#[cfg(verus_keep_ghost)]
use super::{is_array, is_seen, lemma_arrays_lie, lemma_said, lies_right, node::*, sees_so};
use super::{check_reading, AttentionFound, CallSizes};
use crate::calls::believed::sighted::sight;
#[cfg(verus_keep_ghost)]
use crate::calls::believed::sighted::sight_of;
use crate::calls::PinnedCall;
#[cfg(verus_keep_ghost)]
use crate::emit::OperatorInput;
use crate::ir::Val;
#[cfg(verus_keep_ghost)]
use crate::ir::{Element, Ty};
#[cfg(verus_keep_ghost)]
use crate::meaning::{border::*, means, ops::*, unit::*, wire::*, HloMeaning, RunStart};
use crate::proofs::attention_windowed::WindowedCall;
use crate::proofs::operators::ProvedOperator;
#[cfg(verus_keep_ghost)]
use crate::proofs::{
    array_places::{lemma_reshaped, numbers_of},
    attended::*,
    attention::*,
    attention_windowed::*,
    compose::*,
    one_head::*,
    operators::lemma_is_operator,
    rows::*,
    store::*,
    windowed_behind::*,
    windowed_call::*,
};
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::op::{attr_words, OpSpec};
#[cfg(verus_keep_ghost)]
use coral_op_dense::attention_scaled::{attention_scaled_exact, AttendScaled};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::{kernel_contract::*, memory::*};
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::mul::{lemma_mul_basics, lemma_mul_strictly_positive};
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- The note
/// `value` is what the pinned kernel `call` gives for the queries, over the pages of `pool` that
/// the tables name, by the window and the scale that the signed list has beside its digest. The
/// pool goes in as it lies, `[pages, page, 2, key heads, dim]`.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct WindowedNote {
    /// The operator's nine words.
    pub words: Vec<u64>,
    /// The kernel.
    pub call: PinnedCall,
    /// Each row's query.
    pub queries: Val,
    /// The pool that it reads: behind the step's own store, what that left.
    pub pool: Val,
    /// Each request's pages.
    pub pages: Val,
    /// Each request's length.
    pub lens: Val,
    /// Each request's first row.
    pub starts: Val,
    /// The value.
    pub value: Val,
}

impl WindowedNote {
    /// What the kernel is given.
    pub(crate) open spec fn arrays(self, b: ModuleValues) -> AttentionArrays {
        AttentionArrays {
            queries: (b.m)(self.queries),
            pool: (b.m)(self.pool),
            pages: (b.m)(self.pages),
            lens: (b.m)(self.lens),
            starts: (b.m)(self.starts),
        }
    }

    /// The note is true of a module with these values.
    pub(crate) open spec fn holds(self, b: ModuleValues) -> bool {
        &&& b.has(self.queries) && b.has(self.pool) && b.has(self.pages) && b.has(self.lens)
            && b.has(self.starts) && b.has(self.value)
        &&& b.ty(self.queries) == rows_of(self.call) && b.ty(self.value) == rows_of(self.call)
        &&& b.ty(self.pool) == self.call.inputs@[1].spec()
        &&& calls_windowed(self.call, attr_words(self.words@), self.arrays(b), (b.m)(self.value))
    }

    /// What it takes for granted of the kernel, in the runs that read bytes as `rd` does.
    pub(crate) open spec fn asks(self, rd: ByteReading) -> bool {
        forall|w: RunStart|
            w.kernels == rd.kernels && w.decode == decoded_by(rd)
                ==> #[trigger] kernel_attends_windowed(w, self.call)
    }
}

// ---------------------------------------------------------------- What was found
/// What was found of such a node, for the proof.
#[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "read by proofs alone"))]
ghost struct Windowed {
    /// The store, the tables and the operands.
    g: AttentionFound,
    /// The module's values.
    f: ModuleValues,
    /// The chip.
    chip: int,
}

impl Windowed {
    /// The type of the pool, by its key heads.
    spec fn ty(self) -> Ty {
        self.g.call.inputs@[1].spec()
    }

    /// The pool from before the step.
    spec fn before(self) -> HloMeaning {
        (self.f.m)(self.g.stored.0)
    }

    /// The pool that the store left.
    spec fn left(self) -> HloMeaning {
        self.g.arrays(self.f).pool
    }

    /// The call in one run.
    spec fn call_at(self, w: RunStart) -> WindowedCall {
        windowed_at(self.g.call, self.g.arrays(self.f), w, self.chip)
    }

    /// The call behind the store, by its key heads.
    spec fn behind(self, w: RunStart, args: Args) -> WindowedBehind {
        let store = self.g.store_into(self.f, self.chip, (self.ty(), self.before()));
        WindowedBehind {
            x: self.call_at(w),
            y: ReadAfterStore {
                call: self.call_at(w).call,
                t: self.ty(),
                from: store.kept,
                rows: store.at.rows,
                live: self.g.t.live(args),
                served: self.g.t.on(args),
            },
        }
    }

    /// As the proof of a node takes it: the pool looked at as one with one key head.
    spec fn at(self) -> AttentionAt {
        let (g, f, t, x) = (self.g, self.f, self.ty(), self.g.arrays(self.f));
        let one = as_one_head(t);
        let z = sizes_of(g.call);
        AttentionAt {
            z: PagedSizes { dim: t.shape[3] as int * z.dim, ..z },
            calls: |w: RunStart| one_view(self.call_at(w), t, self.left(), w),
            words: attr_words(g.words),
            x: AttentionArrays { pool: means::reshape(self.left(), one), ..x },
            chip: self.chip,
            s: g.s,
            t: g.t,
            store: g.store_into(f, self.chip, (one, means::reshape(self.before(), one))),
            keys: g.halves.0,
            values: g.halves.1,
        }
    }
}

/// **The text has the kernel's call there**, on the pool that the step's own store left: the
/// kernel is a listed one that sees the whole text, and keeps to what is believed of it.
#[verifier::opaque]
spec fn windowed_there(u: Lowered, b: int, x: Windowed) -> bool {
    let (g, t, z) = (x.g, x.ty(), sizes_of(x.g.call));
    let store = g.store_into(x.f, x.chip, (t, x.before()));
    &&& calls_windowed(g.call, attr_words(g.words), g.arrays(x.f), u.nodes[b].m)
    &&& sight_of(g.call.kernel()) matches Some(s) && sees_so(g.s.window, s.window)
    &&& u.nodes[b].chip == x.chip && 0 <= x.chip < u.p.chips
    &&& stores(t, g.z.rows, store.kept, x.left())
    &&& typed_as(x.before(), t) && typed_as(x.left(), t) && is_pool(t) && t.element is U16
    &&& z.rows == g.z.rows && z.pages == g.s.pages && z.page == g.s.page && g.s.dim == t.shape[3]
        * z.dim
    &&& z.requests == g.s.requests && z.listed == g.s.listed
    &&& g.s.format is Bf16 && g.s.powers is None && g.s.pool.element is U16 && g.s.one_head()
    &&& forall|w: RunStart|
        w.kernels == u.rd.kernels && w.decode == decoded_by(u.rd)
            ==> #[trigger] kernel_attends_windowed(w, g.call)
}

// ---------------------------------------------------------------- What a node rests on
/// The read that the node's proof speaks of is the call's, as the contract sees it.
proof fn lemma_one_read_of(x: Windowed, w: RunStart, args: Args)
    ensures
        x.at().read(w, args) == one_read(x.behind(w, args), x.left(), w),
{
}

/// **The call reads what the step's store left.**
proof fn lemma_windowed_reads_there(u: Lowered, b: int, x: Windowed)
    requires
        windowed_there(u, b, x),
    ensures
        reads_there(u, b, x.at()),
{
    let (at, t, g) = (x.at(), x.ty(), x.g);
    let store = g.store_into(x.f, x.chip, (t, x.before()));
    reveal(windowed_there);
    lemma_stores_as_one(t, g.z.rows, store.kept, x.left());
    assert(at.store.kept == kept_as_one(t, store.kept));
    assert forall|w: RunStart, args: Args| w.exact implies calls_so(at, w) && (#[trigger] at.read(
        w,
        args,
    )).reads(w, at.x.pool) by {
        let r = x.behind(w, args);
        lemma_one_read_of(x, w, args);
        lemma_windowed_pool(g.call, attr_words(g.words), g.arrays(x.f), u.nodes[b].m, w, r);
        lemma_one_view_reads(r, x.left(), w);
        reveal(calls_so);
    }
    reveal(reads_there);
}

/// **And its rows are the operator's exact values.**
proof fn lemma_windowed_answers(u: Lowered, b: int, x: Windowed)
    requires
        windowed_there(u, b, x) && stands_there(u, b, x.at()),
    ensures
        answers_there::<AttendScaled>(u, b, x.at()),
{
    let at = x.at();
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
        let w = u.start(r);
        assert(stands_behind(at.read(w, r.args), w, at.x.pool)) by {
            reveal(stands_there);
        }
        assert(w.exact && w.chips == u.p.chips) by {
            reveal(world);
        }
        lemma_decoded(u.p, u.rd, launch_of(u.k), (r.args, r.m0), true, r.own);
        lemma_windowed_one_row(u, b, x, (w, r.args), (i, q));
    }
    reveal(answers_there);
}

/// One row of it, in one run.
proof fn lemma_windowed_one_row(
    u: Lowered,
    b: int,
    x: Windowed,
    (w, args): (RunStart, Args),
    (i, q): (int, int),
)
    requires
        windowed_there(u, b, x) && w.exact && w.chips == u.p.chips,
        w.kernels == u.rd.kernels && w.decode == decoded_by(u.rd),
        ({
            let (at, y) = (x.at(), x.at().read(w, args));
            &&& stands_behind(y, w, at.x.pool)
            &&& y.call.is_row_of(i, q) && q < y.served
            &&& is_row((at.x.queries)(w), at.chip, i) && y.call.request_whole(w, q)
        }),
    ensures
        ({
            let (at, out) = (x.at(), (u.nodes[b].m)(w));
            attention_scaled_exact(
                at.words,
                taken_from(at.read(w, args), w, at.x.queries, (i, q), at.sees_from(w, args, i, q)),
            ) matches Some(v) ==> is_row(out, at.chip, i) && row_of(out, at.chip, i) == v
        }),
{
    let (g, arrays, left) = (x.g, x.g.arrays(x.f), x.left());
    let (call, words, r) = (g.call, attr_words(g.words), x.behind(w, args));
    reveal(windowed_there);
    lemma_one_read_of(x, w, args);
    lemma_windowed_pool(call, words, arrays, u.nodes[b].m, w, r);
    lemma_stands_by_heads(r, w, left);
    lemma_whole_by_heads(r, w, left, q);
    lemma_taken_by_heads(r, w, left, arrays.queries, (i, q));
    lemma_windowed_stands(call, words, arrays, u.nodes[b].m, w, x.chip);
    assert(kernel_attends_windowed(w, call));
    assert(r.x.sees_from(i, q) == x.at().sees_from(w, args, i, q));
    lemma_windowed_row(r, w, left, call, words, (arrays.queries, u.nodes[b].m), (i, q));
}

/// An array of the launch has its numbers in the same order under the shape with one key head.
pub(super) proof fn lemma_array_as_one(u: Lowered, v: HloMeaning, at: super::Lies, c: int, t: Ty)
    requires
        is_array(u, v, at, c, t.shape) && is_pool(t) && at.element == t.element,
    ensures
        is_array(u, means::reshape(v, as_one_head(t)), at, c, as_one_head(t).shape),
{
    let (from, to, a) = (t.shape, as_one_head(t).shape, at.array());
    reveal(is_array);
    lemma_one_volume(t);
    assert(numbers_of(v, u, a, c, from, |i: HloIndex| 0 + flat(from, i))) by {
        reveal(numbers_of);
    }
    lemma_reshaped(v, u, a, c, from, 0, to);
    assert(numbers_of(means::reshape(v, as_one_head(t)), u, a, c, to, |i: HloIndex| flat(to, i)))
        by {
        reveal(numbers_of);
    }
}

// ---------------------------------------------------------------- The check
/// The sizes of a call, whose key is all its key heads.
fn sizes(call: &PinnedCall, Ghost(x): Ghost<WindowedCall>) -> (z: CallSizes)
    requires
        is_windowed(*call, x) && is_pool(call.inputs@[1].spec()),
    ensures
        ({
            let (own, of) = (sizes_of(*call), |i: int| call.inputs@[i].spec().shape);
            &&& z.rows == own.rows && z.requests == own.requests && z.listed == own.listed
            &&& z.pages == own.pages && z.page == own.page && z.dim == of(1)[3] * own.dim
            &&& z.requests < u64::MAX && of(2) == seq![z.requests, z.listed]
            &&& of(3) == seq![z.requests] && of(4) == seq![(z.requests + 1) as u64]
        }),
{
    proof {
        lemma_windowed_shapes(*call, x);
        reveal(is_pool);
    }
    let of = &call.inputs;
    CallSizes {
        rows: of[0].shape[0],
        requests: of[2].shape[0],
        listed: of[2].shape[1],
        pages: of[1].shape[0],
        page: of[1].shape[1],
        dim: of[1].shape[3] * of[1].shape[4],
    }
}

/// **Whether node `b` is the attention that its note says**: with the contract's nine words, of the
/// query, the pool's old rows and the step's own ones that the contract names.
///
/// # Errors
/// What of the node, of the text or of the contract is another, by its name.
pub(crate) fn check_windowed(
    x: NodesAsked<'_>,
    b: usize,
    note: &LoweringNote,
    asks: &mut Vec<PortAsked>,
) -> (r: Result<(), No>)
    requires
        x.right() && b < x.who.nodes@.len(),
        x.who.nodes@[b as int].note < x.f.noted().len(),
        *note == x.f.noted()[x.who.nodes@[b as int].note as int],
        note.holds(x.f.values()) && note is AttendedWindowed,
    ensures
        old(asks)@.is_prefix_of(final(asks)@),
        r is Ok ==> node_right(x.held(), final(asks)@, b as int),
{
    proof {
        reveal(ProvedOperator::stands);
    }
    let LoweringNote::AttendedWindowed(n) = note else {
        return Err("a node whose note is no windowed attention's");
    };
    let Some(own) = sight(&n.call) else {
        return Err(UNLISTED);
    };
    let ghost f = x.f.values();
    let ghost some = windowed_at(n.call, n.arrays(f), arbitrary::<RunStart>(), 0);
    proof {
        reveal(LoweringNote::holds);
        reveal(calls_windowed);
        reveal(fits_windowed);
    }
    let z = sizes(&n.call, Ghost(some));
    let given = (n.queries, n.pool, n.pages, n.lens, n.starts);
    let of = (ProvedOperator::AttentionScaled, &n.words);
    let found = check_reading(x, b, of, (Ghost(n.call), given, n.value), (z, own.window), asks)?;
    proof {
        let (h, g) = (x.held(), found@);
        assert forall|u: Lowered| #[trigger] h.given(u, asks@, b as int) implies u.node_owed(
            b as int,
        ) by {
            assert(h.is_unit(u)) by {
                reveal(HeldAgainst::given);
            }
            lemma_windowed_owes(x, u, b as int, *n, g, asks@);
        }
        reveal(node_right);
    }
    Ok(())
}

/// What the note of node `b` says of the call.
spec fn is_noted(x: NodesAsked<'_>, b: int, n: WindowedNote, g: AttentionFound) -> bool {
    let (z, of) = (sizes_of(g.call), |i: int| g.call.inputs@[i].spec().shape);
    &&& x.who.nodes@[b].note < x.f.noted().len() && x.f.noted()[x.who.nodes@[b].note as int]
        == LoweringNote::AttendedWindowed(n)
    &&& n.holds(x.f.values()) && n.words@ == g.words && n.call == g.call
    &&& (n.queries, n.pool, n.pages, n.lens, n.starts) == g.given
    &&& x.who.nodes@[b].at == (ValueSeen { value: n.value, bits_of: None, of: SeenAs::Itself })
    &&& sight_of(g.call.kernel()) matches Some(s) && sees_so(g.s.window, s.window)
    &&& g.z.rows == z.rows && g.z.requests == z.requests && g.z.listed == z.listed
    &&& g.z.pages == z.pages && g.z.page == z.page && g.z.dim == of(1)[3] * z.dim
    &&& g.z.requests < u64::MAX && of(2) == seq![g.z.requests, g.z.listed]
    &&& of(3) == seq![g.z.requests] && of(4) == seq![(g.z.requests + 1) as u64]
}

/// The call is in the text, in one unit.
proof fn lemma_windowed_text(
    x: NodesAsked<'_>,
    u: Lowered,
    b: int,
    n: WindowedNote,
    g: AttentionFound,
)
    requires
        x.right() && 0 <= b < x.who.nodes@.len() && x.held().is_unit(u),
        is_noted(x, b, n, g) && is_seen(x, b, g) && x.who.nodes@[b].chip < x.f.it().chips,
    ensures
        windowed_there(u, b, Windowed { g, f: x.f.values(), chip: x.who.nodes@[b].chip as int }),
        x.f.values().ty(g.stored.0) == g.call.inputs@[1].spec(),
{
    let (h, f, chip) = (x.held(), x.f.values(), x.who.nodes@[b].chip as int);
    let at = Windowed { g, f, chip };
    let t = at.ty();
    lemma_unit(h, u);
    assert(g.store.holds(f) && f.ty(g.stored.0) == t && f.has(g.stored.0)) by {
        reveal(LoweringNote::holds);
    }
    assert(is_pool(t) && typed_as(at.left(), t) && t.element is U16) by {
        reveal(calls_windowed);
        reveal(fits_windowed);
        reveal(in_bf16);
    }
    lemma_has_types(x.steps);
    assert(typed_as(at.before(), t)) by {
        reveal(has_types);
        reveal(typed_as);
    }
    let store = g.store_into(f, chip, (t, at.before()));
    assert(stores(t, g.z.rows, store.kept, at.left())) by {
        reveal(LoweringNote::holds);
    }
    assert(u.p == x.f.it().program()) by {
        reveal(HeldAgainst::is_unit);
    }
    assert forall|w: RunStart|
        w.kernels == u.rd.kernels && w.decode == decoded_by(
            u.rd,
        ) implies #[trigger] kernel_attends_windowed(w, g.call) by {
        reveal(HeldAgainst::is_unit);
        reveal(kernels_keep);
        assert(x.f.noted()[x.who.nodes@[b].note as int].asks(u.rd));
        assert(n.asks(u.rd));
    }
    reveal(windowed_there);
}

/// The three tables that the call is given are of the kernel's types.
proof fn lemma_windowed_tables(x: NodesAsked<'_>, b: int, n: WindowedNote, g: AttentionFound)
    requires
        x.right() && is_noted(x, b, n, g),
    ensures
        x.f.values().ty(g.given.2) == g.call.inputs@[2].spec(),
        x.f.values().ty(g.given.3) == g.call.inputs@[3].spec(),
        x.f.values().ty(g.given.4) == g.call.inputs@[4].spec(),
{
    let f = x.f.values();
    let (_, _, pages, lens, starts) = g.given;
    let w = arbitrary::<RunStart>();
    lemma_has_types(x.steps);
    reveal(calls_windowed);
    reveal(typed_as);
    reveal(has_types);
    assert((f.m)(pages)(w).ty == f.ty(pages));
    assert((f.m)(lens)(w).ty == f.ty(lens));
    assert((f.m)(starts)(w).ty == f.ty(starts));
}

/// The pool looked at as one with one key head has the sizes that were found.
proof fn lemma_windowed_sizes(x: NodesAsked<'_>, b: int, n: WindowedNote, g: AttentionFound)
    requires
        is_noted(x, b, n, g) && is_seen(x, b, g),
    ensures
        ({
            let t = g.call.inputs@[1].spec();
            &&& is_pool(t) && t.element is U16
            &&& as_one_head(t).shape == seq![g.s.pages, g.s.page, 2, 1, g.s.dim] && 0 < g.s.dim
        }),
{
    let (f, t) = (x.f.values(), g.call.inputs@[1].spec());
    let some = windowed_at(g.call, n.arrays(f), arbitrary::<RunStart>(), 0);
    assert(is_windowed(g.call, some) && is_pool(t) && t.element is U16) by {
        reveal(calls_windowed);
        reveal(fits_windowed);
        reveal(in_bf16);
    }
    lemma_windowed_shapes(g.call, some);
    assert(t.shape[3] * t.shape[4] <= u64::MAX) by {
        reveal(is_pool);
    }
    lemma_mul_strictly_positive(t.shape[3] as int, t.shape[4] as int);
    assert(as_one_head(t).shape =~= seq![g.s.pages, g.s.page, 2, 1, g.s.dim]);
}

/// The arrays are the contract's, the pool looked at as one with one key head.
proof fn lemma_windowed_arrays(
    x: NodesAsked<'_>,
    u: Lowered,
    b: int,
    n: WindowedNote,
    g: AttentionFound,
)
    requires
        x.right() && 0 <= b < x.who.nodes@.len() && x.held().is_unit(u),
        is_noted(x, b, n, g) && is_seen(x, b, g) && lies_right(x, u, b, g),
        x.f.values().ty(g.stored.0) == g.call.inputs@[1].spec(),
    ensures
        arrays_there(u, (Windowed { g, f: x.f.values(), chip: x.who.nodes@[b].chip as int }).at()),
{
    let (f, chip) = (x.f.values(), x.who.nodes@[b].chip as int);
    let own = Windowed { g, f, chip };
    let (at, t) = (own.at(), own.ty());
    lemma_windowed_tables(x, b, n, g);
    lemma_windowed_sizes(x, b, n, g);
    lemma_array_as_one(u, own.before(), g.s.pool, chip, t);
    lemma_mul_basics(g.s.dim as int);
    lemma_arrays_lie(u, at, as_one_head(t).shape);
}

/// **What was found is such a node behind the step's own store**, in one unit.
proof fn lemma_windowed_owes(
    x: NodesAsked<'_>,
    u: Lowered,
    b: int,
    n: WindowedNote,
    g: AttentionFound,
    asks: Seq<PortAsked>,
)
    requires
        x.right() && 0 <= b < x.who.nodes@.len() && x.held().given(u, asks, b),
        x.held().is_unit(u) && is_noted(x, b, n, g) && is_seen(x, b, g) && lies_right(x, u, b, g),
        x.asked.contract.body@[b].args@.len() == 3 && x.who.nodes@[b].chip < x.f.it().chips,
        head_right(x.held(), b, ProvedOperator::AttentionScaled, g.words, g.z.rows),
        operand_right(
            x.held(),
            asks,
            b,
            0,
            read_so(x.f.values(), OperatorInput::Rows(g.given.0), None),
        ),
    ensures
        u.node_owed(b),
{
    reveal(read_operand);
    reveal(ProvedOperator::stands);
    let (h, f, chip) = (x.held(), x.f.values(), x.who.nodes@[b].chip as int);
    let own = Windowed { g, f, chip };
    let (at, t) = (own.at(), own.ty());
    lemma_unit(h, u);
    assert(u.rd.codecs == u.sem.codecs) by {
        reveal(HeldAgainst::is_unit);
    }
    assert(u.k.body[b] == read_body_node(h.c.body@[b]));
    lemma_windowed_text(x, u, b, n, g);
    lemma_windowed_arrays(x, u, b, n, g);
    let one = as_one_head(t);
    assert(is_pool(one) && t.element is U16 && t.shape[0] == g.z.pages && t.shape[1] == g.z.page)
        by {
        reveal(windowed_there);
        lemma_is_pool_as_one(t);
    }
    lemma_said(x, u, b, g, at, (one, means::reshape(own.before(), one)));
    lemma_half_there(u, b, at, 0);
    lemma_half_there(u, b, at, 1);
    lemma_windowed_reads_there(u, b, own);
    if stands_there(u, b, at) {
        lemma_windowed_answers(u, b, own);
    }
    assert(is_found(u, b, 0, OperandMeaning::Rows((f.m)(g.given.0)))) by {
        reveal(operand_right);
    }
    lemma_found_one(u, b, 0, OperandMeaning::Rows((f.m)(g.given.0)));
    reveal(head_right);
    lemma_is_operator::<AttendScaled>(u.sem, u.k.body[b].op, attr_words(g.words));
    lemma_has_shape(u, b, g.z.rows as int, type_seen(f, x.who.nodes@[b].at));
    lemma_reading_owes::<AttendScaled>(u, b, at, g.z.rows as int);
}

} // verus!
