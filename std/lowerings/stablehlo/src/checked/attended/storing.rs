//! **An attention whose pinned kernel stores the step's rows itself**
//! ([`LoweringNote::StoredAndAttended`]): the check that the call which the note names is the
//! contract's node (`check_stored_and_attended`).
//!
//! The text has no store of its own there. What the node owes is said behind a store of our own
//! ([`super::node`]), so the proof imagines one: of the rows as the kernel left them, by the slots
//! that the note names, over the pool as it came in. The pool that the kernel gives back is that
//! store's, element by element, and its rows read back as the numbers of the step's own nodes
//! (`proofs/storing_reads.rs`). The step's tables and slots are found by `find_step`, one finding
//! for this node and for the pool that comes back. The keys and the values are the node's own
//! operands, as the text gives them to the kernel.
#![allow(
    non_shorthand_field_patterns,
    reason = "the verus! macro writes a field pattern `x` out as `x: x`"
)]
use super::super::asked::No;
#[cfg(verus_keep_ghost)]
use super::super::bytes::named::Lies;
use super::super::held::*;
#[cfg(verus_keep_ghost)]
use super::super::held::node_right; // the contract's own word of that name is another
use super::super::nodes::{check_head, check_operand};
use super::super::note::LoweringNote;
#[cfg(verus_keep_ghost)]
use super::super::note::ModuleValues;
#[cfg(verus_keep_ghost)]
use super::super::noted::*;
use super::super::paged::PagedSeen;
#[cfg(verus_keep_ghost)]
use super::super::pool::called::lemma_library_step;
use super::super::pool::step::find_step;
#[cfg(verus_keep_ghost)]
use super::super::pool::{
    first_of,
    step::{is_step_of, is_taken, lemma_step_found, step_found, Taken},
};
#[cfg(verus_keep_ghost)]
use super::super::unit::{kernels_keep, SeenAs, ValueSeen};
#[cfg(verus_keep_ghost)]
use super::{is_array, lemma_argument_lies, lemma_arrays_lie, node::*, tables::*};
use super::check_goes_on;
use crate::emit::OperatorInput;
use crate::ir::Element;
#[cfg(verus_keep_ghost)]
use crate::ir::float_format;
#[cfg(verus_keep_ghost)]
use crate::meaning::{border::*, means, ops::*, unit::*, wire::*, RunStart};
use crate::proofs::operators::ProvedOperator;
#[cfg(verus_keep_ghost)]
use crate::proofs::{
    attended::*, attention_stores::*, compose::*, member_list::reads_back, module::input,
    operators::lemma_is_operator, rows::*, store::*, stored::*, storing_call::*, storing_reads::*,
};
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::op::attr_words;
#[cfg(verus_keep_ghost)]
use coral_op_dense::attention::{attention_exact, Attend};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::{kernel_contract::*, memory::*};
use coral_spec::execution::memory::Affine;
#[cfg(verus_keep_ghost)]
use crate::calls::believed::is_listed_with;
use crate::calls::PinnedCall;
use crate::checked::pool::step::StepSeen;
use crate::meaning::HloMeaning;
use crate::proofs::storing_call::StoringArrays;
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- What is found
/// **What the check has found of the module and of the contract**, for the proof.
#[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "read by proofs alone"))]
ghost struct Storing {
    /// The note's kernel.
    call: PinnedCall,
    /// Its words.
    words: Seq<nat>,
    /// What it is given.
    x: StoringArrays,
    /// The pool that it gives back.
    left: HloMeaning,
    /// The step's tables and slots.
    step: StepSeen,
    /// The pool and the tables again, for the ports.
    s: PagedSeen,
    /// The two operands.
    halves: ((nat, nat, Affine), (nat, nat, Affine)),
    /// The chip.
    chip: int,
}

impl Storing {
    /// **The store that is imagined**: of the rows as the kernel left them.
    spec fn store(self, f: ModuleValues) -> PoolStore {
        self.step.store(
            f,
            (0, self.chip),
            (
                rows_left(self.call, self.x, self.chip, 0),
                rows_left(self.call, self.x, self.chip, 1),
            ),
        )
    }

    /// The call in one run.
    spec fn call_at(self, w: RunStart) -> StoringCall {
        storing_at(self.call, self.x, w, self.chip)
    }

    /// As the proof of a node takes it: the call reads the pool that this store leaves.
    spec fn at(self, f: ModuleValues) -> AttentionAt {
        let store = self.store(f);
        AttentionAt {
            z: storing_sizes(self.call),
            calls: |w: RunStart| self.call_at(w).behind(w, self.call.kernel()),
            words: self.words,
            x: AttentionArrays {
                queries: self.x.queries,
                pool: own_left(store.at.t, store.at.rows, store.kept),
                pages: self.x.pages,
                lens: self.x.lens,
                starts: self.x.starts,
            },
            chip: self.chip,
            s: self.s,
            t: self.step.t,
            store,
            keys: self.halves.0,
            values: self.halves.1,
        }
    }
}

/// The pool and the tables of a step, as the ports of the two operands are asked for them.
spec fn paged_of(x: StepSeen) -> PagedSeen {
    PagedSeen {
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
        window: None,
    }
}

/// **The text has the storing kernel's call there, with the step's tables**: node `b` is its rows,
/// and the kernel is a listed one, believed to store and to attend.
#[verifier::opaque]
spec fn storing_there(u: Lowered, b: int, f: ModuleValues, g: Storing) -> bool {
    let (z, x, step) = (storing_sizes(g.call), g.x, g.step);
    &&& stores_and_attends(g.call, g.words, x, (u.nodes[b].m, g.left))
    &&& is_listed_with(g.call.kernel(), z.dim)
    &&& u.nodes[b].chip == g.chip && 0 <= g.chip < u.p.chips
    &&& step_found(u.p, u.k, f, step, g.chip) && g.s == paged_of(step)
    &&& x.pool == (f.m)(step.pool.value) && x.pages == (f.m)(step.pages.value)
    &&& x.lens == (f.m)(step.lens.value) && x.starts == (f.m)(step.starts.value)
    &&& step.rows == z.rows && step.dim == z.dim && step.many == z.pages
    &&& step.t.page == z.page && step.t.requests == z.requests && step.t.listed == z.listed
    &&& step.pool_ty() == pool_kept(g.call) && step.heads == 1 && step.head == step.dim
    &&& forall|w: RunStart|
        w.kernels == u.rd.kernels && w.decode == decoded_by(u.rd) ==> #[trigger] kernel_stores(
            w,
            g.call,
        )
    &&& forall|w: RunStart|
        w.kernels == u.rd.kernels && w.decode == decoded_by(u.rd)
            ==> #[trigger] kernel_attends_behind(w, g.call)
}

/// Operand `half + 1` goes on with the rows that the kernel is given.
spec fn half_given(u: Lowered, b: int, g: Storing, half: int) -> bool {
    let own = if half == 0 {
        g.halves.0
    } else {
        g.halves.1
    };
    &&& goes_on_with(u, b, own, (g.s, half), (g.step.rows, g.chip))
    &&& u.nodes[own.1 as int].m == if half == 0 {
        g.x.keys
    } else {
        g.x.values
    }
}

// ---------------------------------------------------------------- One run
/// The call has the step's tables.
proof fn lemma_reads_step(u: Lowered, b: int, f: ModuleValues, g: Storing, r: ProgramLaunch)
    requires
        storing_there(u, b, f, g) && u.happened(r),
    ensures
        ({
            let (w, y) = (u.start(r), g.at(f).read(u.start(r), r.args));
            &&& reads_step(g.step.tables(f, g.store(f)), y, w, r.args)
            &&& step_there(u.p, u.k, g.step.tables(f, g.store(f)))
        }),
{
    let (w, y, step) = (u.start(r), g.at(f).read(u.start(r), r.args), g.step);
    let (s, xs) = (g.store(f), g.call_at(w).xs);
    reveal(storing_there);
    lemma_step_found(u.p, u.k, f, step, (0, g.chip), (s.kept.keys, s.kept.values));
    let t = step.tables(f, s);
    assert(t.pages.m() == g.x.pages && t.lens.m() == g.x.lens && t.starts.m() == g.x.starts) by {
        reveal(step_found);
        reveal(is_taken);
        assert(t.pages.ty() == f.ty(step.pages.value));
        assert(t.lens.ty() == f.ty(step.lens.value));
        assert(t.starts.ty() == f.ty(step.starts.value));
    }
    assert(xs[4] == (g.x.pages)(w) && xs[5] == (g.x.lens)(w) && xs[6] == (g.x.starts)(w));
    reveal(reads_step);
}

/// **In a launch the call stands behind the store that is imagined**, and the kernel gives what is
/// believed of it.
proof fn lemma_storing_run(u: Lowered, b: int, f: ModuleValues, g: Storing, r: ProgramLaunch)
    requires
        storing_there(u, b, f, g) && u.happened(r),
    ensures
        ({
            let (w, at) = (u.start(r), g.at(f));
            let y = at.read(w, r.args);
            &&& calls_so(at, w) && y.call.chip == g.chip && 0 <= g.chip < w.chips && w.exact
            &&& of_one_step(g.call_at(w), y, w, g.call.kernel()) && launch_says(y, w)
            &&& stands_behind(y, w, at.x.pool)
            &&& kernel_stores(w, g.call) && kernel_attends_behind(w, g.call)
            &&& is_listed_with(g.call.kernel(), storing_sizes(g.call).dim)
        }),
{
    let (w, at, run) = (u.start(r), g.at(f), (r.args, r.m0, true, r.own));
    let (y, s) = (at.read(w, r.args), g.store(f));
    lemma_reads_step(u, b, f, g, r);
    assert(launched(u.p, u.k, r.args, r.m0)) by {
        reveal(Lowered::happened);
    }
    lemma_step_says(u.p, u.rd, u.k, g.step.tables(f, s), run, y);
    lemma_decoded(u.p, u.rd, launch_of(u.k), (r.args, r.m0), true, r.own);
    assert(w.exact && w.chips == u.p.chips) by {
        reveal(world);
    }
    reveal(storing_there);
    let made = (u.nodes[b].m, g.left);
    assert(calls_so(at, w)) by {
        reveal(calls_so);
    }
    assert(y.call.tables_right(y.live)) by {
        reveal(launch_says);
    }
    lemma_is_one_step(g.call, g.words, g.x, made, w, y);
    lemma_storing_stands(g.call, g.words, g.x, made, w, g.chip);
    assert forall|v: RunStart| (#[trigger] (s.kept.slots)(v)).ty.shape == seq![s.at.rows] by {
        assert(s.at.typed() && s.kept.slots == first_of(g.step.slots, g.step.rows)) by {
            lemma_step_found(u.p, u.k, f, g.step, (0, g.chip), (s.kept.keys, s.kept.values));
        }
        lemma_first_words(s, v);
    }
    lemma_own_left(s.at.t, s.at.rows, s.kept);
    lemma_stands_behind(g.call_at(w), y, w, g.call, at.x.pool);
}

// ---------------------------------------------------------------- What a node rests on
/// So the node stands behind it.
proof fn lemma_storing_stands_there(u: Lowered, b: int, f: ModuleValues, g: Storing)
    requires
        storing_there(u, b, f, g),
    ensures
        stands_there(u, b, g.at(f)),
{
    let at = g.at(f);
    assert forall|r: ProgramLaunch| #[trigger] u.happened(r) implies calls_so(at, u.start(r))
        && stands_behind(at.read(u.start(r), r.args), u.start(r), at.x.pool) by {
        lemma_storing_run(u, b, f, g, r);
    }
    reveal(storing_there);
    assert(at.s.pool.element is U16) by {
        reveal(step_found);
        reveal(is_taken);
        lemma_step_found(
            u.p,
            u.k,
            f,
            g.step,
            (0, g.chip),
            (at.store.kept.keys, at.store.kept.values),
        );
        reveal(StoredRows::typed);
    }
    reveal(stands_there);
}

/// Its rows are the operator's.
proof fn lemma_storing_answers(u: Lowered, b: int, f: ModuleValues, g: Storing)
    requires
        storing_there(u, b, f, g),
    ensures
        answers_there::<Attend>(u, b, g.at(f)),
{
    let at = g.at(f);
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
        attention_exact(at.words, taken_from(y, w, at.x.queries, (i, q), from)) matches Some(v)
            ==> is_row(out, at.chip, i) && row_of(out, at.chip, i) == v
    }) by {
        let (w, y) = (u.start(r), at.read(u.start(r), r.args));
        lemma_storing_run(u, b, f, g, r);
        reveal(storing_there);
        lemma_row_attended_behind(
            g.call,
            g.words,
            g.x,
            (u.nodes[b].m, g.left),
            w,
            (y, at.x.pool),
            (i, q),
        );
        assert(at.sees_from(w, r.args, i, q) == 0);
        lemma_taken_from_first(y, w, at.x.queries, (i, q));
    }
    reveal(answers_there);
}

/// What is stored of an operand's own rows reads back as them.
proof fn lemma_storing_half(u: Lowered, b: int, f: ModuleValues, g: Storing, half: int)
    requires
        storing_there(u, b, f, g) && half_given(u, b, g, half) && 0 <= half < 2,
    ensures
        half_there(u, b, g.at(f), half),
{
    reveal(reads_back);
    let at = g.at(f);
    let new = u.nodes[at.operand(half).1 as int].m;
    assert forall|r: ProgramLaunch, h: int, q: int|
        #![trigger u.happened(r), at.read(u.start(r), r.args).call.is_row_of(h, q)]
        u.happened(r) && at.read(u.start(r), r.args).call.is_row_of(h, q) implies reads_back(
        u.start(r),
        new,
        at.bits(half),
        (at.chip, h),
    ) by {
        let (w, y) = (u.start(r), at.read(u.start(r), r.args));
        lemma_storing_run(u, b, f, g, r);
        reveal(storing_there);
        let made = (u.nodes[b].m, g.left);
        lemma_left_reads_back((g.call, g.words), g.x, made, w, y, (h, q), half);
    }
    assert(sums_old(at.s)) by {
        reveal(storing_there);
    }
    reveal(half_there);
}

/// An array that the program takes there is that array.
pub(super) proof fn lemma_taken_lies(u: Lowered, f: ModuleValues, x: Taken, c: int)
    requires
        is_taken(u.p, launch_of(u.k), f, x, c),
    ensures
        is_array(u, (f.m)(x.value), x.at, c, f.ty(x.value).shape),
{
    reveal(is_taken);
    lemma_argument_lies(u, (x.take as int, x.value.0 as int), f.ty(x.value), x.at, c);
}

/// Two names of one array: the value is there by either.
pub(super) proof fn lemma_same_array(
    u: Lowered,
    x: HloMeaning,
    (a, b): (Lies, Lies),
    c: int,
    shape: Seq<u64>,
)
    requires
        is_array(u, x, a, c, shape) && a.array() == b.array(),
    ensures
        is_array(u, x, b, c, shape),
{
    reveal(is_array);
}

/// The arrays, and what the contract asks of the tables.
proof fn lemma_storing_said(u: Lowered, b: int, f: ModuleValues, g: Storing)
    requires
        storing_there(u, b, f, g),
    ensures
        arrays_there(u, g.at(f)) && tables_said(u, g.at(f)),
{
    let (at, step, s) = (g.at(f), g.step, g.store(f));
    reveal(storing_there);
    lemma_step_found(u.p, u.k, f, step, (0, g.chip), (s.kept.keys, s.kept.values));
    let t = step.tables(f, s);
    assert(step_there(u.p, u.k, t));
    reveal(step_found);
    lemma_taken_lies(u, f, step.pool, g.chip);
    lemma_taken_lies(u, f, step.pages, g.chip);
    lemma_taken_lies(u, f, step.lens, g.chip);
    lemma_taken_lies(u, f, step.starts, g.chip);
    lemma_pool_type(u, b, f, g);
    assert(f.ty(step.pages.value).shape == seq![step.t.requests, step.t.listed] && f.ty(
        step.lens.value,
    ).shape == seq![step.t.requests] && f.ty(step.starts.value).shape == seq![
        (step.t.requests + 1) as u64,
    ]) by {
        reveal(step_there);
    }
    assert(0 < step.t.requests < u64::MAX && 0 < step.t.page) by {
        reveal(step_there);
    }
    assert(step.pages.at.array() == step.t.table.array() && step.lens.at.array()
        == step.t.lens.array() && step.starts.at.array() == step.t.starts.array() && !float_format(
        step.t.table.element,
    ) && !float_format(step.t.lens.element) && !float_format(step.t.starts.element)) by {
        reveal(step_there);
        reveal(table_there);
    }
    lemma_same_array(
        u,
        g.x.pages,
        (step.pages.at, step.t.table),
        g.chip,
        f.ty(step.pages.value).shape,
    );
    lemma_same_array(u, g.x.lens, (step.lens.at, step.t.lens), g.chip, f.ty(step.lens.value).shape);
    lemma_same_array(
        u,
        g.x.starts,
        (step.starts.at, step.t.starts),
        g.chip,
        f.ty(step.starts.value).shape,
    );
    assert(0 < step.dim) by {
        reveal(stores_and_attends);
        reveal(is_storing);
    }
    vstd::arithmetic::mul::lemma_mul_basics(step.dim as int);
    lemma_arrays_lie(u, at, step.pool_ty().shape);
    assert(tables_said(u, at)) by {
        reveal(step_there);
        assert forall|m: Mem, args: Args| #[trigger]
            ints_hold(u.k.events[0].int_pre, m, args) implies launch_right(at, m, args) by {
            assert(step_is(t, m, args));
        }
        reveal(tables_said);
    }
}

/// The pool's type in the module is the step's.
proof fn lemma_pool_type(u: Lowered, b: int, f: ModuleValues, g: Storing)
    requires
        storing_there(u, b, f, g),
    ensures
        f.ty(g.step.pool.value) == g.step.pool_ty() && g.step.pool.at.element is U16,
{
    reveal(storing_there);
    reveal(stores_and_attends);
    reveal(typed_as);
    reveal(step_found);
    reveal(is_taken);
    let w = arbitrary::<RunStart>();
    assert((g.x.pool)(w).ty == pool_kept(g.call));
    assert(input(g.step.pool.value.0 as int, f.ty(g.step.pool.value))(w).ty == f.ty(
        g.step.pool.value,
    ));
}

/// **An attention whose kernel stores the step's rows itself owes nothing.**
proof fn lemma_storing_owes(u: Lowered, b: int, f: ModuleValues, g: Storing)
    requires
        0 <= b < u.k.body.len() && u.k.body[b].args.len() == 3,
        is_operator::<Attend>(u.sem, u.k.body[b].op, g.words) && u.node_shaped(
            b,
            g.step.rows as int,
        ),
        u.rd.codecs == u.sem.codecs,
        u.operand_is(b, 0, OperandMeaning::Rows(g.x.queries)),
        storing_there(u, b, f, g) && half_given(u, b, g, 0) && half_given(u, b, g, 1),
    ensures
        u.node_owed(b),
{
    lemma_storing_stands_there(u, b, f, g);
    lemma_storing_answers(u, b, f, g);
    lemma_storing_said(u, b, f, g);
    lemma_storing_half(u, b, f, g, 0);
    lemma_storing_half(u, b, f, g, 1);
    lemma_behind_owes::<Attend>(u, b, g.at(f), g.step.rows as int);
}

// ---------------------------------------------------------------- The check
/// **Whether node `b` is the attention that its note says**, by the kernel that stores the step's
/// rows: with the contract's words, of the query, the pool's old rows and the step's own ones that
/// the contract names.
///
/// # Errors
/// What of the node, of the text or of the contract is another, by its name.
pub(crate) fn check_stored_and_attended(
    x: NodesAsked<'_>,
    b: usize,
    note: &LoweringNote,
    asks: &mut Vec<PortAsked>,
) -> (r: Result<(), No>)
    requires
        x.right() && b < x.who.nodes@.len(),
        x.who.nodes@[b as int].note < x.f.noted().len(),
        *note == x.f.noted()[x.who.nodes@[b as int].note as int],
        note.holds(x.f.values()) && note is StoredAndAttended && !x.held().is_everywhere(b as int)
            && x.held().tokens_of(b as int) is None,
    ensures
        old(asks)@.is_prefix_of(final(asks)@),
        r is Ok ==> node_right(x.held(), final(asks)@, b as int),
{
    proof {
        reveal(ProvedOperator::stands);
    }
    let LoweringNote::StoredAndAttended { words, queries, keys, values, value, .. } = note else {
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
    let of = (x.steps.whole(), x.steps);
    let step = find_step(x.asked, of, &contract.events[0].writes, note, chip)?;
    check_head(x, b, ProvedOperator::Attention, words, step.rows, *value)?;
    let s = PagedSeen {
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
    let (new_keys, first) = check_goes_on(x, b, (&s, 0), step.rows)?;
    let (new_values, second) = check_goes_on(x, b, (&s, 1), step.rows)?;
    if new_keys.0 != keys.0 || new_values.0 != values.0 {
        return Err("a kernel that is given other rows than those which the contract names");
    }
    check_operand(x, (b, 0), OperatorInput::Rows(*queries), (None, None), asks)?;
    proof {
        let h = x.held();
        let g = found(x.f.values(), *note, (step, s), (first@, second@), chip as int);
        assert forall|u: Lowered| #[trigger] h.given(u, asks@, b as int) implies u.node_owed(
            b as int,
        ) by {
            assert(h.is_unit(u)) by {
                reveal(HeldAgainst::given);
            }
            lemma_found_storing(x, u, b as int, *note, g, asks@);
        }
        reveal(node_right);
    }
    Ok(())
}

/// What was found, of a note.
spec fn found(
    f: ModuleValues,
    note: LoweringNote,
    (step, s): (StepSeen, PagedSeen),
    halves: ((nat, nat, Affine), (nat, nat, Affine)),
    chip: int,
) -> Storing
    recommends
        note is StoredAndAttended,
{
    match note {
        LoweringNote::StoredAndAttended {
            words,
            call,
            queries,
            keys,
            values,
            pool,
            pages,
            lens,
            starts,
            left,
            ..
        } => Storing {
            call,
            words: attr_words(words@),
            x: StoringArrays {
                queries: (f.m)(queries),
                keys: (f.m)(keys),
                values: (f.m)(values),
                pool: (f.m)(pool),
                pages: (f.m)(pages),
                lens: (f.m)(lens),
                starts: (f.m)(starts),
            },
            left: (f.m)(left),
            step,
            s,
            halves,
            chip,
        },
        _ => arbitrary(),
    }
}

/// **What was found is such a node**, in one unit.
proof fn lemma_found_storing(
    x: NodesAsked<'_>,
    u: Lowered,
    b: int,
    note: LoweringNote,
    g: Storing,
    asks: Seq<PortAsked>,
)
    requires
        x.right() && 0 <= b < x.who.nodes@.len() && x.held().given(u, asks, b),
        x.held().is_unit(u) && x.who.nodes@[b].note < x.f.noted().len() && note
            == x.f.noted()[x.who.nodes@[b].note as int],
        x.asked.contract.body@[b].args@.len() == 3 && x.who.nodes@[b].chip < x.f.it().chips,
        note.holds(x.f.values()) && is_step_of(g.step, note) && step_found(
            x.f.it().program(),
            read_contract(*x.asked.contract),
            x.f.values(),
            g.step,
            g.chip,
        ),
        g.s == paged_of(g.step) && g.chip == x.who.nodes@[b].chip,
        g == found(x.f.values(), note, (g.step, g.s), g.halves, g.chip),
        half_given(u, b, g, 0) && half_given(u, b, g, 1),
        note matches LoweringNote::StoredAndAttended { words, queries, value, .. } && {
            &&& x.who.nodes@[b].at == (ValueSeen { value, bits_of: None, of: SeenAs::Itself })
            &&& head_right(x.held(), b, ProvedOperator::Attention, words@, g.step.rows)
            &&& operand_right(
                x.held(),
                asks,
                b,
                0,
                read_so(x.f.values(), OperatorInput::Rows(queries), None),
            )
        },
    ensures
        u.node_owed(b),
{
    reveal(read_operand);
    reveal(ProvedOperator::stands);
    let (h, f) = (x.held(), x.f.values());
    lemma_unit(h, u);
    assert(u.p == x.f.it().program()) by {
        reveal(HeldAgainst::is_unit);
    }
    assert(u.k.body[b] == read_body_node(h.c.body@[b]));
    if let LoweringNote::StoredAndAttended { words, queries, value, .. } = note {
        assert(u.nodes[b].chip == g.chip && u.nodes[b].m == (f.m)(value));
        assert(storing_there(u, b, f, g)) by {
            reveal(LoweringNote::holds);
            reveal(is_step_of);
            lemma_library_step(g.step, note, f);
            assert(note.asks(u.rd)) by {
                reveal(HeldAgainst::is_unit);
                reveal(kernels_keep);
            }
            reveal(storing_there);
        }
        assert(is_found(u, b, 0, OperandMeaning::Rows((f.m)(queries)))) by {
            reveal(operand_right);
        }
        lemma_found_one(u, b, 0, OperandMeaning::Rows((f.m)(queries)));
        reveal(head_right);
        lemma_is_operator::<Attend>(u.sem, u.k.body[b].op, attr_words(words@));
        lemma_has_shape(u, b, g.step.rows as int, type_seen(f, x.who.nodes@[b].at));
        lemma_storing_owes(u, b, f, g);
    }
}

} // verus!
