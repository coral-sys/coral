//! **Every byte that a plan reads from an inbox must be one that the block's writer fills**
//! ([`check_reads`]). This is checked once for each plan at open. The host reads an inbox's bytes
//! in the inbox, and the kernels read them in what the plan's copies make of it. So the copies are
//! followed first (`InboxReadWalk::trace`). A buffer that a copy states equal to an inbox, by a
//! word pair in each direction over all of it, has the inbox's byte at each byte
//! (`InboxReadWalk::same`), and so has a buffer that starts at the same place of the same memory.
//! In any other buffer that a copy fills from the inbox, or that shares its memory, it is not known
//! where a byte lies (`InboxReadWalk::loose`). If the inbox has a byte that no writer fills, a plan
//! that reads such a buffer is refused.
//!
//! Then every term, view and name of the plan is checked over the range from the least to the most
//! that its index can be (`extreme`). If no writer fills some byte in that range, the read is
//! checked again at each value of one coordinate (`InboxReadWalk::by_item`): a kernel may read
//! every second word of a table, and then the words between need no writer. The rows of a client
//! leaf may lie like that.
//!
//! **The two words of a store that is read a window back** (`find_windows`, `record_window`) are
//! found by the facts that the copies of the block leave. The facts speak of buffers on the GPU,
//! whose bytes are the block's (`InboxReadWalk::same`).
//!
//! **A word that no table and no leaf fills may take a constant** (`find_consts`, in
//! `record_reads/consts.rs`). This is for a word of which the plan says only that it is at least
//! some number. The copy that brings the block states the fact, and verified startup checks that it
//! follows from the number (`written::const_laws`); the least such number is a right one. The word
//! takes it only where nothing else rests on the word. If the plan also reads the word in a place,
//! a guard, a count, a name or a launch, or a value lies in it, the word has no writer. A table
//! takes constants too where two such facts, one from below and one from above, give each of its
//! words exactly one number, as in "word `r` is `r`". A table whose bounds leave a choice has no
//! writer. A bound that the numbers break refuses the plan.
//!
//! **The lists of blocks are found the same way** (`find_runs`, in `record_reads/runs.rs`). A
//! kernel that takes its runs of batch tokens in blocks of a fixed size reads tables that say which
//! blocks there are, and its facts say what the tables hold. The places of the tables, their sizes
//! and the batch tokens in a block are read off these facts.
//!
//! **So are the lists that divide a step's requests between two kernels** (`find_beside`, in
//! `record_reads/beside.rs`), in a step that takes pieces of prompts together with requests that
//! have proposed tokens.
//!
//! **No proof uses this walk.** It refuses plans early. What a record proves rests on
//! `block_checked` and `verify_deployment`.
//!
//! **What it does not cover:**
//!
//! - The bytes of a staging slot that no copy filled, when every byte of the inbox that fills the
//!   slot has a writer: they are not an inbox's bytes.
//! - A plan without an inbox part, which is one whose host inboxes neither a word pair nor a client
//!   leaf names. For the load plan, the loader's own premise says that its host buffers are filled.
//!   For a plan that updates the block table, it is the check of that plan when the table is
//!   opened. Nothing covers any other plan without a part that reads a host buffer.
use super::record_check::{InboxPart, InvocationPlaces};
use super::record_group_lists::{find_groups, GroupsListPlan};
use super::record_numbers::{find_numbers, NumbersPlan};
use super::record_window::{find_window, BlockSpan, WindowWritePlan};
use super::record_write_beside::SplitListTable;
use super::record_write_runs::RunsWritePlan;
use super::record_write_states::StateWritePlan;
use super::record_writer::{
    AuxiliaryInputWritePlan, CellsWritePlan, ConstWriteSpec, LeafWriteSpec, PlanBlockWriter,
    WriterFault,
};
use coral_plan_devices::copy::{host::pair_of, check_is_host};
use coral_plan_ir::data::{
    AffineData, ArgData, AssertData, BindingData, CellData, ContractData, DeploymentData,
    EventData, FrameData, LaunchData, LinearData, PinData, TargetData, VarData, ViewData, WordData,
};
use coral_spec::model::value::WordKindData;
use coral_plan_input_tables::column::Column;
use coral_plan_ir::ids::BufferIx;
use vstd::prelude::*;
#[cfg(verus_keep_ghost)]
use {coral_plan_ir::bounds::input_bounds_ok, coral_spec::execution::memory::word_width};
use coral_plan_ir::data::kind_width;

mod beside;
mod consts;
mod runs;

verus! {

// ---------------------------------------------------------------- The least and the most a term
// can be
/// `n` zeros.
fn zeros(n: usize) -> (r: Vec<i64>)
    ensures
        r@.len() == n,
{
    let mut r: Vec<i64> = Vec::new();
    while r.len() < n
        invariant
            r@.len() <= n,
        decreases n - r@.len(),
    {
        r.push(0);
    }
    r
}

/// Adds `c` to entry `p` of `coefs`; `None` where there is no such entry or no such number.
fn add_at(coefs: &mut Vec<i64>, p: u64, c: i64) -> (r: Option<()>)
    ensures
        final(coefs)@.len() == old(coefs)@.len(),
{
    if p >= coefs.len() as u64 {
        return None;
    }
    let x = coefs[p as usize].checked_add(c)?;
    coefs.set(p as usize, x);
    Some(())
}

/// Adds `c * (b - 1)`, the end of a coordinate below bound `b`, to the constant `sum` and the
/// parameters' coefficients.
fn add_end(coefs: &mut Vec<i64>, sum: i64, c: i64, b: &LinearData) -> (r: Option<i64>)
    ensures
        final(coefs)@.len() == old(coefs)@.len(),
{
    if !b.stride_terms.is_empty() {
        return None;
    }
    let mut i: usize = 0;
    while i < b.terms.len()
        invariant
            coefs@.len() == old(coefs)@.len(),
        decreases b.terms@.len() - i,
    {
        match &b.terms[i].1 {
            VarData::Param(p) => add_at(coefs, p.0, c.checked_mul(b.terms[i].0)?)?,
            _ => return None,
        }
        i += 1;
    }
    sum.checked_add(c.checked_mul(b.constant.checked_sub(1)?)?)
}

/// **The most (`up`) or the least that `l` can be**, over the coordinates below `bounds` and the
/// parameters in their ranges. Each coordinate is first replaced by its end, as a term of the
/// parameters, so that `d + p` with `d < n - p` gives `n - 1`. `None`: not known. If a bound is
/// never above 0, the most is less than the least.
pub(super) fn extreme(l: &LinearData, bounds: &[LinearData], params: &[(i64, i64)], up: bool) -> (r:
    Option<i64>) {
    if !l.stride_terms.is_empty() {
        return None;
    }
    let mut coefs = zeros(params.len());
    let mut sum = l.constant;
    let mut i: usize = 0;
    while i < l.terms.len()
        invariant
            coefs@.len() == params@.len(),
        decreases l.terms@.len() - i,
    {
        let c = l.terms[i].0;
        match &l.terms[i].1 {
            VarData::Param(p) => add_at(&mut coefs, p.0, c)?,
            VarData::Dim(k) => {
                if *k >= bounds.len() as u64 {
                    return None;
                }
                if c != 0 && (c > 0) == up {
                    sum = add_end(&mut coefs, sum, c, &bounds[*k as usize])?;
                }
            },
            _ => return None,
        }
        i += 1;
    }
    let mut p: usize = 0;
    while p < params.len()
        invariant
            coefs@.len() == params@.len(),
        decreases params@.len() - p,
    {
        let c = coefs[p];
        let x = if (c > 0) == up {
            params[p].1
        } else {
            params[p].0
        };
        sum = sum.checked_add(c.checked_mul(x)?)?;
        p += 1;
    }
    Some(sum)
}

/// Bytes of the block that one table or leaf fills: `len` bytes from `from` on, and `len` bytes at
/// each further `step`, all before `to`.
struct Filled {
    from: usize,
    to: usize,
    step: usize,
    len: usize,
}

impl Filled {
    /// Byte `b` of the block is one of them.
    spec fn has(self, b: int) -> bool {
        self.from <= b < self.to && self.step > 0 && (b - self.from) % (self.step as int) < self.len
    }

    /// The end of the unbroken run of filled bytes that starts at `at`. `None`: byte `at` is not
    /// filled.
    fn run_from(&self, at: usize) -> (r: Option<usize>)
        ensures
            r matches Some(e) ==> at < e && forall|b: int| at <= b < e ==> #[trigger] self.has(b),
            r is None ==> !self.has(at as int),
    {
        if at < self.from || at >= self.to || self.step == 0 {
            return None;
        }
        let into = (at - self.from) % self.step;
        if into >= self.len {
            return None;
        }
        let rest = self.len - into;
        let end = if rest > self.to - at {
            self.to
        } else {
            at + rest
        };
        assert forall|b: int| at <= b < end implies #[trigger] self.has(b) by {
            lemma_still_in_item(*self, at as int, b);
        }
        Some(end)
    }
}

/// Bytes `at` to `b` lie in one row: if the first is filled and the row's bytes reach as far as the
/// last, the last is filled too.
proof fn lemma_still_in_item(x: Filled, at: int, b: int)
    requires
        x.from <= at <= b < x.to && 0 < x.step,
        (at - x.from) % (x.step as int) + (b - at) < x.len,
    ensures
        x.has(b),
{
    let (step, d) = (x.step as int, at - x.from);
    let into = d % step;
    vstd::arithmetic::div_mod::lemma_mod_bound(d, step);
    vstd::arithmetic::div_mod::lemma_mod_bound(b - x.from, step);
    if into + (b - at) < step {
        vstd::arithmetic::div_mod::lemma_fundamental_div_mod(d, step);
        vstd::arithmetic::mul::lemma_mul_is_commutative(step, d / step);
        vstd::arithmetic::div_mod::lemma_fundamental_div_mod_converse(
            b - x.from,
            step,
            d / step,
            into + (b - at),
        );
    }
}

/// Byte `b` of the block is one that the writer of a table or a leaf fills.
#[verifier::opaque]
spec fn is_filled(spans: Seq<Filled>, b: int) -> bool {
    exists|i: int| 0 <= i < spans.len() && (#[trigger] spans[i]).has(b)
}

/// Byte `b` of the block is one of a word that takes a constant.
#[verifier::opaque]
spec fn is_const(consts: Seq<ConstWriteSpec>, b: int) -> bool {
    exists|i: int|
        0 <= i < consts.len() && (#[trigger] consts[i]).at <= b < consts[i].at + word_width(
            consts[i].kind.den(),
        )
}

/// Byte `b` of the block is one of `n` words of `kind` from byte `at` on.
spec fn table_has(at: int, n: int, kind: WordKindData, b: int) -> bool {
    at <= b < at + n * word_width(kind.den())
}

/// Byte `b` is one of the words of a store of pages: its starts, lengths, slots or first listed
/// pages.
spec fn cells_have(c: CellsWritePlan, b: int) -> bool {
    ||| table_has(c.starts_at as int, c.requests + 1, c.kind, b)
    ||| table_has(c.lens_at as int, c.requests as int, c.kind, b)
    ||| table_has(c.slots_at as int, c.tokens as int, c.slot_kind, b)
    ||| (c.first_at matches Some(at) && table_has(at as int, c.requests as int, c.kind, b))
}

/// Byte `b` is one of a store's words. Each batched request writes `keeps` units.
spec fn state_has(s: StateWritePlan, b: int) -> bool {
    ||| table_has(s.from_at as int, s.requests as int, s.kind, b)
    ||| table_has(s.to_at as int, s.requests * s.keeps, s.kind, b)
    ||| (s.cell_at matches Some(at) && table_has(at as int, s.requests as int, s.kind, b))
    ||| table_has(s.has_at as int, s.requests as int, s.has_kind, b)
    ||| (s.starts_at matches Some((at, kind)) && table_has(at as int, s.requests + 1, kind, b))
    ||| (s.cut_at matches Some((at, kind)) && table_has(at as int, s.requests + 1, kind, b))
}

/// Byte `b` is one of row `r`'s words in leaf `l`.
spec fn item_has(l: LeafWriteSpec, r: int, b: int) -> bool {
    &&& 0 <= r && b < l.span_end
    &&& l.span_start + r * l.row_stride <= b < l.span_start + r * l.row_stride + l.elem_count
        * l.elem_stride
}

/// Byte `b` is one of the words of some row of leaf `l`. A byte between two rows is not.
spec fn leaf_has(l: LeafWriteSpec, b: int) -> bool {
    exists|r: int| #[trigger] item_has(l, r, b)
}

/// Byte `b` is among the words of one of the first `n` stores of pages.
#[verifier::opaque]
spec fn cells_listed(cs: Seq<CellsWritePlan>, n: int, b: int) -> bool {
    exists|i: int| 0 <= i < n && cells_have(#[trigger] cs[i], b)
}

/// Byte `b` is among the words of one of the first `n` stores.
#[verifier::opaque]
spec fn states_have(ss: Seq<StateWritePlan>, n: int, b: int) -> bool {
    exists|i: int| 0 <= i < n && state_has(#[trigger] ss[i], b)
}

/// Byte `b` is among the words of one of the first `n` leaves.
#[verifier::opaque]
spec fn leaves_have(ls: Seq<LeafWriteSpec>, n: int, b: int) -> bool {
    exists|i: int| 0 <= i < n && leaf_has(#[trigger] ls[i], b)
}

/// Byte `b` is one of the words about auxiliary input values or about groups.
spec fn aux_inputs_have(w: AuxiliaryInputWritePlan, b: int) -> bool {
    let n = w.tokens as int;
    ||| (w.values matches Some(v) && (table_has(v.has_at as int, n, WordKindData::I32, b)
        || table_has(v.unit_at as int, n, WordKindData::I32, b) || (v.at_at matches Some(at)
        && table_has(at as int, n, WordKindData::I32, b))))
    ||| (w.groups matches Some(g) && (table_has(g.high_at as int, n, WordKindData::I32, b)
        || table_has(g.req_at as int, n, WordKindData::I32, b) || table_has(
        g.pos_at as int,
        n,
        WordKindData::I32,
        b,
    )))
}

/// **The bytes of the block that `w`'s tables and leaves have**: these and no others.
spec fn writer_has(w: PlanBlockWriter, b: int) -> bool {
    ||| cells_listed(w.cells_plans@, w.cells_plans@.len() as int, b)
    ||| (w.picks_plan matches Some(k) && table_has(k.at as int, k.entries as int, k.kind, b))
    ||| (w.feed_plan matches Some(f) && (table_has(
        f.has_at as int,
        f.tokens as int,
        WordKindData::I32,
        b,
    ) || table_has(f.src_at as int, f.tokens as int, WordKindData::I32, b)))
    ||| (w.aux_inputs_plan matches Some(x) && aux_inputs_have(x, b))
    ||| states_have(w.states_plan@, w.states_plan@.len() as int, b)
    ||| leaves_have(w.leaves_plan@, w.leaves_plan@.len() as int, b)
}

/// One more entry adds the bytes that it fills, and the others fill what they did before.
proof fn lemma_filled_more(spans: Seq<Filled>, x: Filled)
    ensures
        forall|b: int| #[trigger] is_filled(spans.push(x), b) <==> is_filled(spans, b) || x.has(b),
{
    reveal(is_filled);
    let more = spans.push(x);
    assert forall|b: int| #[trigger] is_filled(more, b) <==> is_filled(spans, b) || x.has(b) by {
        if is_filled(spans, b) {
            let i = choose|i: int| 0 <= i < spans.len() && (#[trigger] spans[i]).has(b);
            assert(more[i].has(b));
        }
        if x.has(b) {
            assert(more[spans.len() as int].has(b));
        }
        if is_filled(more, b) {
            let i = choose|i: int| 0 <= i < more.len() && (#[trigger] more[i]).has(b);
            assert(i < spans.len() ==> spans[i].has(b));
        }
    }
}

/// An entry of one step that fills the whole step is one unbroken run of bytes.
proof fn lemma_one_run(x: Filled)
    requires
        x.step == x.len && x.to == x.from + x.len && 0 < x.len,
    ensures
        forall|b: int| #[trigger] x.has(b) <==> x.from <= b < x.to,
{
    assert forall|b: int| #[trigger] x.has(b) <==> x.from <= b < x.to by {
        if x.from <= b < x.to {
            vstd::arithmetic::div_mod::lemma_mod_bound(b - x.from, x.step as int);
        }
    }
}

/// The bytes of a leaf's rows, told by the remainder of their distance from the leaf's first byte.
proof fn lemma_leaf_has(x: Filled, l: LeafWriteSpec)
    requires
        x.from == l.span_start && x.to == l.span_end && x.step == l.row_stride && x.len
            == l.elem_count * l.elem_stride,
        0 < x.step && x.len <= x.step,
    ensures
        forall|b: int| #[trigger] x.has(b) <==> leaf_has(l, b),
{
    let step = x.step as int;
    assert forall|b: int| #[trigger] x.has(b) <==> leaf_has(l, b) by {
        let d = b - x.from;
        if x.has(b) {
            vstd::arithmetic::div_mod::lemma_fundamental_div_mod(d, step);
            vstd::arithmetic::div_mod::lemma_mod_bound(d, step);
            vstd::arithmetic::div_mod::lemma_div_pos_is_pos(d, step);
            vstd::arithmetic::mul::lemma_mul_is_commutative(step, d / step);
            assert(item_has(l, d / step, b));
        }
        if leaf_has(l, b) {
            let r = choose|r: int| #[trigger] item_has(l, r, b);
            vstd::arithmetic::mul::lemma_mul_nonnegative(r, step);
            vstd::arithmetic::div_mod::lemma_fundamental_div_mod_converse(d, step, r, d - r * step);
        }
    }
}

/// **A leaf whose rows follow one another has every byte from its first to its last**, as a table
/// does.
proof fn lemma_packed_leaf(l: LeafWriteSpec)
    requires
        l.row_stride == l.elem_count * l.elem_stride && 0 < l.row_stride,
    ensures
        forall|b: int| #[trigger] leaf_has(l, b) <==> l.span_start <= b < l.span_end,
{
    let step = l.row_stride as int;
    assert forall|b: int| #[trigger] leaf_has(l, b) <==> l.span_start <= b < l.span_end by {
        let d = b - l.span_start;
        if 0 <= d && b < l.span_end {
            vstd::arithmetic::div_mod::lemma_fundamental_div_mod(d, step);
            vstd::arithmetic::div_mod::lemma_mod_bound(d, step);
            vstd::arithmetic::div_mod::lemma_div_pos_is_pos(d, step);
            vstd::arithmetic::mul::lemma_mul_is_commutative(step, d / step);
            assert(item_has(l, d / step, b));
        }
        if leaf_has(l, b) {
            let r = choose|r: int| #[trigger] item_has(l, r, b);
            vstd::arithmetic::mul::lemma_mul_nonnegative(r, step);
        }
    }
}

proof fn lemma_cells_next(cs: Seq<CellsWritePlan>, n: int)
    requires
        0 <= n < cs.len(),
    ensures
        forall|b: int| #[trigger]
            cells_listed(cs, n + 1, b) <==> cells_listed(cs, n, b) || cells_have(cs[n], b),
{
    reveal(cells_listed);
    assert forall|b: int| #[trigger]
        cells_listed(cs, n + 1, b) <==> cells_listed(cs, n, b) || cells_have(cs[n], b) by {
        if cells_have(cs[n], b) {
            assert(cells_have(cs[n], b) && n < n + 1);
        }
        if cells_listed(cs, n, b) {
            let i = choose|i: int| 0 <= i < n && cells_have(#[trigger] cs[i], b);
            assert(0 <= i < n + 1 && cells_have(cs[i], b));
        }
    }
}

proof fn lemma_states_next(ss: Seq<StateWritePlan>, n: int)
    requires
        0 <= n < ss.len(),
    ensures
        forall|b: int| #[trigger]
            states_have(ss, n + 1, b) <==> states_have(ss, n, b) || state_has(ss[n], b),
{
    reveal(states_have);
    assert forall|b: int| #[trigger]
        states_have(ss, n + 1, b) <==> states_have(ss, n, b) || state_has(ss[n], b) by {
        if state_has(ss[n], b) {
            assert(state_has(ss[n], b) && n < n + 1);
        }
        if states_have(ss, n, b) {
            let i = choose|i: int| 0 <= i < n && state_has(#[trigger] ss[i], b);
            assert(0 <= i < n + 1 && state_has(ss[i], b));
        }
    }
}

proof fn lemma_leaves_next(ls: Seq<LeafWriteSpec>, n: int)
    requires
        0 <= n < ls.len(),
    ensures
        forall|b: int| #[trigger]
            leaves_have(ls, n + 1, b) <==> leaves_have(ls, n, b) || leaf_has(ls[n], b),
{
    reveal(leaves_have);
    assert forall|b: int| #[trigger]
        leaves_have(ls, n + 1, b) <==> leaves_have(ls, n, b) || leaf_has(ls[n], b) by {
        if leaf_has(ls[n], b) {
            assert(leaf_has(ls[n], b) && n < n + 1);
        }
        if leaves_have(ls, n, b) {
            let i = choose|i: int| 0 <= i < n && leaf_has(#[trigger] ls[i], b);
            assert(0 <= i < n + 1 && leaf_has(ls[i], b));
        }
    }
}

/// Adds the starts, the lengths, the slots and the first listed pages.
fn push_cells(spans: &mut Vec<Filled>, c: &CellsWritePlan) -> (r: bool)
    ensures
        r ==> forall|b: int| #[trigger]
            is_filled(final(spans)@, b) <==> is_filled(old(spans)@, b) || cells_have(*c, b),
{
    let (requests, tokens) = (c.requests as u64, c.tokens as u64);
    if !push_span(spans, c.starts_at, requests + 1, c.kind) || !push_span(
        spans,
        c.lens_at,
        requests,
        c.kind,
    ) || !push_span(spans, c.slots_at, tokens, c.slot_kind) {
        return false;
    }
    match c.first_at {
        Some(at) => push_span(spans, at, requests, c.kind),
        None => true,
    }
}

/// Adds the words of one store.
fn push_state(spans: &mut Vec<Filled>, s: &StateWritePlan) -> (r: bool)
    ensures
        r ==> forall|b: int| #[trigger]
            is_filled(final(spans)@, b) <==> is_filled(old(spans)@, b) || state_has(*s, b),
{
    let requests = s.requests as u64;
    let Some(units) = requests.checked_mul(s.keeps as u64) else { return false };
    if !push_span(spans, s.from_at, requests, s.kind) || !push_span(spans, s.to_at, units, s.kind)
        || !push_span(spans, s.has_at, requests, s.has_kind) {
        return false;
    }
    if let Some(at) = s.cell_at {
        if !push_span(spans, at, requests, s.kind) {
            return false;
        }
    }
    if let Some((at, kind)) = s.starts_at {
        if !push_span(spans, at, requests + 1, kind) {
            return false;
        }
    }
    match s.cut_at {
        Some((at, kind)) => push_span(spans, at, requests + 1, kind),
        None => true,
    }
}

/// Adds the rows of one leaf, as one run if they follow one another. `false`: a row has no byte, or
/// two rows share some. No writer's leaf is like that (`leaf_for`).
fn push_leaf(spans: &mut Vec<Filled>, l: &LeafWriteSpec) -> (r: bool)
    ensures
        r ==> forall|b: int| #[trigger]
            is_filled(final(spans)@, b) <==> is_filled(old(spans)@, b) || leaf_has(*l, b),
{
    let len = match l.elem_count.checked_mul(l.elem_stride) {
        Some(len) if len <= l.row_stride && 0 < l.row_stride => len,
        _ => return false,
    };
    if len == l.row_stride {
        proof {
            lemma_packed_leaf(*l);
        }
        if l.span_start < l.span_end {
            let all = l.span_end - l.span_start;
            let x = Filled { from: l.span_start, to: l.span_end, step: all, len: all };
            proof {
                lemma_filled_more(spans@, x);
                lemma_one_run(x);
            }
            spans.push(x);
        }
        return true;
    }
    let x = Filled { from: l.span_start, to: l.span_end, step: l.row_stride, len };
    proof {
        lemma_filled_more(spans@, x);
        lemma_leaf_has(x, *l);
    }
    spans.push(x);
    true
}

/// The bytes of the block that the writers of tables and leaves fill. `None`: the end of a table or
/// a leaf does not fit a `usize`. That never happens to one that lies in a part.
fn spans_of(w: &PlanBlockWriter) -> (r: Option<Vec<Filled>>)
    ensures
        r matches Some(spans) ==> forall|b: int| #[trigger]
            is_filled(spans@, b) <==> writer_has(*w, b),
{
    let mut r: Vec<Filled> = Vec::new();
    assert(forall|b: int| !#[trigger] is_filled(r@, b)) by {
        reveal(is_filled);
    }
    let mut s: usize = 0;
    assert(forall|b: int| !#[trigger] cells_listed(w.cells_plans@, 0, b)) by {
        reveal(cells_listed);
    }
    while s < w.cells_plans.len()
        invariant
            s <= w.cells_plans@.len(),
            forall|b: int| #[trigger]
                is_filled(r@, b) <==> cells_listed(w.cells_plans@, s as int, b),
        decreases w.cells_plans@.len() - s,
    {
        if !push_cells(&mut r, &w.cells_plans[s]) {
            return None;
        }
        proof {
            lemma_cells_next(w.cells_plans@, s as int);
        }
        s += 1;
    }
    if let Some(k) = &w.picks_plan {
        if !push_span(&mut r, k.at, k.entries as u64, k.kind) {
            return None;
        }
    }
    if let Some(f) = &w.feed_plan {
        if !push_span(&mut r, f.has_at, f.tokens as u64, WordKindData::I32) || !push_span(
            &mut r,
            f.src_at,
            f.tokens as u64,
            WordKindData::I32,
        ) {
            return None;
        }
    }
    if let Some(x) = &w.aux_inputs_plan {
        if !push_aux_inputs(&mut r, x) {
            return None;
        }
    }
    let ghost tables = r@;
    let mut g: usize = 0;
    assert(forall|b: int| !#[trigger] states_have(w.states_plan@, 0, b)) by {
        reveal(states_have);
    }
    while g < w.states_plan.len()
        invariant
            g <= w.states_plan@.len(),
            forall|b: int| #[trigger]
                is_filled(r@, b) <==> is_filled(tables, b) || states_have(
                    w.states_plan@,
                    g as int,
                    b,
                ),
        decreases w.states_plan@.len() - g,
    {
        if !push_state(&mut r, &w.states_plan[g]) {
            return None;
        }
        proof {
            lemma_states_next(w.states_plan@, g as int);
        }
        g += 1;
    }
    let ghost stores = r@;
    let mut i: usize = 0;
    assert(forall|b: int| !#[trigger] leaves_have(w.leaves_plan@, 0, b)) by {
        reveal(leaves_have);
    }
    while i < w.leaves_plan.len()
        invariant
            i <= w.leaves_plan@.len(),
            forall|b: int| #[trigger]
                is_filled(r@, b) <==> is_filled(stores, b) || leaves_have(
                    w.leaves_plan@,
                    i as int,
                    b,
                ),
        decreases w.leaves_plan@.len() - i,
    {
        if !push_leaf(&mut r, &w.leaves_plan[i]) {
            return None;
        }
        proof {
            lemma_leaves_next(w.leaves_plan@, i as int);
        }
        i += 1;
    }
    Some(r)
}

/// Adds the bytes of the words about auxiliary input values and about groups. `false`: as for
/// `push_span`.
fn push_aux_inputs(spans: &mut Vec<Filled>, w: &AuxiliaryInputWritePlan) -> (r: bool)
    ensures
        r ==> forall|b: int| #[trigger]
            is_filled(final(spans)@, b) <==> is_filled(old(spans)@, b) || aux_inputs_have(*w, b),
{
    let n = w.tokens as u64;
    if let Some(v) = &w.values {
        if !push_span(spans, v.has_at, n, WordKindData::I32) || !push_span(
            spans,
            v.unit_at,
            n,
            WordKindData::I32,
        ) {
            return false;
        }
        if let Some(at) = v.at_at {
            if !push_span(spans, at, n, WordKindData::I32) {
                return false;
            }
        }
    }
    if let Some(g) = &w.groups {
        if !push_span(spans, g.high_at, n, WordKindData::I32) || !push_span(
            spans,
            g.req_at,
            n,
            WordKindData::I32,
        ) || !push_span(spans, g.pos_at, n, WordKindData::I32) {
            return false;
        }
    }
    true
}

/// Adds the words of a plugin's column. `false`: their end does not fit a `usize`.
fn push_column(spans: &mut Vec<Filled>, c: &Column) -> (r: bool) {
    let len = kind_width(&c.kind) as usize;
    if c.n == 0 || c.step == len {
        return push_span(spans, c.at, c.n as u64, c.kind);
    }
    let Some(items) = (c.n - 1).checked_mul(c.step) else { return false };
    let Some(last) = c.at.checked_add(items) else { return false };
    let Some(to) = last.checked_add(len) else { return false };
    spans.push(Filled { from: c.at, to, step: c.step, len });
    true
}

/// Adds the bytes of `n` words of `kind` from byte `at` on. `false`: their end does not fit a
/// `usize`.
fn push_span(spans: &mut Vec<Filled>, at: usize, n: u64, kind: WordKindData) -> (r: bool)
    ensures
        r ==> forall|b: int| #[trigger]
            is_filled(final(spans)@, b) <==> is_filled(old(spans)@, b) || table_has(
                at as int,
                n as int,
                kind,
                b,
            ),
{
    let len = match n.checked_mul(kind_width(&kind)) {
        Some(len) if len <= (usize::MAX - at) as u64 => len as usize,
        _ => return false,
    };
    if len > 0 {
        let x = Filled { from: at, to: at + len, step: len, len };
        proof {
            lemma_filled_more(spans@, x);
            lemma_one_run(x);
        }
        spans.push(x);
    }
    true
}

/// `b` is one of `bs`.
fn listed(bs: &[BufferIx], b: BufferIx) -> (r: bool) {
    let mut i: usize = 0;
    while i < bs.len()
        decreases bs@.len() - i,
    {
        if bs[i].0 == b.0 {
            return true;
        }
        i += 1;
    }
    false
}

/// `b` is listed with part `i`.
fn of_part(bs: &[(BufferIx, usize)], b: BufferIx, i: usize) -> (r: bool) {
    let mut k: usize = 0;
    while k < bs.len()
        decreases bs@.len() - k,
    {
        if bs[k].0.0 == b.0 && bs[k].1 == i {
            return true;
        }
        k += 1;
    }
    false
}

/// `b` is listed with some part.
fn of_any(bs: &[(BufferIx, usize)], b: BufferIx) -> (r: bool) {
    let mut k: usize = 0;
    while k < bs.len()
        decreases bs@.len() - k,
    {
        if bs[k].0.0 == b.0 {
            return true;
        }
        k += 1;
    }
    false
}

/// The buffers of the cells and write units of `vs`.
fn buffers_of(vs: &[ViewData]) -> (r: Vec<BufferIx>) {
    let mut r: Vec<BufferIx> = Vec::new();
    let mut i: usize = 0;
    while i < vs.len()
        decreases vs@.len() - i,
    {
        add_buffers(&mut r, vs[i].cells.as_slice());
        add_buffers(&mut r, vs[i].write_units.as_slice());
        i += 1;
    }
    r
}

/// Adds the cells' buffers that `r` does not have.
fn add_buffers(r: &mut Vec<BufferIx>, cs: &[CellData]) {
    let mut i: usize = 0;
    while i < cs.len()
        decreases cs@.len() - i,
    {
        if !listed(r.as_slice(), cs[i].buffer) {
            r.push(cs[i].buffer);
        }
        i += 1;
    }
}

/// `l`, copied.
fn copied(l: &LinearData) -> (r: LinearData) {
    let mut terms: Vec<(i64, VarData)> = Vec::new();
    let mut i: usize = 0;
    while i < l.terms.len()
        decreases l.terms@.len() - i,
    {
        let v = match &l.terms[i].1 {
            VarData::Dim(x) => VarData::Dim(*x),
            VarData::Param(p) => VarData::Param(*p),
            VarData::ItemDiv(m) => VarData::ItemDiv(*m),
            VarData::ItemMod(m) => VarData::ItemMod(*m),
        };
        terms.push((l.terms[i].0, v));
        i += 1;
    }
    let mut stride_terms: Vec<(u64, u64)> = Vec::new();
    let mut j: usize = 0;
    while j < l.stride_terms.len()
        decreases l.stride_terms@.len() - j,
    {
        stride_terms.push(l.stride_terms[j]);
        j += 1;
    }
    LinearData { constant: l.constant, terms, stride_terms }
}

/// `bounds` with the pinned coordinate below `count` (coordinate 3, the core's `pin_dim`).
fn pinned_below(bounds: &[LinearData], count: &LinearData) -> (r: Vec<LinearData>) {
    let mut r: Vec<LinearData> = Vec::new();
    let mut i: usize = 0;
    while i < 3
        decreases 3 - i,
    {
        r.push(
            if i < bounds.len() {
                copied(&bounds[i])
            } else {
                LinearData { constant: 1, terms: Vec::new(), stride_terms: Vec::new() }
            },
        );
        i += 1;
    }
    r.push(copied(count));
    r
}

/// Launch `i` of `e` is a copy between devices, or runs on the host.
fn moves_bytes(d: &DeploymentData, e: &EventData, i: usize) -> (r: bool)
    requires
        i < e.launches@.len(),
{
    e.launches[i].peer.is_some() || check_is_host(d.devices.as_slice(), e.launches[i].device)
}

/// Some launch of `e` moves bytes (`moves_bytes`).
fn moves_some(d: &DeploymentData, e: &EventData) -> (r: bool) {
    let mut i: usize = 0;
    while i < e.launches.len()
        decreases e.launches@.len() - i,
    {
        if moves_bytes(d, e, i) {
            return true;
        }
        i += 1;
    }
    false
}

/// View `v` has a point under every value of the parameters: it has no guard, and each bound is at
/// least 1.
fn has_point(v: &ViewData, params: &[(i64, i64)]) -> (r: bool) {
    let none: [LinearData; 0] = [];
    let mut i: usize = 0;
    while i < v.bounds.len()
        decreases v.bounds@.len() - i,
    {
        match extreme(&v.bounds[i], &none, params, false) {
            Some(n) if n >= 1 => {},
            _ => return false,
        }
        i += 1;
    }
    v.guards.is_empty()
}

/// The buffers in which `e` certainly writes a byte. A view that names no cell, or that may have no
/// point, is not certain to write anything.
fn written_by(e: &EventData, params: &[(i64, i64)]) -> (r: Vec<BufferIx>) {
    let mut r: Vec<BufferIx> = Vec::new();
    let mut i: usize = 0;
    while i < e.writes.len()
        decreases e.writes@.len() - i,
    {
        if has_point(&e.writes[i], params) {
            add_buffers(&mut r, e.writes[i].cells.as_slice());
            add_buffers(&mut r, e.writes[i].write_units.as_slice());
        }
        i += 1;
    }
    r
}

/// `e` moves bytes, does nothing else, and says where they go. It reads whole blocks, with the
/// bytes between the tables, so its reads are not checked themselves; the buffers that it writes
/// are (`InboxReadWalk::trace`).
fn only_moves(d: &DeploymentData, e: &EventData, params: &[(i64, i64)]) -> (r: bool) {
    let mut i: usize = 0;
    while i < e.launches.len()
        decreases e.launches@.len() - i,
    {
        if !moves_bytes(d, e, i) {
            return false;
        }
        i += 1;
    }
    !e.launches.is_empty() && !written_by(e, params).is_empty()
}

/// `e` states that the first `len` bytes of `x` are those of `y`, by a word pair in each direction
/// over all of them.
fn made_equal(e: &EventData, x: BufferIx, y: BufferIx, len: usize) -> (r: bool) {
    let (mut there, mut back) = (false, false);
    let mut i: usize = 0;
    while i < e.int_post.len()
        decreases e.int_post@.len() - i,
    {
        if let Some((a, b, n)) = pair_of(&e.int_post[i]) {
            let all = 4 * (n as i128) >= len as i128;
            there = there || all && a.0 == x.0 && b.0 == y.0;
            back = back || all && a.0 == y.0 && b.0 == x.0;
        }
        i += 1;
    }
    there && back
}

/// The contract of unit `u` of plan `q`.
fn contract_of(d: &DeploymentData, q: usize, u: usize) -> (r: &ContractData)
    requires
        input_bounds_ok(*d),
        q < d.plans@.len(),
        u < d.plans@[q as int].units@.len(),
{
    proof {
        coral_plan_ir::bounds::lemma_bounds_unit(*d, q as int, u as int);
    }
    let c = d.plans[q].units[u].contract.0;
    let nk = d.contracts.len();
    assert(c < nk as u64);
    &d.contracts[c as usize]
}

/// `b` is a part's buffer.
fn is_part_buffer(parts: &[InboxPart], b: BufferIx) -> (r: bool) {
    let mut i: usize = 0;
    while i < parts.len()
        decreases parts@.len() - i,
    {
        if parts[i].buffer.0 == b.0 {
            return true;
        }
        i += 1;
    }
    false
}

/// Some event of plan `q` certainly writes a byte of buffer `b` (`written_by`).
fn plan_writes(d: &DeploymentData, q: usize, b: BufferIx) -> (r: bool)
    requires
        input_bounds_ok(*d),
        q < d.plans@.len(),
{
    let (units, params) = (&d.plans[q].units, d.plans[q].frame.params.as_slice());
    let mut u: usize = 0;
    while u < units.len()
        invariant
            input_bounds_ok(*d),
            q < d.plans@.len(),
            *units == d.plans@[q as int].units,
        decreases units@.len() - u,
    {
        let k = contract_of(d, q, u);
        let mut j: usize = 0;
        while j < k.events.len()
            decreases k.events@.len() - j,
        {
            if listed(written_by(&k.events[j], params).as_slice(), b) {
                return true;
            }
            j += 1;
        }
        u += 1;
    }
    false
}

/// **The host buffers of plan `q` that nothing fills from the record**: they are not part of the
/// block, and no event writes them.
fn unfilled(d: &DeploymentData, q: usize, parts: &[InboxPart]) -> (r: Vec<BufferIx>)
    requires
        input_bounds_ok(*d),
        q < d.plans@.len(),
{
    let f = &d.plans[q].frame;
    let mut r: Vec<BufferIx> = Vec::new();
    let mut i: usize = 0;
    while i < f.buffers.len()
        invariant
            input_bounds_ok(*d),
            q < d.plans@.len(),
        decreases f.buffers@.len() - i,
    {
        let (b, a) = (BufferIx(i as u64), f.buffers[i].alloc);
        let host = a < f.allocs.len() as u64 && check_is_host(
            d.devices.as_slice(),
            f.allocs[a as usize].device,
        );
        if host && !is_part_buffer(parts, b) && !plan_writes(d, q, b) {
            r.push(b);
        }
        i += 1;
    }
    r
}

/// Buffer `y` of `f` shares a tile with a buffer that `bs` lists with part `i`. `aligned`: whether
/// the two begin at the same tile.
fn shares(f: &FrameData, y: usize, bs: &[(BufferIx, usize)], i: usize, aligned: bool) -> (r: bool)
    requires
        y < f.buffers@.len(),
{
    let (a, first, count) = (f.buffers[y].alloc, f.buffers[y].first, f.buffers[y].count);
    let mut k: usize = 0;
    while k < bs.len()
        decreases bs@.len() - k,
    {
        let x = bs[k].0.0;
        if bs[k].1 == i && x != y as u64 && x < f.buffers.len() as u64 {
            let o = &f.buffers[x as usize];
            let (from, to) = (first as i128, first as i128 + count as i128);
            let (o_from, o_to) = (o.first as i128, o.first as i128 + o.count as i128);
            let meet = from < o_to && o_from < to;
            if o.alloc == a && meet && (o.first == first) == aligned {
                return true;
            }
        }
        k += 1;
    }
    false
}

/// What is required of the bytes of a view's cells.
#[derive(Clone, Copy)]
enum CellBytes {
    /// Nothing: an event writes them, or only moves them.
    Any,
    /// A table or a leaf fills them, since a value of the plan lies there.
    Value,
    /// Some writer fills them, that of a constant included, since a kernel reads them.
    Filled,
}

/// **Where the walk over single values ends**: the most values of one coordinate at which a read is
/// checked one after the other (`InboxReadWalk::by_item`), and the most words that a table of
/// constants may have. It bounds the time of a start and stands in no proof: without it a plan with
/// a huge number would be walked for hours, and with it the plan is refused by that number. It has
/// to be above the most batch tokens that any plan computes in one step.
const MOST_VALUES_IN_TURN: i64 = 65_536;

/// The walk over what a plan reads.
struct InboxReadWalk<'a> {
    parts: &'a [InboxPart],
    /// The range of each parameter.
    params: &'a [(i64, i64)],
    /// The bytes of the block that a table's or a leaf's writer fills.
    spans: Vec<Filled>,
    /// The words of the stores that are read a window back (`find_windows`).
    windows: Vec<WindowWritePlan>,
    /// The lists of groups of the kernels (`find_group_lists`).
    groups: Vec<GroupsListPlan>,
    /// The tables that go by the numbers of the batch (`find_group_lists`).
    numbers: Vec<NumbersPlan>,
    /// The words that take a constant (`find_consts`).
    consts: Vec<ConstWriteSpec>,
    /// Each buffer that holds a part's words byte for byte from its first byte on, with the part:
    /// the inbox itself, and each buffer that a copy states equal to it over the whole part.
    same: Vec<(BufferIx, usize)>,
    /// Each buffer that a copy fills from a part, or from a buffer that has the part's words,
    /// without stating the two equal: it is not known where a byte of the part lies there. Only for
    /// a part with a byte that no writer fills. A buffer in both lists counts as one of these.
    loose: Vec<(BufferIx, usize)>,
    /// Host buffers that nothing fills (`unfilled`).
    unfilled: Vec<BufferIx>,
}

impl<'a> InboxReadWalk<'a> {
    /// Whether each byte of `b` is known to be a part's byte at the same place. Refused if `b` may
    /// hold bytes that nothing fills.
    fn known(&self, b: BufferIx) -> (r: Result<bool, WriterFault>) {
        if listed(self.unfilled.as_slice(), b) {
            return Err(WriterFault::Unwritten { buffer: b, at: 0 });
        }
        if of_any(self.loose.as_slice(), b) {
            return Err(WriterFault::Unplaced { buffer: b });
        }
        Ok(of_any(self.same.as_slice(), b))
    }

    /// `x` and `y` both have the words of one part.
    fn tied(&self, x: BufferIx, y: BufferIx) -> (r: bool) {
        let mut k: usize = 0;
        while k < self.same.len()
            decreases self.same@.len() - k,
        {
            if self.same[k].0.0 == x.0 && of_part(self.same.as_slice(), y, self.same[k].1) {
                return true;
            }
            k += 1;
        }
        false
    }

    /// The end, inside part `p`, of the bytes from byte `at` on that a table or a leaf fills.
    fn written_to(&self, p: InboxPart, at: u64) -> (r: Option<u64>)
        ensures
            r matches Some(e) ==> e > at && forall|b: int|
                at <= b < e ==> #[trigger] is_filled(self.spans@, p.start + b),
            r is None && p.start + at < p.end ==> !is_filled(self.spans@, p.start + at),
    {
        let from = (p.start as u64).checked_add(at)?;
        if from >= p.end as u64 {
            return None;
        }
        let mut i: usize = 0;
        while i < self.spans.len()
            invariant
                from == p.start + at,
                from < p.end,
                i <= self.spans@.len(),
                forall|k: int| 0 <= k < i ==> !(#[trigger] self.spans@[k]).has(from as int),
            decreases self.spans@.len() - i,
        {
            if let Some(to) = self.spans[i].run_from(from as usize) {
                let end = if to < p.end {
                    to
                } else {
                    p.end
                };
                assert forall|b: int| at <= b < end - p.start implies #[trigger] is_filled(
                    self.spans@,
                    p.start + b,
                ) by {
                    reveal(is_filled);
                    assert(self.spans@[i as int].has(p.start + b));
                }
                return Some(end as u64 - p.start as u64);
            }
            i += 1;
        }
        proof {
            reveal(is_filled);
        }
        None
    }

    /// The end, inside part `p`, of the constant that has byte `at`.
    fn const_to(&self, p: InboxPart, at: u64) -> (r: Option<u64>)
        ensures
            r matches Some(e) ==> e > at && forall|b: int|
                at <= b < e ==> #[trigger] is_const(self.consts@, p.start + b),
    {
        let from = (p.start as u64).checked_add(at)?;
        if from >= p.end as u64 {
            return None;
        }
        let mut i: usize = 0;
        while i < self.consts.len()
            invariant
                from == p.start + at,
                from < p.end,
            decreases self.consts@.len() - i,
        {
            let c = &self.consts[i];
            let end = (c.at as u64).checked_add(kind_width(&c.kind))?;
            if c.at as u64 <= from && from < end {
                let end = if end < p.end as u64 {
                    end
                } else {
                    p.end as u64
                };
                assert forall|b: int| at <= b < end - p.start implies #[trigger] is_const(
                    self.consts@,
                    p.start + b,
                ) by {
                    reveal(is_const);
                    assert(self.consts@[i as int].at <= p.start + b);
                }
                return Some(end - p.start as u64);
            }
            i += 1;
        }
        None
    }

    /// The first of bytes `from .. to` of part `p` that no table and no leaf fills, nor a constant
    /// if `consts`. **`None`: each of them is filled. A byte that is returned is one that no table
    /// and no leaf fills**, or it lies after the part.
    fn gap(&self, p: InboxPart, from: u64, to: u64, consts: bool) -> (r: Option<u64>)
        ensures
            r is None ==> forall|b: int|
                from <= b < to ==> #[trigger] is_filled(self.spans@, p.start + b) || consts
                    && is_const(self.consts@, p.start + b),
            r matches Some(at) ==> from <= at < to && (p.start + at < p.end ==> !is_filled(
                self.spans@,
                p.start + at,
            )),
    {
        let mut at = from;
        while at < to
            invariant
                from <= at,
                forall|b: int|
                    from <= b < at && b < to ==> #[trigger] is_filled(self.spans@, p.start + b)
                        || consts && is_const(self.consts@, p.start + b),
            decreases to - at,
        {
            let end = match self.written_to(p, at) {
                None if consts => self.const_to(p, at),
                end => end,
            };
            match end {
                Some(e) => at = if e < to {
                    e
                } else {
                    to
                },
                None => return Some(at),
            }
        }
        None
    }

    /// Some byte of part `p` is filled by no table and no leaf.
    fn has_gap(&self, p: InboxPart) -> (r: bool) {
        p.start > p.end || self.gap(p, 0, (p.end - p.start) as u64, false).is_some()
    }

    /// Bytes `from .. to` of buffer `b` are filled in each part whose words `b` has. If `consts`, a
    /// constant may fill them too.
    fn bytes(&self, b: BufferIx, from: u64, to: u64, consts: bool) -> (r: Result<(), WriterFault>) {
        let mut k: usize = 0;
        while k < self.same.len()
            decreases self.same@.len() - k,
        {
            let (x, i) = self.same[k];
            if x.0 == b.0 && i < self.parts.len() {
                let p = self.parts[i];
                if let Some(at) = self.gap(p, from, to, consts) {
                    return Err(WriterFault::Unwritten { buffer: p.buffer, at: at as usize });
                }
            }
            k += 1;
        }
        Ok(())
    }

    /// Adds what copy `e` makes of the parts' bytes; `true` if that is new. A plan does not state
    /// which of an event's reads went to which of its writes, so each write is taken to come from
    /// every inbox that the event reads. So a plan that fills two slots from two inboxes in one
    /// event is refused if one of the inboxes has a gap.
    fn trace_event(&mut self, e: &EventData) -> (r: bool) {
        let (from, to) = (buffers_of(e.reads.as_slice()), buffers_of(e.writes.as_slice()));
        let mut new = false;
        let mut t: usize = 0;
        while t < to.len()
            decreases to@.len() - t,
        {
            let b = to[t];
            let mut i: usize = 0;
            while i < self.parts.len()
                invariant
                    t < to@.len(),
                decreases self.parts@.len() - i,
            {
                // Each part by itself: that `b` equals one inbox says nothing about the bytes that
                // `e` brought from another.
                let p = self.parts[i];
                if self.states_part_equal(e, from.as_slice(), b, i) {
                    if !of_part(self.same.as_slice(), b, i) {
                        self.same.push((b, i));
                        new = true;
                    }
                } else if !of_part(self.loose.as_slice(), b, i) && self.takes(from.as_slice(), i)
                    && self.has_gap(p) {
                    self.loose.push((b, i));
                    new = true;
                }
                i += 1;
            }
            t += 1;
        }
        new
    }

    /// `e` states that `b` equals, over the whole of part `i`, one of the buffers `from` that has
    /// the part's words.
    fn states_part_equal(&self, e: &EventData, from: &[BufferIx], b: BufferIx, i: usize) -> (r:
        bool) {
        if i >= self.parts.len() || self.parts[i].start > self.parts[i].end {
            return false;
        }
        let len = self.parts[i].end - self.parts[i].start;
        let mut k: usize = 0;
        while k < from.len()
            decreases from@.len() - k,
        {
            let s = from[k];
            if of_part(self.same.as_slice(), s, i) && !of_any(self.loose.as_slice(), s)
                && made_equal(e, b, s, len) {
                return true;
            }
            k += 1;
        }
        false
    }

    /// One of `from` has bytes of part `i`.
    fn takes(&self, from: &[BufferIx], i: usize) -> (r: bool) {
        let mut k: usize = 0;
        while k < from.len()
            decreases from@.len() - k,
        {
            if of_part(self.same.as_slice(), from[k], i) || of_part(
                self.loose.as_slice(),
                from[k],
                i,
            ) {
                return true;
            }
            k += 1;
        }
        false
    }

    /// Adds the buffers of `f` that share memory with a buffer that has a part's bytes; `true` if
    /// one is new. A buffer that starts at the same tile has each byte at the same place.
    fn trace_shared(&mut self, f: &FrameData) -> (r: bool) {
        let mut new = false;
        let mut y: usize = 0;
        while y < f.buffers.len()
            decreases f.buffers@.len() - y,
        {
            let b = BufferIx(y as u64);
            let mut i: usize = 0;
            while i < self.parts.len()
                invariant
                    y < f.buffers@.len(),
                decreases self.parts@.len() - i,
            {
                let p = self.parts[i];
                if !of_part(self.same.as_slice(), b, i) && shares(
                    f,
                    y,
                    self.same.as_slice(),
                    i,
                    true,
                ) {
                    self.same.push((b, i));
                    new = true;
                }
                let moved = shares(f, y, self.same.as_slice(), i, false) || shares(
                    f,
                    y,
                    self.loose.as_slice(),
                    i,
                    false,
                ) || shares(f, y, self.loose.as_slice(), i, true);
                if moved && !of_part(self.loose.as_slice(), b, i) && self.has_gap(p) {
                    self.loose.push((b, i));
                    new = true;
                }
                i += 1;
            }
            y += 1;
        }
        new
    }

    /// **Finds where the plan's copies bring the parts' bytes** (`same`, `loose`), whatever the
    /// order of the units: it goes over the units and the buffers that share memory until nothing
    /// is new.
    fn trace(&mut self, d: &DeploymentData, q: usize) -> (r: Result<(), WriterFault>)
        requires
            input_bounds_ok(*d),
            q < d.plans@.len(),
    {
        let units = &d.plans[q].units;
        let mut round: usize = 0;
        while round <= units.len()
            invariant
                input_bounds_ok(*d),
                q < d.plans@.len(),
                *units == d.plans@[q as int].units,
            decreases units@.len() + 1 - round,
        {
            let mut new = self.trace_shared(&d.plans[q].frame);
            let mut u: usize = 0;
            while u < units.len()
                invariant
                    input_bounds_ok(*d),
                    q < d.plans@.len(),
                    *units == d.plans@[q as int].units,
                decreases units@.len() - u,
            {
                let k = contract_of(d, q, u);
                let mut j: usize = 0;
                while j < k.events.len()
                    decreases k.events@.len() - j,
                {
                    if moves_some(d, &k.events[j]) && self.trace_event(&k.events[j]) {
                        new = true;
                    }
                    j += 1;
                }
                u += 1;
            }
            if !new {
                return Ok(());
            }
            if round == units.len() {
                break;
            }
            round += 1;
        }
        // The copies of copies did not end within the plan's length, so they are not followed
        // further.
        Err(WriterFault::Unplaced { buffer: BufferIx(0) })
    }

    /// The byte of the block where word `w` lies, if its index is a number and its buffer has the
    /// words of one part and of no other.
    fn place_of(&self, w: &WordData) -> (r: Option<usize>) {
        self.place_at(w.buffer, w.index.constant, w.kind)
    }

    /// The same for word `word`, of kind `kind`, in `buffer`.
    fn place_at(&self, buffer: BufferIx, word: i64, kind: WordKindData) -> (r: Option<usize>) {
        if of_any(self.loose.as_slice(), buffer) || word < 0 {
            return None;
        }
        let mut found: Option<usize> = None;
        let mut k: usize = 0;
        while k < self.same.len()
            decreases self.same@.len() - k,
        {
            let (x, i) = self.same[k];
            if x.0 == buffer.0 {
                if found.is_some() || i >= self.parts.len() {
                    return None;
                }
                found = Some(i);
            }
            k += 1;
        }
        let i = found?;
        if i >= self.parts.len() || self.parts[i].start > self.parts[i].end {
            return None;
        }
        let p = self.parts[i];
        let room = (p.end - p.start) as u64;
        let off = (word as u64).checked_mul(kind_width(&kind))?;
        if off > room || kind_width(&kind) > room - off {
            return None;
        }
        Some(p.start + off as usize)
    }

    /// Some table or leaf fills one of the `width` bytes of the block from byte `at` on.
    fn taken(&self, at: usize, width: u64) -> (r: bool) {
        let mut i: usize = 0;
        while i < self.spans.len()
            decreases self.spans@.len() - i,
        {
            let (lo, hi) = (self.spans[i].from as i128, self.spans[i].to as i128);
            if lo < at as i128 + width as i128 && (at as i128) < hi {
                return true;
            }
            i += 1;
        }
        false
    }

    /// The table of `n` words that begins at word `w`, each `step` words after the one before: its
    /// first byte in the block, the bytes from one word to the next, and the byte after its last
    /// word. `None`: the table does not lie in exactly one part.
    fn table_at(&self, w: &WordData, step: u64, n: u64) -> (r: Option<(usize, usize, usize)>) {
        let (width, last) = (kind_width(&w.kind), n.checked_sub(1)?.checked_mul(step)?);
        if last > i64::MAX as u64 {
            return None;
        }
        let (at, end) = (
            self.place_of(w)?,
            self.place_at(w.buffer, w.index.constant.checked_add(last as i64)?, w.kind)?,
        );
        let by = step.checked_mul(width)?;
        if by > usize::MAX as u64 {
            return None;
        }
        Some((at, by as usize, end.checked_add(width as usize)?))
    }

    /// The buffers that hold the bytes of one part and of no other, each with the range of the
    /// part's bytes in the block.
    fn places(&self) -> (r: Vec<BlockSpan>) {
        let mut r: Vec<BlockSpan> = Vec::new();
        let mut k: usize = 0;
        while k < self.same.len()
            decreases self.same@.len() - k,
        {
            let (b, i) = self.same[k];
            let mut of: usize = 0;
            let mut n: usize = 0;
            while n < self.same.len()
                invariant
                    of <= n <= self.same@.len(),
                decreases self.same@.len() - n,
            {
                if self.same[n].0.0 == b.0 {
                    of += 1;
                }
                n += 1;
            }
            if of == 1 && i < self.parts.len() && !of_any(self.loose.as_slice(), b) {
                let p = &self.parts[i];
                r.push(BlockSpan { buffer: b, start: p.start, end: p.end });
            }
            k += 1;
        }
        r
    }

    /// **Finds the two words of each store that is read a window back**, from what the plan's
    /// copies state (`find_window`). A store whose words are not found gets no writer, and if the
    /// plan reads them the walk refuses it. `false`: the end of the words does not fit a `usize`,
    /// which never happens to words in a part.
    fn find_windows(&mut self, d: &DeploymentData, q: usize, cells: &[CellsWritePlan]) -> (r: bool)
        requires
            input_bounds_ok(*d),
            q < d.plans@.len(),
    {
        let places = self.places();
        let units = &d.plans[q].units;
        let mut s: usize = 0;
        while s < cells.len()
            invariant
                input_bounds_ok(*d),
                q < d.plans@.len(),
                *units == d.plans@[q as int].units,
            decreases cells@.len() - s,
        {
            let mut found: Option<WindowWritePlan> = None;
            let mut u: usize = 0;
            while u < units.len()
                invariant
                    input_bounds_ok(*d),
                    q < d.plans@.len(),
                    s < cells@.len(),
                    *units == d.plans@[q as int].units,
                decreases units@.len() - u,
            {
                let k = contract_of(d, q, u);
                let mut j: usize = 0;
                while j < k.events.len()
                    invariant
                        s < cells@.len(),
                    decreases k.events@.len() - j,
                {
                    let e = &k.events[j];
                    if found.is_none() && only_moves(d, e, self.params) {
                        found = find_window(e.int_post.as_slice(), places.as_slice(), s, &cells[s]);
                    }
                    j += 1;
                }
                u += 1;
            }
            if let Some(x) = found {
                let (requests, tokens) = (cells[s].requests as u64, cells[s].tokens as u64);
                if !push_span(&mut self.spans, x.listed.0, requests, x.listed.1) || !push_span(
                    &mut self.spans,
                    x.low.0,
                    tokens,
                    x.low.1,
                ) {
                    return false;
                }
                self.windows.push(x);
            }
            s += 1;
        }
        true
    }

    /// Whether byte `at` of the block has a writer.
    fn has_writer(&self, at: usize) -> (r: bool) {
        let mut k: usize = 0;
        while k < self.spans.len()
            decreases self.spans@.len() - k,
        {
            if self.spans[k].run_from(at).is_some() {
                return true;
            }
            k += 1;
        }
        false
    }

    /// **Finds the lists of the groups of a record**, and the tables that go by the numbers of
    /// the batch, from what the plan's copies state (`find_groups`, `find_numbers`). A plan without
    /// them has none. If a kernel's facts have another form, its list gets no writer and the walk
    /// refuses the plan. A table that has a writer already is none of these, whatever a fact says:
    /// a request's first page is bounded by its older length just as a count of closed blocks is.
    /// `false`: as for `find_windows`.
    fn find_group_lists(&mut self, d: &DeploymentData, q: usize, cells: &[CellsWritePlan]) -> (r:
        bool)
        requires
            input_bounds_ok(*d),
            q < d.plans@.len(),
    {
        let places = self.places();
        let units = &d.plans[q].units;
        let mut found: Vec<GroupsListPlan> = Vec::new();
        let mut numbers: Vec<NumbersPlan> = Vec::new();
        let mut u: usize = 0;
        while u < units.len()
            invariant
                input_bounds_ok(*d),
                q < d.plans@.len(),
                *units == d.plans@[q as int].units,
            decreases units@.len() - u,
        {
            let k = contract_of(d, q, u);
            let mut j: usize = 0;
            while j < k.events.len()
                decreases k.events@.len() - j,
            {
                let e = &k.events[j];
                if only_moves(d, e, self.params) {
                    find_groups(e.int_post.as_slice(), places.as_slice(), cells, &mut found);
                    find_numbers(
                        e.int_post.as_slice(),
                        places.as_slice(),
                        cells,
                        self.windows.as_slice(),
                        &mut numbers,
                    );
                }
                j += 1;
            }
            u += 1;
        }
        let mut i: usize = 0;
        while i < found.len()
            decreases found@.len() - i,
        {
            let x = found[i];
            let words = match (x.requests as u64).checked_mul(x.most as u64) {
                Some(n) if n < u32::MAX as u64 => 2 * n,
                _ => return false,
            };
            if !push_span(&mut self.spans, x.runs, words, WordKindData::I32) {
                return false;
            }
            if let Some((from, _)) = x.from {
                if !push_span(&mut self.spans, from, x.requests as u64, WordKindData::I32) {
                    return false;
                }
            }
            self.groups.push(x);
            i += 1;
        }
        let mut i: usize = 0;
        while i < numbers.len()
            decreases numbers@.len() - i,
        {
            let x = numbers[i];
            if self.has_writer(x.at) {
                i += 1;
                continue;
            }
            if !push_span(&mut self.spans, x.at, x.words as u64, x.kind) {
                return false;
            }
            self.numbers.push(x);
            i += 1;
        }
        true
    }

    /// `width` bytes from byte `unit * l` of buffer `b` on are filled, at every point below
    /// `bounds`. If `consts`, a constant may fill them too. If some byte between the first and the
    /// last is not filled, the points are checked at one value of a coordinate after the other
    /// (`by_item`).
    fn reach(
        &self,
        b: BufferIx,
        l: &LinearData,
        bounds: &[LinearData],
        unit: u64,
        width: u64,
        consts: bool,
    ) -> (r: Result<(), WriterFault>) {
        let one = self.run(b, l, bounds, unit, width, consts);
        if matches!(one, Err(WriterFault::Unwritten { .. })) && self.by_item(
            b,
            l,
            bounds,
            unit,
            width,
            consts,
        )? {
            return Ok(());
        }
        one
    }

    /// `reach` at each value of the coordinate that moves the place the most, for all values of the
    /// others together. `Ok(false)`: there is no such coordinate, or its values are not known, so
    /// nothing more is learned about the read.
    fn by_item(
        &self,
        b: BufferIx,
        l: &LinearData,
        bounds: &[LinearData],
        unit: u64,
        width: u64,
        consts: bool,
    ) -> (r: Result<bool, WriterFault>) {
        let mut most: Option<(usize, i64, u64)> = None;
        let mut i: usize = 0;
        while i < l.terms.len()
            invariant
                most matches Some((t, _, k)) ==> t < l.terms@.len() && k < bounds@.len(),
            decreases l.terms@.len() - i,
        {
            if let VarData::Dim(k) = &l.terms[i].1 {
                let c = l.terms[i].0;
                let more = match most {
                    Some((_, m, _)) => m < c,
                    None => c > 0,
                };
                if more && *k < bounds.len() as u64 {
                    most = Some((i, c, *k));
                }
            }
            i += 1;
        }
        let Some((t, c, k)) = most else {
            return Ok(false);
        };
        let none: [LinearData; 0] = [];
        let Some(n) = extreme(&bounds[k as usize], &none, self.params, true) else {
            return Ok(false);
        };
        if n > MOST_VALUES_IN_TURN {
            return Err(WriterFault::Rows { buffer: b, rows: n });
        }
        let mut rest = copied(l);
        if t >= rest.terms.len() {
            return Ok(false);
        }
        let _ = rest.terms.remove(t);
        let mut v: i64 = 0;
        while v < n
            decreases n - v,
        {
            let from = match c.checked_mul(v) {
                Some(x) => l.constant.checked_add(x),
                None => None,
            };
            rest.constant = match from {
                Some(x) => x,
                None => return Ok(false),
            };
            self.run(b, &rest, bounds, unit, width, consts)?;
            v += 1;
        }
        Ok(true)
    }

    /// Every byte between the first and the last that a read at the points below `bounds` can touch
    /// is filled.
    fn run(
        &self,
        b: BufferIx,
        l: &LinearData,
        bounds: &[LinearData],
        unit: u64,
        width: u64,
        consts: bool,
    ) -> (r: Result<(), WriterFault>) {
        let unplaced = Err(WriterFault::Unplaced { buffer: b });
        let (lo, hi) = match (
            extreme(l, bounds, self.params, false),
            extreme(l, bounds, self.params, true),
        ) {
            (Some(lo), Some(hi)) => (lo, hi),
            _ => return unplaced,
        };
        if hi < lo {
            // The read has no point.
            return Ok(());
        }
        if lo < 0 {
            return unplaced;
        }
        match ((lo as u64).checked_mul(unit), (hi as u64).checked_mul(unit)) {
            (Some(from), Some(last)) => match last.checked_add(width) {
                Some(to) => self.bytes(b, from, to, consts),
                None => unplaced,
            },
            _ => unplaced,
        }
    }

    /// The words that `a` loads are filled, and not by a constant, since what `a` says rests on
    /// them.
    fn affine(&self, bounds: &[LinearData], a: &AffineData) -> (r: Result<(), WriterFault>) {
        let mut i: usize = 0;
        while i < a.words.len()
            decreases a.words@.len() - i,
        {
            let w = &a.words[i].1;
            if self.known(w.buffer)? {
                self.reach(
                    w.buffer,
                    &w.index,
                    bounds,
                    kind_width(&w.kind),
                    kind_width(&w.kind),
                    false,
                )?;
            }
            i += 1;
        }
        Ok(())
    }

    fn affines(&self, bounds: &[LinearData], xs: &[AffineData]) -> (r: Result<(), WriterFault>) {
        let mut i: usize = 0;
        while i < xs.len()
            decreases xs@.len() - i,
        {
            self.affine(bounds, &xs[i])?;
            i += 1;
        }
        Ok(())
    }

    /// The words that the cells' places load are filled, and the cells themselves as `bytes`
    /// requires. No event may read a buffer that nothing fills, not even a copy.
    fn cells(&self, bounds: &[LinearData], cs: &[CellData], bytes: CellBytes) -> (r: Result<
        (),
        WriterFault,
    >) {
        let mut i: usize = 0;
        while i < cs.len()
            decreases cs@.len() - i,
        {
            let c = &cs[i];
            self.affine(bounds, &c.offset)?;
            if listed(self.unfilled.as_slice(), c.buffer) {
                return Err(WriterFault::Unwritten { buffer: c.buffer, at: 0 });
            }
            if !matches!(bytes, CellBytes::Any) && self.known(c.buffer)? {
                if !c.offset.words.is_empty() {
                    return Err(WriterFault::Unplaced { buffer: c.buffer });
                }
                self.reach(
                    c.buffer,
                    &c.offset.linear,
                    bounds,
                    1,
                    c.width,
                    matches!(bytes, CellBytes::Filled),
                )?;
            }
            i += 1;
        }
        Ok(())
    }

    /// A view: the words that it loads, and its cells and write units as `bytes` requires.
    fn view(&self, v: &ViewData, bytes: CellBytes) -> (r: Result<(), WriterFault>) {
        let bounds = v.bounds.as_slice();
        self.affines(bounds, v.guards.as_slice())?;
        self.cells(bounds, v.cells.as_slice(), bytes)?;
        self.cells(bounds, v.write_units.as_slice(), bytes)
    }

    fn views(&self, vs: &[ViewData], bytes: CellBytes) -> (r: Result<(), WriterFault>) {
        let mut i: usize = 0;
        while i < vs.len()
            decreases vs@.len() - i,
        {
            self.view(&vs[i], bytes)?;
            i += 1;
        }
        Ok(())
    }

    /// A pin's guards, at every row that it chooses from.
    fn pin(&self, bounds: &[LinearData], p: &Option<PinData>) -> (r: Result<(), WriterFault>) {
        match p {
            Some(p) => self.affines(pinned_below(bounds, &p.count).as_slice(), p.guards.as_slice()),
            None => Ok(()),
        }
    }

    /// The name of a value, at the points below `bounds`; a pinned name's step at every row that
    /// the pin chooses from.
    fn target(&self, bounds: &[LinearData], t: &TargetData) -> (r: Result<(), WriterFault>) {
        self.pin(bounds, &t.pin)?;
        self.affine(bounds, &t.element)?;
        if let Some(p) = &t.pin {
            let below = pinned_below(bounds, &p.count);
            self.affine(below.as_slice(), &t.group)?;
            return self.affine(below.as_slice(), &t.index);
        }
        self.affine(bounds, &t.group)?;
        self.affine(bounds, &t.index)
    }

    /// A fact. A word pair between two buffers of `same` is what makes them equal. It holds for any
    /// bytes, so it reads no table.
    fn fact(&self, a: &AssertData) -> (r: Result<(), WriterFault>) {
        if let Some((x, y, _)) = pair_of(a) {
            if self.known(x)? && self.known(y)? && self.tied(x, y) {
                return Ok(());
            }
        }
        match a {
            AssertData::Stores { view, target } => {
                self.view(view, CellBytes::Value)?;
                self.target(view.bounds.as_slice(), target)
            },
            AssertData::AllHold { bounds, guards, conclusion, .. } => {
                self.affines(bounds.as_slice(), guards.as_slice())?;
                self.affine(bounds.as_slice(), conclusion)
            },
            AssertData::Distinct { bounds, guards, value, .. } => {
                self.affines(bounds.as_slice(), guards.as_slice())?;
                self.affine(bounds.as_slice(), value)
            },
            AssertData::Apart { left, right } => {
                self.affines(left.bounds.as_slice(), left.guards.as_slice())?;
                self.affine(left.bounds.as_slice(), &left.value)?;
                self.affines(right.bounds.as_slice(), right.guards.as_slice())?;
                self.affine(right.bounds.as_slice(), &right.value)
            },
        }
    }

    fn facts(&self, xs: &[AssertData]) -> (r: Result<(), WriterFault>) {
        let mut i: usize = 0;
        while i < xs.len()
            decreases xs@.len() - i,
        {
            self.fact(&xs[i])?;
            i += 1;
        }
        Ok(())
    }

    /// The facts of a unit's event. A bound of a word that takes a constant needs no further check
    /// here, since the record evaluates it.
    fn unit_facts(&self, xs: &[AssertData]) -> (r: Result<(), WriterFault>) {
        let mut i: usize = 0;
        while i < xs.len()
            decreases xs@.len() - i,
        {
            if !self.bounds_const(&xs[i]) {
                self.fact(&xs[i])?;
            }
            i += 1;
        }
        Ok(())
    }

    /// The words that a launch's grid, block and arguments load. The buffers that its pointers name
    /// are those of the event's views.
    fn launch(&self, l: &LaunchData) -> (r: Result<(), WriterFault>) {
        let none: [LinearData; 0] = [];
        self.affines(&none, l.grid.as_slice())?;
        self.affines(&none, l.block.as_slice())?;
        let mut i: usize = 0;
        while i < l.args.len()
            decreases l.args@.len() - i,
        {
            match &l.args[i] {
                ArgData::Ptr { offset, .. } => self.affine(&none, offset)?,
                ArgData::Scalar { value, .. } => self.affine(&none, value)?,
                ArgData::Null => {},
            }
            i += 1;
        }
        Ok(())
    }

    /// What a unit's events read: their launches, their facts, the words that their views load and
    /// the cells that they read. The cells of an event that only moves bytes are left out
    /// (`only_moves`).
    fn events(&self, d: &DeploymentData, k: &ContractData) -> (r: Result<(), WriterFault>) {
        let mut j: usize = 0;
        while j < k.events.len()
            decreases k.events@.len() - j,
        {
            let e = &k.events[j];
            let mut i: usize = 0;
            while i < e.launches.len()
                decreases e.launches@.len() - i,
            {
                self.launch(&e.launches[i])?;
                i += 1;
            }
            self.unit_facts(e.int_pre.as_slice())?;
            self.unit_facts(e.int_post.as_slice())?;
            let read = if only_moves(d, e, self.params) {
                CellBytes::Any
            } else {
                CellBytes::Filled
            };
            self.views(e.reads.as_slice(), read)?;
            self.views(e.writes.as_slice(), CellBytes::Any)?;
            j += 1;
        }
        Ok(())
    }

    /// The names that a unit's binding `b` gives, each at the points of its item, port or output;
    /// the ports and outputs themselves; and the counts of its items and of its body's elements.
    fn names(&self, k: &ContractData, b: &BindingData) -> (r: Result<(), WriterFault>) {
        let mut items: Vec<LinearData> = Vec::new();
        self.affine(items.as_slice(), &k.items)?;
        if k.items.words.is_empty() {
            items.push(copied(&k.items.linear));
        }
        self.affine(items.as_slice(), &b.item_group)?;
        self.affine(items.as_slice(), &b.item_index)?;
        let mut i: usize = 0;
        while i < k.body.len()
            decreases k.body@.len() - i,
        {
            self.affine(items.as_slice(), &k.body[i].len)?;
            i += 1;
        }
        let mut i: usize = 0;
        while i < k.inputs.len()
            decreases k.inputs@.len() - i,
        {
            let p = &k.inputs[i];
            let bounds = p.view.bounds.as_slice();
            self.view(&p.view, CellBytes::Value)?;
            self.affine(bounds, &p.members)?;
            self.affines(bounds, p.zero.as_slice())?;
            self.pin(bounds, &p.pin)?;
            if let Some(pin) = &p.pin {
                self.affine(pinned_below(bounds, &pin.count).as_slice(), &p.members)?;
            }
            if i < b.inputs.len() {
                self.target(bounds, &b.inputs[i])?;
            }
            i += 1;
        }
        let mut i: usize = 0;
        while i < k.outputs.len()
            decreases k.outputs@.len() - i,
        {
            let o = &k.outputs[i];
            let bounds = o.view.bounds.as_slice();
            self.view(&o.view, CellBytes::Value)?;
            self.affines(bounds, o.live.as_slice())?;
            self.pin(bounds, &o.pin)?;
            if let Some(pin) = &o.pin {
                self.affines(pinned_below(bounds, &pin.count).as_slice(), o.live.as_slice())?;
            }
            if i < b.outputs.len() {
                self.target(bounds, &b.outputs[i])?;
            }
            i += 1;
        }
        Ok(())
    }
}

/// What the walk finds in a plan's facts that the writer has to write.
pub(super) struct ReadsFound {
    /// The two words of each store that is read a window back.
    pub windows: Vec<WindowWritePlan>,
    /// The lists of groups.
    pub groups: Vec<GroupsListPlan>,
    /// The tables that go by the numbers of the batch.
    pub numbers: Vec<NumbersPlan>,
    /// The lists of blocks.
    pub runs: RunsWritePlan,
    /// The lists that divide the requests between two kernels.
    pub beside: Vec<SplitListTable>,
    /// The words that take a constant.
    pub consts: Vec<ConstWriteSpec>,
}

/// **Checks that every byte that plan `q` reads from an inbox is filled**: by `w`, or by one of the
/// tables that this returns, which it finds in the plan's facts (the words of a window, the lists
/// of groups, `find_runs`, `find_beside`, `find_consts`). The reads are those of its entry and exit
/// facts and of its units' events, ports, outputs, names and counts, in the inbox or in what a copy
/// made of it. The plan must also not read a host buffer that nothing fills (`unfilled`). `beside`:
/// columns that a plugin's writer fills.
///
/// A plan without a part of the block is not walked (see the head of this file).
#[allow(clippy::type_complexity, reason = "the lists that a plan writes, side by side, and what its reads need")]
pub(super) fn check_reads(
    d: &DeploymentData,
    q: usize,
    places: &InvocationPlaces,
    w: &PlanBlockWriter,
    beside: &[Column],
) -> (r: Result<ReadsFound, WriterFault>)
    requires
        input_bounds_ok(*d),
        q < d.plans@.len(),
{
    let p = &d.plans[q];
    let parts = places.parts.as_slice();
    if parts.is_empty() {
        let runs = RunsWritePlan { lists: Vec::new(), tables: Vec::new() };
        return Ok(
            ReadsFound {
                windows: Vec::new(),
                groups: Vec::new(),
                numbers: Vec::new(),
                runs,
                beside: Vec::new(),
                consts: Vec::new(),
            },
        );
    }
    let mut same: Vec<(BufferIx, usize)> = Vec::new();
    let mut i: usize = 0;
    while i < parts.len()
        decreases parts@.len() - i,
    {
        same.push((parts[i].buffer, i));
        i += 1;
    }
    let Some(mut spans) = spans_of(w) else {
        return Err(WriterFault::Outside { buffer: parts[0].buffer });
    };
    let mut c: usize = 0;
    while c < beside.len()
        invariant
            parts@.len() > 0,
        decreases beside@.len() - c,
    {
        if !push_column(&mut spans, &beside[c]) {
            return Err(WriterFault::Outside { buffer: parts[0].buffer });
        }
        c += 1;
    }
    let mut reads = InboxReadWalk {
        parts,
        params: p.frame.params.as_slice(),
        spans,
        windows: Vec::new(),
        groups: Vec::new(),
        numbers: Vec::new(),
        consts: Vec::new(),
        same,
        loose: Vec::new(),
        unfilled: unfilled(d, q, parts),
    };
    reads.trace(d, q)?;
    if !reads.find_windows(d, q, w.cells_plans.as_slice()) || !reads.find_group_lists(
        d,
        q,
        w.cells_plans.as_slice(),
    ) {
        return Err(WriterFault::Outside { buffer: parts[0].buffer });
    }
    // The lists come before the constants: a kernel says that a list's first begin is 0, and
    // `find_consts` would take that word for a constant.

    let runs = reads.find_runs(d, q, w.states_plan.as_slice(), w.cells_plans.as_slice())?;
    let parted = reads.find_beside(d, q, w.states_plan.as_slice())?;
    reads.find_consts(d, q)?;
    reads.facts(p.entry.as_slice())?;
    let mut u: usize = 0;
    while u < p.units.len()
        invariant
            input_bounds_ok(*d),
            q < d.plans@.len(),
            *p == d.plans@[q as int],
        decreases p.units@.len() - u,
    {
        let k = contract_of(d, q, u);
        reads.events(d, k)?;
        reads.names(k, &p.units[u].binding)?;
        u += 1;
    }
    reads.facts(p.exit.as_slice())?;
    Ok(
        ReadsFound {
            windows: reads.windows,
            groups: reads.groups,
            numbers: reads.numbers,
            runs,
            beside: parted,
            consts: reads.consts,
        },
    )
}

} // verus!
#[cfg(test)]
mod tests;
