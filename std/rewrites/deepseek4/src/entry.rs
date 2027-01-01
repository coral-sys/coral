//! **The split of `coral/block-entry` by columns.** Number `e` of an entry is made of the numbers
//! for `e` in each half of a step's rows, and of the weights that the gates give for `e`. So a part
//! that has the same run of each half, of every step's values and gates, makes that run of the
//! entry. Which steps are read, and which half of each, goes by the block and the number of steps,
//! which are the same for every part.
//!
//! The run of each half is a cut by sections (`halves_of`): rows 1 and a section for each half.
//! The operators that make these rows are split by the same slices, so that a part reads its
//! neighbour's part. The entry is one plain run of its own.
#[cfg(verus_keep_ghost)]
use coral_graph_ir::data::{opt_ops, ops_den, parts_den};
use coral_graph_ir::data::{AxisData, PartUseData};
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::law::{operator_semantics_of, part_use_ok};
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::list::ids_distinct;
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::op::{attr_words, At, OpSpec};
#[cfg(verus_keep_ghost)]
use coral_math::{
    sum::{lemma_sum_range_ext, sum_range},
    vector::softmax,
};
#[cfg(verus_keep_ghost)]
use coral_op_dense::copy::{Concat, Slice};
#[cfg(verus_keep_ghost)]
use coral_op_dense::sections::{shares_before, SectionSlice};
use coral_op_shaped::shaped::ShapedOp;
#[cfg(verus_keep_ghost)]
use coral_op_shaped::shaped::Meaning;
use coral_op_sparse_attention::entry::BlockEntry;
#[cfg(verus_keep_ghost)]
use coral_op_sparse_attention::entry::{block_place, column_at, entry_shares, read_at, steps_read};
#[cfg(verus_keep_ghost)]
use coral_rewrite_dense::partition::cuts::*;
#[cfg(verus_keep_ghost)]
use coral_rewrite_dense::partition::division::*;
use coral_rewrite_dense::partition::law::PartitionRefusal;
#[cfg(verus_keep_ghost)]
use coral_rewrite_dense::partition::runs::*;
use coral_rewrite_dense::partition::section_rows::*;
#[cfg(verus_keep_ghost)]
use coral_rewrite_dense::partition::sections::*;
use coral_rewrite_dense::partition::small_ops::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::{OpId, PartitionOps};
#[cfg(verus_keep_ghost)]
use coral_spec::optimization::preservation::*;
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::{
    div_mod::{lemma_div_pos_is_pos, lemma_multiply_divide_lt},
    mul::{
        lemma_mul_basics, lemma_mul_is_associative, lemma_mul_is_commutative,
        lemma_mul_is_distributive_add_other_way, lemma_mul_strictly_positive,
    },
};
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- What the table says
/// The words of an entry that do not count its numbers.
#[derive(Clone, Copy)]
pub struct EntryWords {
    /// The steps of a block.
    pub block: u64,
    /// Whether an entry reads the block before too: 1 or 0.
    pub before: u64,
    /// The number format of the result.
    pub format: u64,
}

impl EntryWords {
    /// The words describe an entry.
    // verus-lint: allow(no-new-open-spec): what the op table must hold; the check ensures it and the law's lemma unfolds it
    pub open spec fn wf(self) -> bool {
        self.block >= 1 && self.before <= 1 && self.format <= 1
    }

    /// The operator's words, for an entry of `width` numbers.
    // verus-lint: allow(no-new-open-spec): what the op table must hold; the check ensures it and the law's lemma unfolds it
    pub open spec fn words(self, width: nat) -> Seq<nat> {
        seq![self.block as nat, self.before as nat, width, self.format as nat]
    }
}

/// How the parts cut a row of values or of gates, where a unit has `w` numbers of the entry: the
/// same units of each half.
// verus-lint: allow(no-new-open-spec): what the op table must hold; the check ensures it and the law's lemma unfolds it
pub open spec fn halves_of(x: SplitAxis, before: u64, w: nat) -> Sections {
    sections_of(x, 1, Seq::new(1 + before as nat, |h: int| w))
}

/// The split's operators: the whole is an entry, every part is the same entry of its own numbers,
/// and the parts read the values and the gates by their halves.
#[verifier::opaque]
pub open spec fn entry_ops(x: SplitAxis, u: PartUseData, z: EntryWords, w: nat) -> bool {
    &&& op_is::<ShapedOp<BlockEntry>>(x.ops@, OpId(u.op as nat), z.words(x.extent as nat * w))
    &&& u.ops@.len() == x.parts@.len()
    &&& forall|k: int|
        0 <= k < u.ops@.len() ==> op_is::<ShapedOp<BlockEntry>>(
            x.ops@,
            OpId(#[trigger] u.ops@[k] as nat),
            z.words(x.width(k, w)),
        )
    &&& u.in_slices@.len() == 2
    &&& forall|i: int|
        0 <= i < 2 ==> (#[trigger] u.in_slices@[i] matches Some(l) && section_slices_are(
            x,
            l.ops@,
            halves_of(x, z.before, w),
        ))
}

// ---------------------------------------------------------------- The check
/// Every part is the entry `z` of its own numbers.
fn check_parts(x: &SplitAxis, u: &PartUseData, z: EntryWords, w: u64) -> (r: Result<
    (),
    PartitionRefusal,
>)
    requires
        x.wf(),
    ensures
        r is Ok ==> u.ops@.len() == x.parts@.len() && forall|k: int|
            0 <= k < u.ops@.len() ==> op_is::<ShapedOp<BlockEntry>>(
                x.ops@,
                OpId(#[trigger] u.ops@[k] as nat),
                z.words(x.width(k, w as nat)),
            ),
{
    if u.ops.len() != x.parts.len() {
        return Err(PartitionRefusal::PartOp);
    }
    let mut k: usize = 0;
    while k < x.parts.len()
        invariant
            x.wf(),
            k <= x.parts@.len(),
            u.ops@.len() == x.parts@.len(),
            forall|i: int|
                0 <= i < k ==> op_is::<ShapedOp<BlockEntry>>(
                    x.ops@,
                    OpId(#[trigger] u.ops@[i] as nat),
                    z.words(x.width(i, w as nat)),
                ),
        decreases x.parts@.len() - k,
    {
        let Some((_, m)) = x.run(k, w) else {
            return Err(PartitionRefusal::TooLarge);
        };
        let words = [z.block, z.before, m, z.format];
        if !check_op_is::<ShapedOp<BlockEntry>>(x.ops, u.ops[k], &words) {
            return Err(PartitionRefusal::PartOp);
        }
        assert(attr_words(words@) =~= z.words(x.width(k as int, w as nat)));
        k += 1;
    }
    Ok(())
}

/// The parts read both inputs by their halves.
fn check_halves(x: &SplitAxis, u: &PartUseData, before: u64, w: u64) -> (r: Result<
    (),
    PartitionRefusal,
>)
    requires
        x.wf(),
        before <= 1,
    ensures
        r is Ok ==> u.in_slices@.len() == 2 && forall|i: int|
            0 <= i < 2 ==> (#[trigger] u.in_slices@[i] matches Some(l) && section_slices_are(
                *x,
                l.ops@,
                halves_of(*x, before, w as nat),
            )),
{
    let halves = if before == 0 {
        vec![w]
    } else {
        vec![w, w]
    };
    assert(attr_words(halves@) =~= Seq::new(1 + before as nat, |h: int| w as nat));
    if u.in_slices.len() != 2 {
        return Err(PartitionRefusal::InputShape);
    }
    let mut i: usize = 0;
    while i < 2
        invariant
            x.wf(),
            i <= 2,
            u.in_slices@.len() == 2,
            attr_words(halves@) == Seq::new(1 + before as nat, |h: int| w as nat),
            forall|j: int|
                0 <= j < i ==> (#[trigger] u.in_slices@[j] matches Some(l) && section_slices_are(
                    *x,
                    l.ops@,
                    halves_of(*x, before, w as nat),
                )),
        decreases 2 - i,
    {
        match &u.in_slices[i] {
            None => return Err(PartitionRefusal::InputShape),
            Some(l) => if !check_section_slices(x, l.ops.as_slice(), 1, halves.as_slice()) {
                return Err(PartitionRefusal::InputSlices);
            },
        }
        i += 1;
    }
    Ok(())
}

/// **The partition is the split of an entry by its columns.** The result is the entry's other
/// words, and its numbers in a unit of the axis.
pub fn check_entry(x: &SplitAxis, u: &PartUseData) -> (r: Result<
    (EntryWords, u64),
    PartitionRefusal,
>)
    requires
        x.wf(),
        x.extent > 0,
    ensures
        r matches Ok((z, w)) ==> z.wf() && w > 0 && entry_ops(*x, *u, z, w as nat) && outputs_ok(
            *x,
            *u,
            1,
            w as nat,
        ),
{
    if !matches!(u.axis, AxisData::Output) || !check_op_family::<ShapedOp<BlockEntry>>(
        x.ops,
        u.op,
    ) {
        return Err(PartitionRefusal::UnknownSplit);
    }
    let words = x.ops[u.op as usize].attributes.as_slice();
    if words.len() != 4 || words[0] == 0 || words[1] > 1 || words[3] > 1 {
        return Err(PartitionRefusal::UnknownSplit);
    }
    let z = EntryWords { block: words[0], before: words[1], format: words[3] };
    let w = words[2] / x.extent;
    if w == 0 || product(x.extent, w) != Some(words[2]) {
        return Err(PartitionRefusal::UnevenUnits);
    }
    check_parts(x, u, z, w)?;
    check_halves(x, u, z.before, w)?;
    match &u.out_slices {
        None => return Err(PartitionRefusal::OutputSlices),
        Some(l) => if !check_slices(x, l.ops.as_slice(), 1, w) {
            return Err(PartitionRefusal::OutputSlices);
        },
    }
    if !check_join(x, u.combine, 1, w) {
        return Err(PartitionRefusal::OutputCombine);
    }
    proof {
        assert(attr_words(words@) =~= z.words(x.extent as nat * w as nat));
        reveal(entry_ops);
        reveal(outputs_ok);
    }
    Ok((z, w))
}

// ---------------------------------------------------------------- The columns of a part
/// A unit has `n * w` numbers in `n` halves of `w`.
proof fn lemma_even_shares(ws: Seq<nat>, w: nat, n: nat)
    requires
        n <= ws.len(),
        forall|h: int| 0 <= h < ws.len() ==> #[trigger] ws[h] == w,
    ensures
        shares_before(ws, n) == n * w,
    decreases n,
{
    if n > 0 {
        lemma_even_shares(ws, w, (n - 1) as nat);
        assert(ws[n - 1] == w);
        lemma_mul_is_distributive_add_other_way(w as int, n - 1, 1);
    }
    lemma_mul_basics(w as int);
}

/// The cut of a row by its halves is well formed. A row has `1 + before` halves of the entry's
/// width, and part `k` has as many of its own.
proof fn lemma_halves(x: SplitAxis, before: u64, w: nat, k: int)
    requires
        x.wf(),
        w > 0,
        0 <= k < x.parts@.len(),
    ensures
        ({
            let (c, n) = (halves_of(x, before, w), 1 + before as nat);
            &&& c.wf() && c.rows == 1 && c.ws.len() == n && c.at().n() == x.parts@.len()
            &&& c.at().extent() == x.extent && c.b == x.cuts(1, w).b
            &&& c.at().width() == n * (x.extent as nat * w) && c.at().part_width(k) == n * x.width(
                k,
                w,
            )
        }),
{
    let (c, n) = (halves_of(x, before, w), 1 + before as nat);
    assert(units_ok(c.ws)) by {
        reveal(units_some);
    }
    lemma_sections_of(x, 1, c.ws);
    lemma_even_shares(c.ws, w, n);
    lemma_axis_cuts(x, 1, n * w);
    lemma_axis_cuts(x, 1, w);
    let m = (hi_of(x.parts@, k) - lo_of(x.parts@, k)) as int;
    lemma_mul_is_associative(x.extent as int, n as int, w as int);
    lemma_mul_is_commutative(x.extent as int, n as int);
    lemma_mul_is_associative(n as int, x.extent as int, w as int);
    lemma_mul_is_associative(m, n as int, w as int);
    lemma_mul_is_commutative(m, n as int);
    lemma_mul_is_associative(n as int, m, w as int);
    lemma_run_at(x.parts@, x.extent as nat, k);
}

/// **Number `j` of half `h` of a part's row** is number `b[k] * w + j` of that half of the row.
proof fn lemma_half_entry(x: SplitAxis, before: u64, w: nat, t: Tensor, k: int, h: nat, j: nat)
    requires
        x.wf(),
        w > 0,
        0 <= k < x.parts@.len(),
        t.len() == (1 + before as nat) * (x.extent as nat * w),
        h <= before,
        j < x.width(k, w),
    ensures
        ({
            let (c, m, lo) = (halves_of(x, before, w), x.width(k, w), lo_of(x.parts@, k) * w);
            c.cut(t, k)[(h * m + j) as int] == t[(h * (x.extent as nat * w) + (lo + j)) as int]
        }),
{
    let c = halves_of(x, before, w);
    let units = (c.b[k + 1] - c.b[k]) as nat;
    lemma_halves(x, before, w, k);
    lemma_even_shares(c.ws, w, h);
    lemma_part_section(c, t, k, h);
    lemma_axis_cuts(x, 1, w);
    lemma_run_at(x.parts@, x.extent as nat, k);
    let (at, from) = (units * (h * w), x.extent as nat * (h * w) + c.b[k] * w);
    assert(units * w == x.width(k, w));
    assert(at == h * (units * w)) by {
        lemma_mul_is_associative(units as int, h as int, w as int);
        lemma_mul_is_commutative(units as int, h as int);
        lemma_mul_is_associative(h as int, units as int, w as int);
    }
    assert(x.extent as nat * (h * w) == h * (x.extent as nat * w)) by {
        lemma_mul_is_associative(x.extent as int, h as int, w as int);
        lemma_mul_is_commutative(x.extent as int, h as int);
        lemma_mul_is_associative(h as int, x.extent as int, w as int);
    }
    let (own, run) = (
        c.cut(t, k).subrange(at as int, (at + units * w) as int),
        t.subrange(from as int, (from + units * w) as int),
    );
    assert(own == run);
    assert(own[j as int] == c.cut(t, k)[(at + j) as int]);
    assert(run[j as int] == t[(from + j) as int]);
}

// ---------------------------------------------------------------- An entry of a part's columns
/// `ps` are the rows `ts` as part `k` has them.
#[verifier::opaque]
spec fn rows_cut(c: Sections, ts: Seq<Tensor>, ps: Seq<Tensor>, k: int) -> bool {
    ps.len() == ts.len() && forall|m: int| 0 <= m < ts.len() ==> #[trigger] ps[m] == c.cut(ts[m], k)
}

/// The rows have the length that an entry reads.
#[verifier::opaque]
spec fn rows_long(ts: Seq<Tensor>, len: nat) -> bool {
    forall|m: int| 0 <= m < ts.len() ==> (#[trigger] ts[m]).len() == len
}

/// The place of a step that is used lies in one of the halves that a row has.
proof fn lemma_half_of_place(z: EntryWords, width: nat, n: nat, m: int)
    requires
        z.wf(),
        0 <= m < steps_read(n, (1 + z.before as nat) * z.block as nat),
    ensures
        0 <= block_place(z.words(width), n, m) / z.block as int <= z.before,
{
    let (w, most) = (z.words(width), (1 + z.before as nat) * z.block as nat);
    let p = block_place(w, n, m);
    assert(w[0] == z.block && w[1] == z.before);
    assert(0 <= p < most);
    lemma_mul_is_commutative(1 + z.before, z.block as int);
    lemma_multiply_divide_lt(p, z.block as int, 1 + z.before);
    lemma_div_pos_is_pos(p, z.block as int);
}

/// **What element `j` of a part's entry reads of a step is what element `at + j` of the whole entry
/// reads**, `at` the part's first number.
proof fn lemma_same_column(
    x: SplitAxis,
    z: EntryWords,
    w: nat,
    (ts, ps): (Seq<Tensor>, Seq<Tensor>),
    (k, j, m): (int, nat, int),
)
    requires
        x.wf() && z.wf() && w > 0,
        0 <= k < x.parts@.len(),
        j < x.width(k, w),
        rows_long(ts, (1 + z.before as nat) * (x.extent as nat * w)),
        rows_cut(halves_of(x, z.before, w), ts, ps, k),
        0 <= m < steps_read(ts.len(), (1 + z.before as nat) * z.block as nat),
    ensures
        ({
            let (whole, part, n) = (z.words(x.extent as nat * w), z.words(x.width(k, w)), ts.len());
            let e = (lo_of(x.parts@, k) * w + j) as int;
            read_at(part, ps, m)[column_at(part, block_place(part, n, m), j as int)] == read_at(
                whole,
                ts,
                m,
            )[column_at(whole, block_place(whole, n, m), e)]
        }),
{
    reveal(rows_long);
    reveal(rows_cut);
    let (whole, part, n) = (z.words(x.extent as nat * w), z.words(x.width(k, w)), ts.len());
    let p = block_place(whole, n, m);
    lemma_half_of_place(z, x.extent as nat * w, n, m);
    let h = (p / z.block as int) as nat;
    let at = n - steps_read(n, (1 + z.before as nat) * z.block as nat) + m;
    assert(block_place(part, n, m) == p);
    assert(whole[0] == z.block && whole[1] == z.before && whole[2] == x.extent as nat * w);
    assert(part[0] == z.block && part[1] == z.before && part[2] == x.width(k, w));
    assert(read_at(whole, ts, m) == ts[at] && read_at(part, ps, m) == ps[at]);
    assert(ps[at] == halves_of(x, z.before, w).cut(ts[at], k));
    assert(ts[at].len() == (1 + z.before as nat) * (x.extent as nat * w));
    lemma_half_entry(x, z.before, w, ts[at], k, h, j);
}

/// **Element `j` of a part's entry is element `at + j` of the whole entry.**
proof fn lemma_entry_at(
    x: SplitAxis,
    z: EntryWords,
    w: nat,
    (cs, ps): (Seq<Seq<Tensor>>, Seq<Seq<Tensor>>),
    k: int,
    j: nat,
)
    requires
        x.wf() && z.wf() && w > 0,
        0 <= k < x.parts@.len(),
        j < x.width(k, w),
        cs.len() == 2 && ps.len() == 2,
        cs[0].len() == cs[1].len(),
        forall|i: int|
            0 <= i < 2 ==> rows_long(
                #[trigger] cs[i],
                (1 + z.before as nat) * (x.extent as nat * w),
            ) && rows_cut(halves_of(x, z.before, w), cs[i], ps[i], k),
    ensures
        BlockEntry::at(z.words(x.width(k, w)), ps, j as int) == BlockEntry::at(
            z.words(x.extent as nat * w),
            cs,
            (lo_of(x.parts@, k) * w + j) as int,
        ),
{
    let (whole, part, n) = (z.words(x.extent as nat * w), z.words(x.width(k, w)), cs[0].len());
    let (e, used) = (
        (lo_of(x.parts@, k) * w + j) as int,
        steps_read(n, (1 + z.before as nat) * z.block as nat),
    );
    assert(rows_cut(halves_of(x, z.before, w), cs[0], ps[0], k) && rows_cut(
        halves_of(x, z.before, w),
        cs[1],
        ps[1],
        k,
    ));
    assert(ps[0].len() == n && ps[1].len() == n) by {
        reveal(rows_cut);
    }
    assert(whole[0] == part[0] && whole[1] == part[1]);
    let (a, b) = (entry_shares(whole, cs, e), entry_shares(part, ps, j as int));
    assert(a == b) by {
        reveal(entry_shares);
        let f = |m: int|
            { read_at(whole, cs[1], m)[column_at(whole, block_place(whole, n, m), e)] };
        let g = |m: int|
            { read_at(part, ps[1], m)[column_at(part, block_place(part, n, m), j as int)] };
        assert forall|m: int| 0 <= m < used implies #[trigger] f(m) == g(m) by {
            lemma_same_column(x, z, w, (cs[1], ps[1]), (k, j, m));
        }
        assert(Seq::new(used, f) =~= Seq::new(used, g));
    }
    let f = |m: int| a[m] * read_at(whole, cs[0], m)[column_at(whole, block_place(whole, n, m), e)];
    let g = |m: int|
        b[m] * read_at(part, ps[0], m)[column_at(part, block_place(part, n, m), j as int)];
    assert forall|m: int| 0 <= m < used implies #[trigger] f(m) == g(m) by {
        lemma_same_column(x, z, w, (cs[0], ps[0]), (k, j, m));
    }
    lemma_sum_range_ext(f, g, 0, used as int);
}

// ---------------------------------------------------------------- The split
/// Input `i` of part `k`: its slices have values just where the rows have the whole's length, and
/// then the part has its halves of each.
proof fn lemma_entry_input<O: At<SectionSlice, S>, S>(
    x: SplitAxis,
    u: PartUseData,
    (z, w): (EntryWords, nat),
    cs: Seq<Seq<Tensor>>,
    (k, i): (int, int),
)
    requires
        x.wf() && w > 0,
        ids_distinct::<O>(),
        entry_ops(x, u, z, w),
        0 <= k < x.parts@.len(),
        cs.len() == 2 && 0 <= i < 2,
    ensures
        ({
            let (p, po, c) = (
                operator_semantics_of::<O>(x.ops@),
                u.den(),
                halves_of(x, z.before, w),
            );
            let all = (1 + z.before as nat) * (x.extent as nat * w);
            &&& po.in_slices.len() == 2 && po.in_slices[i] is Some
            &&& takes_parts(p, po.in_slices[i]->Some_0, by_sections(c))
            &&& part_inputs(p, po, cs, k).len() == 2
            &&& part_inputs(p, po, cs, k)[i].len() == cs[i].len()
            &&& forall|m: int|
                #![trigger cs[i][m]]
                0 <= m < cs[i].len() ==> ((p.exact)(
                    po.in_slices[i]->Some_0[k],
                    seq![seq![cs[i][m]]],
                ) is Some <==> cs[i][m].len() == all)
            &&& rows_long(cs[i], all) ==> rows_cut(c, cs[i], part_inputs(p, po, cs, k)[i], k)
        }),
{
    let (p, po, c) = (operator_semantics_of::<O>(x.ops@), u.den(), halves_of(x, z.before, w));
    let (d, all) = (by_sections(c), (1 + z.before as nat) * (x.extent as nat * w));
    lemma_halves(x, z.before, w, k);
    lemma_mul_basics(all as int);
    assert(d.len() == all);
    assert(u.in_slices@.len() == 2) by {
        reveal(entry_ops);
    }
    assert(po.in_slices[i] == opt_ops(u.in_slices@[i]));
    assert(u.in_slices@[i] is Some && section_slices_are(x, u.in_slices@[i]->Some_0.ops@, c)) by {
        reveal(entry_ops);
    }
    lemma_section_slices_take::<O, S>(x, u.in_slices@[i]->Some_0.ops@, c);
    let ops = po.in_slices[i]->Some_0;
    assert(ops == ops_den(u.in_slices@[i]->Some_0.ops@));
    assert forall|m: int| #![trigger cs[i][m]] 0 <= m < cs[i].len() implies (p.exact)(
        ops[k],
        seq![seq![cs[i][m]]],
    ) == if cs[i][m].len() == all {
        Some(c.cut(cs[i][m], k))
    } else {
        None
    } by {
        reveal(takes_parts);
        assert((d.cut)(cs[i][m], k) == c.cut(cs[i][m], k));
    }
    let q = part_inputs(p, po, cs, k)[i];
    if rows_long(cs[i], all) {
        reveal(rows_long);
        reveal(rows_cut);
        assert forall|m: int| 0 <= m < cs[i].len() implies #[trigger] q[m] == c.cut(
            cs[i][m],
            k,
        ) by {
            assert(cs[i][m].len() == all);
        }
    }
}

/// What the entry of `width` numbers asks of its inputs.
proof fn lemma_entry_defined(z: EntryWords, width: nat, cs: Seq<Seq<Tensor>>)
    requires
        z.wf() && width > 0,
    ensures
        ({
            let (w, all) = (z.words(width), (1 + z.before as nat) * width);
            let value = ShapedOp::<BlockEntry>::exact(w, cs);
            &&& value is Some <==> cs.len() == 2 && cs[0].len() >= 1 && cs[1].len() == cs[0].len()
                && rows_long(cs[0], all) && rows_long(cs[1], all)
            &&& value matches Some(y) ==> y.len() == width && forall|e: int|
                0 <= e < width ==> #[trigger] y[e] == BlockEntry::at(w, cs, e)
        }),
{
    reveal(rows_long);
    let (w, all) = (z.words(width), (1 + z.before as nat) * width);
    assert(w[0] == z.block && w[1] == z.before && w[2] == width);
    assert(BlockEntry::takes(w) =~= seq![all, all]);
    if cs.len() == 2 && rows_long(cs[0], all) && rows_long(cs[1], all) {
        assert forall|i: int, m: int| 0 <= i < cs.len() && 0 <= m < cs[i].len() implies (
        #[trigger] cs[i][m]).len() == BlockEntry::takes(w)[i] by {
            assert(i == 0 || i == 1);
        }
    }
}

/// The operators of the split, each with its words.
proof fn lemma_entry_means<O: At<ShapedOp<BlockEntry>, I>, I>(
    x: SplitAxis,
    u: PartUseData,
    (z, w): (EntryWords, nat),
    cs: Seq<Seq<Tensor>>,
    k: int,
)
    requires
        x.wf(),
        ids_distinct::<O>(),
        entry_ops(x, u, z, w),
        0 <= k < x.parts@.len(),
    ensures
        ({
            let (p, po) = (operator_semantics_of::<O>(x.ops@), u.den());
            &&& po.parts.len() == x.parts@.len()
            &&& (p.exact)(OpId(u.op as nat), cs) == ShapedOp::<BlockEntry>::exact(
                z.words(x.extent as nat * w),
                cs,
            )
            &&& (p.exact)(po.parts[k], part_inputs(p, po, cs, k)) == ShapedOp::<BlockEntry>::exact(
                z.words(x.width(k, w)),
                part_inputs(p, po, cs, k),
            )
        }),
{
    reveal(entry_ops);
    let (p, po) = (operator_semantics_of::<O>(x.ops@), u.den());
    assert(po.parts[k] == OpId(u.ops@[k] as nat));
    lemma_row_means::<O, ShapedOp<BlockEntry>, I>(
        x.ops@,
        OpId(u.op as nat),
        z.words(x.extent as nat * w),
        cs,
    );
    lemma_row_means::<O, ShapedOp<BlockEntry>, I>(
        x.ops@,
        po.parts[k],
        z.words(x.width(k, w)),
        part_inputs(p, po, cs, k),
    );
}

/// Part `k` has numbers of the entry, and its cut is the run from its first number on.
proof fn lemma_entry_run(x: SplitAxis, w: nat, y: Tensor, k: int)
    requires
        x.wf() && w > 0,
        0 <= k < x.parts@.len(),
        y.len() == x.extent as nat * w,
    ensures
        x.width(k, w) > 0,
        lo_of(x.parts@, k) * w + x.width(k, w) <= y.len(),
        x.cuts(1, w).cut(y, k) == y.subrange(
            (lo_of(x.parts@, k) * w) as int,
            (lo_of(x.parts@, k) * w + x.width(k, w)) as int,
        ),
{
    let c = x.cuts(1, w);
    lemma_axis_cuts(x, 1, w);
    lemma_run_at(x.parts@, x.extent as nat, k);
    lemma_cut_bounds(c, k);
    lemma_mul_strictly_positive(hi_of(x.parts@, k) - lo_of(x.parts@, k), w as int);
    lemma_one_row_cut(c, y, k);
}

/// Part `k`'s entry is defined, and its numbers are the whole's from the part's first number on.
proof fn lemma_entry_part<O: At<ShapedOp<BlockEntry>, I> + At<SectionSlice, S>, I, S>(
    x: SplitAxis,
    u: PartUseData,
    (z, w): (EntryWords, nat),
    cs: Seq<Seq<Tensor>>,
    k: int,
)
    requires
        x.wf() && z.wf() && w > 0 && x.extent > 0,
        ids_distinct::<O>(),
        entry_ops(x, u, z, w),
        ShapedOp::<BlockEntry>::exact(z.words(x.extent as nat * w), cs) is Some,
        0 <= k < x.parts@.len(),
    ensures
        ({
            let (p, po) = (operator_semantics_of::<O>(x.ops@), u.den());
            let y = ShapedOp::<BlockEntry>::exact(z.words(x.extent as nat * w), cs)->Some_0;
            let lo = lo_of(x.parts@, k) * w;
            &&& y.len() == x.extent as nat * w && lo + x.width(k, w) <= y.len()
            &&& ShapedOp::<BlockEntry>::exact(z.words(x.width(k, w)), part_inputs(p, po, cs, k))
                == Some(y.subrange(lo as int, (lo + x.width(k, w)) as int))
        }),
{
    let (p, po, width) = (operator_semantics_of::<O>(x.ops@), u.den(), x.extent as nat * w);
    let (q, m, lo) = (part_inputs(p, po, cs, k), x.width(k, w), lo_of(x.parts@, k) * w);
    lemma_mul_strictly_positive(x.extent as int, w as int);
    lemma_entry_defined(z, width, cs);
    let y = ShapedOp::<BlockEntry>::exact(z.words(width), cs)->Some_0;
    lemma_entry_input::<O, S>(x, u, (z, w), cs, (k, 0));
    lemma_entry_input::<O, S>(x, u, (z, w), cs, (k, 1));
    lemma_entry_run(x, w, y, k);
    lemma_halves(x, z.before, w, k);
    lemma_rows_cut_long(halves_of(x, z.before, w), cs[0], q[0], k);
    lemma_rows_cut_long(halves_of(x, z.before, w), cs[1], q[1], k);
    assert(q[0].len() == cs[0].len() && q[1].len() == cs[1].len());
    lemma_entry_defined(z, m, q);
    let part = ShapedOp::<BlockEntry>::exact(z.words(m), q)->Some_0;
    assert forall|i: int| 0 <= i < 2 implies rows_long(
        #[trigger] cs[i],
        (1 + z.before as nat) * width,
    ) && rows_cut(halves_of(x, z.before, w), cs[i], q[i], k) by {
        assert(i == 0 || i == 1);
    }
    assert forall|j: int| 0 <= j < m implies #[trigger] part[j] == y[lo + j] by {
        lemma_entry_at(x, z, w, (cs, q), k, j as nat);
    }
    assert(part =~= y.subrange(lo as int, (lo + m) as int));
}

/// The slices of part `k` have values where the whole entry has one.
proof fn lemma_entry_slices<O: At<SectionSlice, S>, S>(
    x: SplitAxis,
    u: PartUseData,
    (z, w): (EntryWords, nat),
    cs: Seq<Seq<Tensor>>,
    k: int,
)
    requires
        x.wf() && z.wf() && w > 0 && x.extent > 0,
        ids_distinct::<O>(),
        entry_ops(x, u, z, w),
        ShapedOp::<BlockEntry>::exact(z.words(x.extent as nat * w), cs) is Some,
        0 <= k < x.parts@.len(),
    ensures
        slices_defined(operator_semantics_of::<O>(x.ops@), u.den(), cs, k),
{
    reveal(rows_long);
    let (p, po) = (operator_semantics_of::<O>(x.ops@), u.den());
    lemma_mul_strictly_positive(x.extent as int, w as int);
    lemma_entry_defined(z, x.extent as nat * w, cs);
    lemma_entry_input::<O, S>(x, u, (z, w), cs, (k, 0));
    lemma_entry_input::<O, S>(x, u, (z, w), cs, (k, 1));
    assert forall|i: int, m: int|
        #![trigger po.in_slices[i], cs[i][m]]
        0 <= i < cs.len() && po.in_slices[i] is Some && 0 <= m < cs[i].len() implies (p.exact)(
        po.in_slices[i]->Some_0[k],
        seq![seq![cs[i][m]]],
    ) is Some by {
        assert(i == 0 || i == 1);
    }
}

/// **Where the whole entry has a value, each part has that value's run.**
proof fn lemma_entry_parts<O: At<ShapedOp<BlockEntry>, I> + At<SectionSlice, S>, I, S>(
    x: SplitAxis,
    u: PartUseData,
    (z, w): (EntryWords, nat),
    cs: Seq<Seq<Tensor>>,
)
    requires
        x.wf() && z.wf() && w > 0 && x.extent > 0,
        ids_distinct::<O>(),
        entry_ops(x, u, z, w),
        (operator_semantics_of::<O>(x.ops@).exact)(OpId(u.op as nat), cs) is Some,
    ensures
        cuts_at(operator_semantics_of::<O>(x.ops@), OpId(u.op as nat), u.den(), x.cuts(1, w), cs),
{
    let (p, po, op) = (operator_semantics_of::<O>(x.ops@), u.den(), OpId(u.op as nat));
    let c = x.cuts(1, w);
    lemma_entry_means::<O, I>(x, u, (z, w), cs, 0);
    lemma_axis_cuts(x, 1, w);
    lemma_mul_basics(c.width() as int);
    let y = (p.exact)(op, cs)->Some_0;
    lemma_entry_part::<O, I, S>(x, u, (z, w), cs, 0);
    assert forall|k: int| 0 <= k < po.parts.len() implies #[trigger] part_defined(p, po, cs, k)
        && part_value(p, po, cs, k) == c.cut(y, k) by {
        lemma_entry_means::<O, I>(x, u, (z, w), cs, k);
        lemma_entry_part::<O, I, S>(x, u, (z, w), cs, k);
        lemma_entry_slices::<O, S>(x, u, (z, w), cs, k);
        lemma_entry_run(x, w, y, k);
    }
    lemma_cuts_at(p, op, po, c, cs, y);
}

/// The rows of a part have the length of a part.
proof fn lemma_rows_cut_long(c: Sections, ts: Seq<Tensor>, ps: Seq<Tensor>, k: int)
    requires
        c.wf() && c.rows == 1,
        0 <= k < c.at().n(),
        rows_cut(c, ts, ps, k),
    ensures
        rows_long(ps, c.at().part_width(k)),
{
    reveal(rows_cut);
    reveal(rows_long);
    lemma_mul_basics(c.at().part_width(k) as int);
    assert forall|m: int| 0 <= m < ps.len() implies (#[trigger] ps[m]).len() == c.at().part_width(
        k,
    ) by {
        assert(ps[m] == c.cut(ts[m], k));
        lemma_section_cut_len(c, ts[m], k);
    }
}

/// **Where the first part has a value, the whole entry has one.**
proof fn lemma_entry_whole<O: At<ShapedOp<BlockEntry>, I> + At<SectionSlice, S>, I, S>(
    x: SplitAxis,
    u: PartUseData,
    (z, w): (EntryWords, nat),
    cs: Seq<Seq<Tensor>>,
)
    requires
        x.wf() && z.wf() && w > 0 && x.extent > 0,
        ids_distinct::<O>(),
        entry_ops(x, u, z, w),
        part_defined(operator_semantics_of::<O>(x.ops@), u.den(), cs, 0),
    ensures
        (operator_semantics_of::<O>(x.ops@).exact)(OpId(u.op as nat), cs) is Some,
{
    let (p, po, width) = (operator_semantics_of::<O>(x.ops@), u.den(), x.extent as nat * w);
    let q = part_inputs(p, po, cs, 0);
    lemma_mul_strictly_positive(x.extent as int, w as int);
    lemma_entry_run(x, w, zero_tensor(width), 0);
    lemma_entry_means::<O, I>(x, u, (z, w), cs, 0);
    lemma_entry_defined(z, x.width(0, w), q);
    assert(cs.len() == 2);
    lemma_entry_input::<O, S>(x, u, (z, w), cs, (0, 0));
    lemma_entry_input::<O, S>(x, u, (z, w), cs, (0, 1));
    assert(rows_long(cs[0], (1 + z.before as nat) * width) && rows_long(
        cs[1],
        (1 + z.before as nat) * width,
    )) by {
        reveal(rows_long);
        assert forall|i: int, m: int| 0 <= i < 2 && 0 <= m < cs[i].len() implies (
        #[trigger] cs[i][m]).len() == (1 + z.before as nat) * width by {
            assert(i == 0 || i == 1);
            assert(po.in_slices[i] is Some);
        }
    }
    lemma_entry_defined(z, width, cs);
}

/// **The split of an entry by its columns is exact**: core's statement for the partition.
pub proof fn lemma_entry_split<
    O: At<ShapedOp<BlockEntry>, I> + At<SectionSlice, H> + At<Slice, S> + At<Concat, C>,
    I,
    H,
    S,
    C,
>(x: SplitAxis, u: PartUseData, z: EntryWords, w: nat)
    requires
        x.wf() && x.extent > 0,
        x.parts@ == u.parts@ && x.extent == u.extent,
        ids_distinct::<O>(),
        z.wf() && w > 0,
        entry_ops(x, u, z, w),
        outputs_ok(x, u, 1, w),
    ensures
        part_use_ok(operator_semantics_of::<O>(x.ops@), u),
{
    let (p, po, op, c, h) = (
        operator_semantics_of::<O>(x.ops@),
        u.den(),
        OpId(u.op as nat),
        x.cuts(1, w),
        halves_of(x, z.before, w),
    );
    assert(parts_are_cuts_of(p, op, po, c)) by {
        assert forall|cs: Seq<Seq<Tensor>>| #[trigger] (p.exact)(op, cs) is Some implies cuts_at(
            p,
            op,
            po,
            c,
            cs,
        ) by {
            lemma_entry_parts::<O, I, H>(x, u, (z, w), cs);
        }
        reveal(parts_are_cuts_of);
    }
    assert(part_implies_whole(p, op, po)) by {
        assert forall|cs: Seq<Seq<Tensor>>|
            #![trigger (p.exact)(op, cs)]
            part_defined(p, po, cs, 0) implies (p.exact)(op, cs) is Some by {
            lemma_entry_whole::<O, I, H>(x, u, (z, w), cs);
        }
        reveal(part_implies_whole);
    }
    lemma_axis_cuts(x, 1, w);
    lemma_checked_runs(x.parts@, x.extent as nat);
    lemma_halves(x, z.before, w, 0);
    lemma_by_sections(h);
    lemma_one_run(c);
    lemma_entry_means::<O, I>(x, u, (z, w), seq![], 0);
    reveal(outputs_ok);
    lemma_join_puts::<O, C>(x, po.combine, 1, w);
    lemma_slices_take::<O, S>(x, u.out_slices->Some_0.ops@, 1, w);
    lemma_output_exact(p, op, po, c);
    lemma_row_defined(p, op, po);
    lemma_takes_one_run(p, po.out_slices->Some_0, c);
    let ds = seq![by_sections(h), by_sections(h)];
    assert(divided(p, po, ds, one_run(c))) by {
        let two = seq![Seq::<Tensor>::empty(), Seq::<Tensor>::empty()];
        lemma_entry_input::<O, H>(x, u, (z, w), two, (0, 0));
        lemma_entry_input::<O, H>(x, u, (z, w), two, (0, 1));
        assert forall|i: int|
            #![trigger ds[i]]
            0 <= i < ds.len() && po.in_slices[i] is Some implies ds[i].wf() && ds[i].at.b == c.b
            && takes_parts(p, po.in_slices[i]->Some_0, ds[i]) by {
            assert(i == 0 || i == 1);
        }
        reveal(divided);
    }
    lemma_division_zero(p, po, u.axis.den(), ds, one_run(c), parts_den(u.parts@));
}

} // verus!
