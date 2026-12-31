//! The ops of the op table that cut a value by its sections and put it back. Each check compares an
//! op's id and words with what the split needs, as [`small_ops`](crate::partition::small_ops) does
//! for slices that take one run of a row.
use crate::partition::small_ops::*;
#[cfg(verus_keep_ghost)]
use crate::partition::runs::*;
#[cfg(verus_keep_ghost)]
use crate::partition::sections::*;
#[cfg(verus_keep_ghost)]
use coral_op_dense::sections::*;
use coral_op_dense::sections::{SectionConcat, SectionSlice};
#[cfg(verus_keep_ghost)]
use coral_graph_ir::data::PartUseData;
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::list::Named;
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::op::attr_words;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::OpId;
#[cfg(verus_keep_ghost)]
use crate::partition::cuts::part_implies_whole;
#[cfg(verus_keep_ghost)]
use crate::partition::cuts::lemma_row_defined;
#[cfg(verus_keep_ghost)]
use crate::partition::division::*;
#[cfg(verus_keep_ghost)]
use coral_op_dense::places::single;
#[cfg(verus_keep_ghost)]
use coral_graph_ir::data::{ops_den, parts_den};
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::law::{part_use_ok, operator_semantics_of};
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::list::ids_distinct;
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::op::At;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::Tensor;
use vstd::prelude::*;

verus! {

/// A unit has at least one element in every section.
#[verifier::opaque]
pub open spec fn units_some(ws: Seq<nat>) -> bool {
    forall|s: int| 0 <= s < ws.len() ==> #[trigger] ws[s] >= 1
}

/// A unit has at least one section, and none of its sections is empty.
// verus-lint: allow(no-new-open-spec): what the law's statement asks of the units
pub open spec fn units_ok(ws: Seq<nat>) -> bool {
    ws.len() >= 1 && units_some(ws)
}

/// How the parts of the axis cut a value of `rows` rows, where a unit has `ws[s]` elements in
/// section `s`.
// verus-lint: allow(no-new-open-spec): what the op table must hold; the check ensures it and the op's lemma unfolds it
pub open spec fn sections_of(x: SplitAxis, rows: nat, ws: Seq<nat>) -> Sections {
    Sections { rows, ws, b: bounds_of(x.parts@, x.extent as nat) }
}

// ---------------------------------------------------------------- The two operators in the op
// table
/// Op `o` takes part `k`: a `section-slice` whose words name `z`'s runs of that part.
#[verifier::opaque]
pub open spec fn is_section_slice(x: SplitAxis, o: OpId, z: Sections, k: int) -> bool {
    let w = attr_words(x.ops@[o.0 as int].attributes@);
    &&& o.0 < x.ops@.len() && x.ops@[o.0 as int].id@ == SectionSlice::id()
    &&& w.len() == 3 * z.ws.len() + 2 && w[0] == z.rows && w[1] == z.at().width() && section_runs(w)
        == z.runs(k)
}

/// Op `o` puts the parts back: a `section-concat` whose words name the length of every part's run
/// of each section.
#[verifier::opaque]
pub open spec fn is_section_concat(x: SplitAxis, o: OpId, z: Sections) -> bool {
    let w = attr_words(x.ops@[o.0 as int].attributes@);
    &&& o.0 < x.ops@.len() && x.ops@[o.0 as int].id@ == SectionConcat::id()
    &&& w.len() == 3 + z.ws.len() * (z.at().n() + 1) && w[0] == z.rows && w[1] == z.at().width()
        && w[2] == z.at().n()
    &&& section_shares(w) == z.shares()
}

/// The listed ops take the parts, in order.
#[verifier::opaque]
pub open spec fn section_slices_are(x: SplitAxis, list: Seq<u64>, z: Sections) -> bool {
    list.len() == x.parts@.len() && forall|k: int|
        0 <= k < list.len() ==> is_section_slice(x, OpId(#[trigger] list[k] as nat), z, k)
}

/// What a split by sections has beside its parts: its axis, the join, and the slices of its result.
#[verifier::opaque]
pub open spec fn section_outputs_ok(x: SplitAxis, u: PartUseData, z: Sections) -> bool {
    &&& u.axis is Output
    &&& is_section_concat(x, OpId(u.combine as nat), z)
    &&& u.out_slices matches Some(l) && section_slices_are(x, l.ops@, z)
}

// ---------------------------------------------------------------- The checks
/// The elements of a unit in each section, as the words of the join `o` suggest. Nothing is proved
/// of them here: the checks below compare them with the words of every op.
pub fn units_of_join(x: &SplitAxis, o: u64) -> (ws: Vec<u64>)
    requires
        x.extent > 0,
{
    let mut ws: Vec<u64> = Vec::new();
    if !check_op_family::<SectionConcat>(x.ops, o) {
        return ws;
    }
    let words = &x.ops[o as usize].attributes;
    let mut at: usize = 3;
    while at < words.len()
        invariant
            x.extent > 0,
        decreases words@.len() - at,
    {
        ws.push(words[at] / x.extent);
        if words.len() - at <= x.parts.len() {
            break;
        }
        at += x.parts.len() + 1;
    }
    ws
}

/// How many elements a unit has in all sections together. `None` if there is no section, if one is
/// empty, or if the sum does not fit in a `u64`.
pub fn unit_of_sections(ws: &[u64]) -> (r: Option<u64>)
    ensures
        r matches Some(w) ==> units_ok(attr_words(ws@)) && w == shares_before(
            attr_words(ws@),
            ws@.len(),
        ),
{
    let (mut sum, mut s): (u64, usize) = (0, 0);
    while s < ws.len()
        invariant
            s <= ws@.len(),
            sum == shares_before(attr_words(ws@), s as nat),
            forall|i: int| 0 <= i < s ==> #[trigger] attr_words(ws@)[i] >= 1,
        decreases ws@.len() - s,
    {
        assert(attr_words(ws@)[s as int] == ws@[s as int]);
        if ws[s] == 0 {
            return None;
        }
        sum = sum.checked_add(ws[s])?;
        s += 1;
    }
    proof {
        reveal(units_some);
    }
    if ws.is_empty() {
        None
    } else {
        Some(sum)
    }
}

/// Op `o` takes part `k` of `rows` rows of `width` entries, where a unit has `ws` elements in the
/// sections.
#[allow(clippy::manual_is_multiple_of, reason = "Verus specifies %, which the proof reads")]
fn check_section_slice(x: &SplitAxis, o: u64, k: usize, rows: u64, width: u64, ws: &[u64]) -> (r:
    bool)
    requires
        x.wf(),
        k < x.parts@.len(),
        width == sections_of(*x, rows as nat, attr_words(ws@)).at().width(),
    ensures
        r ==> is_section_slice(
            *x,
            OpId(o as nat),
            sections_of(*x, rows as nat, attr_words(ws@)),
            k as int,
        ),
{
    if !check_op_family::<SectionSlice>(x.ops, o) {
        return false;
    }
    let words = &x.ops[o as usize].attributes;
    let (n, len) = (ws.len(), words.len());
    if words.len() < 2 || (words.len() - 2) / 3 != n || (words.len() - 2) % 3 != 0 || words[0]
        != rows || words[1] != width {
        return false;
    }
    let ghost z = sections_of(*x, rows as nat, attr_words(ws@));
    let ghost w = attr_words(words@);
    proof {
        lemma_run_at(x.parts@, x.extent as nat, k as int);
        lemma_axis_cuts(*x, rows as nat, z.at().w);
    }
    let mut s: usize = 0;
    while s < n
        invariant
            x.wf(),
            k < x.parts@.len(),
            n == ws@.len(),
            s <= n,
            len == words@.len() && len == 3 * n + 2,
            z == sections_of(*x, rows as nat, attr_words(ws@)),
            z.at().extent() == x.extent,
            z.b[k as int] == lo_of(x.parts@, k as int) && z.b[k + 1] == hi_of(x.parts@, k as int),
            w == attr_words(words@),
            forall|i: int| 0 <= i < s ==> #[trigger] section_runs(w)[i] == z.runs(k as int)[i],
        decreases n - s,
    {
        let (own, run) = (product(x.extent, ws[s]), x.run(k, ws[s]));
        match (own, run) {
            (Some(own), Some((at, m))) => if words[3 * s + 2] != own || words[3 * s + 3] != at
                || words[3 * s + 4] != m {
                return false;
            },
            _ => return false,
        }
        assert(section_runs(w)[s as int] == z.runs(k as int)[s as int]);
        s += 1;
    }
    proof {
        assert(section_runs(w) =~= z.runs(k as int));
        reveal(is_section_slice);
    }
    true
}

/// **The listed ops take the parts of `rows` rows, where a unit has `ws` elements in the
/// sections.**
pub fn check_section_slices(x: &SplitAxis, list: &[u64], rows: u64, ws: &[u64]) -> (r: bool)
    requires
        x.wf(),
    ensures
        r ==> section_slices_are(*x, list@, sections_of(*x, rows as nat, attr_words(ws@))),
{
    let n = x.parts.len();
    if list.len() != n {
        return false;
    }
    let width = match unit_of_sections(ws) {
        Some(unit) => match product(x.extent, unit) {
            Some(v) => v,
            None => return false,
        },
        None => return false,
    };
    let ghost z = sections_of(*x, rows as nat, attr_words(ws@));
    proof {
        lemma_axis_cuts(*x, rows as nat, z.at().w);
    }
    let mut k: usize = 0;
    while k < n
        invariant
            x.wf(),
            n == x.parts@.len(),
            list@.len() == n,
            k <= n,
            z == sections_of(*x, rows as nat, attr_words(ws@)),
            width == z.at().width(),
            forall|i: int|
                0 <= i < k ==> is_section_slice(*x, OpId(#[trigger] list@[i] as nat), z, i),
        decreases n - k,
    {
        if !check_section_slice(x, list[k], k, rows, width, ws) {
            return false;
        }
        k += 1;
    }
    proof {
        reveal(section_slices_are);
    }
    true
}

/// The words of one section of a join, from word `at` on, are its width and the length of each
/// part's run. A unit has `w` elements in the section.
fn check_shares(x: &SplitAxis, words: &[u64], at: usize, w: u64) -> (r: bool)
    requires
        x.wf(),
        at + x.parts@.len() < words@.len(),
    ensures
        r ==> words@[at as int] == x.extent * w && forall|k: int|
            0 <= k < x.parts@.len() ==> #[trigger] words@[at + 1 + k] == x.width(k, w as nat),
{
    match product(x.extent, w) {
        Some(own) => if words[at] != own {
            return false;
        },
        None => return false,
    }
    let (n, len) = (x.parts.len(), words.len());
    let mut k: usize = 0;
    while k < n
        invariant
            x.wf(),
            n == x.parts@.len(),
            len == words@.len() && at + n < len,
            k <= n,
            forall|i: int| 0 <= i < k ==> #[trigger] words@[at + 1 + i] == x.width(i, w as nat),
        decreases n - k,
    {
        match x.run(k, w) {
            Some((_, m)) => if words[at + 1 + k] != m {
                return false;
            },
            None => return false,
        }
        k += 1;
    }
    true
}

/// **Op `o` puts back the parts of `rows` rows, where a unit has `ws` elements in the sections.**
#[allow(clippy::manual_is_multiple_of, reason = "Verus specifies %, which the proof reads")]
pub fn check_section_join(x: &SplitAxis, o: u64, rows: u64, ws: &[u64]) -> (r: bool)
    requires
        x.wf(),
    ensures
        r ==> is_section_concat(*x, OpId(o as nat), sections_of(*x, rows as nat, attr_words(ws@))),
{
    if !check_op_family::<SectionConcat>(x.ops, o) {
        return false;
    }
    let width = match unit_of_sections(ws) {
        Some(unit) => match product(x.extent, unit) {
            Some(v) => v,
            None => return false,
        },
        None => return false,
    };
    let words = &x.ops[o as usize].attributes;
    let (n, m, len) = (x.parts.len(), ws.len(), words.len());
    if words.len() < 3 || n >= words.len() {
        return false;
    }
    let step = n + 1;
    if (words.len() - 3) / step != m || (words.len() - 3) % step != 0 || words[0] != rows
        || words[1] != width || words[2] != n as u64 {
        return false;
    }
    let ghost z = sections_of(*x, rows as nat, attr_words(ws@));
    let ghost w = attr_words(words@);
    proof {
        lemma_axis_cuts(*x, rows as nat, z.at().w);
        vstd::arithmetic::div_mod::lemma_fundamental_div_mod(words@.len() - 3, step as int);
        vstd::arithmetic::mul::lemma_mul_is_commutative(step as int, m as int);
        vstd::arithmetic::mul::lemma_mul_basics(step as int);
    }
    let (mut s, mut at): (usize, usize) = (0, 3);
    while s < m
        invariant
            x.wf(),
            n == x.parts@.len(),
            m == ws@.len(),
            step == n + 1,
            s <= m,
            len == words@.len() && len == m * step + 3,
            at == s * step + 3,
            z == sections_of(*x, rows as nat, attr_words(ws@)),
            z.at().extent() == x.extent && z.at().n() == n,
            w == attr_words(words@),
            w[2] == n,
            section_shares(w).len() == m,
            forall|i: int| 0 <= i < s ==> #[trigger] section_shares(w)[i] == z.shares()[i],
        decreases m - s,
    {
        proof {
            vstd::arithmetic::mul::lemma_mul_is_distributive_add_other_way(
                step as int,
                s as int,
                1,
            );
            vstd::arithmetic::mul::lemma_mul_inequality(s + 1, m as int, step as int);
        }
        if !check_shares(x, words, at, ws[s]) {
            return false;
        }
        proof {
            let (a, b) = (section_shares(w)[s as int], z.shares()[s as int]);
            assert(a == shares_at(w, at as int, n as nat));
            assert forall|k: int| 0 <= k < n implies a.counts[k] == b.counts[k] by {
                lemma_run_at(x.parts@, x.extent as nat, k);
                assert(words@[at + 1 + k] == x.width(k, ws@[s as int] as nat));
            }
            assert(a.counts =~= b.counts);
            assert(a == b);
        }
        s += 1;
        at += step;
    }
    proof {
        assert(section_shares(w) =~= z.shares());
        reveal(is_section_concat);
    }
    true
}

// ---------------------------------------------------------------- What the checked ops mean
/// The cut by sections of a checked axis is well formed, and its parts have the widths that the
/// axis gives.
pub proof fn lemma_sections_of(x: SplitAxis, rows: nat, ws: Seq<nat>)
    requires
        x.wf(),
        units_ok(ws),
    ensures
        sections_of(x, rows, ws).wf(),
        sections_of(x, rows, ws).at().n() == x.parts@.len(),
        forall|k: int|
            0 <= k < x.parts@.len() ==> #[trigger] sections_of(x, rows, ws).at().part_width(k)
                == x.width(k, shares_before(ws, ws.len())),
{
    reveal(units_some);
    reveal(Sections::filled);
    let z = sections_of(x, rows, ws);
    lemma_axis_cuts(x, rows, z.at().w);
    assert forall|k: int| 0 <= k < z.at().n() implies #[trigger] z.b[k] < z.b[k + 1] by {
        lemma_run_at(x.parts@, x.extent as nat, k);
    }
}

/// **Checked slices take the parts.**
pub proof fn lemma_section_slices_take<O: At<SectionSlice, S>, S>(
    x: SplitAxis,
    list: Seq<u64>,
    z: Sections,
)
    requires
        ids_distinct::<O>(),
        z.wf() && z.at().n() == x.parts@.len(),
        section_slices_are(x, list, z),
    ensures
        takes_parts(operator_semantics_of::<O>(x.ops@), ops_den(list), by_sections(z)),
{
    reveal(section_slices_are);
    let (p, d, ops) = (operator_semantics_of::<O>(x.ops@), by_sections(z), ops_den(list));
    assert forall|k: int, t: Tensor| 0 <= k < ops.len() implies #[trigger] (p.exact)(
        ops[k],
        seq![seq![t]],
    ) == if t.len() == d.len() {
        Some((d.cut)(t, k))
    } else {
        None
    } by {
        assert(ops[k] == OpId(list[k] as nat));
        assert(is_section_slice(x, ops[k], z, k)) by {
            assert(is_section_slice(x, OpId(list[k] as nat), z, k));
        }
        reveal(is_section_slice);
        let w = attr_words(x.ops@[ops[k].0 as int].attributes@);
        lemma_row_means::<O, SectionSlice, S>(x.ops@, ops[k], w, seq![seq![t]]);
        lemma_section_words(z, k);
        reveal(section_slice_exact);
        reveal(single);
        assert(seq![seq![t]][0][0] == t);
    }
    reveal(takes_parts);
}

/// **A checked join puts the parts back.**
pub proof fn lemma_section_join_puts<O: At<SectionConcat, C>, C>(x: SplitAxis, o: OpId, z: Sections)
    requires
        ids_distinct::<O>(),
        z.wf(),
        is_section_concat(x, o, z),
    ensures
        puts_back(operator_semantics_of::<O>(x.ops@), o, by_sections(z)),
{
    reveal(is_section_concat);
    let (p, d) = (operator_semantics_of::<O>(x.ops@), by_sections(z));
    let w = attr_words(x.ops@[o.0 as int].attributes@);
    assert forall|t: Tensor, ins: Seq<Seq<Tensor>>|
        #![trigger (p.exact)(o, ins), t.len()]
        t.len() == d.len() && single(ins, d.at.n()) && (forall|k: int|
            0 <= k < d.at.n() ==> (#[trigger] ins[k])[0] == (d.cut)(t, k)) implies (p.exact)(o, ins)
        == Some(t) by {
        lemma_row_means::<O, SectionConcat, C>(x.ops@, o, w, ins);
        assert forall|k: int| 0 <= k < z.at().n() implies (#[trigger] ins[k])[0] == z.cut(t, k) by {
            assert(ins[k][0] == (d.cut)(t, k));
        }
        lemma_sections_join(z, w, t, ins);
    }
    reveal(puts_back);
}

/// **An output split by sections is exact**, given three facts about its op: every part's value is
/// its part of the whole value, the op has a value wherever part 0 has one, and each input that is
/// read sliced is cut by its division `ds[i]`.
pub proof fn lemma_section_output_closes<O: At<SectionSlice, S> + At<SectionConcat, C>, S, C>(
    x: SplitAxis,
    u: PartUseData,
    z: Sections,
    ds: Seq<Division>,
)
    requires
        x.wf(),
        x.parts@ == u.parts@ && x.extent == u.extent,
        ids_distinct::<O>(),
        z.wf() && z.b == bounds_of(x.parts@, x.extent as nat),
        section_outputs_ok(x, u, z),
        u.ops@.len() == x.parts@.len(),
        parts_are_of(
            operator_semantics_of::<O>(x.ops@),
            OpId(u.op as nat),
            u.den(),
            by_sections(z),
        ),
        part_implies_whole(operator_semantics_of::<O>(x.ops@), OpId(u.op as nat), u.den()),
        divided(operator_semantics_of::<O>(x.ops@), u.den(), ds, by_sections(z)),
    ensures
        part_use_ok(operator_semantics_of::<O>(x.ops@), u),
{
    let (p, po, op) = (operator_semantics_of::<O>(x.ops@), u.den(), OpId(u.op as nat));
    reveal(section_outputs_ok);
    lemma_checked_runs(x.parts@, x.extent as nat);
    lemma_axis_cuts(x, z.rows, z.at().w);
    lemma_section_join_puts::<O, C>(x, po.combine, z);
    lemma_section_slices_take::<O, S>(x, u.out_slices->Some_0.ops@, z);
    lemma_division_exact(p, op, po, by_sections(z));
    lemma_row_defined(p, op, po);
    lemma_division_zero(p, po, u.axis.den(), ds, by_sections(z), parts_den(u.parts@));
}

} // verus!
