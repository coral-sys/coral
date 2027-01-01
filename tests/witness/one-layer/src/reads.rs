//! **Whether each host read of a plan is of a sampler's words, by the three units before it**,
//! asked of the plans' data (`check_reads`): the product that makes the logits, the sampler that
//! reads just these, the copy that brings its words to the host, and the read of just that block.
#![allow(
    clippy::ptr_arg,
    clippy::type_complexity,
    non_shorthand_field_patterns,
    reason = "the plan data holds a Vec, and its view is what the statements read; a position for each operator that the crate knows; Verus writes a pattern's fields out"
)]
use super::brought::*;
use super::check::*;
use super::formats::*;
use super::last::*;
use super::met::*;
use super::operators::*;
use super::ports::*;
use super::rows::*;
use super::steps::*;
use super::tables::*;
use super::told::*;
use super::units::*;
use super::values::*;
use super::wished::*;
use coral_graph_ir::data::RegisteredSpec;
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::list::ids_distinct;
use coral_graph_ir::plugin::op::*;
#[cfg(verus_keep_ghost)]
use coral_runtime_session::execution_state::serial::can::*;
use coral_op_dense::linear::Matmul;
use coral_op_dense::sample::{Sample, MAX_VOCAB};
use coral_plan_analysis::ranges::*;
use coral_plan_ir::data::*;
use coral_plan_ir::facts::check_is_constant_linear;
#[cfg(verus_keep_ghost)]
use coral_plan_ir::facts::lin_c;
use coral_plan_ir::terms::*;
#[cfg(verus_keep_ghost)]
use coral_plan_devices::host_reads::host_read_unit;
use coral_spec::execution::kernel_contract::*;
use coral_spec::execution::memory::*;
use coral_spec::execution::plan_verifier::*;
use coral_spec::model::eval::*;
use coral_spec::model::value::WordKindData;
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- The logits
/// **`makes_logits`**: how many logits a row has.
fn check_logits<O, C, J, I, M>(
    k: &ContractData,
    params: &Vec<Ivl>,
    rows: (&Vec<RegisteredSpec>, &Vec<RegisteredSpec>),
) -> (r: Option<u64>) where C: HoldsFloats<J>, O: HoldsFamilies<I> + At<Matmul, M>
    requires
        ids_distinct::<O>() && ids_distinct::<C>() && C::len() <= usize::MAX,
    ensures
        r matches Some(n) ==> makes_logits(
            meaning::<O, C>(rows.0@, rows.1@),
            k.den(),
            params@,
            n as nat,
        ),
{
    if k.events.len() != 1 || !k.events[0].int_post.is_empty() || k.body.len() != 1
        || k.outputs.len() != 1 {
        return None;
    }
    let x = &k.outputs[0];
    if !matches!(x.source, OperandData::Body(0)) || x.view.cells.len() != 1 || x.view.cells[0].width
        != 2 {
        return None;
    }
    let Some(FormatTag::Short) = format_of::<C, J>(rows.1, x.view.codec) else {
        return None;
    };
    let Ok(w) = walk_contract::<O, C, J, I>(k, params, rows) else {
        return None;
    };
    let ghost sem = meaning::<O, C>(rows.0@, rows.1@);
    let ws = check_takes::<O, Matmul, M>(k, rows.0, Ghost(sem), &w.seen)?;
    proof {
        reveal(takes_there);
    }
    let n = <Matmul as super::lengths::Fits>::result_len(ws.as_slice())?;
    if !check_const(&k.body[0].len, n) {
        return None;
    }
    proof {
        let kd = k.den();
        assert(seen_right(sem, kd, params@, w.seen@)) by {
            reveal(walked);
        }
        assert(takes_there::<Matmul>(sem, kd, w.seen@, attr_words(ws@)));
        reveal(ContractData::den);
        reveal(EventData::den);
        reveal(ViewData::den);
        assert(kd.events[0] == k.events@[0].den() && kd.body[0] == k.body@[0].den() && kd.outputs[0]
            == x.den());
        assert(kd.outputs[0].view.cells[0] == x.view.cells@[0].den());
        reveal(makes_logits);
    }
    Some(n)
}

// ---------------------------------------------------------------- The sampler
/// `setting_fact`, of the fact `a`.
fn check_setting_fact(
    a: &AssertData,
    items: &LinearData,
    b: u64,
    (y, z): (i64, i64),
    (c, s): (i64, i64),
) -> (r: bool)
    ensures
        r ==> a.den() == setting_fact(
            items.den(),
            BufferId(b as nat),
            y as int,
            z as int,
            c as int,
            s as int,
        ),
{
    let AssertData::AllHold { rank, bounds, guards, conclusion } = a else {
        return false;
    };
    if *rank != 1 || bounds.len() != 1 || !guards.is_empty() || conclusion.words.len() != 1
        || !linear_eq(&bounds[0], items) || !check_is_constant_linear(
        &conclusion.linear,
        c as i128,
    ) {
        return false;
    }
    let (by, w) = (conclusion.words[0].0, &conclusion.words[0].1);
    let l = &w.index;
    let r = by == s && w.buffer.0 == b && matches!(w.kind, WordKindData::U32) && l.constant == z
        && l.stride_terms.is_empty() && l.terms.len() == 1 && l.terms[0].0 == y
        && matches!(l.terms[0].1, VarData::Dim(0));
    proof {
        if r {
            reveal(AssertData::den);
            assert(linears_den(bounds@) =~= seq![items.den()]);
            assert(affines_den(guards@) =~= Seq::empty());
            assert(l.den().terms =~= seq![(y as int, Var::Dim(DimId(0)))]);
            assert(l.den().stride_terms =~= Seq::empty());
            assert(conclusion.den().words =~= seq![(s as int, w.den())]);
        }
    }
    r
}

/// Some fact of `pre` is that one.
fn check_some_fact(
    pre: &Vec<AssertData>,
    items: &LinearData,
    b: u64,
    at: (i64, i64),
    by: (i64, i64),
) -> (r: bool)
    ensures
        r ==> asserts_den(pre@).contains(
            setting_fact(
                items.den(),
                BufferId(b as nat),
                at.0 as int,
                at.1 as int,
                by.0 as int,
                by.1 as int,
            ),
        ),
{
    let mut j: usize = 0;
    while j < pre.len()
        invariant
            j <= pre@.len(),
        decreases pre@.len() - j,
    {
        if check_setting_fact(&pre[j], items, b, at, by) {
            assert(asserts_den(pre@)[j as int] == pre@[j as int].den());
            return true;
        }
        j += 1;
    }
    false
}

/// The place of a setting: `y` and `z` of `setting_place`.
fn see_setting_place(a: &AffineData) -> (r: Option<(i64, i64)>)
    ensures
        r matches Some(x) ==> setting_place(a.den(), x.0 as int, x.1 as int) && 0 <= x.1
            < 0x1000_0000_0000,
{
    let l = &a.linear;
    if !a.words.is_empty() || !l.stride_terms.is_empty() || l.terms.len() != 2 || l.constant < 0
        || l.constant >= 0x1000_0000_0000 || l.constant % 4 != 0 || l.terms[0].0 < 0 || l.terms[0].0
        % 4 != 0 || l.terms[1].0 != 4 || !matches!(l.terms[0].1, VarData::Dim(0))
        || !matches!(l.terms[1].1, VarData::Dim(2)) {
        return None;
    }
    let (y, z) = (l.terms[0].0 / 4, l.constant / 4);
    assert(a.den().linear.terms[0] == (4 * y, Var::Dim(DimId(0))));
    assert(a.den().linear.terms[1] == (4int, Var::Dim(DimId(2))));
    Some((y, z))
}

/// **`asks_settings`.**
fn check_settings<C: HoldsFloats<J>, J>(k: &ContractData, codecs: &Vec<RegisteredSpec>) -> (r: bool)
    requires
        ids_distinct::<C>() && C::len() <= usize::MAX && k.events@.len() == 1 && k.inputs@.len()
            == 3,
    ensures
        r ==> exists|y: int, z: int| #[trigger]
            asks_settings(coral_plan_ir::plugin::library::codecs_of::<C>(codecs@), k.den(), y, z),
{
    let (q, pre) = (&k.inputs[1], &k.events[0].int_pre);
    if !k.items.words.is_empty() || !q.zero.is_empty() || !check_plain_read(&q.view) || q.view.rank
        != 3 || q.view.cells[0].width != 4 {
        return false;
    }
    let Some(FormatTag::Word(WordKindData::U32)) = format_of::<C, J>(codecs, q.view.codec) else {
        return false;
    };
    let Some((y, z)) = see_setting_place(&q.view.cells[0].offset) else {
        return false;
    };
    let (i, b) = (&k.items.linear, q.view.cells[0].buffer.0);
    let r = check_some_fact(pre, i, b, (y, z + 2), (-1, 1)) && check_some_fact(
        pre,
        i,
        b,
        (y, z + 2),
        (0x3f80_0000, -1),
    ) && check_some_fact(pre, i, b, (y, z + 3), (0x3f80_0000, -1));
    proof {
        if r {
            let kd = k.den();
            reveal(asks_settings);
            reveal(ContractData::den);
            reveal(EventData::den);
            reveal(ViewData::den);
            assert(kd.inputs[1] == q.den() && kd.events[0] == k.events@[0].den());
            assert(kd.inputs[1].view.cells[0] == q.view.cells@[0].den());
            assert(kd.items.words =~= Seq::empty() && kd.inputs[1].zero =~= Seq::empty());
            assert(asks_settings(
                coral_plan_ir::plugin::library::codecs_of::<C>(codecs@),
                kd,
                y as int,
                z as int,
            ));
        }
    }
    r
}

/// The sampler's logits port reads what output `v` of the logits' unit writes.
fn check_same_logits<C: HoldsFloats<J>, J>(
    q: &PortData,
    v: &ViewData,
    codecs: &Vec<RegisteredSpec>,
) -> (r: bool)
    requires
        ids_distinct::<C>() && C::len() <= usize::MAX,
    ensures
        r ==> {
            let (x, y) = (q.den(), v.den());
            &&& x.zero.len() == 0 && plain_read(x.view) && x.view.rank == 3 && y.rank == 3
            &&& x.view.bounds == y.bounds && x.view.guards == y.guards && x.view.cells == y.cells
            &&& reads_as(
                coral_plan_ir::plugin::library::codecs_of::<C>(codecs@),
                x.view.codec,
                CellFormat::Short,
            )
        },
{
    let Some(FormatTag::Short) = format_of::<C, J>(codecs, q.view.codec) else {
        return false;
    };
    let r = q.zero.is_empty() && check_plain_read(&q.view) && q.view.rank == 3 && v.rank == 3
        && linears_eq(&q.view.bounds, &v.bounds) && affines_eq(&q.view.guards, &v.guards)
        && cells_eq(&q.view.cells, &v.cells);
    proof {
        reveal(ViewData::den);
        if r {
            assert(q.den().zero =~= Seq::empty());
        }
    }
    r
}

/// **`chooses_words`**, for logits that the view `v` holds, `n` a row: how many rows of words the
/// step has.
fn check_sampler<O, C, J, I, S>(
    k: &ContractData,
    v: &ViewData,
    n: u64,
    params: &Vec<Ivl>,
    rows: (&Vec<RegisteredSpec>, &Vec<RegisteredSpec>),
) -> (r: Option<u64>) where C: HoldsFloats<J>, O: HoldsFamilies<I> + At<Sample, S>
    requires
        ids_distinct::<O>() && ids_distinct::<C>() && C::len() <= usize::MAX,
    ensures
        r matches Some(m) ==> {
            let kd = k.den();
            &&& chooses_words(
                meaning::<O, C>(rows.0@, rows.1@),
                kd,
                params@,
                v.den(),
                n as nat,
                m as nat,
            )
            &&& vocab_of(kd) == n && rows_of(kd) == m && kd.items.words.len() == 0 && bound_reaches(
                kd.items.linear,
                lin_c(m as int),
                params@,
            )
        },
{
    if k.events.len() != 1 || k.body.len() != 1 || k.outputs.len() != 1 || k.inputs.len() != 3 {
        return None;
    }
    let (e, x, s) = (&k.events[0], &k.outputs[0], &k.body[0]);
    if !matches!(x.source, OperandData::Body(0)) || !check_const(&s.len, 1) || n == 0 || n
        > MAX_VOCAB || e.int_post.is_empty() || e.writes.len() != 1 || s.args.len() != 3
        || !matches!(s.args[0], OperandData::Input(0))
        || !matches!(
        s.args[1],
        OperandData::Input(1)
    )
        || !matches!(s.args[2], OperandData::Input(2)) {
        return None;
    }
    let Some(FormatTag::Word(WordKindData::I64)) = format_of::<C, J>(rows.1, x.view.codec) else {
        return None;
    };
    let (q, u) = (&k.inputs[0], &e.writes[0]);
    if !check_same_logits::<C, J>(q, v, rows.1) || !check_settings::<C, J>(k, rows.1)
        || q.view.bounds.len() != 3 || !check_is_constant_linear(&q.view.bounds[2], n as i128)
        || u.bounds.is_empty() || u.bounds[0].constant < 0 {
        return None;
    }
    let m = u.bounds[0].constant as u64;
    let top = LinearData {
        constant: u.bounds[0].constant,
        terms: Vec::new(),
        stride_terms: Vec::new(),
    };
    if !check_is_constant_linear(&u.bounds[0], m as i128) || !check_bound(
        &k.items.linear,
        &top,
        params,
    ) || !k.items.words.is_empty() {
        return None;
    }
    let Ok(w) = walk_contract::<O, C, J, I>(k, params, rows) else {
        return None;
    };
    let ghost sem = meaning::<O, C>(rows.0@, rows.1@);
    let ws = check_takes::<O, Sample, S>(k, rows.0, Ghost(sem), &w.seen)?;
    if w.xs.len() != 1 || ws.len() != 1 || ws[0] != n {
        return None;
    }
    let NumbersFrom::Words(most) = w.xs[0].numbers else {
        return None;
    };
    if most != n {
        return None;
    }
    proof {
        let kd = k.den();
        assert(top.den().terms =~= Seq::empty() && top.den().stride_terms =~= Seq::empty());
        assert(top.den() == lin_c(m as int));
        assert(attr_words(ws@) =~= seq![n as nat]);
        assert(walked(sem, kd, params@, w.seen@, w.xs@, w.fs@) && takes_there::<Sample>(
            sem,
            kd,
            w.seen@,
            seq![n as nat],
        ));
        reveal(ContractData::den);
        reveal(EventData::den);
        reveal(ViewData::den);
        reveal(BodyNodeData::den);
        assert(kd.events[0] == e.den() && kd.events.last() == e.den() && kd.body[0] == s.den()
            && kd.outputs[0] == x.den() && kd.inputs[0] == q.den());
        assert(kd.body[0].args[0] == s.args@[0].den() && kd.body[0].args[1] == s.args@[1].den()
            && kd.body[0].args[2] == s.args@[2].den());
        assert(e.den().writes[0] == u.den() && u.den().bounds[0] == u.bounds@[0].den());
        assert(q.den().view.bounds[2] == q.view.bounds@[2].den());
        assert(kd.items.words =~= Seq::empty());
        reveal(chooses_words);
    }
    Some(m)
}

// ---------------------------------------------------------------- The copy and the read
/// `half_cells`.
fn check_half_cells(cs: &Vec<CellData>, b: u64) -> (r: bool)
    ensures
        r ==> half_cells(cells_den(cs@), BufferId(b as nat)),
{
    if cs.len() != 1 || cs[0].buffer.0 != b || cs[0].width != 4 {
        return false;
    }
    let l = &cs[0].offset.linear;
    let r = cs[0].offset.words.is_empty() && l.constant == 0 && l.stride_terms.is_empty()
        && l.terms.len() == 1 && l.terms[0].0 == 4 && matches!(l.terms[0].1, VarData::Dim(0));
    proof {
        if r {
            assert(cells_den(cs@)[0] == cs@[0].den());
            assert(cs@[0].den().offset.linear.terms[0] == (4int, Var::Dim(DimId(0))));
        }
    }
    r
}

/// `one_row` of `2 rows` points.
fn check_one_row(v: &ViewData, rows: u64) -> (r: bool)
    ensures
        r ==> one_row(v.den(), (2 * rows) as nat),
{
    let r = v.rank == 1 && v.bounds.len() == 1 && v.guards.is_empty() && check_is_constant_linear(
        &v.bounds[0],
        2 * rows as i128,
    );
    proof {
        reveal(ViewData::den);
        if r {
            assert(v.den().bounds[0] == v.bounds@[0].den());
        }
    }
    r
}

/// The copy reads the words that `w` has, one a row, and no more rows than `top`.
fn check_words_port<C: HoldsFloats<J>, J>(
    q: &PortData,
    w: &ViewData,
    top: &LinearData,
    params: &Vec<Ivl>,
    codecs: &Vec<RegisteredSpec>,
) -> (r: bool)
    requires
        ids_distinct::<C>() && C::len() <= usize::MAX,
    ensures
        r ==> {
            let x = q.den();
            &&& x.zero.len() == 0 && x.pin.get() is None && x.members == const_affine(1)
            &&& plain_read(x.view) && x.view.rank == 3 && x.view.bounds.len() == 3
            &&& x.view.bounds[1] == lin_c(1) && x.view.bounds[2] == lin_c(1) && x.view.cells
                == w.den().cells
            &&& bound_reaches(x.view.bounds[0], top.den(), params@)
            &&& reads_as(
                coral_plan_ir::plugin::library::codecs_of::<C>(codecs@),
                x.view.codec,
                CellFormat::Word(WordKind::I64),
            )
        },
{
    let Some(FormatTag::Word(WordKindData::I64)) = format_of::<C, J>(codecs, q.view.codec) else {
        return false;
    };
    let v = &q.view;
    let r = q.zero.is_empty() && q.pin.is_none() && check_const(&q.members, 1) && check_plain_read(
        v,
    ) && v.rank == 3 && v.bounds.len() == 3 && check_is_constant_linear(&v.bounds[1], 1)
        && check_is_constant_linear(&v.bounds[2], 1) && cells_eq(&v.cells, &w.cells) && check_bound(
        &v.bounds[0],
        top,
        params,
    );
    proof {
        if r {
            lemma_no_pin();
            reveal(ViewData::den);
            assert(q.den().zero =~= Seq::empty());
        }
    }
    r
}

/// **`brings_block`**, from the rows `w` of the sampler to the block that `h` reads.
fn check_copy<C: HoldsFloats<J>, J>(
    k: &ContractData,
    w: &ViewData,
    h: &ViewData,
    rows: u64,
    params: &Vec<Ivl>,
    codecs: &Vec<RegisteredSpec>,
) -> (r: bool)
    requires
        ids_distinct::<C>() && C::len() <= usize::MAX && rows <= i64::MAX,
    ensures
        r ==> brings_block(
            coral_plan_ir::plugin::library::codecs_of::<C>(codecs@),
            k.den(),
            params@,
            w.den(),
            h.den(),
            rows as nat,
        ),
{
    if k.events.len() != 1 || k.inputs.len() != 1 || k.outputs.len() != 1 || !k.body.is_empty() {
        return false;
    }
    let (e, q, x) = (&k.events[0], &k.inputs[0], &k.outputs[0]);
    if !e.int_pre.is_empty() || !e.int_post.is_empty() || e.launches.len() > 1 || e.writes.len()
        != 1 || !matches!(x.source, OperandData::Input(0)) {
        return false;
    }
    let top = LinearData { constant: rows as i64, terms: Vec::new(), stride_terms: Vec::new() };
    if !check_word_rows(&x.view) || !check_word_rows(w) || x.view.codec != q.view.codec {
        return false;
    }
    let u = &e.writes[0];
    let r = check_words_port::<C, J>(q, w, &top, params, codecs) && check_bound(
        &x.view.bounds[0],
        &top,
        params,
    ) && check_is_constant_linear(&w.bounds[0], rows as i128) && check_one_row(u, rows)
        && check_half_cells(&u.write_units, x.view.cells[0].buffer.0) && check_one_row(h, rows)
        && check_half_cells(&h.cells, x.view.cells[0].buffer.0) && h.write_units.is_empty();
    proof {
        if r {
            let kd = k.den();
            assert(top.den().terms =~= Seq::empty() && top.den().stride_terms =~= Seq::empty());
            assert(top.den() == lin_c(rows as int));
            reveal(ContractData::den);
            reveal(EventData::den);
            reveal(ViewData::den);
            assert(kd.events[0] == e.den() && kd.inputs[0] == q.den() && kd.outputs[0] == x.den());
            assert(e.den().writes[0] == u.den());
            assert(h.den().write_units =~= Seq::empty());
            assert(x.view.den().cells[0] == x.view.cells@[0].den());
            reveal(brings_block);
        }
    }
    r
}

// ---------------------------------------------------------------- A plan's reads
/// Each fact of `a` is one of `b`.
fn check_facts_asked(a: &Vec<AssertData>, b: &Vec<AssertData>) -> (r: bool)
    ensures
        r ==> forall|j: int|
            0 <= j < a@.len() ==> asserts_den(b@).contains(#[trigger] asserts_den(a@)[j]),
{
    let mut j: usize = 0;
    while j < a.len()
        invariant
            j <= a@.len(),
            forall|x: int| 0 <= x < j ==> asserts_den(b@).contains(#[trigger] asserts_den(a@)[x]),
        decreases a@.len() - j,
    {
        let mut i: usize = 0;
        let mut found = false;
        while i < b.len() && !found
            invariant
                i <= b@.len() && j < a@.len(),
                found ==> asserts_den(b@).contains(asserts_den(a@)[j as int]),
            decreases
                    b@.len() - i + (if found {
                        0int
                    } else {
                        1int
                    }),
        {
            if fact_eq(&a[j], &b[i]) {
                assert(asserts_den(b@)[i as int] == b@[i as int].den());
                assert(asserts_den(a@)[j as int] == a@[j as int].den());
                found = true;
            }
            i += 1;
        }
        if !found {
            return false;
        }
        j += 1;
    }
    true
}

/// The two facts are one: a bound of each point, or numbers that differ. No for the other kinds.
fn fact_eq(a: &AssertData, b: &AssertData) -> (r: bool)
    ensures
        r ==> a.den() == b.den(),
{
    proof {
        reveal(AssertData::den);
    }
    match (a, b) {
        (
            AssertData::AllHold { rank, bounds, guards, conclusion },
            AssertData::AllHold { rank: r2, bounds: b2, guards: g2, conclusion: c2 },
        ) => *rank == *r2 && linears_eq(bounds, b2) && affines_eq(guards, g2) && affine_eq(
            conclusion,
            c2,
        ),
        (
            AssertData::Distinct { rank, bounds, guards, value },
            AssertData::Distinct { rank: r2, bounds: b2, guards: g2, value: v2 },
        ) => *rank == *r2 && linears_eq(bounds, b2) && affines_eq(guards, g2) && affine_eq(
            value,
            v2,
        ),
        _ => false,
    }
}

/// The data of a host read: one launch on a host that writes nothing.
proof fn lemma_read_form(d: DeploymentData, q: int, u: int)
    requires
        0 <= q < d.plans@.len() && 0 <= u < d.plans@[q].units@.len(),
        d.plans@[q].units@[u].contract.0 < d.contracts@.len(),
        reads_host(d.den(), q as nat, u),
    ensures
        ({
            let k = d.contracts@[d.plans@[q].units@[u].contract.0 as int];
            &&& k.events@.len() == 1 && k.events@[0].launches@.len() == 1
            &&& k.events@[0].writes@.len() == 0
            &&& is_host(d.den().devices, DeviceId(k.events@[0].launches@[0].device as nat))
        }),
{
    let k = d.contracts@[d.plans@[q].units@[u].contract.0 as int];
    let (h, v) = choose|h: DeviceId, v: coral_spec::execution::memory::View| #[trigger]
        host_read_unit(d.den(), q as nat, u, h, v);
    reveal(host_read_unit);
    let kd = contract_of(d.den(), q as nat, u);
    assert(kd == k.den()) by {
        reveal(DeploymentData::den);
        reveal(PlanData::den);
    }
    reveal(ContractData::den);
    reveal(EventData::den);
    reveal(LaunchData::den);
    assert(k.events@.len() == 1 && kd.events[0] == k.events@[0].den());
    assert(kd.events[0].launches[0] == k.events@[0].launches@[0].den());
}

/// Whether unit `u` of plan `q` may be a host read: one launch on a host that writes nothing.
fn may_read(d: &DeploymentData, q: usize, u: usize) -> (r: bool)
    requires
        q < d.plans@.len() && u < d.plans@[q as int].units@.len(),
        d.plans@[q as int].units@[u as int].contract.0 < d.contracts@.len(),
    ensures
        !r ==> !reads_host(d.den(), q as nat, u as int),
        r ==> d.contracts@[d.plans@[q as int].units@[u as int].contract.0 as int].events@.len()
            == 1,
{
    let _many = d.contracts.len();
    assert(_many == d.contracts@.len());
    let k = &d.contracts[d.plans[q].units[u].contract.0 as usize];
    let r = k.events.len() == 1 && k.events[0].launches.len() == 1 && k.events[0].writes.is_empty()
        && on_host(d, k.events[0].launches[0].device);
    proof {
        if reads_host(d.den(), q as nat, u as int) {
            lemma_read_form(*d, q as int, u as int);
        }
    }
    r
}

/// `is_gpu_unit`, of a unit of one launch.
fn check_gpu_unit(d: &DeploymentData, q: usize, u: usize) -> (r: bool)
    requires
        q < d.plans@.len() && u < d.plans@[q as int].units@.len(),
        d.plans@[q as int].units@[u as int].contract.0 < d.contracts@.len(),
    ensures
        r ==> is_gpu_unit(d.den(), q as nat, u as int),
{
    let p = &d.plans[q];
    let _many = d.contracts.len();
    assert(_many == d.contracts@.len());
    let k = &d.contracts[p.units[u].contract.0 as usize];
    if k.events.len() != 1 || k.events[0].launches.len() != 1 || on_host(
        d,
        k.events[0].launches[0].device,
    ) {
        return false;
    }
    let e = &k.events[0];
    let alone = e.launches[0].peer.is_none();
    let mut w: usize = 0;
    while !alone && w < e.writes.len()
        invariant
            w <= e.writes@.len() && q < d.plans@.len() && *p == d.plans@[q as int],
            forall|a: int, x: int|
                0 <= a < w && 0 <= x < e.writes@[a].write_units@.len() ==> cell_on_host(
                    *d,
                    p.frame,
                    #[trigger] e.writes@[a].write_units@[x],
                ),
        decreases e.writes@.len() - w,
    {
        let cs = &e.writes[w].write_units;
        let mut x: usize = 0;
        while x < cs.len()
            invariant
                x <= cs@.len() && *p == d.plans@[q as int],
                forall|a: int| 0 <= a < x ==> cell_on_host(*d, p.frame, #[trigger] cs@[a]),
            decreases cs@.len() - x,
        {
            let b = cs[x].buffer.0;
            if b >= p.frame.buffers.len() as u64 {
                return false;
            }
            let a = p.frame.buffers[b as usize].alloc;
            if a >= p.frame.allocs.len() as u64 || !on_host(d, p.frame.allocs[a as usize].device) {
                return false;
            }
            x += 1;
        }
        w += 1;
    }
    proof {
        lemma_gpu_there(*d, q as int, u as int, alone);
    }
    true
}

/// The cell lies in a buffer on a host.
spec fn cell_on_host(d: DeploymentData, f: FrameData, c: CellData) -> bool {
    let b = c.buffer.0 as int;
    &&& b < f.buffers@.len() && f.buffers@[b].alloc < f.allocs@.len()
    &&& is_host(d.den().devices, DeviceId(f.allocs@[f.buffers@[b].alloc as int].device as nat))
}

/// What `check_gpu_unit` has seen makes the unit a kernel's.
proof fn lemma_gpu_there(d: DeploymentData, q: int, u: int, alone: bool)
    requires
        ({
            let p = d.plans@[q];
            let k = d.contracts@[p.units@[u].contract.0 as int];
            let e = k.events@[0];
            &&& 0 <= q < d.plans@.len() && 0 <= u < p.units@.len() && p.units@[u].contract.0
                < d.contracts@.len()
            &&& k.events@.len() == 1 && e.launches@.len() == 1 && !is_host(
                d.den().devices,
                DeviceId(e.launches@[0].device as nat),
            )
            &&& alone ==> e.launches@[0].peer is None
            &&& !alone ==> forall|a: int, x: int|
                0 <= a < e.writes@.len() && 0 <= x < e.writes@[a].write_units@.len()
                    ==> cell_on_host(d, p.frame, #[trigger] e.writes@[a].write_units@[x])
        }),
    ensures
        is_gpu_unit(d.den(), q as nat, u),
{
    let (dd, p) = (d.den(), d.plans@[q]);
    let kd = d.contracts@[p.units@[u].contract.0 as int];
    let (k, e) = (contract_of(dd, q as nat, u), kd.events@[0]);
    assert(k == kd.den() && dd.plans[q].frame == p.frame.den()) by {
        reveal(DeploymentData::den);
        reveal(PlanData::den);
    }
    assert(k.events.len() == 1 && k.events[0] == e.den()) by {
        reveal(ContractData::den);
    }
    reveal(EventData::den);
    assert(k.events[0].launches[0] == e.launches@[0].den());
    reveal(LaunchData::den);
    if !alone {
        assert forall|w: int, x: int|
            0 <= w < k.events[0].writes.len() && 0 <= x
                < k.events[0].writes[w].write_units.len() implies is_host(
            dd.devices,
            buffer_device(
                dd.plans[q].frame,
                (#[trigger] k.events[0].writes[w].write_units[x]).buffer,
            ),
        ) by {
            reveal(ViewData::den);
            reveal(FrameData::den);
            assert(k.events[0].writes[w] == e.writes@[w].den());
            assert(k.events[0].writes[w].write_units[x] == e.writes@[w].write_units@[x].den());
            assert(cell_on_host(d, p.frame, e.writes@[w].write_units@[x]));
        }
    }
    lemma_is_gpu_unit(dd, q as nat, u);
}

/// **`read_known`**, of the host read `r` of plan `q`.
fn check_read<O, C, J, I, M, S>(d: &DeploymentData, q: usize, r: usize) -> (ok: bool) where
    C: HoldsFloats<J>,
    O: HoldsFamilies<I> + At<Matmul, M> + At<Sample, S>,

    requires
        q < d.plans@.len() && r < d.plans@[q as int].units@.len(),
        ids_distinct::<O>() && ids_distinct::<C>() && C::len() <= usize::MAX,
        d.plans@[q as int].units@[r as int].contract.0 < d.contracts@.len(),
        d.contracts@[d.plans@[q as int].units@[r as int].contract.0 as int].events@.len() == 1,
    ensures
        ok ==> read_known(meaning::<O, C>(d.policy.ops@, d.policy.codecs@), *d, q as int, r as int),
{
    let p = &d.plans[q];
    let m = d.contracts.len() as u64;
    if r < 3 || p.units[r - 3].contract.0 >= m || p.units[r - 2].contract.0 >= m || p.units[r
        - 1].contract.0 >= m || !check_gpu_unit(d, q, r - 3) || !check_gpu_unit(d, q, r - 2)
        || !check_gpu_unit(d, q, r - 1) {
        return false;
    }
    let l = &d.contracts[p.units[r - 3].contract.0 as usize];
    let s = &d.contracts[p.units[r - 2].contract.0 as usize];
    let c = &d.contracts[p.units[r - 1].contract.0 as usize];
    let h = &d.contracts[p.units[r].contract.0 as usize];
    let (ps, tables) = (&p.frame.params, (&d.policy.ops, &d.policy.codecs));
    let Some(n) = check_logits::<O, C, J, I, M>(l, ps, tables) else {
        return false;
    };
    if l.events.len() != 1 || l.outputs.is_empty() || s.events.len() != 1 || h.events[0].reads.len()
        != 1 {
        return false;
    }
    let Some(rows) = check_sampler::<O, C, J, I, S>(s, &l.outputs[0].view, n, ps, tables) else {
        return false;
    };
    if s.events[0].writes.len() != 1 || rows > i64::MAX as u64 || !check_facts_asked(
        &l.events[0].int_pre,
        &s.events[0].int_pre,
    ) || !check_copy::<C, J>(c, &s.events[0].writes[0], &h.events[0].reads[0], rows, ps, tables.1) {
        return false;
    }
    proof {
        let dd = d.den();
        let (a, b, x, y) = (
            contract_of(dd, q as nat, r - 3),
            contract_of(dd, q as nat, r - 2),
            contract_of(dd, q as nat, r - 1),
            contract_of(dd, q as nat, r as int),
        );
        assert(a == l.den() && b == s.den() && x == c.den() && y == h.den()) by {
            reveal(DeploymentData::den);
            reveal(PlanData::den);
        }
        assert(all_rows(b) is Some) by {
            reveal(chooses_words);
        }
        reveal(ContractData::den);
        reveal(EventData::den);
        assert(a.events[0] == l.events@[0].den() && b.events[0] == s.events@[0].den()
            && b.events.last() == s.events@[0].den() && y.events[0] == h.events@[0].den());
        assert(a.outputs[0] == l.outputs@[0].den());
        assert(b.events[0].writes[0] == s.events@[0].writes@[0].den());
        assert(y.events[0].reads[0] == h.events@[0].reads@[0].den());
        reveal(read_known);
    }
    true
}

/// **`reads_known`.** The first host read of which it is not so is told: its plan and its number
/// there.
pub fn check_reads<O, C, J, I, M, S>(d: &DeploymentData) -> (r: Result<(), (usize, usize)>) where
    C: HoldsFloats<J>,
    O: HoldsFamilies<I> + At<Matmul, M> + At<Sample, S>,

    requires
        ids_distinct::<O>() && ids_distinct::<C>() && C::len() <= usize::MAX,
        d.den().plans.len() == d.plans@.len(),
    ensures
        r is Ok ==> reads_known(meaning::<O, C>(d.policy.ops@, d.policy.codecs@), *d),
{
    let ghost sem = meaning::<O, C>(d.policy.ops@, d.policy.codecs@);
    let ghost dd = d.den();
    let mut q: usize = 0;
    while q < d.plans.len()
        invariant
            q <= d.plans@.len() && dd == d.den(),
            sem == meaning::<O, C>(d.policy.ops@, d.policy.codecs@),
            ids_distinct::<O>() && ids_distinct::<C>() && C::len() <= usize::MAX,
            forall|a: nat, u: int|
                a < q && #[trigger] reads_host(dd, a, u) ==> read_known(sem, *d, a as int, u),
            forall|a: nat, u: int, u2: int|
                a < q && #[trigger] reads_host(dd, a, u) && #[trigger] reads_host(dd, a, u2) ==> u
                    == u2,
        decreases d.plans@.len() - q,
    {
        let n = d.plans[q].units.len();
        let mut read: Option<usize> = None;
        let mut u: usize = 0;
        while u < n
            invariant
                u <= n && n == d.plans@[q as int].units@.len() && q < d.plans@.len(),
                dd == d.den() && sem == meaning::<O, C>(d.policy.ops@, d.policy.codecs@),
                ids_distinct::<O>() && ids_distinct::<C>() && C::len() <= usize::MAX,
                forall|x: int|
                    0 <= x < u && #[trigger] reads_host(dd, q as nat, x) ==> read == Some(
                        x as usize,
                    ),
                read matches Some(x) ==> read_known(sem, *d, q as int, x as int),
            decreases n - u,
        {
            if d.plans[q].units[u].contract.0 >= d.contracts.len() as u64 {
                return Err((q, u));
            }
            if may_read(d, q, u) {
                if read.is_some() || !check_read::<O, C, J, I, M, S>(d, q, u) {
                    return Err((q, u));
                }
                read = Some(u);
            }
            u += 1;
        }
        proof {
            assert forall|x: int| #[trigger] reads_host(dd, q as nat, x) implies 0 <= x < n && read
                == Some(x as usize) by {
                lemma_read_in_plan(dd, q as nat, x);
                assert(dd.plans[q as int].units.len() == n) by {
                    reveal(DeploymentData::den);
                    reveal(PlanData::den);
                }
            }
        }
        q += 1;
    }
    proof {
        reveal(reads_known);
    }
    Ok(())
}

} // verus!
