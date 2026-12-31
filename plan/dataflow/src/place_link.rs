//! **The check of the name link at a unit that reads whole groups**: the unit's query is named by
//! its row's place (`place_name`), and its read of the pool is that of a group (`coral-plan-units`'
//! `group_read`).
//!
//! `own_name` takes the link of a unit from the last member of its read, which is the row's own
//! step. A place of a group has no such member. So the link is taken from the query: the port whose
//! key is two words a row, the request and the position, read at the item's own step. Four of the
//! unit's facts tie the two words to the starts and the lengths that the read of the pool goes by.
#![allow(
    clippy::ptr_arg,
    reason = "the plan data holds a Vec, and its view is what the statements read"
)]
use crate::own_name::*;
use crate::place_name::*;
use crate::reach_values::NameLinkData;
use coral_plan_ir::data::*;
use coral_plan_ir::facts::*;
use coral_plan_ir::ids::*;
use coral_graph_rewrites::derived::NodesData;
use coral_plan_units::group_read::*;
use coral_plan_units::paged_read::*;
use coral_plan_units::read_check::PagedReadData;
use coral_plan_units::read_points::*;
use coral_spec::execution::kernel_contract::*;
use coral_spec::model::graph::*;
use coral_spec::execution::memory::*;
use coral_spec::model::value::WordKindData;
use vstd::prelude::*;
use vstd::view::View as _; // the trait behind `@`, which `execution::memory::View` hides

verus! {

/// The table whose entry for the row the term is, if it is one.
fn row_table_of(a: &AffineData) -> (r: Option<TableAt>)
    ensures
        r matches Some(b) ==> a.den() == row_table(b),
{
    if a.words.len() != 1 || a.words[0].0 != 1 || !check_is_constant_linear(&a.linear, 0) {
        return None;
    }
    let w = &a.words[0].1;
    let b = TableAt { buf: w.buffer.0, at: w.index.constant };
    if !table_is(w, b, 0, 0) {
        return None;
    }
    assert(a.den().words =~= seq![(1int, table(b, 0, 0))]);
    Some(b)
}

/// The two tables that name port `p` by its row's place, if the port is the unit's query: one
/// member, no pin, and the items the token rows.
fn place_words_of(k: &ContractData, b: &BindingData, p: usize) -> (r: Option<PlaceTables>)
    requires
        p < k.inputs@.len() && p < b.inputs@.len(),
    ensures
        r matches Some(w) ==> {
            let (q, t) = (k.inputs@[p as int].den(), b.inputs@[p as int].den());
            &&& q.members == const_term(1) && q.pin.get() is None && t.pin.get() is None
            &&& t.group == row_table(w.req) && t.index == row_table(w.pos)
            &&& b.item_group.den() == const_term(-2) && b.item_index.den() == dim_term(0)
        },
{
    let (q, t) = (&k.inputs[p], &b.inputs[p]);
    if q.pin.is_some() || t.pin.is_some() || !const_is(&q.members, 1) || !const_is(
        &b.item_group,
        -2,
    ) || !dim_is(&b.item_index, 0) {
        return None;
    }
    let req = row_table_of(&t.group)?;
    let pos = row_table_of(&t.index)?;
    proof {
        lemma_no_pin();
    }
    Some(PlaceTables { req, pos })
}

/// `c >= 0` for each row and its request, as `place_fact` says it.
proof fn lemma_place_fact(x: ReadForm, c: Affine)
    ensures
        place_fact(x, c) == x.for_tokens(Seq::empty(), c),
{
    reveal(served_link);
    assert(served_link(x).guards =~= x.own_token() + Seq::empty());
}

/// Entry `coordinate d + more` of table `b`, as data.
pub(crate) fn entry_word(b: TableAt, more: i64, d: u64) -> (r: WordData)
    requires
        i64::MIN <= b.at + more <= i64::MAX,
    ensures
        r.den() == table(b, more as int, d as nat),
{
    let index = LinearData {
        constant: b.at + more,
        terms: vec![(1, VarData::Dim(d))],
        stride_terms: Vec::new(),
    };
    let r = WordData { buffer: BufferIx(b.buf), index, kind: WordKindData::I32 };
    proof {
        assert(r.den().index.terms =~= table(b, more as int, d as nat).index.terms);
        assert(r.den().index.stride_terms =~= Seq::empty());
    }
    r
}

/// `k` times coordinate `d`, plus the words.
fn one_term(k: i64, d: u64, words: Vec<(i64, WordData)>) -> (r: AffineData)
    ensures
        r.den().linear == dims_lin(0, seq![(k as int, d as nat)]),
        r.den().words == words@.map_values(|w: (i64, WordData)| (w.0 as int, w.1.den())),
{
    let ghost ws = words@;
    let r = AffineData {
        linear: LinearData {
            constant: 0,
            terms: vec![(k, VarData::Dim(d))],
            stride_terms: Vec::new(),
        },
        words,
    };
    proof {
        assert(r.den().linear.terms =~= dims_lin(0, seq![(k as int, d as nat)]).terms);
        assert(r.den().linear.stride_terms =~= Seq::empty());
        assert(r.den().words =~= ws.map_values(|w: (i64, WordData)| (w.0 as int, w.1.den())));
    }
    r
}

/// `off_request` as data.
fn off_request_data(w: &PlaceTables, k: i64, n: i64) -> (r: AffineData)
    ensures
        r.den() == off_request(*w, k as int, n as int),
{
    let r = one_term(k, 1, vec![(n, entry_word(w.req, 0, 0))]);
    assert(r.den().words =~= off_request(*w, k as int, n as int).words);
    r
}

/// `off_position` as data.
fn off_position_data(x: &PagedReadData, w: &PlaceTables, k: i64, n: i64) -> (r: AffineData)
    requires
        x.b.at < i64::MAX,
    ensures
        r.den() == off_position(x.form(), *w, k as int, n as int),
{
    let r = one_term(
        k,
        0,
        vec![(n, entry_word(w.pos, 0, 0)), (k, entry_word(x.lens, 0, 1)), (n, entry_word(x.b, 1, 1))],
    );
    assert(r.den().words =~= off_position(x.form(), *w, k as int, n as int).words);
    r
}

/// `place_stated`, computed.
fn check_place_stated(
    x: &PagedReadData,
    w: &PlaceTables,
    pre: &Vec<AssertData>,
    steps: &mut u64,
) -> (r: bool)
    ensures
        r ==> place_stated(x.form(), *w, pre@),
{
    if x.b.at == i64::MAX {
        return false;
    }
    let at = (x.b, x.token_count_param, x.s);
    let request = token_fact_there(at, pre, off_request_data(w, 1, -1), steps) && token_fact_there(
        at,
        pre,
        off_request_data(w, -1, 1),
        steps,
    );
    if !request {
        return false;
    }
    let position = token_fact_there(at, pre, off_position_data(x, w, 1, -1), steps)
        && token_fact_there(at, pre, off_position_data(x, w, -1, 1), steps);
    if !position {
        return false;
    }
    proof {
        let f = x.form();
        lemma_place_fact(f, off_request(*w, 1, -1));
        lemma_place_fact(f, off_request(*w, -1, 1));
        lemma_place_fact(f, off_position(f, *w, 1, -1));
        lemma_place_fact(f, off_position(f, *w, -1, 1));
        reveal(place_stated);
    }
    true
}

/// The read of a group among the unit's ports, by its tables and numbers.
fn group_of(k: &ContractData, b: &BindingData, f: &FrameData, steps: &mut u64) -> (r: Option<
    PagedReadData,
>)
    requires
        k.events@.len() > 0,
    ensures
        r matches Some(x) ==> x.form().facts(entry_facts(k.events@), f.params@) && k.items.den()
            == (Affine { linear: scaled_param(1, x.token_count_param), words: Seq::empty() }),
{
    let mut p: usize = 0;
    while p < k.inputs.len() && p < b.inputs.len()
        invariant
            k.events@.len() > 0,
        decreases k.inputs@.len() - p,
    {
        let gs = &k.inputs[p].view.guards;
        if gs.len() == 6 && gs[2].words.len() == 2 {
            if let Ok((y, n, longest)) = find_group(
                &k.inputs[p],
                &b.inputs[p],
                &k.items,
                &k.events[0].int_pre,
                &f.params,
                steps,
            ) {
                let z = &y.x;
                let whole = PagedReadData {
                    b: z.b,
                    lens: z.lens,
                    s: z.s,
                    token_count_param: z.token_count_param,
                    pp: z.pp,
                    l: longest,
                    e: z.e,
                    c: z.c,
                    n,
                    ends: None,
                };
                proof {
                    let g = y.form(n as int, longest as int);
                    assert(whole.form() == g.x.f);
                    reveal(GroupReadForm::facts);
                    reveal(GroupReadForm::port);
                    reveal(GroupReadForm::shape);
                }
                return Some(whole);
            }
        }
        p += 1;
    }
    None
}

/// Port `p` is the unit's query, named by its row's place, and the unit reads a group from the
/// pool: that read, the two tables, and the body node and argument that read the query.
pub(crate) fn port_by_place(
    ns: &NodesData,
    kb: (&ContractData, &BindingData),
    p: usize,
    f: &FrameData,
    steps: &mut u64,
) -> (r: Option<(PagedReadData, PlaceTables, (usize, usize))>)
    requires
        p < kb.0.inputs@.len() && p < kb.1.inputs@.len(),
        kb.0.events@.len() > 0,
    ensures
        r matches Some((x, w, at)) ==> {
            let (pre, t) = (entry_facts(kb.0.events@), kb.1.inputs@[p as int].den());
            &&& x.form().facts(pre, f.params@) && place_stated(x.form(), w, pre)
            &&& reads_query(
                ns.den(),
                kb.0.den(),
                kb.1.den(),
                x.token_count_param,
                w,
                (p as int, at.0 as int, at.1 as int),
            )
            &&& t.group == row_table(w.req) && t.index == row_table(w.pos) && t.pin.get() is None
                && kb.0.items.den().linear == scaled_param(1, x.token_count_param)
        },
{
    let (k, b) = kb;
    let w = place_words_of(k, b, p)?;
    let x = group_of(k, b, f, steps)?;
    if !check_place_stated(&x, &w, &k.events[0].int_pre, steps) {
        return None;
    }
    let (bi, a) = own_arg(ns, k, b, p, steps)?;
    proof {
        assert(k.den().inputs.len() == k.inputs@.len() && k.den().inputs[p as int]
            == k.inputs@[p as int].den() && k.den().items == k.items.den()) by {
            reveal(ContractData::den);
        }
        assert(b.den().inputs[p as int] == b.inputs@[p as int].den());
        reveal(reads_query);
    }
    Some((x, w, (bi, a)))
}

/// Such a port, where `l` is the link of the unit's read of the pool.
pub(crate) fn port_links_place(
    ns: &NodesData,
    kb: (&ContractData, &BindingData),
    p: usize,
    f: &FrameData,
    l: &NameLinkData,
    steps: &mut u64,
) -> (r: Option<(PagedReadData, PlaceTables, (usize, usize))>)
    requires
        p < kb.0.inputs@.len() && p < kb.1.inputs@.len(),
        kb.0.events@.len() > 0,
    ensures
        r matches Some((x, w, at)) ==> {
            let pre = entry_facts(kb.0.events@);
            &&& l.den() == served_link(x.form()) && x.form().facts(pre, f.params@) && place_stated(
                x.form(),
                w,
                pre,
            )
            &&& reads_query(
                ns.den(),
                kb.0.den(),
                kb.1.den(),
                x.token_count_param,
                w,
                (p as int, at.0 as int, at.1 as int),
            )
        },
{
    let (x, w, at) = port_by_place(ns, kb, p, f, steps)?;
    if !link_is(l, &x) {
        return None;
    }
    Some((x, w, at))
}

} // verus!
