//! **A port that reads one row for each closed block of a chain reads the store's own cells**
//! (`reads_store`): its cell is that of an entry fact of its plan about a value kept in pages. The
//! buffer, the first row, the strides of page and row, the elements of a row, the rows of a page
//! and the word of the page table are one, coordinate `d + 1` of the port standing for coordinate
//! `d` of the fact: a point of the port is one of the fact after the token row. And the fact counts
//! a request's pages from its first: where old pages leave, entry `q` of the table is a later page
//! than `q`, and the port has no word that says so. Data against data, a part of
//! `closed_block_reads`; so a port over another table of the block, or over the pool of another
//! value, is refused.
//!
//! At a point of the port the two cells then have one address, in every memory
//! (`lemma_moved_addr`).
#![cfg_attr(not(verus_keep_ghost), allow(unused_imports, dead_code))]
use coral_plan_ir::data::{AssertData, CellData, DeploymentData, LinearData, VarData, ViewData};
use coral_plan_ir::terms::{kind_eq, linear_eq};
#[cfg(verus_keep_ghost)]
use crate::kept_covers::paged;
#[cfg(verus_keep_ghost)]
use crate::kept_named::{found_at, named_by_cached_position, PageKey};
use crate::kept_covers::paged_x;
use crate::kept_named::{named_x, page_place_x};
use coral_spec::execution::memory::View;
use coral_spec::execution::memory::*;
use vstd::prelude::*;
#[cfg(verus_keep_ghost)]
use vstd::view::View as _; // the trait behind `@`, which `execution::memory::View` hides

verus! {

/// Variable `v`, a coordinate or a parameter, one coordinate on.
// verus-lint: allow(no-new-open-spec): one case for each kind of variable
pub open spec fn var_on(v: Var) -> Var {
    match v {
        Var::Dim(d) => Var::Dim(DimId((d.0 + 1) as nat)),
        _ => v,
    }
}

/// Term `p` is term `f` one coordinate on.
// verus-lint: allow(no-new-open-spec): two equations between the parts of two terms
pub open spec fn term_on(p: (int, Var), f: (int, Var)) -> bool {
    p.0 == f.0 && (f.1 is Dim || f.1 is Param) && p.1 == var_on(f.1)
}

/// The sum `p` is the sum `f` one coordinate on, term by term.
#[verifier::opaque]
pub open spec fn linear_on(p: Linear, f: Linear) -> bool {
    &&& p.constant == f.constant && p.terms.len() == f.terms.len() && p.stride_terms.len() == 0
        && f.stride_terms.len() == 0
    &&& forall|i: int| 0 <= i < f.terms.len() ==> term_on(#[trigger] p.terms[i], f.terms[i])
}

/// So is word `p` word `f`.
// verus-lint: allow(no-new-open-spec): equations between the parts of two words
pub open spec fn word_on(p: (int, Word), f: (int, Word)) -> bool {
    p.0 == f.0 && p.1.buffer == f.1.buffer && p.1.kind == f.1.kind && linear_on(
        p.1.index,
        f.1.index,
    )
}

/// And cell `p` cell `f`.
#[verifier::opaque]
pub open spec fn cell_on(p: Cell, f: Cell) -> bool {
    &&& p.buffer == f.buffer && p.dtype == f.dtype && linear_on(p.offset.linear, f.offset.linear)
        && p.offset.words.len() == f.offset.words.len()
    &&& forall|i: int|
        0 <= i < f.offset.words.len() ==> word_on(#[trigger] p.offset.words[i], f.offset.words[i])
}

/// Entry fact `x` of plan `q` is about a value kept in pages, a row for each `k` places, of
/// requests that list all their pages; the one cell of view `v` is its cell one coordinate on, and
/// a row has as many elements and a page as many rows for both.
#[verifier::opaque]
pub open spec fn cell_of_fact(d: DeploymentData, q: int, x: int, v: View, k: int) -> bool {
    let a = d.plans@[q].entry@[x];
    &&& 0 <= x < d.plans@[q].entry@.len() && paged(a) && named_by_cached_position(a.den(), k)
    &&& a.den() matches MemAssert::Stores { view, .. } && view.cells.len() == 1 && v.cells.len()
        == 1 && cell_on(v.cells[0], view.cells[0])
    &&& a.den() matches MemAssert::Stores { view, .. } && v.bounds.len() == 6 && view.bounds.len()
        == 5 && v.bounds[2] == view.bounds[1]
    &&& exists|key: PageKey| #[trigger]
        found_at(a.den(), key, None) && v.bounds[5].constant == key.rows
}

/// **Some entry fact of plan `q` has the cell of view `v`.**
#[verifier::opaque]
pub open spec fn reads_store(d: DeploymentData, q: int, v: View, k: int) -> bool {
    exists|x: int| #[trigger] cell_of_fact(d, q, x, v, k)
}

// ---------------------------------------------------------------- Deciding it
/// `linear_on`, decided.
fn check_linear_on(p: &LinearData, f: &LinearData) -> (r: bool)
    ensures
        r ==> linear_on(p.den(), f.den()),
{
    if p.constant != f.constant || p.terms.len() != f.terms.len() || !p.stride_terms.is_empty()
        || !f.stride_terms.is_empty() {
        return false;
    }
    let mut i: usize = 0;
    while i < f.terms.len()
        invariant
            i <= f.terms@.len() && p.terms@.len() == f.terms@.len(),
            forall|j: int|
                0 <= j < i ==> term_on(
                    (#[trigger] p.terms@[j].0 as int, p.terms@[j].1.den()),
                    (f.terms@[j].0 as int, f.terms@[j].1.den()),
                ),
        decreases f.terms@.len() - i,
    {
        let same = match (&p.terms[i].1, &f.terms[i].1) {
            (VarData::Dim(a), VarData::Dim(b)) => *a > 0 && *a - 1 == *b,
            (VarData::Param(a), VarData::Param(b)) => a.0 == b.0,
            _ => false,
        };
        if !same || p.terms[i].0 != f.terms[i].0 {
            return false;
        }
        i += 1;
    }
    proof {
        reveal(linear_on);
        assert forall|j: int| 0 <= j < f.den().terms.len() implies term_on(
            #[trigger] p.den().terms[j],
            f.den().terms[j],
        ) by {
            assert(p.den().terms[j] == (p.terms@[j].0 as int, p.terms@[j].1.den())
                && f.den().terms[j] == (f.terms@[j].0 as int, f.terms@[j].1.den()));
        }
    }
    true
}

/// `cell_on`, decided.
fn check_cell_on(p: &CellData, f: &CellData) -> (r: bool)
    ensures
        r ==> cell_on(p.den(), f.den()),
{
    let (pw, fw) = (&p.offset.words, &f.offset.words);
    if p.buffer.0 != f.buffer.0 || p.width != f.width || pw.len() != fw.len() || !check_linear_on(
        &p.offset.linear,
        &f.offset.linear,
    ) {
        return false;
    }
    let mut i: usize = 0;
    while i < fw.len()
        invariant
            i <= fw@.len() && pw@.len() == fw@.len(),
            forall|j: int|
                0 <= j < i ==> word_on(
                    (#[trigger] pw@[j].0 as int, pw@[j].1.den()),
                    (fw@[j].0 as int, fw@[j].1.den()),
                ),
        decreases fw@.len() - i,
    {
        let (a, b) = (&pw[i], &fw[i]);
        if a.0 != b.0 || a.1.buffer.0 != b.1.buffer.0 || !kind_eq(&a.1.kind, &b.1.kind)
            || !check_linear_on(&a.1.index, &b.1.index) {
            return false;
        }
        i += 1;
    }
    proof {
        reveal(cell_on);
        let (x, y) = (p.den().offset.words, f.den().offset.words);
        assert forall|j: int| 0 <= j < y.len() implies word_on(#[trigger] x[j], y[j]) by {
            assert(x[j] == (pw@[j].0 as int, pw@[j].1.den()) && y[j] == (
                fw@[j].0 as int,
                fw@[j].1.den(),
            ));
        }
    }
    true
}

/// The entry facts of plan `q` whose cell a read of closed blocks may have: about a value kept in
/// pages, a row for two places or more. Found once a plan, for all its reads.
pub(crate) fn find_kept_by_blocks(d: &DeploymentData, q: usize) -> (r: Vec<usize>)
    requires
        q < d.plans@.len(),
{
    let es = &d.plans[q].entry;
    let mut r: Vec<usize> = Vec::new();
    let mut x: usize = 0;
    while x < es.len()
        decreases es@.len() - x,
    {
        let blocks = match named_x(&es[x]) {
            Some(n) => n >= 2,
            None => false,
        };
        if blocks && paged_x(&es[x]) {
            r.push(x);
        }
        x += 1;
    }
    r
}

/// `reads_store`, decided: the first entry fact that has the cell, of the facts `kept`
/// (`find_kept_by_blocks`). A fact that the list leaves out is not found, and then the read is
/// refused.
pub(crate) fn check_reads_store(
    d: &DeploymentData,
    q: usize,
    kept: &[usize],
    v: &ViewData,
    k: u64,
) -> (r: bool)
    requires
        q < d.plans@.len(),
    ensures
        r ==> reads_store(*d, q as int, v.den(), k as int),
{
    if v.cells.len() != 1 || v.bounds.len() != 6 {
        return false;
    }
    let es = &d.plans[q].entry;
    let mut i: usize = 0;
    while i < kept.len()
        invariant
            q < d.plans@.len() && *es == d.plans@[q as int].entry && v.cells@.len() == 1
                && v.bounds@.len() == 6,
        decreases kept@.len() - i,
    {
        let x = kept[i];
        if x >= es.len() {
            return false;
        }
        if let AssertData::Stores { view, .. } = &es[x] {
            if view.cells.len() == 1 && view.bounds.len() == 5 && linear_eq(
                &v.bounds[2],
                &view.bounds[1],
            ) && paged_x(&es[x]) && check_cell_on(&v.cells[0], &view.cells[0]) {
                if let (Some(n), Some((key, None))) = (named_x(&es[x]), page_place_x(&es[x])) {
                    if n as u64 == k && v.bounds[5].constant == key.rows {
                        proof {
                            reveal(AssertData::den);
                            reveal(ViewData::den);
                            reveal(reads_store);
                            assert(cell_of_fact(*d, q as int, x as int, v.den(), k as int)) by {
                                reveal(cell_of_fact);
                                assert(found_at(es@[x as int].den(), key, None));
                            }
                        }
                        return true;
                    }
                }
            }
        }
        i += 1;
    }
    false
}

// ---------------------------------------------------------------- What it gives
/// The first `n` terms have one sum.
proof fn lemma_terms_on(args: Args, pt: Point, p: Linear, f: Linear, n: nat)
    requires
        linear_on(p, f),
        n <= f.terms.len() && 0 < pt.len(),
    ensures
        sum_terms(args, pt, p.terms, n) == sum_terms(args, pt.skip(1), f.terms, n),
    decreases n,
{
    reveal(linear_on);
    if n > 0 {
        lemma_terms_on(args, pt, p, f, (n - 1) as nat);
        assert(term_on(p.terms[n - 1], f.terms[n - 1]));
    }
}

/// A sum one coordinate on has at a point the other's value after the point's first coordinate.
proof fn lemma_linear_on(args: Args, pt: Point, p: Linear, f: Linear)
    requires
        linear_on(p, f),
        0 < pt.len(),
    ensures
        eval_linear(args, pt, p) == eval_linear(args, pt.skip(1), f),
{
    lemma_terms_on(args, pt, p, f, f.terms.len());
    reveal(linear_on);
    reveal_with_fuel(sum_strides, 1);
}

/// The word that the port's one cell loads at a point is the one that the fact's loads after the
/// point's first coordinate.
pub proof fn lemma_moved_word(m: Mem, args: Args, pt: Point, p: Cell, f: Cell)
    requires
        cell_on(p, f) && f.offset.words.len() == 1 && 0 < pt.len(),
    ensures
        p.offset.words.len() == 1 && p.offset.words[0].1.buffer == f.offset.words[0].1.buffer,
        word_value(m, args, pt, p.offset.words[0].1) == word_value(
            m,
            args,
            pt.skip(1),
            f.offset.words[0].1,
        ),
{
    reveal(cell_on);
    assert(word_on(p.offset.words[0], f.offset.words[0]));
    lemma_linear_on(args, pt, p.offset.words[0].1.index, f.offset.words[0].1.index);
}

/// And the first `n` words.
proof fn lemma_words_on(m: Mem, args: Args, pt: Point, p: Cell, f: Cell, n: nat)
    requires
        cell_on(p, f),
        n <= f.offset.words.len() && 0 < pt.len(),
    ensures
        sum_words(m, args, pt, p.offset.words, n) == sum_words(
            m,
            args,
            pt.skip(1),
            f.offset.words,
            n,
        ),
    decreases n,
{
    reveal(cell_on);
    if n > 0 {
        lemma_words_on(m, args, pt, p, f, (n - 1) as nat);
        assert(word_on(p.offset.words[n - 1], f.offset.words[n - 1]));
        lemma_linear_on(args, pt, p.offset.words[n - 1].1.index, f.offset.words[n - 1].1.index);
    }
}

/// **The two cells have one address**, and so the same bytes: the port's at a point, the fact's
/// after its first coordinate.
pub proof fn lemma_moved_addr(m: Mem, args: Args, pt: Point, p: Cell, f: Cell)
    requires
        cell_on(p, f),
        0 < pt.len(),
    ensures
        cell_addr(m, args, pt, p) == cell_addr(m, args, pt.skip(1), f) && cell_bytes(m, args, pt, p)
            == cell_bytes(m, args, pt.skip(1), f),
{
    lemma_words_on(m, args, pt, p, f, f.offset.words.len());
    reveal(cell_on);
    lemma_linear_on(args, pt, p.offset.linear, f.offset.linear);
}

} // verus!
#[cfg(test)]
mod tests {
    use super::{
        check_cell_on, check_reads_store, find_kept_by_blocks, AssertData, CellData,
        DeploymentData, LinearData, VarData, ViewData,
    };
    use coral_graph_ir::data::{GraphData, PaddingSpecData, NodeIdData};
    use coral_plan_ir::data::{AffineData, FrameData, PlanData, PolicyData, TargetData, WordData};
    use coral_graph_ir::ids::NodeIx;
    use coral_plan_ir::ids::{BufferIx, ParamIx};
    use coral_spec::model::value::WordKindData;

    /// A sum of coordinates.
    fn sum(constant: i64, terms: &[(i64, u64)]) -> LinearData {
        LinearData {
            constant,
            terms: terms.iter().map(|t| (t.0, VarData::Dim(t.1))).collect(),
            stride_terms: vec![],
        }
    }

    /// `base + 584 r + e + 18_688 bt[1_024 s + q]` in buffer `pool`, the table in buffer `table`;
    /// `d`: the coordinate of the element.
    fn cell(pool: u64, table: u64, base: i64, d: u64) -> CellData {
        let word = WordData {
            buffer: BufferIx(table),
            index: sum(0, &[(1_024, d + 1), (1, d + 2)]),
            kind: WordKindData::I32,
        };
        CellData {
            buffer: BufferIx(pool),
            offset: AffineData {
                linear: sum(base, &[(584, d + 3), (1, d)]),
                words: vec![(18_688, word)],
            },
            width: 1,
        }
    }

    /// The port's cell is the fact's one coordinate on, and no other: not over another table,
    /// another pool or another value's place in the page, and not where it stands.
    #[test]
    fn a_port_has_the_cell_of_the_fact_and_no_other() {
        let fact = cell(3, 5, 0, 1);
        assert!(check_cell_on(&cell(3, 5, 0, 2), &fact));
        assert!(!check_cell_on(&cell(3, 6, 0, 2), &fact), "another table");
        assert!(!check_cell_on(&cell(4, 5, 0, 2), &fact), "another pool");
        assert!(
            !check_cell_on(&cell(3, 5, 584, 2), &fact),
            "another value of the page"
        );
        assert!(
            !check_cell_on(&cell(3, 5, 0, 1), &fact),
            "the same coordinates"
        );
    }

    /// Elements a row, rows a page and pages a request of the kept value; a row for each 4 places.
    const ELEMENTS: i64 = 584;
    const ROWS: i64 = 32;
    const WIDTH: i64 = 1_024;
    const EACH: i64 = 4;

    fn plain(linear: LinearData) -> AffineData {
        AffineData {
            linear,
            words: vec![],
        }
    }

    fn requests() -> LinearData {
        LinearData {
            constant: 0,
            terms: vec![(1, VarData::Param(ParamIx(0)))],
            stride_terms: vec![],
        }
    }

    fn view(bounds: Vec<LinearData>, guards: Vec<AffineData>, cell: CellData) -> ViewData {
        ViewData {
            rank: bounds.len() as u64,
            bounds,
            guards,
            cells: vec![cell],
            write_units: vec![],
            codec: 0,
            lane: sum(0, &[]),
        }
    }

    /// The view of a port with `elements` a row and `rows` a page, over the cell of the kept value.
    fn port(elements: i64, rows: i64) -> ViewData {
        let one = |c| sum(c, &[]);
        view(
            vec![
                one(12),
                one(WIDTH * rows),
                one(elements),
                requests(),
                one(WIDTH),
                one(rows),
            ],
            vec![],
            cell(3, 5, 0, 2),
        )
    }

    /// A plan whose one entry fact keeps a row for each `each` places, `ROWS` a page. `gone`:
    /// requests may have let their first pages go, so many as a word of buffer 6 says.
    fn keeps(each: i64, gone: bool) -> DeploymentData {
        let word = |buffer, at| WordData {
            buffer: BufferIx(buffer),
            index: sum(at, &[(1, 2)]),
            kind: WordKindData::I32,
        };
        let page = |sign: i64| AffineData {
            linear: sum(0, &[(sign, 0), (-sign * ROWS, 3), (-sign, 4)]),
            words: if gone {
                vec![(-sign * ROWS, word(6, 0))]
            } else {
                vec![]
            },
        };
        let old = AffineData {
            linear: sum(-each, &[(-each, 0)]),
            words: vec![(1, word(7, 0)), (-1, word(7, 9)), (1, word(7, 8))],
        };
        let bounds = vec![
            sum(WIDTH * ROWS, &[]),
            sum(ELEMENTS, &[]),
            requests(),
            sum(WIDTH, &[]),
            sum(ROWS, &[]),
        ];
        let target = TargetData {
            node: NodeIdData {
                base: NodeIx(0),
                sub: 0,
            },
            group: plain(sum(0, &[(1, 2)])),
            index: plain(sum(each - 1, &[(each, 0)])),
            element: plain(sum(0, &[(1, 1)])),
            pin: None,
        };
        let fact = AssertData::Stores {
            view: view(bounds, vec![old, page(1), page(-1)], cell(3, 5, 0, 1)),
            target,
        };
        let frame = FrameData {
            params: vec![(1, 4)],
            allocs: vec![],
            buffers: vec![],
        };
        let hist = PaddingSpecData {
            pad: None,
            padded: vec![],
        };
        DeploymentData {
            policy: PolicyData {
                ops: vec![],
                codecs: vec![],
                decode: vec![],
                laws: vec![],
                parts: vec![],
            },
            devices: vec![],
            reference_graph: GraphData {
                nodes: vec![],
                kinds: vec![],
                laws: vec![],
                parts: vec![],
                stages: vec![],
                lens: vec![],
                padding: hist,
            },
            cert: vec![],
            contracts: vec![],
            plans: vec![PlanData {
                units: vec![],
                streams: 1,
                entry: vec![fact],
                exit: vec![],
                exit_srcs: vec![],
                frame,
                captured: None,
                hints: vec![],
            }],
        }
    }

    /// Whether a fact of the plan has the cell of a port that reads blocks of `k` places, among
    /// those that the plan's list has.
    fn finds(d: &DeploymentData, v: &ViewData, k: u64) -> bool {
        check_reads_store(d, 0, &find_kept_by_blocks(d, 0), v, k)
    }

    /// A port reads a store only by a fact that keeps the value as the port reads it: for blocks of
    /// the same length, with as many elements a row and rows a page, of requests that list all
    /// their pages.
    #[test]
    fn a_port_reads_the_store_as_its_fact_keeps_it() {
        let (d, k) = (keeps(EACH, false), EACH as u64);
        assert!(finds(&d, &port(ELEMENTS, ROWS), k));
        assert!(
            !finds(&d, &port(ELEMENTS + 1, ROWS), k),
            "more elements than a row has"
        );
        assert!(
            !finds(&d, &port(ELEMENTS, ROWS / 2), k),
            "other rows a page"
        );
        assert!(
            !finds(&d, &port(ELEMENTS, ROWS), 2 * k),
            "blocks of another length"
        );
        assert!(
            finds(&keeps(2 * EACH, false), &port(ELEMENTS, ROWS), 2 * k),
            "that length by its own fact"
        );
        assert!(
            !finds(&keeps(EACH, true), &port(ELEMENTS, ROWS), k),
            "a store that lets a request's old pages go"
        );
    }
}
