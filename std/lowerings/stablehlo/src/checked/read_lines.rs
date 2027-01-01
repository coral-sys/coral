//! **An operand that is the numbers of a request's last rows as their bits** (`check_lines`): a run
//! of f32 of each line of a pool of raw rows, read as [`super::kept_lines`] has it.
//!
//! What a row reads is said of the module's values alone (`LastRowsNote::run_of`): of each of the
//! last positions of its request up to its own, one run of numbers of its line, read in another
//! format. **Where the step's tables are not right the list holds something that is no number**, so
//! nothing is claimed there.
//!
//! Here is that the store was given the bits of the node which the operand goes on with
//! (`brings_run`), and that such bits stand for its numbers. What stands at the places of the
//! text's read is another statement, of the note (`LastRowsNote::lemma_note_reads`).
use super::asked::No;
use super::blocks::joined_from;
#[cfg(verus_keep_ghost)]
use super::blocks::{has_types, lemma_has_types, meanings_of};
use super::held::NodesAsked;
#[cfg(verus_keep_ghost)]
use super::held::*;
use super::kept_lines::{check_kept_lines, KeptAs, OTHER_ROWS};
#[cfg(verus_keep_ghost)]
use super::kept_lines::LinesGiven;
#[cfg(verus_keep_ghost)]
use super::kept_lines::{
    brings_in, is_node_before, lemma_shown_of, lines_as, operand_shown, store_brings, StepLines,
};
use super::last_rows::LastRowsNote;
#[cfg(verus_keep_ghost)]
use super::note::ModuleValues;
use super::origin::Steps;
use super::outputs::cast_from;
use crate::builder::{same_element, same_shape};
use crate::ir::{is_float, Element, Val};
#[cfg(verus_keep_ghost)]
use crate::ir::{float_format, Ty};
#[cfg(verus_keep_ghost)]
use crate::meaning::{means, num::*, ops::*, requests::*, unit::*, HloMeaning, RunStart};
#[cfg(verus_keep_ghost)]
use crate::proofs::{attention::*, compose::*, last_rows::*, rows::*};
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- What a row reads
/// `many` numbers of each row from number `from` on, with their bits read in the format `of`.
// verus-lint: allow(no-new-open-spec): the statement, which a reader has to see
// verus-lint: allow(no-nested-ghost-seq): a list of rows, as every operand that is a list
pub open spec fn run_of_lines(
    w: RunStart,
    rows: Seq<TensorNumbers>,
    (from, many): (int, int),
    (kept, of): (Element, Element),
) -> Seq<TensorNumbers> {
    Seq::new(
        rows.len(),
        |m: int|
            numbers_at(many as nat, |e: int| rebitten(w.decode, rows[m].get(from + e), kept, of)),
    )
}

impl LastRowsNote {
    /// The request of row `i` of the step, as the text has it.
    pub(crate) open spec fn request_at(
        self,
        b: ModuleValues,
        (w, c, i): (RunStart, int, int),
    ) -> int {
        index_at((b.m)(self.each_request)(w), c, i)->Int_0
    }

    /// The step's tables are right in this run, on this chip, and row `i` is one of that request.
    #[verifier::opaque]
    pub(crate) open spec fn row_known(
        self,
        b: ModuleValues,
        (w, c, i): (RunStart, int, int),
    ) -> bool {
        let x = (self.calls(b))(w, c);
        x.is_row_of(i, self.request_at(b, (w, c, i))) && exists|live: int| #[trigger]
            x.tables_right(live)
    }

    /// **What row `i` of the step reads**: of its request's last positions up to its own, the
    /// oldest first, `many` numbers of each from number `from` on, their bits read in the format
    /// `of`. Where the tables are not right it is one row of something that is no number.
    // verus-lint: allow(no-new-open-spec): the statement, which a reader has to see
    pub(crate) open spec fn run_of(
        self,
        b: ModuleValues,
        (from, many): (int, int),
        of: Element,
    ) -> ListMeaning {
        |w: RunStart, c: int, i: int|
            if self.row_known(b, (w, c, i)) {
                run_of_lines(
                    w,
                    last_rows_of(
                        (self.calls(b))(w, c),
                        ((b.m)(self.array)(w), self.wide as int),
                        (i, self.request_at(b, (w, c, i))),
                        self.places as int,
                    ),
                    (from, many),
                    (b.ty(self.array).element, of),
                )
            } else {
                seq![TensorNumbers { numbers: seq![HloNum::Unknown] }]
            }
    }
}

/// **The store is given the node's numbers**: of each row it brings, from number `at` on, the bits
/// of the `many` numbers that `node` has for the row.
#[verifier::opaque]
pub(crate) open spec fn brings_run(
    new: HloMeaning,
    (at, many): (int, int),
    node: HloMeaning,
    (of, kept): (Element, Element),
) -> bool {
    forall|w: RunStart, c: int, i: int, e: int|
        0 <= e < many ==> #[trigger] cell(new(w), c, i, at + e) == rebitten(
            w.decode,
            cell(node(w), c, i, e),
            of,
            kept,
        )
}

// ---------------------------------------------------------------- What the text makes of it
impl LastRowsNote {
    /// Which row of the step the text's row `k` is.
    pub(crate) open spec fn row_for(self, b: ModuleValues, (w, c, k): (RunStart, int, int)) -> int {
        (self.read(b).which)(w, c, k)
    }

    /// **The same list to row `k` of the text**, which reads for some rows of the step alone.
    // verus-lint: allow(no-new-open-spec): the statement, which a reader has to see
    pub(crate) open spec fn asked_run(
        self,
        b: ModuleValues,
        run: (int, int),
        of: Element,
    ) -> ListMeaning {
        |w: RunStart, c: int, k: int| (self.run_of(b, run, of))(w, c, self.row_for(b, (w, c, k)))
    }
}

/// `x` has at each place the run of numbers from number `from` on that `seen` has there, their
/// bits read in the format `of`.
#[verifier::opaque]
pub(crate) open spec fn cut_of(
    x: HloMeaning,
    seen: HloMeaning,
    from: int,
    (kept, of): (Element, Element),
) -> bool {
    forall|w: RunStart, c: int, u: int, p: int, e: int|
        w.exact ==> #[trigger] number_at(x(w), c, (u, p), e) == rebitten(
            w.decode,
            number_at(seen(w), c, (u, p), from + e),
            kept,
            of,
        )
}

/// The cast of what was read, and a slice of that, is such a run.
pub(crate) proof fn lemma_cut_of(seen: HloMeaning, (cast, cut): (Ty, Ty), from: u64, kept: Element)
    requires
        forall|w: RunStart| (#[trigger] seen(w)).ty.element == kept,
    ensures
        cut_of(
            means::slice(crate::builder::sliced_from(3, 2, from), means::bits_as(seen, cast), cut),
            seen,
            from as int,
            (kept, cast.element),
        ),
{
    let starts = crate::builder::sliced_from(3, 2, from);
    let x = means::slice(starts, means::bits_as(seen, cast), cut);
    assert(starts[0] == 0 && starts[1] == 0 && starts[2] == from);
    assert forall|w: RunStart, c: int, u: int, p: int, e: int| w.exact implies #[trigger] number_at(
        x(w),
        c,
        (u, p),
        e,
    ) == rebitten(w.decode, number_at(seen(w), c, (u, p), from + e), kept, cast.element) by {
        let i = seq![u, p, e];
        assert(Seq::new(i.len(), |d: int| i[d] + starts[d]) =~= seq![u, p, from + e]);
        assert(seen(w).ty.element == kept);
    }
    reveal(cut_of);
}

/// **What is cut so out of a true note's read stands as the list**, at the end of the row's places
/// and with the read's own mark, wherever the step's tables are right.
pub(crate) proof fn lemma_run_stands(
    n: LastRowsNote,
    b: ModuleValues,
    x: HloMeaning,
    (from, many): (int, int),
    of: Element,
    (w, c, k): (RunStart, int, int),
)
    requires
        n.holds(b) && w.exact && 0 <= k < n.asked,
        cut_of(x, (b.m)(n.seen), from, (b.ty(n.array).element, of)),
        0 <= from && 0 <= many && from + many <= n.wide,
        n.row_known(b, (w, c, n.row_for(b, (w, c, k)))),
    ensures
        stands_last(
            (x(w), (b.m)(n.there)(w)),
            (c, k),
            n.places as int,
            (n.asked_run(b, (from, many), of))(w, c, k),
        ),
{
    let (t, call, places) = (n.row_for(b, (w, c, k)), (n.calls(b))(w, c), n.places as int);
    let r = n.request_at(b, (w, c, t));
    let (seen, there) = ((b.m)(n.seen)(w), (b.m)(n.there)(w));
    let rows = last_rows_of(call, ((b.m)(n.array)(w), n.wide as int), (t, r), places);
    let list = (n.asked_run(b, (from, many), of))(w, c, k);
    n.lemma_note_reads(b);
    assert(stands_last((seen, there), (c, k), places, rows)) by {
        reveal(LastRowsNote::row_known);
        reveal(reads_last);
        let live = choose|live: int| #[trigger] call.tables_right(live);
        assert(call.tables_right(live) && call.is_row_of(t, r));
    }
    assert(list == run_of_lines(w, rows, (from, many), (b.ty(n.array).element, of)));
    let first = places - rows.len();
    assert forall|p: int, e: int|
        first <= p < places && 0 <= e < list[p - first].len() implies #[trigger] number_at(
        x(w),
        c,
        (k, p),
        e,
    ) == list[p - first].get(e) by {
        assert(rows[p - first].len() == n.wide);
        assert(number_at(seen, c, (k, p), from + e) == rows[rows.len() - places + p].get(from + e));
        reveal(cut_of);
    }
    assert(list.len() - places == -first);
}

// ---------------------------------------------------------------- The step's own rows in the store
/// How many numbers of a row the first `k` parts have.
spec fn width_before(parts: Seq<HloValue>, k: int) -> int
    decreases parts.len(),
{
    if k <= 0 || parts.len() == 0 {
        0
    } else {
        parts[0].ty.shape[1] + width_before(parts.drop_first(), k - 1)
    }
}

/// With one part more they have its numbers more.
proof fn lemma_width_more(parts: Seq<HloValue>, k: int)
    requires
        0 <= k < parts.len(),
    ensures
        width_before(parts, k + 1) == width_before(parts, k) + parts[k].ty.shape[1],
    decreases parts.len(),
{
    let rest = parts.drop_first();
    if k > 0 {
        lemma_width_more(rest, k - 1);
        assert(rest[k - 1] == parts[k]);
    } else {
        assert(width_before(rest, 0) == 0);
    }
}

/// Number `e` of part `k` stands behind all numbers of the parts before it.
proof fn lemma_in_part_of_row(parts: Seq<HloValue>, k: int, c: int, (i, e): (int, int))
    requires
        0 <= k < parts.len() && 0 <= e < parts[k].ty.shape[1],
    ensures
        0 <= width_before(parts, k),
        behind(parts, 1, c, seq![i, width_before(parts, k) + e]) == (parts[k].at)(c, seq![i, e]),
    decreases parts.len(),
{
    let rest = parts.drop_first();
    if k > 0 {
        lemma_in_part_of_row(rest, k - 1, c, (i, e));
        assert(rest[k - 1] == parts[k]);
        let (at, first) = (seq![i, width_before(parts, k) + e], parts[0].ty.shape[1] as int);
        assert(at.update(1, at[1] - first) =~= seq![i, width_before(rest, k - 1) + e]);
    }
}

/// The cast of a node's numbers brings them all.
proof fn lemma_cast_brings(
    node: HloMeaning,
    (rows, many): (u64, u64),
    (of, kept): (Element, Element),
)
    requires
        typed_as(node, Ty { element: of, shape: seq![rows, many] }) && !float_format(kept),
    ensures
        brings_run(
            means::bits_as(node, Ty { element: kept, shape: seq![rows, many] }),
            (0, many as int),
            node,
            (of, kept),
        ),
{
    let bits = means::bits_as(node, Ty { element: kept, shape: seq![rows, many] });
    reveal(typed_as);
    assert forall|w: RunStart, c: int, i: int, e: int| 0 <= e < many implies #[trigger] cell(
        bits(w),
        c,
        i,
        0 + e,
    ) == rebitten(w.decode, cell(node(w), c, i, e), of, kept) by {
        assert(node(w).ty.element == of);
    }
    reveal(brings_run);
}

/// Number `at + e` of a row of `new` is number `e` of that row of `part`, for each that `part` has.
#[verifier::opaque]
pub(crate) open spec fn is_part(f: ModuleValues, (new, at): (Val, int), part: Val) -> bool {
    forall|w: RunStart, c: int, i: int, e: int|
        0 <= e < f.ty(part).shape[1] ==> #[trigger] cell((f.m)(new)(w), c, i, at + e) == cell(
            (f.m)(part)(w),
            c,
            i,
            e,
        )
}

/// Parts one behind the other have each of them that far on.
proof fn lemma_part_cells(f: ModuleValues, (parts, new): (Seq<Val>, Val), (k, at): (int, int))
    requires
        has_types(f) && 0 <= k < parts.len() && f.has(parts[k]) && f.ty(parts[k]).shape.len() == 2,
        (f.m)(new) == means::concatenate(1, meanings_of(f, parts), f.ty(new)),
        !float_format(f.ty(new).element),
        forall|w: RunStart| #[trigger]
            width_before(means::all_in(meanings_of(f, parts), w), k) == at,
    ensures
        is_part(f, (new, at), parts[k]),
{
    let all = meanings_of(f, parts);
    assert forall|w: RunStart, c: int, i: int, e: int|
        0 <= e < f.ty(parts[k]).shape[1] implies #[trigger] cell((f.m)(new)(w), c, i, at + e)
        == cell((f.m)(parts[k])(w), c, i, e) by {
        let xs = means::all_in(all, w);
        assert(xs[k] == (f.m)(parts[k])(w));
        assert(xs[k].ty == f.ty(parts[k])) by {
            reveal(has_types);
        }
        assert(width_before(xs, k) == at);
        lemma_in_part_of_row(xs, k, c, (i, e));
    }
    reveal(is_part);
}

/// So the whole brings what one of them does.
proof fn lemma_part_brings(
    f: ModuleValues,
    (new, part): (Val, Val),
    (at, many): (int, int),
    (node, of, kept): (HloMeaning, Element, Element),
)
    requires
        is_part(f, (new, at), part) && many <= f.ty(part).shape[1],
        brings_run((f.m)(part), (0, many), node, (of, kept)),
    ensures
        brings_run((f.m)(new), (at, many), node, (of, kept)),
{
    reveal(brings_run);
    reveal(is_part);
    assert forall|w: RunStart, c: int, i: int, e: int| 0 <= e < many implies #[trigger] cell(
        (f.m)(new)(w),
        c,
        i,
        at + e,
    ) == rebitten(w.decode, cell(node(w), c, i, e), of, kept) by {
        assert(cell((f.m)(part)(w), c, i, 0 + e) == rebitten(
            w.decode,
            cell(node(w), c, i, e),
            of,
            kept,
        ));
    }
}

/// Whether `bits` are the bits of `node`, `[rows, many]` numbers.
fn check_cast(
    steps: &Steps<'_>,
    (bits, node): (Val, Val),
    (rows, many): (u64, u64),
    (of, kept): (Element, Element),
) -> (r: Result<(), No>)
    requires
        steps.right() && steps.values().has(node),
        typed_as((steps.values().m)(node), Ty { element: of, shape: seq![rows, many] }),
    ensures
        r is Ok ==> steps.values().has(bits) && brings_run(
            (steps.values().m)(bits),
            (0, many as int),
            (steps.values().m)(node),
            (of, kept),
        ) && typed_as((steps.values().m)(bits), Ty { element: kept, shape: seq![rows, many] }),
{
    let (Some(from), Some(ty)) = (cast_from(steps, bits), steps.ty(bits)) else {
        return Err(OTHER_ROWS);
    };
    let own = [rows, many];
    if from.0 != node.0 || !same_element(ty.element, kept) || is_float(kept) || !same_shape(
        &ty.shape,
        &own,
    ) {
        return Err(OTHER_ROWS);
    }
    proof {
        let f = steps.values();
        assert(own@ =~= seq![rows, many]);
        assert(f.ty(bits) == (Ty { element: kept, shape: seq![rows, many] }));
        lemma_cast_brings((f.m)(node), (rows, many), (of, kept));
        reveal(typed_as);
    }
    Ok(())
}

/// The part of `new` that begins at number `at` of a row: one of the values that stand one behind
/// the other in it, or itself. `kept` is the type of its elements.
pub(crate) fn part_at(steps: &Steps<'_>, (new, at): (Val, u64), kept: Element) -> (r: Result<
    Val,
    No,
>)
    requires
        steps.right(),
    ensures
        r matches Ok(p) ==> steps.values().has(p) && steps.values().ty(p).shape.len() == 2
            && is_part(steps.values(), (new, at as int), p),
{
    let Some((dim, parts)) = joined_from(steps, new) else {
        let Some(own) = steps.ty(new) else {
            return Err(OTHER_ROWS);
        };
        if at != 0 || own.shape.len() != 2 {
            return Err(OTHER_ROWS);
        }
        proof {
            reveal(is_part);
        }
        return Ok(new);
    };
    let Some(whole) = steps.ty(new) else {
        return Err(OTHER_ROWS);
    };
    if dim != 1 || !same_element(whole.element, kept) || is_float(kept) {
        return Err(OTHER_ROWS);
    }
    let ghost f = steps.values();
    let ghost xs = meanings_of(f, parts@);
    let mut k: usize = 0;
    let mut before: u64 = 0;
    proof {
        lemma_has_types(steps);
    }
    while k < parts.len() && before < at
        invariant
            k <= parts@.len() && f == steps.values() && xs == meanings_of(f, parts@),
            steps.right() && has_types(f),
            forall|j: int| 0 <= j < parts@.len() ==> f.has(#[trigger] parts@[j]),
            forall|w: RunStart| #[trigger] width_before(means::all_in(xs, w), k as int) == before,
        decreases parts@.len() - k,
    {
        let Some(ty) = steps.ty(parts[k]) else {
            return Err(OTHER_ROWS);
        };
        if ty.shape.len() != 2 {
            return Err(OTHER_ROWS);
        }
        let Some(next) = before.checked_add(ty.shape[1]) else {
            return Err(OTHER_ROWS);
        };
        proof {
            assert forall|w: RunStart| #[trigger]
                width_before(means::all_in(xs, w), k as int + 1) == next by {
                let all = means::all_in(xs, w);
                lemma_width_more(all, k as int);
                assert(all[k as int] == (f.m)(parts@[k as int])(w));
                assert(all[k as int].ty == f.ty(parts@[k as int])) by {
                    reveal(has_types);
                }
                assert(width_before(all, k as int) == before);
            }
        }
        before = next;
        k += 1;
    }
    if before != at || k >= parts.len() {
        return Err(OTHER_ROWS);
    }
    match steps.ty(parts[k]) {
        Some(own) if own.shape.len() == 2 => {},
        _ => return Err(OTHER_ROWS),
    }
    proof {
        lemma_part_cells(f, (parts@, new), (k as int, at as int));
    }
    Ok(parts[k])
}

/// Whether the store is given the bits of `node` from number `at` of a row on: the cast of the
/// node, or that beside others.
pub(crate) fn check_brings(
    steps: &Steps<'_>,
    (new, node): (Val, Val),
    at: u64,
    ((rows, many), (of, kept)): ((u64, u64), (Element, Element)),
) -> (r: Result<(), No>)
    requires
        steps.right() && steps.values().has(node),
        typed_as((steps.values().m)(node), Ty { element: of, shape: seq![rows, many] }),
    ensures
        r is Ok ==> brings_run(
            (steps.values().m)(new),
            (at as int, many as int),
            (steps.values().m)(node),
            (of, kept),
        ),
{
    let part = part_at(steps, (new, at), kept)?;
    check_cast(steps, (part, node), (rows, many), (of, kept))?;
    proof {
        let f = steps.values();
        lemma_has_types(steps);
        assert(f.ty(part).shape == seq![rows, many]) by {
            reveal(has_types);
            reveal(typed_as);
            assert((f.m)(part)(arbitrary()).ty == f.ty(part));
        }
        lemma_part_brings(f, (new, part), (at as int, many as int), ((f.m)(node), of, kept));
    }
    Ok(())
}

/// The bits of a number read back as it.
pub(crate) proof fn lemma_bits_back(w: RunStart, x: HloNum, (of, kept): (Element, Element))
    requires
        x is Real && float_format(of) && !float_format(kept),
    ensures
        rebitten(w.decode, rebitten(w.decode, x, of, kept), kept, of) == x,
{
    reveal(rebitten);
}

/// **So the bits of a node's numbers stand for them**, in each launch: a row whose request is known
/// up to node `b` has numbers at each node before it.
pub(crate) proof fn lemma_bits_bring(
    x: NodesAsked<'_>,
    (b, k): (int, LinesGiven),
    (rows, many): (u64, u64),
    (of, kept): (Element, Element),
)
    requires
        x.right() && 0 <= b < x.who.nodes@.len() && is_node_before(x, b, k.node_at as int, k.node),
        brings_run(
            (x.f.values().m)(k.new),
            (k.at as int, many as int),
            (x.f.values().m)(k.node),
            (of, kept),
        ) && float_format(of) && !float_format(kept),
        typed_as((x.f.values().m)(k.node), Ty { element: of, shape: seq![rows, many] }),
    ensures
        store_brings(
            (x.held(), x.f.values()),
            (b, x.who.nodes@[b].chip as int),
            (k.new, k.node),
            (k.at as int, many as int),
            (kept, KeptAs::Bits(of)),
        ),
{
    let (h, f, chip) = (x.held(), x.f.values(), x.who.nodes@[b].chip as int);
    let (new, node, by) = ((f.m)(k.new), (f.m)(k.node), KeptAs::Bits(of));
    assert forall|u: Lowered| #[trigger] h.is_unit(u) implies brings_in(
        u,
        (b, chip),
        (new, node),
        (k.at as int, many as int),
        (kept, by),
    ) by {
        lemma_unit(h, u);
        let j = k.node_at as int;
        assert(u.nodes[j].m == node && u.nodes[j].chip == chip);
        assert forall|r: ProgramLaunch, i: int|
            u.happened(r) && #[trigger] u.item(r, i) && u.request_known(r, i, b) implies forall|
            e: int,
        |
            0 <= e < many ==> by.number(
                u.start(r),
                kept,
                #[trigger] cell(new(u.start(r)), chip, i, k.at + e),
            ) == cell(node(u.start(r)), chip, i, e) by {
            let w = u.start(r);
            assert(is_row(node(w), chip, i)) by {
                reveal(Lowered::request_known);
                assert(rows_with(u.k, u.unit(r), i, i)) by {
                    reveal(rows_with);
                }
                reveal(Lowered::nodes_known);
                assert(u.node_known(r, i, j));
            }
            assert forall|e: int| 0 <= e < many implies by.number(
                w,
                kept,
                #[trigger] cell(new(w), chip, i, k.at + e),
            ) == cell(node(w), chip, i, e) by {
                reveal(brings_run);
                reveal(typed_as);
                reveal(is_row);
                lemma_bits_back(w, cell(node(w), chip, i, e), (of, kept));
            }
        }
        reveal(brings_in);
    }
    reveal(store_brings);
}

// ---------------------------------------------------------------- The check
/// **What the note says that each row reads is such a read.**
proof fn lemma_note_is_read(n: LastRowsNote, f: ModuleValues, run: (int, int), of: Element)
    requires
        n.holds(f),
    ensures
        n.step_lines().is_read(f, n.run_of(f, run, of), run, KeptAs::Bits(of)),
{
    let (x, read, by) = (n.step_lines(), n.run_of(f, run, of), KeptAs::Bits(of));
    let kept = f.ty(n.array).element;
    assert forall|w: RunStart, c: int, i: int, q: int, live: int|
        #![trigger (x.calls(f))(w, c).tables_right(live), (x.calls(f))(w, c).is_row_of(i, q)]
        (x.calls(f))(w, c).tables_right(live) && (x.calls(f))(w, c).is_row_of(i, q) implies read(
        w,
        c,
        i,
    ) == lines_as(
        w,
        last_rows_of(
            (x.calls(f))(w, c),
            ((f.m)(x.array)(w), x.wide as int),
            (i, q),
            x.places as int,
        ),
        run,
        (kept, by),
    ) by {
        assert((n.calls(f))(w, c) == (x.calls(f))(w, c));
        n.lemma_row_known(f, w, c, live, (i, q));
        assert(n.row_known(f, (w, c, i))) by {
            reveal(LastRowsNote::row_known);
        }
        let rows = last_rows_of(
            (x.calls(f))(w, c),
            ((f.m)(x.array)(w), x.wide as int),
            (i, q),
            x.places as int,
        );
        let (mine, theirs) = (
            run_of_lines(w, rows, run, (kept, of)),
            lines_as(w, rows, run, (kept, by)),
        );
        assert(read(w, c, i) == mine);
        assert forall|m: int| 0 <= m < rows.len() implies mine[m] == theirs[m] by {
            assert(mine[m] =~= theirs[m]);
        }
        assert(mine =~= theirs);
    }
    reveal(StepLines::is_read);
}

/// **Whether operand `a` of node `b` is what the read `n` has of each row**, the run of `many`
/// numbers from number `from` of a line on ([`check_kept_lines`]), and the store has at that run
/// the bits of the node with which the operand goes on.
///
/// # Errors
/// What of the text or of the contract is another, by its name.
pub(crate) fn check_lines(
    x: NodesAsked<'_>,
    (b, a): (usize, usize),
    n: &LastRowsNote,
    (from, many): (u64, u64),
) -> (r: Result<(), No>)
    requires
        x.right() && b < x.who.nodes@.len() && x.who.nodes@[b as int].chip < x.f.it().chips,
        a < x.asked.contract.body@[b as int].args@.len() && n.holds(x.f.values()),
    ensures
        r is Ok ==> operand_shown(
            x.held(),
            b as int,
            a as int,
            OperandMeaning::List(
                Element::F32,
                n.run_of(x.f.values(), (from as int, many as int), Element::F32),
            ),
        ),
{
    let Some(kept) = x.steps.ty(n.array) else {
        return Err("a read of a pool that the module has not");
    };
    if !same_element(kept.element, Element::U32) {
        return Err("a pool that has no bits of numbers of 32 bits");
    }
    let lines = n.lines_of();
    let given = check_kept_lines(x, (b, a), &lines, KeptAs::Bits(Element::F32), (from, many))?;
    if !same_element(given.of, Element::F32) {
        return Err(OTHER_ROWS);
    }
    let bits = (Element::F32, Element::U32);
    check_brings(x.steps, (given.new, given.node), given.at, ((n.rows, many), bits))?;
    proof {
        let (f, run) = (x.f.values(), (from as int, many as int));
        lemma_bits_bring(x, (b as int, given), (n.rows, many), bits);
        lemma_note_is_read(*n, f, run, Element::F32);
        let read = n.run_of(f, run, Element::F32);
        let at = (b as int, a as int, x.who.nodes@[b as int].chip as int);
        let by = KeptAs::Bits(Element::F32);
        lemma_shown_of((x.held(), f), at, lines, (run, by), (Element::F32, read));
    }
    Ok(())
}

} // verus!
