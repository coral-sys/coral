//! **On which chip a value is made** (`check_chips`). A contract over several ranks names no chip:
//! it says which arrays a value is made of. Arrays that lie on one chip make a value there and
//! nowhere else, and it comes out there. So data in which two ranks' weights stand on each other's
//! chips are refused: every array alone looks right, and the word would be a wrong one.
//!
//! What several chips make together is a node over other nodes, a part from each: a sum or a row of
//! the parts (`joined`). A text gathers a row by the chips' numbers, so part `r` has to be that of
//! the `r`-th chip, or of the `r`-th group of neighbouring chips where a part has copies.
//!
//! One value goes the other way: the token that a step takes from the step before. Chip 0 has the
//! picks, and the program gives each row's token to all chips (`token_for_all`).
//!
//! And one is found by all chips together: an attention over a pool that is dealt to them
//! (`crate::dealt`), a run of pages on each (`pages_for_all`, `takes_dealt`).
//!
//! An array that is on all chips, whole or cut, says nothing here. Whether a program has one that
//! is cut is a word of its own (`crate::data::ported`).
use crate::copies::is_slot_in;
#[cfg(verus_keep_ghost)]
use crate::copies::slot_in;
#[cfg(verus_keep_ghost)]
use crate::data::slot_of_result;
#[cfg(verus_keep_ghost)]
use crate::dealt::{dealt, rows_paged};
use crate::dealt::{cuts_a_page, has_rows_paged, is_dealt};
use crate::groups::*;
use crate::misfit::ProgramMisfit;
use coral_graph_ir::plugin::text::same_text;
use coral_plan_ir::data::*;
use coral_plan_schema::program::{ProgramPlaceWire, ProgramResultWire, ProgramWire};
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::mul::*;
use vstd::prelude::*;

verus! {

/// Which chips can have a value: one answer for each chip.
pub struct Chips {
    /// The answers.
    pub on: Vec<bool>,
}

/// An array at `place` lies on chip `k`, all of it or its part.
// verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
pub open spec fn lies_on(place: ProgramPlaceWire, k: int) -> bool {
    match place {
        ProgramPlaceWire::OnChip(chip) => k == chip,
        ProgramPlaceWire::Whole | ProgramPlaceWire::Cut { .. } => true,
    }
}

/// A term has a word of buffer `b`.
#[verifier::opaque]
pub open spec fn names_word(a: AffineData, b: u64) -> bool {
    exists|j: int| 0 <= j < a.words@.len() && (#[trigger] a.words@[j]).1.buffer.0 == b
}

/// View `v` takes numbers from buffer `b`, or a word that says which numbers they are.
#[verifier::opaque]
pub open spec fn reads_from(v: ViewData, b: u64) -> bool {
    ||| exists|j: int|
        0 <= j < v.cells@.len() && ((#[trigger] v.cells@[j]).buffer.0 == b || names_word(
            v.cells@[j].offset,
            b,
        ))
    ||| exists|j: int| 0 <= j < v.guards@.len() && names_word(#[trigger] v.guards@[j], b)
}

/// The array under pointer `nth` is one that view `v` reads.
#[verifier::opaque]
pub open spec fn read_by(l: LaunchData, nth: int, v: ViewData) -> bool {
    exists|b: u64| #[trigger] slot_in(l, nth, b) && reads_from(v, b)
}

/// Chip `k` has every array that view `v` reads.
#[verifier::opaque]
pub open spec fn view_on(w: ProgramWire, l: LaunchData, v: ViewData, k: int) -> bool {
    forall|i: int|
        0 <= i < w.takes@.len() && read_by(l, (#[trigger] w.takes@[i]).slot as int, v) ==> lies_on(
            w.takes@[i].array.place,
            k,
        )
}

/// Chip `k` has the numbers of port `p`, or of another copy of it.
#[verifier::opaque]
pub open spec fn port_on(w: ProgramWire, l: LaunchData, c: ContractData, p: int, k: int) -> bool {
    &&& 0 <= p < c.inputs@.len()
    &&& exists|q: int|
        0 <= q < c.inputs@.len() && (q == p || c.inputs@[q].mirror == Some(p as u64)) && view_on(
            w,
            l,
            (#[trigger] c.inputs@[q]).view,
            k,
        )
}

/// Chip `k` can have operand `x`, where `made` says which chips can have each node.
// verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
pub open spec fn operand_on(
    w: ProgramWire,
    l: LaunchData,
    c: ContractData,
    made: Seq<Chips>,
    x: OperandData,
    k: int,
) -> bool {
    match x {
        OperandData::Input(p) => port_on(w, l, c, p as int, k),
        OperandData::Body(b) => b < made.len() && made[b as int].on@[k],
        OperandData::Carry { init, .. } => port_on(w, l, c, init as int, k),
        // Members of the port and, after them, values of the node: both, always.
        OperandData::Extended { init, body, .. } => port_on(w, l, c, init as int, k) && body
            < made.len() && made[body as int].on@[k],
    }
}

/// Chip `k` has all that node `n` is made of.
#[verifier::opaque]
pub open spec fn node_on(
    w: ProgramWire,
    l: LaunchData,
    c: ContractData,
    made: Seq<Chips>,
    n: int,
    k: int,
) -> bool {
    forall|j: int|
        0 <= j < c.body@[n].args@.len() ==> operand_on(
            w,
            l,
            c,
            made,
            #[trigger] c.body@[n].args@[j],
            k,
        )
}

/// Operator `op` puts parts of several chips together.
///
/// The lists that `coral/choice-by-scores` joins carry scores, which are floats. In the program a
/// part's scores and its count go once, in one list, to the chip that has the row (`all_to_all`);
/// that chip alone makes the row's choice, and the truths of the choices are put side by side for
/// all. That a chip gets what was sent to it, and that the truths have the same bits on every chip,
/// is believed (`xla-equal-copies`). So the choice is one on all; how a score was rounded on its
/// chip is not claimed.
// verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
pub open spec fn puts_together(d: DeploymentData, op: u64) -> bool {
    op < d.policy.ops@.len() && (d.policy.ops@[op as int].id@ == "coral/add"@
        || d.policy.ops@[op as int].id@ == "coral/concat"@ || d.policy.ops@[op as int].id@
        == "coral/choice-by-scores"@)
}

/// **Node `n` is made by the chips together**: its operator puts parts together, they are nodes
/// before it, and part `r` of `parts` is just what chips `r * mesh / parts` and on have, as many as
/// each part has copies.
#[verifier::opaque]
pub open spec fn joined(
    d: DeploymentData,
    c: ContractData,
    mesh: int,
    made: Seq<Chips>,
    n: int,
) -> bool {
    let args = c.body@[n].args@;
    &&& puts_together(d, c.body@[n].op)
    &&& forall|r: int|
        0 <= r < args.len() ==> ((#[trigger] args[r]) matches OperandData::Body(b) && b < n && b
            < made.len() && forall|k: int|
            0 <= k < mesh ==> #[trigger] made[b as int].on@[k] == (k * args.len() / mesh == r))
}

/// The array under pointer `nth` is one that view `v` takes its numbers from, and not one of the
/// words that say which.
#[verifier::opaque]
pub open spec fn holds_numbers(l: LaunchData, nth: int, v: ViewData) -> bool {
    exists|j: int| 0 <= j < v.cells@.len() && slot_in(l, nth, (#[trigger] v.cells@[j]).buffer.0)
}

/// **The numbers of view `v` lie on chip 0 and on no other**, and every word that says which of
/// them are read lies on all chips.
#[verifier::opaque]
pub open spec fn numbers_on_first(w: ProgramWire, l: LaunchData, v: ViewData) -> bool {
    forall|i: int|
        0 <= i < w.takes@.len() && read_by(l, (#[trigger] w.takes@[i]).slot as int, v) ==> {
            if holds_numbers(l, w.takes@[i].slot as int, v) {
                w.takes@[i].array.place == ProgramPlaceWire::OnChip(0)
            } else {
                w.takes@[i].array.place is Whole
            }
        }
}

/// **Node `n` is the token of a row, which chip 0 finds in what the step before left and gives to
/// all chips.** Its operator is `coral/feed-word`: the first operand is the host's token, on all
/// chips, the second the picks. No other operator and no other port of this one may take an array
/// of one chip for all.
// verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
#[verifier::opaque]
pub open spec fn token_for_all(
    d: DeploymentData,
    w: ProgramWire,
    l: LaunchData,
    c: ContractData,
    n: int,
) -> bool {
    let args = c.body@[n].args@;
    &&& c.body@[n].op < d.policy.ops@.len() && d.policy.ops@[c.body@[n].op as int].id@
        == "coral/feed-word"@
    &&& args.len() == 2
    &&& args[0] matches OperandData::Input(leaf) && forall|k: int|
        0 <= k < w.mesh ==> #[trigger] port_on(w, l, c, leaf as int, k)
    &&& args[1] matches OperandData::Input(p) && p < c.inputs@.len() && numbers_on_first(
        w,
        l,
        c.inputs@[p as int].view,
    )
}

/// Operand `x` has the numbers of a pool that is dealt to the chips, and after them, if it goes on,
/// values that every chip has.
#[verifier::opaque]
pub open spec fn from_all(
    f: FrameData,
    w: ProgramWire,
    l: LaunchData,
    c: ContractData,
    made: Seq<Chips>,
    x: OperandData,
) -> bool {
    match x {
        OperandData::Input(p) => p < c.inputs@.len() && dealt(f, w, l, c.inputs@[p as int].view),
        OperandData::Extended { init, body, .. } => init < c.inputs@.len() && dealt(
            f,
            w,
            l,
            c.inputs@[init as int].view,
        ) && body < made.len() && forall|k: int|
            0 <= k < w.mesh ==> #[trigger] made[body as int].on@[k],
        OperandData::Body(_) | OperandData::Carry { .. } => false,
    }
}

/// **Which operands of which operator may lie dealt to the chips.** Operand `j` of the `many` that
/// operator `id` has is what the pages of a pool keep: of `coral/mla-attend-latent` the last two of
/// five, the latents and the turned keys.
///
/// A name or a count that does not stand here has no such operand. Each name has its line in the
/// trust row `xla-attention-in-parts`, which says how its parts are put together and what is
/// believed of that.
// verus-lint: allow(no-new-open-spec): the names are a part of the statement, which a reader has to see
pub open spec fn takes_dealt(id: Seq<char>, many: int, j: int) -> bool {
    id == "coral/mla-attend-latent"@ && many == 5 && 3 <= j < 5
}

/// **Node `n` is an attention over a pool that is dealt to the chips**: each chip looks at the
/// pages that it has, and all put their parts together, so all have the value. What the pages keep
/// are the operands that `takes_dealt` names, all of them, and every other operand lies on every
/// chip. No other operator and no other operand may take a buffer that is dealt.
///
/// This says where the numbers lie. That the parts put together are the attention over all pages no
/// check of the start sees: it is believed of the text (`xla-attention-in-parts`).
// verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
#[verifier::opaque]
pub open spec fn pages_for_all(
    d: DeploymentData,
    f: FrameData,
    w: ProgramWire,
    l: LaunchData,
    c: ContractData,
    made: Seq<Chips>,
    n: int,
) -> bool {
    let args = c.body@[n].args@;
    let id = d.policy.ops@[c.body@[n].op as int].id@;
    let many = args.len() as int;
    &&& c.body@[n].op < d.policy.ops@.len()
    &&& exists|j: int| 0 <= j < many && #[trigger] takes_dealt(id, many, j)
    &&& forall|j: int, k: int|
        #![trigger operand_on(w, l, c, made, args[j], k)]
        0 <= j < many && 0 <= k < w.mesh && !takes_dealt(id, many, j) ==> operand_on(
            w,
            l,
            c,
            made,
            args[j],
            k,
        )
    &&& forall|j: int|
        0 <= j < many && takes_dealt(id, many, j) ==> from_all(f, w, l, c, made, #[trigger] args[j])
}

/// **Which operators may have one result for all chips, by a node of chip 0.** Each chooses, and
/// its result is whole numbers.
// verus-lint: allow(no-new-open-spec): the names are a part of the statement, which a reader has to see
pub open spec fn chooses_for_all(id: Seq<char>) -> bool {
    id == "coral/routed-choice"@
}

/// **Node `n` is one choice for all chips, and in the contract chip 0 makes it**: its operator is
/// on the list, and chip 0 has all that it is made of. The numbers are whole, so none is rounded on
/// the way. **This says nothing of which chip computes a row in the program:** the text may let
/// chip 0 make all rows, or the chip whose row it is make that one and gather them. That every chip
/// then has what chip 0's node is, is the text's own check.
// verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
#[verifier::opaque]
pub open spec fn chosen_for_all(
    d: DeploymentData,
    w: ProgramWire,
    l: LaunchData,
    c: ContractData,
    made: Seq<Chips>,
    n: int,
) -> bool {
    &&& c.body@[n].op < d.policy.ops@.len() && chooses_for_all(
        d.policy.ops@[c.body@[n].op as int].id@,
    )
    &&& node_on(w, l, c, made, n, 0)
}

/// `made` says of node `n` which chips can have it: those that have all it is made of; or all,
/// where they make it together, where chip 0 gives a token to all, and where each looks at its own
/// pages.
#[verifier::opaque]
pub open spec fn node_made(
    d: DeploymentData,
    f: FrameData,
    w: ProgramWire,
    l: LaunchData,
    c: ContractData,
    made: Seq<Chips>,
    n: int,
) -> bool {
    let mesh = w.mesh as int;
    &&& made[n].on@.len() == mesh
    &&& {
        ||| forall|k: int|
            0 <= k < mesh ==> #[trigger] made[n].on@[k] == node_on(w, l, c, made, n, k)
        ||| (joined(d, c, mesh, made, n) || token_for_all(d, w, l, c, n) || pages_for_all(
            d,
            f,
            w,
            l,
            c,
            made,
            n,
        ) || chosen_for_all(d, w, l, c, made, n)) && forall|k: int|
            0 <= k < mesh ==> #[trigger] made[n].on@[k]
    }
    &&& exists|k: int| 0 <= k < mesh && #[trigger] made[n].on@[k]
}

/// Result `r` lies where output `o` is made: every chip that has it can have the output's source.
#[verifier::opaque]
pub open spec fn comes_out(
    w: ProgramWire,
    l: LaunchData,
    c: ContractData,
    made: Seq<Chips>,
    o: OutputData,
    r: int,
) -> bool {
    let source = match o.source {
        OperandData::Carry { body, .. } => OperandData::Body(body),
        x => x,
    };
    forall|u: int, k: int|
        #![trigger o.view.write_units@[u], lies_on(w.gives@[r].array.place, k)]
        0 <= u < o.view.write_units@.len() && slot_in(
            l,
            slot_of_result(w, r),
            o.view.write_units@[u].buffer.0,
        ) && 0 <= k < w.mesh && lies_on(w.gives@[r].array.place, k) ==> operand_on(
            w,
            l,
            c,
            made,
            source,
            k,
        )
}

/// The chip of an array is one of the mesh.
// verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
pub open spec fn in_mesh(place: ProgramPlaceWire, mesh: u32) -> bool {
    place matches ProgramPlaceWire::OnChip(chip) ==> chip < mesh
}

/// `made` says of every node which chips can have it, and every result lies where its value is
/// made.
#[verifier::opaque]
pub open spec fn made_and_given(
    d: DeploymentData,
    f: FrameData,
    w: ProgramWire,
    l: LaunchData,
    c: ContractData,
    made: Seq<Chips>,
) -> bool {
    &&& made.len() == c.body@.len()
    &&& forall|n: int| 0 <= n < c.body@.len() ==> #[trigger] node_made(d, f, w, l, c, made, n)
    &&& forall|o: int, r: int|
        #![trigger c.outputs@[o], w.gives@[r]]
        0 <= o < c.outputs@.len() && 0 <= r < w.gives@.len() ==> comes_out(
            w,
            l,
            c,
            made,
            c.outputs@[o],
            r,
        )
}

/// **Every value of the contract is made on a chip that has all it is made of, or by all chips
/// together from their own parts, and comes out where it is made.**
#[verifier::opaque]
pub open spec fn on_their_chips(
    d: DeploymentData,
    f: FrameData,
    w: ProgramWire,
    l: LaunchData,
    c: ContractData,
) -> bool {
    &&& forall|i: int|
        0 <= i < w.takes@.len() ==> in_mesh((#[trigger] w.takes@[i]).array.place, w.mesh)
    &&& forall|r: int|
        0 <= r < w.gives@.len() ==> in_mesh((#[trigger] w.gives@[r]).array.place, w.mesh)
    &&& exists|made: Seq<Chips>| #[trigger] made_and_given(d, f, w, l, c, made)
}

// ---------------------------------------------------------------- Decided
/// `lies_on`, decided.
fn is_on(place: ProgramPlaceWire, k: u32) -> (r: bool)
    ensures
        r == lies_on(place, k as int),
{
    match place {
        ProgramPlaceWire::OnChip(chip) => k == chip,
        _ => true,
    }
}

/// `names_word`, decided.
fn is_word_of(a: &AffineData, b: u64) -> (r: bool)
    ensures
        r == names_word(*a, b),
{
    proof {
        reveal(names_word);
    }
    let mut j: usize = 0;
    while j < a.words.len()
        invariant
            j <= a.words@.len(),
            forall|i: int| 0 <= i < j ==> (#[trigger] a.words@[i]).1.buffer.0 != b,
        decreases a.words@.len() - j,
    {
        proof {
            reveal(names_word);
        }
        if a.words[j].1.buffer.0 == b {
            return true;
        }
        j += 1;
    }
    false
}

/// `reads_from`, decided.
pub(crate) fn is_read_from(v: &ViewData, b: u64) -> (r: bool)
    ensures
        r == reads_from(*v, b),
{
    proof {
        reveal(names_word);
        reveal(reads_from);
    }
    let mut j: usize = 0;
    while j < v.cells.len()
        invariant
            j <= v.cells@.len(),
            forall|i: int|
                0 <= i < j ==> (#[trigger] v.cells@[i]).buffer.0 != b && !names_word(
                    v.cells@[i].offset,
                    b,
                ),
        decreases v.cells@.len() - j,
    {
        proof {
            reveal(names_word);
            reveal(reads_from);
        }
        if v.cells[j].buffer.0 == b || is_word_of(&v.cells[j].offset, b) {
            assert(v.cells@[j as int].buffer.0 == b || names_word(v.cells@[j as int].offset, b));
            return true;
        }
        j += 1;
    }
    let mut j: usize = 0;
    while j < v.guards.len()
        invariant
            j <= v.guards@.len(),
            forall|i: int| 0 <= i < j ==> !names_word(#[trigger] v.guards@[i], b),
        decreases v.guards@.len() - j,
    {
        proof {
            reveal(names_word);
            reveal(reads_from);
        }
        if is_word_of(&v.guards[j], b) {
            assert(names_word(v.guards@[j as int], b));
            return true;
        }
        j += 1;
    }
    false
}

/// `read_by`, decided.
pub(crate) fn is_read_by(l: &LaunchData, nth: u32, v: &ViewData) -> (r: bool)
    ensures
        r == read_by(*l, nth as int, *v),
{
    proof {
        reveal(read_by);
    }
    if nth as usize >= l.args.len() {
        return false;
    }
    match &l.args[nth as usize] {
        ArgData::Ptr { buffer, .. } => {
            let b = buffer.0;
            assert(slot_in(*l, nth as int, b));
            assert(forall|x: u64| #[trigger] slot_in(*l, nth as int, x) ==> x == b);
            is_read_from(v, b)
        },
        _ => false,
    }
}

/// `by` has under each buffer the arguments of the program that lie in it.
#[verifier::opaque]
spec fn by_buffer(w: ProgramWire, l: LaunchData, by: Groups) -> bool {
    forall|b: u64, i: int| #[trigger]
        by.has(b as int, i) <==> 0 <= i < w.takes@.len() && slot_in(l, w.takes@[i].slot as int, b)
}

/// The arguments under their buffers, of which there are `many`. `None`: one lies in no buffer of
/// these.
fn list_by_buffer(w: &ProgramWire, l: &LaunchData, many: usize) -> (r: Option<Groups>)
    ensures
        r matches Some(by) ==> by_buffer(*w, *l, by),
{
    let mut pairs: Vec<(u64, usize)> = Vec::new();
    let mut i: usize = 0;
    proof {
        reveal(paired);
    }
    while i < w.takes.len()
        invariant
            i <= w.takes@.len(),
            forall|b: u64, n: int| #[trigger]
                paired(pairs@, b as int, n) <==> 0 <= n < i && slot_in(
                    *l,
                    w.takes@[n].slot as int,
                    b,
                ),
        decreases w.takes@.len() - i,
    {
        let nth = w.takes[i].slot;
        if (nth as usize) < l.args.len() {
            if let ArgData::Ptr { buffer, .. } = &l.args[nth as usize] {
                proof {
                    lemma_paired_with(pairs@, (buffer.0, i));
                }
                pairs.push((buffer.0, i));
            }
        }
        i += 1;
    }
    let by = group(&pairs, many)?;
    proof {
        reveal(by_buffer);
    }
    Some(by)
}

/// Takes the chips from `on` that lack one of the arrays of `list`.
fn keep_with(w: &ProgramWire, list: &[usize], on: &mut Vec<bool>)
    requires
        old(on)@.len() == w.mesh,
        forall|n: int| #[trigger] listed(list@, n) ==> 0 <= n < w.takes@.len(),
    ensures
        final(on)@.len() == w.mesh,
        forall|k: int|
            0 <= k < w.mesh ==> #[trigger] final(on)@[k] == (old(on)@[k] && forall|n: int|
             #[trigger]
                listed(list@, n) ==> lies_on(w.takes@[n].array.place, k)),
{
    let ghost was = on@;
    let mut j: usize = 0;
    while j < list.len()
        invariant
            j <= list@.len() && on@.len() == w.mesh && was.len() == w.mesh,
            forall|n: int| #[trigger] listed(list@, n) ==> 0 <= n < w.takes@.len(),
            forall|k: int|
                0 <= k < w.mesh ==> #[trigger] on@[k] == (was[k] && forall|x: int|
                    0 <= x < j ==> lies_on(w.takes@[#[trigger] list@[x] as int].array.place, k)),
        decreases list@.len() - j,
    {
        assert(listed(list@, list@[j as int] as int)) by {
            reveal(listed);
        }
        let place = w.takes[list[j]].array.place;
        let ghost before = on@;
        let mut k: u32 = 0;
        while k < w.mesh
            invariant
                k <= w.mesh && on@.len() == w.mesh && before.len() == w.mesh,
                forall|h: int| 0 <= h < k ==> #[trigger] on@[h] == (before[h] && lies_on(place, h)),
                forall|h: int| k <= h < w.mesh ==> #[trigger] on@[h] == before[h],
            decreases w.mesh - k,
        {
            if !is_on(place, k) {
                on.set(k as usize, false);
            }
            k += 1;
        }
        j += 1;
    }
    proof {
        assert forall|k: int| 0 <= k < w.mesh implies #[trigger] on@[k] == (was[k] && forall|n: int|
         #[trigger]
            listed(list@, n) ==> lies_on(w.takes@[n].array.place, k)) by {
            lemma_all_listed(*w, list@, k);
        }
    }
}

/// The arrays of a list lie on chip `k`, by their places in the list and by their numbers.
proof fn lemma_all_listed(w: ProgramWire, list: Seq<usize>, k: int)
    ensures
        (forall|x: int|
            0 <= x < list.len() ==> lies_on(w.takes@[#[trigger] list[x] as int].array.place, k))
            <==> forall|n: int| #[trigger] listed(list, n) ==> lies_on(w.takes@[n].array.place, k),
{
    if forall|x: int|
        0 <= x < list.len() ==> lies_on(w.takes@[#[trigger] list[x] as int].array.place, k) {
        assert forall|n: int| #[trigger] listed(list, n) implies lies_on(
            w.takes@[n].array.place,
            k,
        ) by {
            let x = lemma_where_listed(list, n);
            assert(lies_on(w.takes@[list[x] as int].array.place, k));
        }
    }
    if forall|n: int| #[trigger] listed(list, n) ==> lies_on(w.takes@[n].array.place, k) {
        assert forall|x: int| 0 <= x < list.len() implies lies_on(
            w.takes@[#[trigger] list[x] as int].array.place,
            k,
        ) by {
            assert(listed(list, list[x] as int)) by {
                reveal(listed);
            }
        }
    }
}

/// Which chips have every array that view `v` reads.
fn chips_of_view(w: &ProgramWire, l: &LaunchData, v: &ViewData, by: &Groups) -> (r: Chips)
    requires
        by_buffer(*w, *l, *by),
    ensures
        r.on@.len() == w.mesh,
        forall|k: int| 0 <= k < w.mesh ==> #[trigger] r.on@[k] == view_on(*w, *l, *v, k),
{
    let bs = buffers_read(v);
    let mut on = every_chip(w.mesh).on;
    let mut j: usize = 0;
    while j < bs.len()
        invariant
            j <= bs@.len() && on@.len() == w.mesh,
            by_buffer(*w, *l, *by),
            forall|k: int|
                0 <= k < w.mesh ==> #[trigger] on@[k] == forall|x: int, n: int|
                    0 <= x < j && #[trigger] by.has(bs@[x] as int, n) ==> lies_on(
                        w.takes@[n].array.place,
                        k,
                    ),
        decreases bs@.len() - j,
    {
        let ghost was = on@;
        proof {
            reveal(by_buffer);
        }
        if let Some(list) = by.of(bs[j]) {
            keep_with(w, list, &mut on);
        }
        proof {
            assert forall|k: int| 0 <= k < w.mesh implies #[trigger] on@[k] == forall|
                x: int,
                n: int,
            |
                0 <= x < j + 1 && #[trigger] by.has(bs@[x] as int, n) ==> lies_on(
                    w.takes@[n].array.place,
                    k,
                ) by {
                assert(was[k] == forall|x: int, n: int|
                    0 <= x < j && #[trigger] by.has(bs@[x] as int, n) ==> lies_on(
                        w.takes@[n].array.place,
                        k,
                    ));
                assert(on@[k] == (was[k] && forall|n: int| #[trigger]
                    by.has(bs@[j as int] as int, n) ==> lies_on(w.takes@[n].array.place, k)));
            }
        }
        j += 1;
    }
    proof {
        assert forall|k: int| 0 <= k < w.mesh implies #[trigger] on@[k] == view_on(
            *w,
            *l,
            *v,
            k,
        ) by {
            lemma_view_on(*w, *l, *v, *by, bs@, k);
        }
    }
    Chips { on }
}

/// What the lists say of a view's arrays, in the words of `view_on`.
proof fn lemma_view_on(w: ProgramWire, l: LaunchData, v: ViewData, by: Groups, bs: Seq<u64>, k: int)
    requires
        by_buffer(w, l, by),
        forall|b: u64| #[trigger] bs.contains(b) <==> reads_from(v, b),
    ensures
        view_on(w, l, v, k) == forall|x: int, n: int|
            0 <= x < bs.len() && #[trigger] by.has(bs[x] as int, n) ==> lies_on(
                w.takes@[n].array.place,
                k,
            ),
{
    reveal(by_buffer);
    reveal(view_on);
    reveal(read_by);
    if view_on(w, l, v, k) {
        assert forall|x: int, n: int|
            0 <= x < bs.len() && #[trigger] by.has(bs[x] as int, n) implies lies_on(
            w.takes@[n].array.place,
            k,
        ) by {
            assert(bs.contains(bs[x]));
            assert(slot_in(l, w.takes@[n].slot as int, bs[x]) && reads_from(v, bs[x]));
            assert(read_by(l, w.takes@[n].slot as int, v));
        }
    }
    if forall|x: int, n: int|
        0 <= x < bs.len() && #[trigger] by.has(bs[x] as int, n) ==> lies_on(
            w.takes@[n].array.place,
            k,
        ) {
        assert forall|i: int|
            0 <= i < w.takes@.len() && read_by(
                l,
                (#[trigger] w.takes@[i]).slot as int,
                v,
            ) implies lies_on(w.takes@[i].array.place, k) by {
            let b = choose|b: u64| #[trigger]
                slot_in(l, w.takes@[i].slot as int, b) && reads_from(v, b);
            assert(bs.contains(b));
            let x = choose|x: int| 0 <= x < bs.len() && bs[x] == b;
            assert(by.has(bs[x] as int, i));
        }
    }
}

/// Port `q` is port `p` or another copy of it.
spec fn copy_of(c: ContractData, p: int, q: int) -> bool {
    0 <= q < c.inputs@.len() && (q == p || c.inputs@[q].mirror == Some(p as u64))
}

/// Where none of the copies of port `p` is on chip `k`, the port is not.
proof fn lemma_no_copy_on(
    w: ProgramWire,
    l: LaunchData,
    c: ContractData,
    copies: Seq<usize>,
    p: int,
    k: int,
)
    requires
        forall|q: int| #[trigger] copy_of(c, p, q) ==> listed(copies, q),
        forall|i: int|
            0 <= i < copies.len() ==> !view_on(
                w,
                l,
                c.inputs@[#[trigger] copies[i] as int].view,
                k,
            ),
    ensures
        !port_on(w, l, c, p, k),
{
    reveal(view_on);
    reveal(port_on);
    reveal(listed);
    if port_on(w, l, c, p, k) {
        let q = choose|q: int|
            0 <= q < c.inputs@.len() && (q == p || c.inputs@[q].mirror == Some(p as u64))
                && view_on(w, l, (#[trigger] c.inputs@[q]).view, k);
        assert(copy_of(c, p, q));
        let i = choose|i: int| 0 <= i < copies.len() && #[trigger] copies[i] == q;
        assert(!view_on(w, l, c.inputs@[copies[i] as int].view, k));
    }
}

/// `by` has under each port the port itself and the other copies of it.
#[verifier::opaque]
spec fn by_copies(c: ContractData, by: Groups) -> bool {
    &&& by.keys() == c.inputs@.len()
    &&& forall|p: int, q: int|
        0 <= p < c.inputs@.len() ==> (#[trigger] by.has(p, q) <==> copy_of(c, p, q))
}

/// Each port under itself, and under the port that it is a copy of.
fn list_by_copies(c: &ContractData) -> (r: Option<Groups>)
    ensures
        r matches Some(by) ==> by_copies(*c, by),
{
    let mut pairs: Vec<(u64, usize)> = Vec::new();
    let mut q: usize = 0;
    proof {
        reveal(paired);
    }
    while q < c.inputs.len()
        invariant
            q <= c.inputs@.len(),
            forall|p: int, n: int|
                0 <= p < c.inputs@.len() ==> (#[trigger] paired(pairs@, p, n) <==> n < q && copy_of(
                    *c,
                    p,
                    n,
                )),
        decreases c.inputs@.len() - q,
    {
        proof {
            lemma_paired_with(pairs@, (q as u64, q));
        }
        pairs.push((q as u64, q));
        if let Some(of) = c.inputs[q].mirror {
            proof {
                lemma_paired_with(pairs@, (of, q));
            }
            pairs.push((of, q));
        }
        q += 1;
    }
    let by = group(&pairs, c.inputs.len())?;
    proof {
        reveal(by_copies);
    }
    Some(by)
}

/// `own` says of each port alone which chips have its numbers.
#[verifier::opaque]
spec fn alone(w: ProgramWire, l: LaunchData, c: ContractData, own: Seq<Chips>) -> bool {
    &&& own.len() == c.inputs@.len()
    &&& forall|q: int, k: int|
        #![trigger own[q].on@[k]]
        0 <= q < own.len() && 0 <= k < w.mesh ==> own[q].on@[k] == view_on(
            w,
            l,
            c.inputs@[q].view,
            k,
        )
    &&& forall|q: int| 0 <= q < own.len() ==> (#[trigger] own[q]).on@.len() == w.mesh
}

/// Whether chip `k` has the numbers of one of `copies`, which are the copies of port `p`.
fn is_port_on(
    w: &ProgramWire,
    l: &LaunchData,
    c: &ContractData,
    own: &Vec<Chips>,
    copies: &[usize],
    p: usize,
    k: usize,
) -> (r: bool)
    requires
        p < c.inputs@.len() && k < w.mesh,
        alone(*w, *l, *c, own@),
        forall|j: int|
            0 <= j < copies@.len() ==> copy_of(*c, p as int, #[trigger] copies@[j] as int),
        forall|q: int| #[trigger] copy_of(*c, p as int, q) ==> listed(copies@, q),
    ensures
        r == port_on(*w, *l, *c, p as int, k as int),
{
    proof {
        reveal(view_on);
        reveal(port_on);
    }
    let mut j: usize = 0;
    while j < copies.len()
        invariant
            j <= copies@.len(),
            p < c.inputs@.len() && k < w.mesh,
            alone(*w, *l, *c, own@),
            forall|i: int|
                0 <= i < copies@.len() ==> copy_of(*c, p as int, #[trigger] copies@[i] as int),
            forall|i: int|
                0 <= i < j ==> !view_on(
                    *w,
                    *l,
                    c.inputs@[#[trigger] copies@[i] as int].view,
                    k as int,
                ),
        decreases copies@.len() - j,
    {
        proof {
            reveal(view_on);
            reveal(port_on);
        }
        let q = copies[j];
        assert(copy_of(*c, p as int, q as int));
        proof {
            reveal(alone);
            assert(own@[q as int].on@.len() == w.mesh);
        }
        if own[q].on[k] {
            assert(view_on(*w, *l, c.inputs@[q as int].view, k as int));
            return true;
        }
        j += 1;
    }
    proof {
        lemma_no_copy_on(*w, *l, *c, copies@, p as int, k as int);
    }
    false
}

/// Which chips have the numbers of port `p`.
fn chips_of_port(
    w: &ProgramWire,
    l: &LaunchData,
    c: &ContractData,
    own: &Vec<Chips>,
    by: &Groups,
    p: usize,
) -> (r: Chips)
    requires
        p < c.inputs@.len(),
        alone(*w, *l, *c, own@),
        by_copies(*c, *by),
    ensures
        r.on@.len() == w.mesh,
        forall|k: int| 0 <= k < w.mesh ==> #[trigger] r.on@[k] == port_on(*w, *l, *c, p as int, k),
{
    proof {
        reveal(port_on);
    }
    proof {
        reveal(by_copies);
    }
    let Some(copies) = by.of(p as u64) else {
        assert(copy_of(*c, p as int, p as int));
        assert(by.has(p as int, p as int));
        return Chips { on: Vec::new() };
    };
    proof {
        assert forall|j: int| 0 <= j < copies@.len() implies copy_of(
            *c,
            p as int,
            #[trigger] copies@[j] as int,
        ) by {
            reveal(listed);
            assert(listed(copies@, copies@[j] as int));
        }
    }
    let mut on: Vec<bool> = Vec::new();
    while on.len() < w.mesh as usize
        invariant
            on@.len() <= w.mesh,
            p < c.inputs@.len(),
            alone(*w, *l, *c, own@),
            forall|j: int|
                0 <= j < copies@.len() ==> copy_of(*c, p as int, #[trigger] copies@[j] as int),
            forall|q: int| #[trigger] copy_of(*c, p as int, q) ==> listed(copies@, q),
            forall|k: int|
                0 <= k < on@.len() ==> #[trigger] on@[k] == port_on(*w, *l, *c, p as int, k),
        decreases w.mesh - on@.len(),
    {
        let is = is_port_on(w, l, c, own, copies, p, on.len());
        on.push(is);
    }
    Chips { on }
}

/// Which chips have the numbers of each port.
fn chips_of_ports(
    w: &ProgramWire,
    l: &LaunchData,
    c: &ContractData,
    by: &Groups,
    copies: &Groups,
) -> (r: Vec<Chips>)
    requires
        by_buffer(*w, *l, *by),
        by_copies(*c, *copies),
    ensures
        ports_are(*w, *l, *c, r@),
{
    proof {
        reveal(view_on);
        reveal(port_on);
    }
    let mut own: Vec<Chips> = Vec::new();
    while own.len() < c.inputs.len()
        invariant
            own@.len() <= c.inputs@.len(),
            by_buffer(*w, *l, *by),
            forall|q: int| 0 <= q < own@.len() ==> (#[trigger] own@[q]).on@.len() == w.mesh,
            forall|q: int, k: int|
                #![trigger own@[q].on@[k]]
                0 <= q < own@.len() && 0 <= k < w.mesh ==> own@[q].on@[k] == view_on(
                    *w,
                    *l,
                    c.inputs@[q].view,
                    k,
                ),
        decreases c.inputs@.len() - own@.len(),
    {
        let one = chips_of_view(w, l, &c.inputs[own.len()].view, by);
        own.push(one);
    }
    proof {
        reveal(alone);
    }
    let mut all: Vec<Chips> = Vec::new();
    while all.len() < c.inputs.len()
        invariant
            all@.len() <= c.inputs@.len(),
            alone(*w, *l, *c, own@),
            by_copies(*c, *copies),
            forall|p: int| 0 <= p < all@.len() ==> (#[trigger] all@[p]).on@.len() == w.mesh,
            forall|p: int, k: int|
                #![trigger all@[p].on@[k]]
                0 <= p < all@.len() && 0 <= k < w.mesh ==> all@[p].on@[k] == port_on(
                    *w,
                    *l,
                    *c,
                    p,
                    k,
                ),
        decreases c.inputs@.len() - all@.len(),
    {
        let one = chips_of_port(w, l, c, &own, copies, all.len());
        all.push(one);
    }
    proof {
        reveal(ports_are);
        assert forall|p: int, k: int|
            #![trigger all@[p].on@[k]]
            0 <= p < all@.len() && 0 <= k < w.mesh implies all@[p].on@.len() == w.mesh
            && all@[p].on@[k] == port_on(*w, *l, *c, p, k) by {
            assert(all@[p].on@.len() == w.mesh);
        }
    }
    all
}

/// The chips of the ports are `ports`.
#[verifier::opaque]
spec fn ports_are(w: ProgramWire, l: LaunchData, c: ContractData, ports: Seq<Chips>) -> bool {
    &&& ports.len() == c.inputs@.len()
    &&& forall|p: int, k: int|
        #![trigger ports[p].on@[k]]
        0 <= p < ports.len() && 0 <= k < w.mesh ==> ports[p].on@.len() == w.mesh && ports[p].on@[k]
            == port_on(w, l, c, p, k)
}

/// The nodes made so far have an answer for each chip.
spec fn full(w: ProgramWire, made: Seq<Chips>) -> bool {
    forall|n: int| 0 <= n < made.len() ==> (#[trigger] made[n]).on@.len() == w.mesh
}

/// What is known of the ports: which chips have each, and of which every number lies in the page
/// that its table's word names.
struct Ports {
    /// The chips of each.
    chips: Vec<Chips>,
    /// Whether the numbers of each lie in their pages, by the plan's own limits.
    paged: Vec<bool>,
    /// The plan's memory.
    frame: Ghost<FrameData>,
}

impl Ports {
    /// The two lists say what they are said to.
    spec fn right(&self, w: ProgramWire, l: LaunchData, c: ContractData) -> bool {
        &&& ports_are(w, l, c, self.chips@)
        &&& self.paged@.len() == c.inputs@.len()
        &&& forall|p: int|
            0 <= p < c.inputs@.len() && #[trigger] self.paged@[p] ==> rows_paged(
                self.frame@,
                c.inputs@[p].view,
            )
    }
}

/// What is known of the ports of `c`, whose plan has the memory `f`. `lists`: the arrays by the
/// buffer that they lie in, and the ports by the one that they are copies of.
fn look_at_ports(
    f: &FrameData,
    w: &ProgramWire,
    l: &LaunchData,
    c: &ContractData,
    lists: (&Groups, &Groups),
) -> (r: Ports)
    requires
        by_buffer(*w, *l, *lists.0),
        by_copies(*c, *lists.1),
    ensures
        r.right(*w, *l, *c) && r.frame@ == *f,
{
    let mut paged: Vec<bool> = Vec::new();
    while paged.len() < c.inputs.len()
        invariant
            paged@.len() <= c.inputs@.len(),
            forall|p: int|
                0 <= p < paged@.len() && #[trigger] paged@[p] ==> rows_paged(*f, c.inputs@[p].view),
        decreases c.inputs@.len() - paged@.len(),
    {
        paged.push(has_rows_paged(f, &c.inputs[paged.len()].view));
    }
    Ports { chips: chips_of_ports(w, l, c, lists.0, lists.1), paged, frame: Ghost(*f) }
}

/// `operand_on`, decided by the ports and the nodes before.
fn is_operand_on(
    w: &ProgramWire,
    l: &LaunchData,
    c: &ContractData,
    ports: &Vec<Chips>,
    made: &Vec<Chips>,
    x: &OperandData,
    k: u32,
) -> (r: bool)
    requires
        ports_are(*w, *l, *c, ports@),
        full(*w, made@),
        k < w.mesh,
    ensures
        r == operand_on(*w, *l, *c, made@, *x, k as int),
{
    proof {
        reveal(port_on);
    }
    proof {
        reveal(ports_are);
    }
    match x {
        OperandData::Input(p) | OperandData::Carry { init: p, .. } => {
            if *p >= ports.len() as u64 {
                return false;
            }
            assert(ports@[*p as int].on@[k as int] == port_on(*w, *l, *c, *p as int, k as int));
            ports[*p as usize].on[k as usize]
        },
        OperandData::Body(b) => *b < made.len() as u64 && made[*b as usize].on[k as usize],
        OperandData::Extended { init, body, .. } => {
            if *init >= ports.len() as u64 {
                return false;
            }
            assert(ports@[*init as int].on@[k as int] == port_on(
                *w,
                *l,
                *c,
                *init as int,
                k as int,
            ));
            ports[*init as usize].on[k as usize] && *body < made.len() as u64
                && made[*body as usize].on[k as usize]
        },
    }
}

/// The chips of operand `x` ask for no node from `n` on. A carry operand may name any node, since
/// its chips are those of its port.
spec fn reads_before(x: OperandData, n: int) -> bool {
    match x {
        OperandData::Body(b) => b < n,
        OperandData::Extended { body, .. } => body < n,
        OperandData::Input(_) | OperandData::Carry { .. } => true,
    }
}

/// `reads_before`, decided.
fn is_reading_before(x: &OperandData, n: usize) -> (r: bool)
    ensures
        r == reads_before(*x, n as int),
{
    match x {
        OperandData::Body(b) => *b < n as u64,
        OperandData::Extended { body, .. } => *body < n as u64,
        OperandData::Input(_) | OperandData::Carry { .. } => true,
    }
}

/// Node `n` reads no node that is not made yet, so nodes made later change nothing for it.
spec fn reads_back(c: ContractData, n: int) -> bool {
    forall|j: int|
        0 <= j < c.body@[n].args@.len() ==> reads_before(#[trigger] c.body@[n].args@[j], n)
}

/// `reads_back`, decided.
fn is_reading_back(c: &ContractData, n: usize) -> (r: bool)
    requires
        n < c.body@.len(),
    ensures
        r == reads_back(*c, n as int),
{
    let args = &c.body[n].args;
    let mut j: usize = 0;
    while j < args.len()
        invariant
            n < c.body@.len() && args == &c.body@[n as int].args,
            j <= args@.len(),
            forall|i: int| 0 <= i < j ==> reads_before(#[trigger] args@[i], n as int),
        decreases args@.len() - j,
    {
        if !is_reading_before(&args[j], n) {
            assert(!reads_before(c.body@[n as int].args@[j as int], n as int));
            return false;
        }
        j += 1;
    }
    true
}

/// `joined`, decided.
fn is_joined(
    d: &DeploymentData,
    w: &ProgramWire,
    c: &ContractData,
    made: &Vec<Chips>,
    n: usize,
) -> (r: bool)
    requires
        n < c.body@.len() && made@.len() == n,
        full(*w, made@),
    ensures
        r ==> joined(*d, *c, w.mesh as int, made@, n as int),
{
    proof {
        reveal(joined);
    }
    let node = &c.body[n];
    if node.op >= d.policy.ops.len() as u64 {
        return false;
    }
    let id = d.policy.ops[node.op as usize].id.as_str();
    if !(same_text(id, "coral/add") || same_text(id, "coral/concat") || same_text(
        id,
        "coral/choice-by-scores",
    )) {
        return false;
    }
    let args = &node.args;
    if args.len() > u32::MAX as usize {
        return false;
    }
    let mesh = w.mesh as u64;
    let mut r: usize = 0;
    while r < args.len()
        invariant
            r <= args@.len() <= u32::MAX,
            mesh == w.mesh,
            made@.len() == n,
            full(*w, made@),
            forall|i: int|
                0 <= i < r ==> ((#[trigger] args@[i]) matches OperandData::Body(b) && b < n && b
                    < made@.len() && forall|k: int|
                    0 <= k < mesh ==> #[trigger] made@[b as int].on@[k] == (k * args@.len() / (
                    mesh as int) == i)),
        decreases args@.len() - r,
    {
        let OperandData::Body(b) = &args[r] else {
            return false;
        };
        if *b >= n as u64 {
            return false;
        }
        let own = &made[*b as usize];
        let mut k: u64 = 0;
        while k < mesh
            invariant
                k <= mesh <= u32::MAX,
                args@.len() <= u32::MAX,
                own.on@.len() == mesh,
                forall|j: int|
                    0 <= j < k ==> #[trigger] own.on@[j] == (j * args@.len() / (mesh as int) == r),
            decreases mesh - k,
        {
            proof {
                lemma_mul_upper_bound(
                    k as int,
                    u32::MAX as int,
                    args@.len() as int,
                    u32::MAX as int,
                );
            }
            let part = k * args.len() as u64 / mesh;
            if own.on[k as usize] != (part == r as u64) {
                return false;
            }
            k += 1;
        }
        r += 1;
    }
    true
}

/// What an attention over dealt pages takes is on the same chips when later nodes are there too.
proof fn lemma_pages_later(
    d: DeploymentData,
    f: FrameData,
    w: ProgramWire,
    l: LaunchData,
    c: ContractData,
    made: Seq<Chips>,
    more: Seq<Chips>,
    n: int,
)
    requires
        0 <= n < c.body@.len() && n <= made.len() <= more.len(),
        forall|i: int| 0 <= i < made.len() ==> #[trigger] more[i] == made[i],
        reads_back(c, n),
        pages_for_all(d, f, w, l, c, made, n),
    ensures
        pages_for_all(d, f, w, l, c, more, n),
{
    reveal(pages_for_all);
    let args = c.body@[n].args@;
    let id = d.policy.ops@[c.body@[n].op as int].id@;
    let many = args.len() as int;
    assert forall|j: int, k: int|
        #![trigger operand_on(w, l, c, more, args[j], k)]
        0 <= j < many && 0 <= k < w.mesh && !takes_dealt(id, many, j) implies operand_on(
        w,
        l,
        c,
        more,
        args[j],
        k,
    ) by {
        assert(reads_before(args[j], n));
        assert(operand_on(w, l, c, made, args[j], k));
    }
    assert forall|j: int| 0 <= j < many && takes_dealt(id, many, j) implies from_all(
        f,
        w,
        l,
        c,
        more,
        #[trigger] args[j],
    ) by {
        reveal(from_all);
        assert(reads_before(args[j], n));
        assert(from_all(f, w, l, c, made, args[j]));
    }
}

/// What chip 0 chooses from is on chip 0 when later nodes are there too.
proof fn lemma_chosen_later(
    d: DeploymentData,
    w: ProgramWire,
    l: LaunchData,
    c: ContractData,
    made: Seq<Chips>,
    more: Seq<Chips>,
    n: int,
)
    requires
        0 <= n < c.body@.len() && n <= made.len() <= more.len(),
        forall|i: int| 0 <= i < made.len() ==> #[trigger] more[i] == made[i],
        reads_back(c, n),
        chosen_for_all(d, w, l, c, made, n),
    ensures
        chosen_for_all(d, w, l, c, more, n),
{
    reveal(chosen_for_all);
    reveal(node_on);
    let args = c.body@[n].args@;
    assert forall|j: int| 0 <= j < args.len() implies operand_on(
        w,
        l,
        c,
        more,
        #[trigger] args[j],
        0,
    ) by {
        assert(reads_before(args[j], n));
        assert(operand_on(w, l, c, made, args[j], 0));
    }
}

/// A node over earlier nodes has the same chips when later nodes are there too.
proof fn lemma_later(
    d: DeploymentData,
    f: FrameData,
    w: ProgramWire,
    l: LaunchData,
    c: ContractData,
    made: Seq<Chips>,
    more: Seq<Chips>,
    n: int,
)
    requires
        0 <= n < made.len() <= more.len() && made.len() <= c.body@.len(),
        more.take(made.len() as int) =~= made,
        reads_back(c, n),
        node_made(d, f, w, l, c, made, n),
    ensures
        node_made(d, f, w, l, c, more, n),
{
    reveal(node_on);
    reveal(joined);
    reveal(node_made);
    assert forall|i: int| 0 <= i < made.len() implies #[trigger] more[i] == made[i] by {
        assert(more.take(made.len() as int)[i] == more[i]);
    }
    let args = c.body@[n].args@;
    assert forall|k: int| 0 <= k < w.mesh implies node_on(w, l, c, more, n, k) == node_on(
        w,
        l,
        c,
        made,
        n,
        k,
    ) by {
        assert forall|j: int| 0 <= j < args.len() implies operand_on(
            w,
            l,
            c,
            more,
            #[trigger] args[j],
            k,
        ) == operand_on(w, l, c, made, args[j], k) by {
            assert(reads_before(args[j], n));
        }
        if node_on(w, l, c, made, n, k) {
            assert forall|j: int| 0 <= j < args.len() implies operand_on(
                w,
                l,
                c,
                more,
                #[trigger] args[j],
                k,
            ) by {
                assert(operand_on(w, l, c, made, args[j], k));
            }
        }
        if node_on(w, l, c, more, n, k) {
            assert forall|j: int| 0 <= j < args.len() implies operand_on(
                w,
                l,
                c,
                made,
                #[trigger] args[j],
                k,
            ) by {
                assert(operand_on(w, l, c, more, args[j], k));
            }
        }
    }
    if joined(d, c, w.mesh as int, made, n) {
        assert(joined(d, c, w.mesh as int, more, n));
    }
    if pages_for_all(d, f, w, l, c, made, n) {
        lemma_pages_later(d, f, w, l, c, made, more, n);
    }
    if chosen_for_all(d, w, l, c, made, n) {
        lemma_chosen_later(d, w, l, c, made, more, n);
    }
    let k = choose|k: int| 0 <= k < w.mesh && #[trigger] made[n].on@[k];
    assert(more[n].on@[k]);
}

/// `holds_numbers`, decided.
fn is_holding_numbers(l: &LaunchData, nth: u32, v: &ViewData) -> (r: bool)
    ensures
        r == holds_numbers(*l, nth as int, *v),
{
    proof {
        reveal(holds_numbers);
    }
    let mut j: usize = 0;
    while j < v.cells.len()
        invariant
            j <= v.cells@.len(),
            forall|i: int|
                0 <= i < j ==> !slot_in(*l, nth as int, (#[trigger] v.cells@[i]).buffer.0),
        decreases v.cells@.len() - j,
    {
        if is_slot_in(l, nth, v.cells[j].buffer.0) {
            assert(slot_in(*l, nth as int, v.cells@[j as int].buffer.0));
            proof {
                reveal(holds_numbers);
            }
            return true;
        }
        j += 1;
    }
    false
}

/// `numbers_on_first`, soundly.
fn is_on_first(w: &ProgramWire, l: &LaunchData, v: &ViewData) -> (r: bool)
    ensures
        r ==> numbers_on_first(*w, *l, *v),
{
    let mut i: usize = 0;
    while i < w.takes.len()
        invariant
            i <= w.takes@.len(),
            forall|j: int|
                0 <= j < i && read_by(*l, (#[trigger] w.takes@[j]).slot as int, *v) ==> {
                    if holds_numbers(*l, w.takes@[j].slot as int, *v) {
                        w.takes@[j].array.place == ProgramPlaceWire::OnChip(0)
                    } else {
                        w.takes@[j].array.place is Whole
                    }
                },
        decreases w.takes@.len() - i,
    {
        let t = &w.takes[i];
        if is_read_by(l, t.slot, v) {
            let right = match t.array.place {
                ProgramPlaceWire::OnChip(chip) => chip == 0 && is_holding_numbers(l, t.slot, v),
                ProgramPlaceWire::Whole => !is_holding_numbers(l, t.slot, v),
                ProgramPlaceWire::Cut { .. } => false,
            };
            if !right {
                return false;
            }
        }
        i += 1;
    }
    proof {
        reveal(numbers_on_first);
    }
    true
}

/// `token_for_all`, soundly.
fn is_token_for_all(
    d: &DeploymentData,
    w: &ProgramWire,
    l: &LaunchData,
    c: &ContractData,
    ports: &Vec<Chips>,
    n: usize,
) -> (r: bool)
    requires
        ports_are(*w, *l, *c, ports@),
        n < c.body@.len(),
    ensures
        r ==> token_for_all(*d, *w, *l, *c, n as int),
{
    let node = &c.body[n];
    if node.op >= d.policy.ops.len() as u64 || !same_text(
        d.policy.ops[node.op as usize].id.as_str(),
        "coral/feed-word",
    ) || node.args.len() != 2 {
        return false;
    }
    let (OperandData::Input(leaf), OperandData::Input(p)) = (&node.args[0], &node.args[1]) else {
        return false;
    };
    let (leaf, p) = (*leaf, *p);
    proof {
        reveal(ports_are);
    }
    if leaf >= ports.len() as u64 || p >= c.inputs.len() as u64 || !is_on_first(
        w,
        l,
        &c.inputs[p as usize].view,
    ) {
        return false;
    }
    let at = leaf as usize;
    let mut k: u32 = 0;
    while k < w.mesh
        invariant
            k <= w.mesh,
            at == leaf && at < ports@.len(),
            ports_are(*w, *l, *c, ports@),
            forall|j: int| 0 <= j < k ==> #[trigger] port_on(*w, *l, *c, leaf as int, j),
        decreases w.mesh - k,
    {
        proof {
            reveal(ports_are);
            assert(ports@[at as int].on@[k as int] == port_on(*w, *l, *c, leaf as int, k as int));
            assert(ports@[at as int].on@.len() == w.mesh);
        }
        if !ports[at].on[k as usize] {
            return false;
        }
        k += 1;
    }
    proof {
        reveal(token_for_all);
    }
    true
}

/// `from_all`, soundly.
fn is_from_all(
    f: Ghost<FrameData>,
    paged: &Vec<bool>,
    w: &ProgramWire,
    l: &LaunchData,
    c: &ContractData,
    made: &Vec<Chips>,
    x: &OperandData,
) -> (r: bool)
    requires
        full(*w, made@),
        paged@.len() == c.inputs@.len(),
        forall|p: int|
            0 <= p < c.inputs@.len() && #[trigger] paged@[p] ==> rows_paged(f@, c.inputs@[p].view),
    ensures
        r ==> from_all(f@, *w, *l, *c, made@, *x),
{
    proof {
        reveal(from_all);
    }
    match x {
        OperandData::Input(p) => *p < c.inputs.len() as u64 && is_dealt(
            f,
            paged[*p as usize],
            w,
            l,
            &c.inputs[*p as usize].view,
        ),
        OperandData::Extended { init, body, .. } => {
            if *init >= c.inputs.len() as u64 || *body >= made.len() as u64 {
                return false;
            }
            let own = &made[*body as usize];
            let mut k: u32 = 0;
            while k < w.mesh
                invariant
                    k <= w.mesh && own.on@.len() == w.mesh,
                    forall|j: int| 0 <= j < k ==> #[trigger] own.on@[j],
                decreases w.mesh - k,
            {
                if !own.on[k as usize] {
                    return false;
                }
                k += 1;
            }
            is_dealt(f, paged[*init as usize], w, l, &c.inputs[*init as usize].view)
        },
        OperandData::Body(_) | OperandData::Carry { .. } => false,
    }
}

/// The operands of the operator `id`, of `many`, that `takes_dealt` names: from the first number up
/// to the second.
fn dealt_operands(id: &str, many: usize) -> (r: Option<(usize, usize)>)
    ensures
        r matches Some((from, to)) ==> from < to <= many && forall|j: int| #[trigger]
            takes_dealt(id@, many as int, j) <==> from <= j < to,
{
    if many == 5 && same_text(id, "coral/mla-attend-latent") {
        Some((3, 5))
    } else {
        None
    }
}

/// Whether every chip has operand `x`.
fn is_on_every_chip(
    w: &ProgramWire,
    l: &LaunchData,
    c: &ContractData,
    ports: &Vec<Chips>,
    made: &Vec<Chips>,
    x: &OperandData,
) -> (r: bool)
    requires
        ports_are(*w, *l, *c, ports@),
        full(*w, made@),
    ensures
        r ==> forall|k: int| 0 <= k < w.mesh ==> #[trigger] operand_on(*w, *l, *c, made@, *x, k),
{
    let mut k: u32 = 0;
    while k < w.mesh
        invariant
            k <= w.mesh,
            ports_are(*w, *l, *c, ports@),
            full(*w, made@),
            forall|h: int| 0 <= h < k ==> #[trigger] operand_on(*w, *l, *c, made@, *x, h),
        decreases w.mesh - k,
    {
        if !is_operand_on(w, l, c, ports, made, x, k) {
            return false;
        }
        k += 1;
    }
    true
}

/// `pages_for_all`, soundly.
fn is_pages_for_all(
    d: &DeploymentData,
    w: &ProgramWire,
    l: &LaunchData,
    c: &ContractData,
    ports: &Ports,
    made: &Vec<Chips>,
    n: usize,
) -> (r: bool)
    requires
        ports.right(*w, *l, *c),
        full(*w, made@),
        n < c.body@.len(),
    ensures
        r ==> pages_for_all(*d, ports.frame@, *w, *l, *c, made@, n as int),
{
    let node = &c.body[n];
    if node.op >= d.policy.ops.len() as u64 {
        return false;
    }
    let args = &node.args;
    let id = d.policy.ops[node.op as usize].id.as_str();
    let Some((from, to)) = dealt_operands(id, args.len()) else {
        return false;
    };
    let ghost many = args@.len() as int;
    let mut j: usize = 0;
    while j < args.len()
        invariant
            j <= args@.len() && many == args@.len(),
            ports.right(*w, *l, *c),
            full(*w, made@),
            forall|i: int| #[trigger] takes_dealt(id@, many, i) <==> from <= i < to,
            forall|i: int, k: int|
                #![trigger operand_on(*w, *l, *c, made@, args@[i], k)]
                0 <= i < j && 0 <= k < w.mesh && !takes_dealt(id@, many, i) ==> operand_on(
                    *w,
                    *l,
                    *c,
                    made@,
                    args@[i],
                    k,
                ),
            forall|i: int|
                0 <= i < j && takes_dealt(id@, many, i) ==> from_all(
                    ports.frame@,
                    *w,
                    *l,
                    *c,
                    made@,
                    #[trigger] args@[i],
                ),
        decreases args@.len() - j,
    {
        let right = if from <= j && j < to {
            is_from_all(ports.frame, &ports.paged, w, l, c, made, &args[j])
        } else {
            is_on_every_chip(w, l, c, &ports.chips, made, &args[j])
        };
        if !right {
            return false;
        }
        j += 1;
    }
    proof {
        assert(takes_dealt(id@, many, from as int));
        reveal(pages_for_all);
    }
    true
}

/// `chosen_for_all`, soundly.
fn is_chosen_for_all(
    d: &DeploymentData,
    w: &ProgramWire,
    l: &LaunchData,
    c: &ContractData,
    ports: &Vec<Chips>,
    made: &Vec<Chips>,
    n: usize,
) -> (r: bool)
    requires
        ports_are(*w, *l, *c, ports@),
        full(*w, made@),
        0 < w.mesh && n < c.body@.len(),
    ensures
        r ==> chosen_for_all(*d, *w, *l, *c, made@, n as int),
{
    let node = &c.body[n];
    if node.op >= d.policy.ops.len() as u64 || !same_text(
        d.policy.ops[node.op as usize].id.as_str(),
        "coral/routed-choice",
    ) {
        return false;
    }
    let args = &node.args;
    let mut j: usize = 0;
    while j < args.len()
        invariant
            j <= args@.len() && 0 < w.mesh,
            ports_are(*w, *l, *c, ports@),
            full(*w, made@),
            forall|i: int| 0 <= i < j ==> operand_on(*w, *l, *c, made@, #[trigger] args@[i], 0),
        decreases args@.len() - j,
    {
        if !is_operand_on(w, l, c, ports, made, &args[j], 0) {
            return false;
        }
        j += 1;
    }
    proof {
        reveal(chosen_for_all);
        reveal(node_on);
    }
    true
}

/// An answer of yes for each chip.
fn every_chip(mesh: u32) -> (r: Chips)
    ensures
        r.on@.len() == mesh,
        forall|j: int| 0 <= j < mesh ==> #[trigger] r.on@[j],
{
    let mut on: Vec<bool> = Vec::new();
    while on.len() < mesh as usize
        invariant
            on@.len() <= mesh,
            forall|j: int| 0 <= j < on@.len() ==> #[trigger] on@[j],
        decreases mesh - on@.len(),
    {
        on.push(true);
    }
    Chips { on }
}

/// The chips that can have node `n`. `None`: it is made of arrays on two chips, or of parts that
/// are not one from each chip in their order.
fn chips_of_node(
    d: &DeploymentData,
    w: &ProgramWire,
    l: &LaunchData,
    c: &ContractData,
    ports: &Ports,
    made: &Vec<Chips>,
    n: usize,
) -> (r: Option<Chips>)
    requires
        ports.right(*w, *l, *c),
        full(*w, made@),
        n < c.body@.len() && made@.len() == n,
        reads_back(*c, n as int),
    ensures
        r matches Some(x) ==> node_made(*d, ports.frame@, *w, *l, *c, made@.push(x), n as int),
{
    proof {
        reveal(node_on);
        reveal(joined);
        reveal(node_made);
    }
    if w.mesh > 0 && is_token_for_all(d, w, l, c, &ports.chips, n) {
        let x = every_chip(w.mesh);
        proof {
            let now = made@.push(x);
            assert(now[n as int] == x);
            assert(now[n as int].on@[0]);
        }
        return Some(x);
    }
    if w.mesh > 0 && is_pages_for_all(d, w, l, c, ports, made, n) {
        let x = every_chip(w.mesh);
        proof {
            let now = made@.push(x);
            assert(now[n as int] == x);
            lemma_pages_later(*d, ports.frame@, *w, *l, *c, made@, now, n as int);
            assert(now[n as int].on@[0]);
        }
        return Some(x);
    }
    if w.mesh > 0 && is_chosen_for_all(d, w, l, c, &ports.chips, made, n) {
        let x = every_chip(w.mesh);
        proof {
            let now = made@.push(x);
            assert(now[n as int] == x);
            lemma_chosen_later(*d, *w, *l, *c, made@, now, n as int);
            assert(now[n as int].on@[0]);
        }
        return Some(x);
    }
    let args = &c.body[n].args;
    let mut on: Vec<bool> = Vec::new();
    let mut some = false;
    let ghost mut at: int = 0;
    let mut k: u32 = 0;
    while k < w.mesh
        invariant
            k <= w.mesh,
            on@.len() == k,
            args@ == c.body@[n as int].args@,
            n < c.body@.len(),
            ports.right(*w, *l, *c),
            full(*w, made@),
            forall|j: int|
                0 <= j < k ==> #[trigger] on@[j] == node_on(*w, *l, *c, made@, n as int, j),
            some ==> 0 <= at < k && on@[at],
        decreases w.mesh - k,
    {
        proof {
            reveal(node_on);
            reveal(joined);
            reveal(node_made);
        }
        let mut all = true;
        let mut j: usize = 0;
        while j < args.len() && all
            invariant
                j <= args@.len(),
                k < w.mesh,
                args@ == c.body@[n as int].args@,
                ports.right(*w, *l, *c),
                full(*w, made@),
                all ==> forall|i: int|
                    0 <= i < j ==> operand_on(*w, *l, *c, made@, #[trigger] args@[i], k as int),
                !all ==> !node_on(*w, *l, *c, made@, n as int, k as int),
            decreases args@.len() - j,
        {
            proof {
                reveal(node_on);
                reveal(joined);
                reveal(node_made);
            }
            if !is_operand_on(w, l, c, &ports.chips, made, &args[j], k) {
                assert(!operand_on(*w, *l, *c, made@, c.body@[n as int].args@[j as int], k as int));
                all = false;
            }
            j += 1;
        }
        on.push(all);
        if all {
            some = true;
            proof {
                at = k as int;
            }
        }
        k += 1;
    }
    if !some {
        if w.mesh == 0 || !is_joined(d, w, c, made, n) {
            return None;
        }
        let x = every_chip(w.mesh);
        proof {
            let now = made@.push(x);
            assert(now[n as int] == x);
            assert(joined(*d, *c, w.mesh as int, now, n as int));
            assert(now[n as int].on@[0]);
        }
        return Some(x);
    }
    let x = Chips { on };
    proof {
        let now = made@.push(x);
        assert(now[n as int] == x);
        assert forall|j: int| 0 <= j < w.mesh implies #[trigger] now[n as int].on@[j] == node_on(
            *w,
            *l,
            *c,
            now,
            n as int,
            j,
        ) by {
            lemma_same_node(*w, *l, *c, made@, now, n as int, j);
        }
        assert(now[n as int].on@[at]);
    }
    Some(x)
}

/// One node more changes nothing for a node over earlier ones.
proof fn lemma_same_node(
    w: ProgramWire,
    l: LaunchData,
    c: ContractData,
    made: Seq<Chips>,
    now: Seq<Chips>,
    n: int,
    k: int,
)
    requires
        0 <= n < c.body@.len() && made.len() == n && now.len() == n + 1,
        forall|i: int| 0 <= i < n ==> #[trigger] now[i] == made[i],
        reads_back(c, n),
    ensures
        node_on(w, l, c, now, n, k) == node_on(w, l, c, made, n, k),
{
    reveal(node_on);
    let args = c.body@[n].args@;
    assert forall|j: int| 0 <= j < args.len() implies operand_on(
        w,
        l,
        c,
        now,
        #[trigger] args[j],
        k,
    ) == operand_on(w, l, c, made, args[j], k) by {
        assert(reads_before(args[j], n));
    }
    if node_on(w, l, c, made, n, k) {
        assert forall|j: int| 0 <= j < args.len() implies operand_on(
            w,
            l,
            c,
            now,
            #[trigger] args[j],
            k,
        ) by {
            assert(operand_on(w, l, c, made, args[j], k));
        }
    }
    if node_on(w, l, c, now, n, k) {
        assert forall|j: int| 0 <= j < args.len() implies operand_on(
            w,
            l,
            c,
            made,
            #[trigger] args[j],
            k,
        ) by {
            assert(operand_on(w, l, c, now, args[j], k));
        }
    }
}

/// `comes_out`, soundly.
fn check_comes_out(
    w: &ProgramWire,
    l: &LaunchData,
    c: &ContractData,
    ports: &Vec<Chips>,
    made: &Vec<Chips>,
    o: &OutputData,
    r: usize,
) -> (ok: bool)
    requires
        ports_are(*w, *l, *c, ports@),
        full(*w, made@),
        r < w.gives@.len(),
    ensures
        ok ==> comes_out(*w, *l, *c, made@, *o, r as int),
{
    proof {
        reveal(comes_out);
    }
    let slot = match w.gives[r].into {
        ProgramResultWire::Fresh(slot) => slot,
        ProgramResultWire::InPlace(argument) => {
            if argument as usize >= w.takes.len() {
                return false;
            }
            w.takes[argument as usize].slot
        },
    };
    let mut stored = false;
    let mut u: usize = 0;
    while u < o.view.write_units.len() && !stored
        invariant
            u <= o.view.write_units@.len(),
            !stored ==> forall|i: int|
                0 <= i < u ==> !slot_in(
                    *l,
                    slot as int,
                    (#[trigger] o.view.write_units@[i]).buffer.0,
                ),
        decreases o.view.write_units@.len() - u,
    {
        stored = is_slot_in(l, slot, o.view.write_units[u].buffer.0);
        u += 1;
    }
    if !stored {
        return true;
    }
    let mut k: u32 = 0;
    while k < w.mesh
        invariant
            k <= w.mesh,
            r < w.gives@.len(),
            ports_are(*w, *l, *c, ports@),
            full(*w, made@),
            forall|j: int|
                0 <= j < k && #[trigger] lies_on(w.gives@[r as int].array.place, j) ==> operand_on(
                    *w,
                    *l,
                    *c,
                    made@,
                    match o.source {
                        OperandData::Carry { body, .. } => OperandData::Body(body),
                        x => x,
                    },
                    j,
                ),
        decreases w.mesh - k,
    {
        if is_on(w.gives[r].array.place, k) {
            let on = match &o.source {
                OperandData::Carry { body: b, .. } | OperandData::Body(b) => {
                    *b < made.len() as u64 && made[*b as usize].on[k as usize]
                },
                OperandData::Input(_) | OperandData::Extended { .. } => {
                    is_operand_on(w, l, c, ports, made, &o.source, k)
                },
            };
            if !on {
                return false;
            }
        }
        k += 1;
    }
    true
}

/// `in_mesh`, decided.
fn is_in_mesh(place: ProgramPlaceWire, mesh: u32) -> (r: bool)
    ensures
        r == in_mesh(place, mesh),
{
    match place {
        ProgramPlaceWire::OnChip(chip) => chip < mesh,
        _ => true,
    }
}

/// The chips that can have each node.
fn chips_of_nodes(
    d: &DeploymentData,
    w: &ProgramWire,
    l: &LaunchData,
    c: &ContractData,
    ports: &Ports,
) -> (r: Option<Vec<Chips>>)
    requires
        ports.right(*w, *l, *c),
    ensures
        r matches Some(made) ==> full(*w, made@) && made@.len() == c.body@.len() && forall|n: int|
            0 <= n < made@.len() ==> #[trigger] node_made(*d, ports.frame@, *w, *l, *c, made@, n),
{
    proof {
        reveal(node_made);
    }
    let mut made: Vec<Chips> = Vec::new();
    while made.len() < c.body.len()
        invariant
            ports.right(*w, *l, *c),
            made@.len() <= c.body@.len(),
            full(*w, made@),
            forall|n: int| 0 <= n < made@.len() ==> #[trigger] reads_back(*c, n),
            forall|n: int|
                0 <= n < made@.len() ==> #[trigger] node_made(
                    *d,
                    ports.frame@,
                    *w,
                    *l,
                    *c,
                    made@,
                    n,
                ),
        decreases c.body@.len() - made@.len(),
    {
        proof {
            reveal(node_made);
        }
        let n = made.len();
        if !is_reading_back(c, n) {
            return None;
        }
        // No `?`: the proof below speaks of both lists.

        let x = match chips_of_node(d, w, l, c, ports, &made, n) {
            Some(x) => x,
            None => return None,
        };
        let ghost was = made@;
        made.push(x);
        proof {
            assert(made@.take(was.len() as int) =~= was);
            assert forall|i: int| 0 <= i < made@.len() implies #[trigger] node_made(
                *d,
                ports.frame@,
                *w,
                *l,
                *c,
                made@,
                i,
            ) by {
                if i < was.len() {
                    assert(reads_back(*c, i));
                    lemma_later(*d, ports.frame@, *w, *l, *c, was, made@, i);
                }
            }
            assert forall|i: int| 0 <= i < made@.len() implies (#[trigger] made@[i]).on@.len()
                == w.mesh by {
                assert(node_made(*d, ports.frame@, *w, *l, *c, made@, i));
            }
        }
    }
    Some(made)
}

/// Why a value has no chip that can make it: a page of a dealt pool is cut in two, or else its
/// arrays are on several chips. Either is a refusal, so nothing hangs on which one it is.
fn why_no_chip(f: &FrameData, w: &ProgramWire, l: &LaunchData, c: &ContractData) -> (r:
    ProgramMisfit) {
    let mut p: usize = 0;
    while p < c.inputs.len()
        invariant
            p <= c.inputs@.len(),
        decreases c.inputs@.len() - p,
    {
        if cuts_a_page(f, w, l, &c.inputs[p].view) {
            return ProgramMisfit::PageCut;
        }
        p += 1;
    }
    ProgramMisfit::SeveralChips
}

/// Whether every value of the contract is made and comes out on chips that have it.
pub fn check_chips(
    d: &DeploymentData,
    f: &FrameData,
    w: &ProgramWire,
    l: &LaunchData,
    c: &ContractData,
) -> (r: Result<(), ProgramMisfit>)
    ensures
        r is Ok ==> on_their_chips(*d, *f, *w, *l, *c),
{
    proof {
        reveal(comes_out);
        reveal(on_their_chips);
    }
    let mut i: usize = 0;
    while i < w.takes.len()
        invariant
            i <= w.takes@.len(),
            forall|j: int| 0 <= j < i ==> in_mesh((#[trigger] w.takes@[j]).array.place, w.mesh),
        decreases w.takes@.len() - i,
    {
        proof {
            reveal(comes_out);
            reveal(on_their_chips);
        }
        if !is_in_mesh(w.takes[i].array.place, w.mesh) {
            return Err(ProgramMisfit::NoSuchChip);
        }
        i += 1;
    }
    let mut r: usize = 0;
    while r < w.gives.len()
        invariant
            r <= w.gives@.len(),
            forall|j: int| 0 <= j < r ==> in_mesh((#[trigger] w.gives@[j]).array.place, w.mesh),
        decreases w.gives@.len() - r,
    {
        proof {
            reveal(comes_out);
            reveal(on_their_chips);
        }
        if !is_in_mesh(w.gives[r].array.place, w.mesh) {
            return Err(ProgramMisfit::NoSuchChip);
        }
        r += 1;
    }
    let Some(by) = list_by_buffer(w, l, f.buffers.len()) else {
        return Err(ProgramMisfit::NoPlace);
    };
    // A copy of a port that is none is a contract that no plan has.
    let Some(copies) = list_by_copies(c) else {
        return Err(ProgramMisfit::SeveralChips);
    };
    let ports = look_at_ports(f, w, l, c, (&by, &copies));
    let Some(made) = chips_of_nodes(d, w, l, c, &ports) else {
        return Err(why_no_chip(f, w, l, c));
    };
    let mut o: usize = 0;
    while o < c.outputs.len()
        invariant
            o <= c.outputs@.len(),
            ports.right(*w, *l, *c),
            full(*w, made@),
            forall|x: int, r: int|
                #![trigger c.outputs@[x], w.gives@[r]]
                0 <= x < o && 0 <= r < w.gives@.len() ==> comes_out(
                    *w,
                    *l,
                    *c,
                    made@,
                    c.outputs@[x],
                    r,
                ),
        decreases c.outputs@.len() - o,
    {
        proof {
            reveal(comes_out);
            reveal(on_their_chips);
        }
        let mut r: usize = 0;
        while r < w.gives.len()
            invariant
                r <= w.gives@.len(),
                o < c.outputs@.len(),
                ports.right(*w, *l, *c),
                full(*w, made@),
                forall|j: int|
                    #![trigger w.gives@[j]]
                    0 <= j < r ==> comes_out(*w, *l, *c, made@, c.outputs@[o as int], j),
            decreases w.gives@.len() - r,
        {
            proof {
                reveal(comes_out);
                reveal(on_their_chips);
            }
            if !check_comes_out(w, l, c, &ports.chips, &made, &c.outputs[o], r) {
                return Err(ProgramMisfit::OtherChip);
            }
            r += 1;
        }
        o += 1;
    }
    proof {
        reveal(made_and_given);
        assert(made_and_given(*d, *f, *w, *l, *c, made@));
    }
    Ok(())
}

} // verus!
