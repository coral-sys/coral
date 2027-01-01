//! Controls of a window that takes the steps which end a block (`Pick::Ends`): one run of a request
//! that has to pass, and the lies beside it, each refused by `members_exact` or `operand_follows`.
//! No theorem reads this file.
//!
//! A value is kept once in 4 steps. The request has ten steps, 0 to 9, one after the other; steps
//! 10 to 19 are another request's. Step 20 is a second step at place 7 of the first request, behind
//! a proposed token that was rejected there, and step 21 follows it. A unit of one item reads the
//! kept values up to its step's place `p`: its table says how many there are, and member `j` has
//! the name (request, `4 j + c`), where `c` is 3.
//!
//! - [`lemma_honest_run`]: at each place the read passes with `(p + 1) / 4` members: none at place
//!   2, step 3 at places 3 and 5, steps 3 and 7 at places 7 and 9.
//! - [`lemma_control_count`]: with any other number it is refused, so also with the newest block
//!   left out, with an open block, and with the blocks counted from where a shared beginning ended.
//! - [`lemma_control_place`]: a first member at any other place is refused, so also the oldest
//!   block skipped. [`lemma_control_foreign`]: a block of the other request is refused.
//! - [`lemma_control_rejected_proposed_token`]: behind the second step at place 7, the entry that
//!   the rejected proposed token made is refused, and the second step's own passes.
//! - [`lemma_control_wrong_steps`]: a kept value made from half of its steps is refused.
//! - [`lemma_closes_at_the_chains_place`]: for blocks of any size, after a start inside the first
//!   block, the block closes at the chain's place and not at the request's own;
//!   [`lemma_blocks_of_4_and_128`] has the two sizes of one served model.
//! - [`lemma_after_whole_shared_blocks`]: after a shared beginning of whole blocks places go on
//!   from the chain's root. [`lemma_two_sizes_in_one_step`]: one step reads blocks of 4 and of 128
//!   over the same chain, and neither read is the other's. [`lemma_no_open_step_is_read`]: a step
//!   that ends no block is no member of any read, whatever lies in memory for it.
//! - [`lemma_control_own_step`]: an operand that takes what the same item just computed over such a
//!   window is refused: at an open step the window is empty.
#![cfg_attr(
    not(verus_keep_ghost),
    allow(
        dead_code,
        unused_imports,
        reason = "specs and proofs, erased by plain cargo"
    )
)]
#[cfg(verus_keep_ghost)]
use crate::execution::kernel_contract::miss::constant_affine;
#[cfg(verus_keep_ghost)]
use crate::optimization::graph::lemma_end_at;
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::*;
use coral_spec::model::graph::*;
#[cfg(verus_keep_ghost)]
use coral_spec::optimization::rewrite::*;
use coral_spec::execution::memory::View; // explicit: vstd's prelude also exports a `View` trait
use coral_spec::execution::memory::*;
use vstd::prelude::*;

verus! {

/// The step before step `s`.
spec fn before(s: int) -> Option<int> {
    if s == 0 || s == 10 {
        None
    } else if s == 20 {
        Some(6)
    } else {
        Some(s - 1)
    }
}

/// The steps.
#[verifier::opaque]
spec fn step_graph() -> StepGraph {
    StepGraph {
        steps: Seq::new(
            22,
            |s: int|
                Step {
                    stage: StageId(0),
                    last: StepId(s as nat),
                    parents: IMap::new(
                        |e: EdgeId| e == EdgeId(0) && before(s) is Some,
                        |e: EdgeId| StepId(before(s)->Some_0 as nat),
                    ),
                },
        ),
        group: EdgeId(0),
    }
}

/// The place of step `s` in its request.
spec fn place(s: int) -> int {
    if s < 10 {
        s
    } else if s < 20 {
        s - 10
    } else {
        s - 13
    }
}

/// The step at place `p` of the request that step `s` is of, the last one before it on its chain.
spec fn step_at(s: int, p: int) -> int {
    if s < 10 || s >= 20 && p < 7 {
        p
    } else if s < 20 {
        p + 10
    } else {
        p + 13
    }
}

/// The kept values: those of the steps that end a block of 4, back to the root.
spec fn kept() -> DepWindow {
    DepWindow { edge: EdgeId(0), lo: 0, hi: None, pick: Pick::Ends(4) }
}

/// The last eight steps.
spec fn last_eight_steps() -> DepWindow {
    DepWindow { edge: EdgeId(0), lo: 0, hi: Some(8), pick: Pick::Each }
}

/// `w` with these steps and one node, 1, that reads node 0 over `win`.
spec fn reads_over(w: EvaluationContext, win: DepWindow) -> EvaluationContext {
    let node = GraphNode { op: OpId(0), inputs: seq![Input { source: nid(0, 0), window: win }] };
    EvaluationContext {
        operator_graph: OperatorGraph {
            nodes: IMap::empty().insert(nid(1, 0), node),
            ..w.operator_graph
        },
        step_graph: step_graph(),
        ..w
    }
}

/// What the unit's table says: `count` members, the first at place `c`.
spec fn table(count: int, c: int) -> Args {
    Args {
        ints: IMap::empty().insert(ParamId(0), count).insert(ParamId(1), c),
        base: IMap::empty(),
    }
}

/// `k j + c` at member `j`, where `c` is parameter 1.
spec fn each(k: int) -> Affine {
    Affine {
        linear: Linear {
            constant: 0,
            terms: seq![(k, Var::Dim(DimId(1))), (1int, Var::Param(ParamId(1)))],
            stride_terms: Seq::empty(),
        },
        words: Seq::empty(),
    }
}

/// As many members as parameter 0 says.
spec fn counted() -> Affine {
    Affine {
        linear: Linear {
            constant: 0,
            terms: seq![(1int, Var::Param(ParamId(0)))],
            stride_terms: Seq::empty(),
        },
        words: Seq::empty(),
    }
}

/// The unit: one item, one port.
spec fn unit() -> KernelContract {
    let view = View {
        rank: 3,
        bounds: seq![
            constant_affine(1).linear,
            constant_affine(9).linear,
            constant_affine(1).linear,
        ],
        guards: Seq::empty(),
        cells: Seq::empty(),
        write_units: Seq::empty(),
        codec: CodecId(0),
        lane: constant_affine(0).linear,
    };
    KernelContract {
        events: Seq::empty(),
        items: constant_affine(1),
        inputs: seq![port(view, counted())],
        body: seq![
            BodyNode { op: OpId(0), args: seq![Operand::Input(0)], len: constant_affine(1) },
        ],
        outputs: Seq::empty(),
    }
}

/// Its names: the item is `(-2, 0)`, and member `j` is place `k j + c` of request `q`.
spec fn bound(q: int, k: int) -> Binding {
    Binding {
        body_nodes: seq![nid(1, 0)],
        item_group: constant_affine(-2),
        item_index: constant_affine(0),
        inputs: seq![
            TargetName {
                node: nid(0, 0),
                group: constant_affine(q),
                index: each(k),
                element: elem_affine(),
                pin: no_pin(),
            },
        ],
        outputs: Seq::empty(),
    }
}

/// The invocation's names: `(-2, 0)` is step `s`, and `(q, p)` the step at place `p` of request
/// `q`: 0 the first, 1 the other, 2 the first as step 21 has it.
spec fn step_names(s: int) -> Names {
    IMap::new(
        |x: ItemKey|
            x == (ItemKey { group: -2, index: 0 }) || 0 <= x.group < 3 && 0 <= x.index < 9
                + if x.group < 2 {
                1int
            } else {
                0
            },
        |x: ItemKey|
            StepId(
                if x.group == -2 {
                    s
                } else if x.group == 0 {
                    x.index
                } else if x.group == 1 {
                    x.index + 10
                } else {
                    step_at(21, x.index)
                } as nat,
            ),
    )
}

/// A read: item 0, at step `s`, over `win`, with `count` members at places `k j + c` of request
/// `q`.
ghost struct KeptRead {
    win: DepWindow,
    s: int,
    q: int,
    count: int,
    k: int,
    c: int,
}

/// The read over `win` at step `s` of `m.1` members at places `m.2 j + m.3` of request `m.0`.
spec fn read(win: DepWindow, s: int, m: (int, int, int, int)) -> KeptRead {
    KeptRead { win, s, q: m.0, count: m.1, k: m.2, c: m.3 }
}

/// The read is exact.
spec fn exact_read(w: EvaluationContext, m: Mem, r: KeptRead) -> bool {
    members_exact(
        reads_over(w, r.win),
        unit(),
        bound(r.q, r.k),
        table(r.count, r.c),
        step_names(r.s),
        m,
        0,
        0,
        0,
    )
}

/// How many steps are before step `s`, and which they are.
proof fn lemma_back(s: int, k: nat)
    requires
        0 <= s < 22,
    ensures
        depth(step_graph(), StepId(s as nat), EdgeId(0)) == place(s),
        k <= place(s) ==> ancestor(step_graph(), StepId(s as nat), EdgeId(0), k) == Some(
            StepId(step_at(s, place(s) - k) as nat),
        ),
    decreases s, k,
{
    let (d, e) = (step_graph(), EdgeId(0));
    assert forall|t: int| 0 <= t < 22 implies #[trigger] parent(d, StepId(t as nat), e)
        == match before(t) {
        Some(p) => Some(StepId(p as nat)),
        None => None,
    } by {
        reveal(step_graph);
        assert(d.steps[StepId(t as nat).0 as int].parents.contains_key(e) == (before(t) is Some));
    }
    assert(parent(d, StepId(s as nat), e) == match before(s) {
        Some(p) => Some(StepId(p as nat)),
        None => None,
    });
    if before(s) is Some {
        lemma_back(before(s)->Some_0, 0);
    }
    if k > 0 && k <= place(s) {
        lemma_back(s, (k - 1) as nat);
        let t = step_at(s, place(s) - (k - 1));
        assert(parent(d, StepId(t as nat), e) == Some(StepId(before(t)->Some_0 as nat)));
        assert(before(t) == Some(step_at(s, place(s) - k)));
    }
}

/// The kept values that step `t` reads: one for each block that is closed up to and with its place.
proof fn lemma_kept(t: StepId)
    requires
        t.0 < 22,
    ensures
        window_steps(step_graph(), t, kept()).len() == (place(t.0 as int) + 1) / 4,
        forall|j: int|
            0 <= j < (place(t.0 as int) + 1) / 4 ==> #[trigger] window_steps(
                step_graph(),
                t,
                kept(),
            )[j] == StepId(step_at(t.0 as int, 4 * j + 3) as nat),
{
    let (d, s) = (step_graph(), t.0 as int);
    lemma_back(s, 0);
    assert forall|j: int| 0 <= j < (place(s) + 1) / 4 implies #[trigger] window_steps(
        d,
        t,
        kept(),
    )[j] == StepId(step_at(s, 4 * j + 3) as nat) by {
        lemma_back(s, (place(s) + 1 - 4 * (j + 1)) as nat);
    }
}

/// The terms' values, for item 0 and its member `j`.
proof fn lemma_terms(m: Mem, count: int, c: int, k: int, j: int)
    ensures
        eval_affine(m, table(count, c), seq![0int], counted()) == Some(count),
        eval_affine(m, table(count, c), seq![0int, j], each(k)) == Some(k * j + c),
        forall|x: int, pt: Point| #[trigger]
            eval_affine(m, table(count, c), pt, constant_affine(x)) == Some(x),
{
    let args = table(count, c);
    reveal_with_fuel(sum_terms, 3);
    reveal_with_fuel(sum_strides, 1);
    reveal_with_fuel(sum_words, 1);
    let ts = each(k).linear.terms;
    assert(ts[0] == (k, Var::Dim(DimId(1))) && ts[1] == (1int, Var::Param(ParamId(1))));
    assert(counted().linear.terms[0] == (1int, Var::Param(ParamId(0))));
    assert(ParamId(0) != ParamId(1));
    let pt = seq![0int, j];
    assert(var_val(args, pt, ts[0].1) == Some(j) && var_val(args, pt, ts[1].1) == Some(c));
    vstd::arithmetic::mul::lemma_mul_basics(c);
    vstd::arithmetic::mul::lemma_mul_basics(count);
}

/// The unit's item is step `s`, it has `count` members, and member `j` is the step of the name
/// (`q`, `k j + c`).
proof fn lemma_named(m: Mem, s: int, q: int, count: int, k: int, c: int, j: int)
    ensures
        item_step(m, table(count, c), step_names(s), bound(q, k), 0) == Some(StepId(s as nat)),
        member_count(m, table(count, c), unit().inputs[0], 0) == count,
        member_id(m, table(count, c), step_names(s), bound(q, k).inputs[0], 0, j) == if step_names(
            s,
        ).contains_key(ItemKey { group: q, index: k * j + c }) {
            Some(
                ValueId {
                    step: step_names(s)[ItemKey { group: q, index: k * j + c }],
                    node: nid(0, 0),
                },
            )
        } else {
            None
        },
{
    lemma_no_pin();
    lemma_terms(m, count, c, k, j);
    let args = table(count, c);
    assert(eval_affine(m, args, seq![0int], constant_affine(-2)) == Some(-2int) && eval_affine(
        m,
        args,
        seq![0int],
        constant_affine(0),
    ) == Some(0int));
    assert(eval_affine(m, args, seq![0int, j], constant_affine(q)) == Some(q));
}

/// Member `j` of the read has a name, and which step that is.
spec fn named(r: KeptRead, j: int) -> Option<StepId> {
    let key = ItemKey { group: r.q, index: r.k * j + r.c };
    if step_names(r.s).contains_key(key) {
        Some(step_names(r.s)[key])
    } else {
        None
    }
}

/// An exact read has as many members as the window, and member `j` is the window's step `j`.
proof fn lemma_exact_says(w: EvaluationContext, m: Mem, r: KeptRead, j: int)
    requires
        exact_read(w, m, r),
    ensures
        r.count == window_steps(step_graph(), StepId(r.s as nat), r.win).len(),
        0 <= j < r.count ==> named(r, j) == Some(
            window_steps(step_graph(), StepId(r.s as nat), r.win)[j],
        ),
{
    hide(eval_affine);
    hide(window_steps);
    let ws = window_steps(step_graph(), StepId(r.s as nat), r.win);
    lemma_named(m, r.s, r.q, r.count, r.k, r.c, j);
    assert(reads_over(w, r.win).operator_graph.nodes[nid(1, 0)].inputs[0] == Input {
        source: nid(0, 0),
        window: r.win,
    });
    if 0 <= j < r.count {
        assert(member_id(m, table(r.count, r.c), step_names(r.s), bound(r.q, r.k).inputs[0], 0, j)
            == Some(ValueId { step: ws[j], node: nid(0, 0) }));
    }
}

/// And a read with these members is exact.
proof fn lemma_exact_if(w: EvaluationContext, m: Mem, r: KeptRead)
    requires
        r.count == window_steps(step_graph(), StepId(r.s as nat), r.win).len(),
        forall|j: int|
            0 <= j < r.count ==> named(r, j) == Some(
                #[trigger] window_steps(step_graph(), StepId(r.s as nat), r.win)[j],
            ),
    ensures
        exact_read(w, m, r),
{
    hide(eval_affine);
    hide(window_steps);
    let ws = window_steps(step_graph(), StepId(r.s as nat), r.win);
    lemma_named(m, r.s, r.q, r.count, r.k, r.c, 0);
    assert(reads_over(w, r.win).operator_graph.nodes[nid(1, 0)].inputs[0] == Input {
        source: nid(0, 0),
        window: r.win,
    });
    assert forall|j: int| 0 <= j < ws.len() implies #[trigger] member_id(
        m,
        table(r.count, r.c),
        step_names(r.s),
        bound(r.q, r.k).inputs[0],
        0,
        j,
    ) == Some(ValueId { step: ws[j], node: nid(0, 0) }) by {
        lemma_named(m, r.s, r.q, r.count, r.k, r.c, j);
        assert(named(r, j) == Some(ws[j]));
    }
}

/// **The honest run**: at each place `p` of the request the read of the kept values passes, with
/// the blocks that are closed up to and with that place.
proof fn lemma_honest_run(w: EvaluationContext, m: Mem, p: int)
    requires
        0 <= p < 10,
    ensures
        exact_read(w, m, read(kept(), p, (0, (p + 1) / 4, 4, 3))),
{
    lemma_kept(StepId(p as nat));
    lemma_exact_if(w, m, read(kept(), p, (0, (p + 1) / 4, 4, 3)));
}

/// Control: any other number of blocks is refused, whatever the members are.
proof fn lemma_control_count(
    w: EvaluationContext,
    m: Mem,
    p: int,
    q: int,
    count: int,
    k: int,
    c: int,
)
    requires
        0 <= p < 10 && count != (p + 1) / 4,
    ensures
        !exact_read(w, m, read(kept(), p, (q, count, k, c))),
{
    if exact_read(w, m, read(kept(), p, (q, count, k, c))) {
        lemma_kept(StepId(p as nat));
        lemma_exact_says(w, m, read(kept(), p, (q, count, k, c)), 0);
    }
}

/// Control: the first member is at another place than where the first block closes (`c`), so also
/// at the second block's: refused, with whatever number of them.
proof fn lemma_control_place(w: EvaluationContext, m: Mem, p: int, count: int, c: int)
    requires
        3 <= p < 10 && c != 3,
    ensures
        !exact_read(w, m, read(kept(), p, (0, count, 4, c))),
{
    if exact_read(w, m, read(kept(), p, (0, count, 4, c))) {
        lemma_kept(StepId(p as nat));
        lemma_exact_says(w, m, read(kept(), p, (0, count, 4, c)), 0);
        assert(window_steps(step_graph(), StepId(p as nat), kept())[0] == StepId(3));
    }
}

/// Control: the blocks of the other request, as many as they should be: refused, where there is
/// one.
proof fn lemma_control_foreign(w: EvaluationContext, m: Mem, p: int, count: int)
    requires
        3 <= p < 10,
    ensures
        !exact_read(w, m, read(kept(), p, (1, count, 4, 3))),
{
    if exact_read(w, m, read(kept(), p, (1, count, 4, 3))) {
        lemma_kept(StepId(p as nat));
        lemma_exact_says(w, m, read(kept(), p, (1, count, 4, 3)), 0);
        assert(window_steps(step_graph(), StepId(p as nat), kept())[0] == StepId(3));
    }
}

/// Control: a proposed token at place 7 was rejected, and with it the entry that its step made. The
/// block is open again until the second step there closes it, which reads its own entry at once;
/// step 21, at place 8 after it, reads that entry too. With the first one's entry in its place
/// either read is refused.
proof fn lemma_control_rejected_proposed_token(w: EvaluationContext, m: Mem)
    ensures
        exact_read(w, m, read(kept(), 6, (0, 1, 4, 3))),
        exact_read(w, m, read(kept(), 20, (2, 2, 4, 3))) && !exact_read(
            w,
            m,
            read(kept(), 20, (0, 2, 4, 3)),
        ),
        exact_read(w, m, read(kept(), 21, (2, 2, 4, 3))) && !exact_read(
            w,
            m,
            read(kept(), 21, (0, 2, 4, 3)),
        ),
{
    lemma_kept(StepId(6));
    lemma_exact_if(w, m, read(kept(), 6, (0, 1, 4, 3)));
    lemma_control_second_step(w, m, 20);
    lemma_control_second_step(w, m, 21);
}

/// The two reads of step `s`, the second step at place 7 or the one after it.
proof fn lemma_control_second_step(w: EvaluationContext, m: Mem, s: int)
    requires
        s == 20 || s == 21,
    ensures
        exact_read(w, m, read(kept(), s, (2, 2, 4, 3))) && !exact_read(
            w,
            m,
            read(kept(), s, (0, 2, 4, 3)),
        ),
{
    lemma_kept(StepId(s as nat));
    lemma_exact_if(w, m, read(kept(), s, (2, 2, 4, 3)));
    if exact_read(w, m, read(kept(), s, (0, 2, 4, 3))) {
        lemma_exact_says(w, m, read(kept(), s, (0, 2, 4, 3)), 1);
        assert(window_steps(step_graph(), StepId(s as nat), kept())[1] == StepId(20));
    }
}

/// Control: at place 7 a value is made from the last eight steps. With the last four of them it is
/// refused, and with all it passes.
proof fn lemma_control_wrong_steps(w: EvaluationContext, m: Mem)
    ensures
        exact_read(w, m, read(last_eight_steps(), 7, (0, 8, 1, 0))),
        !exact_read(w, m, read(last_eight_steps(), 7, (0, 4, 1, 4))),
{
    let (d, t) = (step_graph(), StepId(7));
    lemma_back(7, 0);
    assert forall|j: int| 0 <= j < 8 implies #[trigger] window_steps(d, t, last_eight_steps())[j]
        == StepId(j as nat) by {
        lemma_back(7, (7 - j) as nat);
    }
    lemma_exact_if(w, m, read(last_eight_steps(), 7, (0, 8, 1, 0)));
    if exact_read(w, m, read(last_eight_steps(), 7, (0, 4, 1, 4))) {
        lemma_exact_says(w, m, read(last_eight_steps(), 7, (0, 4, 1, 4)), 0);
    }
}

/// Control: at an open step the window `0..1` of every fourth step is empty, so no operand may take
/// the item's own value over it.
proof fn lemma_control_own_step(
    g: OperatorGraph,
    k: KernelContract,
    b: Binding,
    bi: int,
    a: int,
    c: nat,
)
    requires
        k.body[bi].args[a] == Operand::Body(c),
        g.nodes[b.body_nodes[bi]].inputs[a].window == (DepWindow {
            edge: EdgeId(0),
            lo: 0,
            hi: Some(1),
            pick: Pick::Ends(4),
        }),
    ensures
        window_steps(
            step_graph(),
            StepId(4),
            DepWindow { edge: EdgeId(0), lo: 0, hi: Some(1), pick: Pick::Ends(4) },
        ).len() == 0,
        !operand_follows(g, k, b, bi, a),
{
    reveal(operand_follows);
    let own = DepWindow { edge: EdgeId(0), lo: 0, hi: Some(1), pick: Pick::Ends(4) };
    lemma_back(4, 0);
    if window_steps(step_graph(), StepId(4), own).len() > 0 {
        let back = lemma_end_at(step_graph(), StepId(4), own, 4, 0);
        assert(back == 0 && depth(step_graph(), StepId(4), EdgeId(0)) == 4);
        assert(false);
    }
}

// ---------------------------------------------------------------- Blocks of any size
/// A chain of `n` steps, one after the other. Which request a step is of is no matter of the graph:
/// the first ones may be a shared beginning.
#[verifier::opaque]
spec fn line(n: nat) -> StepGraph {
    StepGraph {
        steps: Seq::new(
            n,
            |s: int|
                Step {
                    stage: StageId(0),
                    last: StepId(s as nat),
                    parents: IMap::new(
                        |e: EdgeId| e == EdgeId(0) && s > 0,
                        |e: EdgeId| StepId((s - 1) as nat),
                    ),
                },
        ),
        group: EdgeId(0),
    }
}

/// The values kept once in `k` steps, back to the root.
spec fn kept_by(k: nat) -> DepWindow {
    DepWindow { edge: EdgeId(0), lo: 0, hi: None, pick: Pick::Ends(k) }
}

/// Step `p` of a line has `p` steps before it, and the one `d` back is step `p - d`.
proof fn lemma_line_back(n: nat, p: nat, d: nat)
    requires
        p < n,
    ensures
        depth(line(n), StepId(p), EdgeId(0)) == p,
        d <= p ==> ancestor(line(n), StepId(p), EdgeId(0), d) == Some(StepId((p - d) as nat)),
    decreases p, d,
{
    let (l, e) = (line(n), EdgeId(0));
    assert forall|t: nat| t < n implies #[trigger] parent(l, StepId(t), e) == if t > 0 {
        Some(StepId((t - 1) as nat))
    } else {
        None
    } by {
        reveal(line);
        assert(l.steps[t as int].parents.contains_key(e) == (t > 0));
    }
    if p > 0 {
        assert(parent(l, StepId(p), e) == Some(StepId((p - 1) as nat)));
        lemma_line_back(n, (p - 1) as nat, 0);
    }
    if 0 < d <= p {
        lemma_line_back(n, p, (d - 1) as nat);
        assert(parent(l, StepId((p - (d - 1)) as nat), e) == Some(StepId((p - d) as nat)));
    }
}

/// **Member `j` of the values that step `p` reads is the step at the chain's place `k j + k - 1`**,
/// and there are `(p + 1) / k`.
proof fn lemma_line_ends(n: nat, s: StepId, k: nat, j: int)
    requires
        s.0 < n && k >= 1,
    ensures
        window_steps(line(n), s, kept_by(k)).len() == (s.0 as int + 1) / k as int,
        0 <= j < (s.0 as int + 1) / k as int ==> 0 <= k as int * j && k as int * j + k <= s.0 + 1
            && window_steps(line(n), s, kept_by(k))[j] == StepId((k as int * j + k - 1) as nat),
{
    let (l, w, p) = (line(n), kept_by(k), s.0);
    lemma_line_back(n, p, 0);
    vstd::arithmetic::div_mod::lemma_div_basics(k as int);
    vstd::arithmetic::div_mod::lemma_div_pos_is_pos(p as int + 1, k as int);
    if 0 <= j < (p as int + 1) / k as int {
        let back = lemma_end_at(l, StepId(p), w, k, j);
        vstd::arithmetic::mul::lemma_mul_is_distributive_add(k as int, j, 1);
        assert(k as int * (0 + j + 1) == k as int * j + k);
        let far = (p as int + 1 - (k as int * j + k)) as nat;
        assert(end_steps(l, StepId(p), w, k)[j] == ancestor(
            l,
            StepId(p),
            EdgeId(0),
            (p as int + 1 - k as int * (0 + j + 1)) as nat,
        ).unwrap());
        let (a, b) = (p as int + 1, k as int);
        vstd::arithmetic::div_mod::lemma_fundamental_div_mod(a, b);
        vstd::arithmetic::div_mod::lemma_mod_bound(a, b);
        vstd::arithmetic::mul::lemma_mul_inequality(j + 1, a / b, b);
        vstd::arithmetic::mul::lemma_mul_is_commutative(b, j + 1);
        vstd::arithmetic::mul::lemma_mul_is_commutative(b, a / b);
        vstd::arithmetic::mul::lemma_mul_nonnegative(b, j);
        lemma_line_back(n, p, far);
    }
}

/// **A block closes at the chain's place.** A request goes on after a shared beginning of `b` words
/// that ends inside the first block. Its step at place `k - 1`, its own word number `k - b`, reads
/// one kept value, its own; the step before reads none. Counted from where the request began there
/// would be none yet.
proof fn lemma_closes_at_the_chains_place(b: nat, k: nat, s: StepId)
    requires
        1 <= b < k && s.0 == k - 1,
    ensures
        window_steps(line(k), s, kept_by(k)) =~= seq![s],
        window_steps(line(k), StepId((k - 2) as nat), kept_by(k)).len() == 0,
        (k - b) / k as int == 0,
{
    vstd::arithmetic::div_mod::lemma_div_basics(k as int);
    vstd::arithmetic::div_mod::lemma_basic_div(k - b, k as int);
    vstd::arithmetic::div_mod::lemma_basic_div(k - 1, k as int);
    lemma_line_ends(k, s, k, 0);
    lemma_line_ends(k, StepId((k - 2) as nat), k, 0);
    vstd::arithmetic::mul::lemma_mul_basics(k as int);
}

/// The two block sizes of one served model, for a prompt that goes on at place 1: three new words
/// close the block of 4, and 127 the block of 128.
proof fn lemma_blocks_of_4_and_128()
    ensures
        window_steps(line(4), StepId(3), kept_by(4)) =~= seq![StepId(3)],
        window_steps(line(128), StepId(127), kept_by(128)) =~= seq![StepId(127)],
{
    lemma_closes_at_the_chains_place(1, 4, StepId(3));
    lemma_closes_at_the_chains_place(1, 128, StepId(127));
}

/// **After a shared beginning of whole blocks places go on from the chain's root**: the request
/// that goes on after `k` words closes its first block at place `2 k - 1` and reads two kept values
/// there, the beginning's and its own. Counted from where it joined there would be one.
proof fn lemma_after_whole_shared_blocks(k: nat, s: StepId)
    requires
        k >= 1 && s.0 == 2 * k - 1,
    ensures
        window_steps(line(2 * k), s, kept_by(k)) =~= seq![StepId((k - 1) as nat), s],
        (2 * k - k) / k as int == 1,
{
    vstd::arithmetic::div_mod::lemma_div_basics(k as int);
    vstd::arithmetic::div_mod::lemma_div_multiples_vanish(2, k as int);
    vstd::arithmetic::mul::lemma_mul_is_commutative(k as int, 2);
    lemma_line_ends(2 * k, s, k, 0);
    lemma_line_ends(2 * k, s, k, 1);
    vstd::arithmetic::mul::lemma_mul_basics(k as int);
}

/// **Two sizes over one chain, read in one step**: at place 127 the read of blocks of 4 has 32
/// members, the last of them the step itself, and that of blocks of 128 has the step alone. At
/// place 126 they have 31 and none.
proof fn lemma_two_sizes_in_one_step()
    ensures
        window_steps(line(128), StepId(127), kept_by(4)).len() == 32 && window_steps(
            line(128),
            StepId(127),
            kept_by(4),
        )[31] == StepId(127),
        window_steps(line(128), StepId(127), kept_by(128)) =~= seq![StepId(127)],
        window_steps(line(128), StepId(126), kept_by(4)).len() == 31 && window_steps(
            line(128),
            StepId(126),
            kept_by(128),
        ).len() == 0,
{
    lemma_line_ends(128, StepId(127), 4, 31);
    lemma_line_ends(128, StepId(126), 4, 0);
    lemma_line_ends(128, StepId(126), 128, 0);
    lemma_blocks_of_4_and_128();
}

/// **A step that ends no block is read by nobody** over such a window: each member ends one.
proof fn lemma_no_open_step_is_read(n: nat, s: StepId, k: nat, u: StepId)
    requires
        s.0 < n && k >= 1 && (u.0 as int + 1) % k as int != 0,
    ensures
        !window_steps(line(n), s, kept_by(k)).contains(u),
{
    let ws = window_steps(line(n), s, kept_by(k));
    if ws.contains(u) {
        let j = choose|j: int| 0 <= j < ws.len() && ws[j] == u;
        lemma_line_ends(n, s, k, j);
        assert(u.0 as int + 1 == k as int * j + k);
        vstd::arithmetic::mul::lemma_mul_is_distributive_add(k as int, j, 1);
        vstd::arithmetic::mul::lemma_mul_is_commutative(k as int, j + 1);
        vstd::arithmetic::div_mod::lemma_mod_multiples_basic(j + 1, k as int);
    }
}

} // verus!
