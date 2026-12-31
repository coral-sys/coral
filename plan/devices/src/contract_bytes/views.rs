//! Writers and den facts of views, pins, targets and assertions.
use super::*;
use coral_graph_ir::data::*;
use coral_plan_ir::data::*;
use coral_plan_ir::ids::*;
use coral_spec::execution::kernel_contract::*;
use coral_spec::execution::memory::*;
use vstd::prelude::*;
use vstd::view::View as _; // the trait behind `@`, which `execution::memory::View` hides

verus! {

// ---------------------------------------------------------------- Views, pins, targets, assertions
pub(super) fn put_view(out: &mut Vec<Tok>, v: &ViewData)
    ensures
        final(out)@ == old(out)@ + enc(tree_view(*v)),
{
    let ghost start = out@;
    put_open(out);
    proof {
        lemma_open(start, out@);
    }
    let ghost acc0 = Seq::<KeyTree>::empty();
    let ghost b0 = out@;
    put_leaf(out, v.rank);
    proof {
        lemma_push_step(start, acc0, KeyTree::Number(v.rank), b0, out@);
    }
    let ghost acc1 = acc0.push(KeyTree::Number(v.rank));
    let ghost b1 = out@;
    put_linears(out, &v.bounds);
    proof {
        lemma_push_step(start, acc1, trees_linear(v.bounds@), b1, out@);
    }
    let ghost acc2 = acc1.push(trees_linear(v.bounds@));
    let ghost b2 = out@;
    put_affines(out, &v.guards);
    proof {
        lemma_push_step(start, acc2, trees_affine(v.guards@), b2, out@);
    }
    let ghost acc3 = acc2.push(trees_affine(v.guards@));
    let ghost b3 = out@;
    put_cells(out, &v.cells);
    proof {
        lemma_push_step(start, acc3, trees_cell(v.cells@), b3, out@);
    }
    let ghost acc4 = acc3.push(trees_cell(v.cells@));
    let ghost b4 = out@;
    put_cells(out, &v.write_units);
    proof {
        lemma_push_step(start, acc4, trees_cell(v.write_units@), b4, out@);
    }
    let ghost acc5 = acc4.push(trees_cell(v.write_units@));
    let ghost b5 = out@;
    put_index(out, K_CODEC, v.codec);
    proof {
        lemma_push_step(start, acc5, KeyTree::Index(K_CODEC, v.codec), b5, out@);
    }
    let ghost acc6 = acc5.push(KeyTree::Index(K_CODEC, v.codec));
    let ghost b6 = out@;
    put_linear(out, &v.lane);
    proof {
        lemma_push_step(start, acc6, tree_linear(v.lane), b6, out@);
    }
    let ghost acc7 = acc6.push(tree_linear(v.lane));
    put_close(out);
    proof {
        lemma_node_bytes(start, acc7, enc_from(acc7, 0));
        assert(acc7 =~= seq![
            KeyTree::Number(v.rank),
            trees_linear(v.bounds@),
            trees_affine(v.guards@),
            trees_cell(v.cells@),
            trees_cell(v.write_units@),
            KeyTree::Index(K_CODEC, v.codec),
            tree_linear(v.lane),
        ]);
        assert(out@ =~= start + enc(KeyTree::Node(acc7)));
    }
}

pub(super) proof fn lemma_view_den(a: ViewData, b: ViewData)
    requires
        tree_view(a) == tree_view(b),
    ensures
        a.den() == b.den(),
{
    reveal(ViewData::den);
    let sa = seq![
        KeyTree::Number(a.rank),
        trees_linear(a.bounds@),
        trees_affine(a.guards@),
        trees_cell(a.cells@),
        trees_cell(a.write_units@),
        KeyTree::Index(K_CODEC, a.codec),
        tree_linear(a.lane),
    ];
    let sb = seq![
        KeyTree::Number(b.rank),
        trees_linear(b.bounds@),
        trees_affine(b.guards@),
        trees_cell(b.cells@),
        trees_cell(b.write_units@),
        KeyTree::Index(K_CODEC, b.codec),
        tree_linear(b.lane),
    ];
    assert(sa[0] == sb[0] && sa[1] == sb[1] && sa[2] == sb[2] && sa[3] == sb[3] && sa[4] == sb[4]
        && sa[5] == sb[5] && sa[6] == sb[6]);
    lemma_linears_eq(a.bounds@, b.bounds@);
    lemma_affines_eq(a.guards@, b.guards@);
    lemma_cells_eq(a.cells@, b.cells@);
    lemma_cells_eq(a.write_units@, b.write_units@);
    lemma_linear_den(a.lane, b.lane);
}

pub(super) fn put_pin(out: &mut Vec<Tok>, p: &PinData)
    ensures
        final(out)@ == old(out)@ + enc(tree_pin(*p)),
{
    let ghost start = out@;
    put_open(out);
    put_affines(out, &p.guards);
    put_linear(out, &p.count);
    put_close(out);
    proof {
        lemma_node2(start, trees_affine(p.guards@), tree_linear(p.count), out@);
    }
}

pub(super) proof fn lemma_pin_den(a: PinData, b: PinData)
    requires
        tree_pin(a) == tree_pin(b),
    ensures
        a.den() == b.den(),
{
    let sa = seq![trees_affine(a.guards@), tree_linear(a.count)];
    let sb = seq![trees_affine(b.guards@), tree_linear(b.count)];
    assert(sa[0] == sb[0] && sa[1] == sb[1]);
    lemma_affines_eq(a.guards@, b.guards@);
    lemma_linear_den(a.count, b.count);
}

pub(super) fn put_opt_pin(out: &mut Vec<Tok>, o: &Option<PinData>)
    ensures
        final(out)@ == old(out)@ + enc(tree_opt_pin(*o)),
{
    let ghost start = out@;
    put_open(out);
    match o {
        None => {},
        Some(p) => put_pin(out, p),
    }
    put_close(out);
    proof {
        match o {
            None => {
                lemma_empty_node(start, out@);
            },
            Some(p) => {
                lemma_node1(start, tree_pin(*p), out@);
            },
        }
    }
}

pub(super) proof fn lemma_opt_pin_den(a: Option<PinData>, b: Option<PinData>)
    requires
        tree_opt_pin(a) == tree_opt_pin(b),
    ensures
        opt_pin(a) == opt_pin(b),
{
    match (a, b) {
        (Some(x), Some(y)) => {
            assert(seq![tree_pin(x)][0] == seq![tree_pin(y)][0]);
            lemma_pin_den(x, y);
        },
        (None, Some(y)) => {
            assert(seq![tree_pin(y)].len() == 1);
        },
        (Some(x), None) => {
            assert(seq![tree_pin(x)].len() == 1);
        },
        _ => {},
    }
}

pub(super) fn put_opt_u64(out: &mut Vec<Tok>, o: &Option<u64>)
    ensures
        final(out)@ == old(out)@ + enc(tree_opt_u64(*o)),
{
    let ghost start = out@;
    put_open(out);
    match o {
        None => {},
        Some(x) => put_leaf(out, *x),
    }
    put_close(out);
    proof {
        match *o {
            None => {
                lemma_empty_node(start, out@);
            },
            Some(x) => {
                lemma_node1(start, KeyTree::Number(x), out@);
            },
        }
    }
}

pub(super) proof fn lemma_opt_u64_den(a: Option<u64>, b: Option<u64>)
    requires
        tree_opt_u64(a) == tree_opt_u64(b),
    ensures
        opt_nat(a) == opt_nat(b),
{
    match (a, b) {
        (Some(x), Some(y)) => {
            assert(seq![KeyTree::Number(x)][0] == seq![KeyTree::Number(y)][0]);
        },
        (None, Some(y)) => {
            assert(seq![KeyTree::Number(y)].len() == 1);
        },
        (Some(x), None) => {
            assert(seq![KeyTree::Number(x)].len() == 1);
        },
        _ => {},
    }
}

pub(super) fn put_node_id(out: &mut Vec<Tok>, n: &NodeIdData)
    ensures
        final(out)@ == old(out)@ + enc(tree_node_id(*n)),
{
    let ghost start = out@;
    put_open(out);
    put_index(out, K_NODE, n.base.0);
    put_leaf(out, n.sub);
    put_close(out);
    proof {
        lemma_node2(start, KeyTree::Index(K_NODE, n.base.0), KeyTree::Number(n.sub), out@);
    }
}

pub(super) proof fn lemma_node_id_den(a: NodeIdData, b: NodeIdData)
    requires
        tree_node_id(a) == tree_node_id(b),
    ensures
        a.den() == b.den(),
{
    let sa = seq![KeyTree::Index(K_NODE, a.base.0), KeyTree::Number(a.sub)];
    let sb = seq![KeyTree::Index(K_NODE, b.base.0), KeyTree::Number(b.sub)];
    assert(sa[0] == sb[0] && sa[1] == sb[1]);
}

pub(super) fn put_target(out: &mut Vec<Tok>, t: &TargetData)
    ensures
        final(out)@ == old(out)@ + enc(tree_target(*t)),
{
    let ghost start = out@;
    put_open(out);
    put_node_id(out, &t.node);
    put_affine(out, &t.group);
    put_affine(out, &t.index);
    put_affine(out, &t.element);
    put_opt_pin(out, &t.pin);
    put_close(out);
    proof {
        lemma_node5(
            start,
            tree_node_id(t.node),
            tree_affine(t.group),
            tree_affine(t.index),
            tree_affine(t.element),
            tree_opt_pin(t.pin),
            out@,
        );
    }
}

pub(super) proof fn lemma_target_den(a: TargetData, b: TargetData)
    requires
        tree_target(a) == tree_target(b),
    ensures
        a.den() == b.den(),
{
    let sa = seq![
        tree_node_id(a.node),
        tree_affine(a.group),
        tree_affine(a.index),
        tree_affine(a.element),
        tree_opt_pin(a.pin),
    ];
    let sb = seq![
        tree_node_id(b.node),
        tree_affine(b.group),
        tree_affine(b.index),
        tree_affine(b.element),
        tree_opt_pin(b.pin),
    ];
    assert(sa[0] == sb[0] && sa[1] == sb[1] && sa[2] == sb[2] && sa[3] == sb[3] && sa[4] == sb[4]);
    lemma_node_id_den(a.node, b.node);
    lemma_affine_den(a.group, b.group);
    lemma_affine_den(a.index, b.index);
    lemma_affine_den(a.element, b.element);
    lemma_opt_pin_den(a.pin, b.pin);
}

pub(super) fn put_hold(
    out: &mut Vec<Tok>,
    tag: u64,
    rank: u64,
    bounds: &Vec<LinearData>,
    guards: &Vec<AffineData>,
    last: &AffineData,
)
    ensures
        final(out)@ == old(out)@ + enc(
            KeyTree::Node(
                seq![
                    KeyTree::Number(tag),
                    KeyTree::Number(rank),
                    trees_linear(bounds@),
                    trees_affine(guards@),
                    tree_affine(*last),
                ],
            ),
        ),
{
    let ghost start = out@;
    put_open(out);
    put_leaf(out, tag);
    put_leaf(out, rank);
    put_linears(out, bounds);
    put_affines(out, guards);
    put_affine(out, last);
    put_close(out);
    proof {
        lemma_node5(
            start,
            KeyTree::Number(tag),
            KeyTree::Number(rank),
            trees_linear(bounds@),
            trees_affine(guards@),
            tree_affine(*last),
            out@,
        );
    }
}

/// Writes one family of an `Apart` fact.
pub(super) fn put_family(out: &mut Vec<Tok>, f: &FamilyData)
    ensures
        final(out)@ == old(out)@ + enc(tree_family(*f)),
{
    let ghost start = out@;
    put_open(out);
    put_leaf(out, f.rank);
    put_linears(out, &f.bounds);
    put_affines(out, &f.guards);
    put_affine(out, &f.value);
    put_close(out);
    proof {
        lemma_node4(
            start,
            KeyTree::Number(f.rank),
            trees_linear(f.bounds@),
            trees_affine(f.guards@),
            tree_affine(f.value),
            out@,
        );
    }
}

pub(super) fn put_assert(out: &mut Vec<Tok>, a: &AssertData)
    ensures
        final(out)@ == old(out)@ + enc(tree_assert(*a)),
{
    match a {
        AssertData::Stores { view, target } => {
            let ghost start = out@;
            put_open(out);
            put_leaf(out, 0);
            put_view(out, view);
            put_target(out, target);
            put_close(out);
            proof {
                lemma_node3(
                    start,
                    KeyTree::Number(0),
                    tree_view(*view),
                    tree_target(*target),
                    out@,
                );
            }
        },
        AssertData::AllHold { rank, bounds, guards, conclusion } => put_hold(
            out,
            1,
            *rank,
            bounds,
            guards,
            conclusion,
        ),
        AssertData::Distinct { rank, bounds, guards, value } => put_hold(
            out,
            2,
            *rank,
            bounds,
            guards,
            value,
        ),
        AssertData::Apart { left, right } => {
            let ghost start = out@;
            put_open(out);
            put_leaf(out, 3);
            put_family(out, left);
            put_family(out, right);
            put_close(out);
            proof {
                lemma_node3(
                    start,
                    KeyTree::Number(3),
                    tree_family(*left),
                    tree_family(*right),
                    out@,
                );
            }
        },
    }
}

/// Two nodes with equal trees have equal first children.
pub(super) proof fn lemma_tag(s1: Seq<KeyTree>, s2: Seq<KeyTree>)
    requires
        s1.len() > 0,
        KeyTree::Node(s1) == KeyTree::Node(s2),
    ensures
        s1[0] == s2[0],
{
}

/// The fields of an `AllHold` or a `Distinct` assertion: rank, bounds, guards and the last affine
/// form.
pub type HoldFields = (u64, Seq<LinearData>, Seq<AffineData>, AffineData);

/// The tree of an `AllHold` (tag 1) or a `Distinct` (tag 2) assertion from its fields.
pub closed spec fn tree_hold(tag: u64, h: HoldFields) -> KeyTree {
    KeyTree::Node(
        seq![
            KeyTree::Number(tag),
            KeyTree::Number(h.0),
            trees_linear(h.1),
            trees_affine(h.2),
            tree_affine(h.3),
        ],
    )
}

/// The fields of two `AllHold` or two `Distinct` assertions with equal trees have equal meanings.
pub(super) proof fn lemma_hold_den(tag: u64, h1: HoldFields, h2: HoldFields)
    requires
        tree_hold(tag, h1) == tree_hold(tag, h2),
    ensures
        h1.0 == h2.0,
        linears_den(h1.1) == linears_den(h2.1),
        affines_den(h1.2) == affines_den(h2.2),
        h1.3.den() == h2.3.den(),
{
    let sa = seq![
        KeyTree::Number(tag),
        KeyTree::Number(h1.0),
        trees_linear(h1.1),
        trees_affine(h1.2),
        tree_affine(h1.3),
    ];
    let sb = seq![
        KeyTree::Number(tag),
        KeyTree::Number(h2.0),
        trees_linear(h2.1),
        trees_affine(h2.2),
        tree_affine(h2.3),
    ];
    assert(sa[1] == sb[1] && sa[2] == sb[2] && sa[3] == sb[3] && sa[4] == sb[4]);
    lemma_linears_eq(h1.1, h2.1);
    lemma_affines_eq(h1.2, h2.2);
    lemma_affine_den(h1.3, h2.3);
}

/// The tag leaf of an assertion's tree.
pub closed spec fn assert_tag(a: AssertData) -> u64 {
    match a {
        AssertData::Stores { .. } => 0,
        AssertData::AllHold { .. } => 1,
        AssertData::Distinct { .. } => 2,
        AssertData::Apart { .. } => 3,
    }
}

/// Equal assertion trees have equal tags, so the assertions are of one variant.
pub(super) proof fn lemma_assert_tag(a: AssertData, b: AssertData)
    requires
        tree_assert(a) == tree_assert(b),
    ensures
        assert_tag(a) == assert_tag(b),
{
    hide(tree_view);
    hide(tree_target);
    hide(tree_affine);
    hide(trees_linear);
    hide(trees_affine);
    hide(tree_family);
    if let (KeyTree::Node(sa), KeyTree::Node(sb)) = (tree_assert(a), tree_assert(b)) {
        lemma_tag(sa, sb);
    }
}

/// Two `Stores` assertions with equal trees have equal meanings.
pub(super) proof fn lemma_stores_den(a: AssertData, b: AssertData)
    requires
        a is Stores,
        b is Stores,
        tree_assert(a) == tree_assert(b),
    ensures
        a.den() == b.den(),
{
    reveal(AssertData::den);
    let (v1, t1, v2, t2) = (a->Stores_view, a->Stores_target, b->Stores_view, b->Stores_target);
    let sa = seq![KeyTree::Number(0), tree_view(v1), tree_target(t1)];
    let sb = seq![KeyTree::Number(0), tree_view(v2), tree_target(t2)];
    assert(sa[1] == sb[1] && sa[2] == sb[2]);
    lemma_view_den(v1, v2);
    lemma_target_den(t1, t2);
}

/// Two `AllHold` or two `Distinct` assertions with equal trees have equal meanings.
pub(super) proof fn lemma_holds_den(a: AssertData, b: AssertData)
    requires
        (a is AllHold && b is AllHold) || (a is Distinct && b is Distinct),
        tree_assert(a) == tree_assert(b),
    ensures
        a.den() == b.den(),
{
    reveal(AssertData::den);
    match (a, b) {
        (
            AssertData::AllHold { rank: r1, bounds: b1, guards: g1, conclusion: c1 },
            AssertData::AllHold { rank: r2, bounds: b2, guards: g2, conclusion: c2 },
        ) => lemma_hold_den(1, (r1, b1@, g1@, c1), (r2, b2@, g2@, c2)),
        (
            AssertData::Distinct { rank: r1, bounds: b1, guards: g1, value: c1 },
            AssertData::Distinct { rank: r2, bounds: b2, guards: g2, value: c2 },
        ) => lemma_hold_den(2, (r1, b1@, g1@, c1), (r2, b2@, g2@, c2)),
        _ => {},
    }
}

/// Two families with equal trees have equal meanings.
pub(super) proof fn lemma_family_den(f1: FamilyData, f2: FamilyData)
    requires
        tree_family(f1) == tree_family(f2),
    ensures
        f1.den() == f2.den(),
{
    let sa = seq![
        KeyTree::Number(f1.rank),
        trees_linear(f1.bounds@),
        trees_affine(f1.guards@),
        tree_affine(f1.value),
    ];
    let sb = seq![
        KeyTree::Number(f2.rank),
        trees_linear(f2.bounds@),
        trees_affine(f2.guards@),
        tree_affine(f2.value),
    ];
    assert(sa[0] == sb[0] && sa[1] == sb[1] && sa[2] == sb[2] && sa[3] == sb[3]);
    lemma_linears_eq(f1.bounds@, f2.bounds@);
    lemma_affines_eq(f1.guards@, f2.guards@);
    lemma_affine_den(f1.value, f2.value);
}

/// Two `Apart` assertions with equal trees have equal meanings.
pub(super) proof fn lemma_apart_den(a: AssertData, b: AssertData)
    requires
        a is Apart,
        b is Apart,
        tree_assert(a) == tree_assert(b),
    ensures
        a.den() == b.den(),
{
    reveal(AssertData::den);
    let (l1, r1, l2, r2) = (a->Apart_left, a->Apart_right, b->Apart_left, b->Apart_right);
    let sa = seq![KeyTree::Number(3), tree_family(l1), tree_family(r1)];
    let sb = seq![KeyTree::Number(3), tree_family(l2), tree_family(r2)];
    assert(sa[1] == sb[1] && sa[2] == sb[2]);
    lemma_family_den(l1, l2);
    lemma_family_den(r1, r2);
}

pub(super) proof fn lemma_assert_den(a: AssertData, b: AssertData)
    requires
        tree_assert(a) == tree_assert(b),
    ensures
        a.den() == b.den(),
{
    lemma_assert_tag(a, b);
    if a is Stores {
        lemma_stores_den(a, b);
    } else if a is Apart {
        lemma_apart_den(a, b);
    } else {
        lemma_holds_den(a, b);
    }
}

} // verus!
