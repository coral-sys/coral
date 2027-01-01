//! Writers and den facts of launches and their arguments, events, operands, ports, body nodes and
//! outputs.
use super::*;
use coral_plan_ir::data::*;
use coral_plan_ir::ids::*;
use coral_spec::execution::kernel_contract::*;
use coral_spec::execution::memory::*;
use vstd::prelude::*;
use vstd::view::View as _; // the trait behind `@`, which `execution::memory::View` hides

verus! {

// ---------------------------------------------------------------- Launches and events
/// Writes one argument of a launch.
pub(super) fn put_arg(out: &mut Vec<Tok>, a: &ArgData)
    ensures
        final(out)@ == old(out)@ + enc(tree_arg(*a)),
{
    let ghost start = out@;
    put_open(out);
    match a {
        ArgData::Ptr { buffer, offset } => {
            put_leaf(out, 0);
            put_index(out, K_BUFFER, buffer.0);
            put_affine_at(out, buffer.0, offset);
        },
        ArgData::Scalar { value, width } => {
            put_leaf(out, 1);
            put_affine(out, value);
            put_leaf(out, *width);
        },
        ArgData::Null => put_leaf(out, 2),
    }
    put_close(out);
    proof {
        match a {
            ArgData::Ptr { buffer, offset } => lemma_node3(
                start,
                KeyTree::Number(0),
                KeyTree::Index(K_BUFFER, buffer.0),
                tree_affine_at(buffer.0, *offset),
                out@,
            ),
            ArgData::Scalar { value, width } => lemma_node3(
                start,
                KeyTree::Number(1),
                tree_affine(*value),
                KeyTree::Number(*width),
                out@,
            ),
            ArgData::Null => lemma_node1(start, KeyTree::Number(2), out@),
        }
    }
}

/// Writes an optional index of kind `k`.
pub(super) fn put_opt_index(out: &mut Vec<Tok>, k: u64, o: &Option<u64>)
    ensures
        final(out)@ == old(out)@ + enc(tree_opt_index(k, *o)),
{
    let ghost start = out@;
    put_open(out);
    match o {
        None => {},
        Some(x) => put_index(out, k, *x),
    }
    put_close(out);
    proof {
        match *o {
            None => {
                lemma_empty_node(start, out@);
            },
            Some(x) => {
                lemma_node1(start, KeyTree::Index(k, x), out@);
            },
        }
    }
}

pub(super) fn put_launch(out: &mut Vec<Tok>, l: &LaunchData)
    ensures
        final(out)@ == old(out)@ + enc(tree_launch(*l)),
{
    let ghost start = out@;
    put_open(out);
    proof {
        lemma_open(start, out@);
    }
    let ghost acc0 = Seq::<KeyTree>::empty();
    let ghost b0 = out@;
    put_index(out, K_KERNEL, l.kernel);
    proof {
        lemma_push_step(start, acc0, KeyTree::Index(K_KERNEL, l.kernel), b0, out@);
    }
    let ghost acc1 = acc0.push(KeyTree::Index(K_KERNEL, l.kernel));
    let ghost b1 = out@;
    put_index(out, K_RANK, l.rank);
    proof {
        lemma_push_step(start, acc1, KeyTree::Index(K_RANK, l.rank), b1, out@);
    }
    let ghost acc2 = acc1.push(KeyTree::Index(K_RANK, l.rank));
    let ghost b2 = out@;
    put_index(out, K_DEVICE, l.device);
    proof {
        lemma_push_step(start, acc2, KeyTree::Index(K_DEVICE, l.device), b2, out@);
    }
    let ghost acc3 = acc2.push(KeyTree::Index(K_DEVICE, l.device));
    let ghost b3 = out@;
    put_u8s(out, &l.digest);
    proof {
        lemma_push_step(start, acc3, trees_u8(l.digest@), b3, out@);
    }
    let ghost acc4 = acc3.push(trees_u8(l.digest@));
    let ghost b4 = out@;
    put_affines(out, &l.grid);
    proof {
        lemma_push_step(start, acc4, trees_affine(l.grid@), b4, out@);
    }
    let ghost acc5 = acc4.push(trees_affine(l.grid@));
    let ghost b5 = out@;
    put_affines(out, &l.block);
    proof {
        lemma_push_step(start, acc5, trees_affine(l.block@), b5, out@);
    }
    let ghost acc6 = acc5.push(trees_affine(l.block@));
    let ghost b6 = out@;
    put_opt_index(out, K_DEVICE, &l.peer);
    proof {
        lemma_push_step(start, acc6, tree_opt_index(K_DEVICE, l.peer), b6, out@);
    }
    let ghost acc7 = acc6.push(tree_opt_index(K_DEVICE, l.peer));
    let ghost b7 = out@;
    put_args(out, &l.args);
    proof {
        lemma_push_step(start, acc7, trees_arg(l.args@), b7, out@);
    }
    let ghost acc8 = acc7.push(trees_arg(l.args@));
    let ghost b8 = out@;
    put_opt_index(out, K_COMM, &l.comm);
    proof {
        lemma_push_step(start, acc8, tree_opt_index(K_COMM, l.comm), b8, out@);
    }
    let ghost acc9 = acc8.push(tree_opt_index(K_COMM, l.comm));
    put_close(out);
    proof {
        lemma_node_bytes(start, acc9, enc_from(acc9, 0));
        assert(acc9 =~= seq![
            KeyTree::Index(K_KERNEL, l.kernel),
            KeyTree::Index(K_RANK, l.rank),
            KeyTree::Index(K_DEVICE, l.device),
            trees_u8(l.digest@),
            trees_affine(l.grid@),
            trees_affine(l.block@),
            tree_opt_index(K_DEVICE, l.peer),
            trees_arg(l.args@),
            tree_opt_index(K_COMM, l.comm),
        ]);
        assert(out@ =~= start + enc(KeyTree::Node(acc9)));
    }
}

pub(super) proof fn lemma_launch_den(a: LaunchData, b: LaunchData)
    requires
        tree_launch(a) == tree_launch(b),
    ensures
        a.den() == b.den(),
{
    reveal(LaunchData::den);
    let sa = seq![
        KeyTree::Index(K_KERNEL, a.kernel),
        KeyTree::Index(K_RANK, a.rank),
        KeyTree::Index(K_DEVICE, a.device),
        trees_u8(a.digest@),
        trees_affine(a.grid@),
        trees_affine(a.block@),
        tree_opt_index(K_DEVICE, a.peer),
        trees_arg(a.args@),
        tree_opt_index(K_COMM, a.comm),
    ];
    let sb = seq![
        KeyTree::Index(K_KERNEL, b.kernel),
        KeyTree::Index(K_RANK, b.rank),
        KeyTree::Index(K_DEVICE, b.device),
        trees_u8(b.digest@),
        trees_affine(b.grid@),
        trees_affine(b.block@),
        tree_opt_index(K_DEVICE, b.peer),
        trees_arg(b.args@),
        tree_opt_index(K_COMM, b.comm),
    ];
    assert(sa[0] == sb[0] && sa[1] == sb[1] && sa[2] == sb[2] && sa[3] == sb[3] && sa[4] == sb[4]
        && sa[5] == sb[5]);
    lemma_u8s(a.digest@, b.digest@);
    assert(a.digest@ =~= b.digest@);
    lemma_affines_eq(a.grid@, b.grid@);
    lemma_affines_eq(a.block@, b.block@);
    assert(sa[6] == sb[6]);
    assert(sa[7] == sb[7] && sa[8] == sb[8]);
    lemma_opt_index_eq(K_DEVICE, a.peer, b.peer);
    lemma_opt_index_eq(K_COMM, a.comm, b.comm);
    lemma_args(a.args@, b.args@);
    assert(a.args@.map_values(|x: ArgData| x.den()) =~= b.args@.map_values(|x: ArgData| x.den()));
}

/// Equal optional-index trees are equal options.
pub(super) proof fn lemma_opt_index_eq(k: u64, a: Option<u64>, b: Option<u64>)
    requires
        tree_opt_index(k, a) == tree_opt_index(k, b),
    ensures
        a == b,
{
    match (a, b) {
        (Some(x), Some(y)) => {
            assert(seq![KeyTree::Index(k, x)][0] == seq![KeyTree::Index(k, y)][0]);
        },
        (None, Some(y)) => {
            assert(seq![KeyTree::Index(k, y)].len() == 1);
        },
        (Some(x), None) => {
            assert(seq![KeyTree::Index(k, x)].len() == 1);
        },
        _ => {},
    }
}

/// Equal argument trees denote the same slot.
pub(super) proof fn lemma_arg_den(a: ArgData, b: ArgData)
    requires
        tree_arg(a) == tree_arg(b),
    ensures
        a.den() == b.den(),
{
    if let (KeyTree::Node(sa), KeyTree::Node(sb)) = (tree_arg(a), tree_arg(b)) {
        assert(sa == sb);
        assert(sa[0] == sb[0]);
        match (a, b) {
            (ArgData::Ptr { buffer: b1, offset: o1 }, ArgData::Ptr { buffer: b2, offset: o2 }) => {
                assert(sa[1] == sb[1] && sa[2] == sb[2]);
                assert(b1.0 == b2.0);
                lemma_affine_at_den(b1.0, o1, o2);
            },
            (ArgData::Scalar { value: v1, .. }, ArgData::Scalar { value: v2, .. }) => {
                assert(sa[1] == sb[1] && sa[2] == sb[2]);
                lemma_affine_den(v1, v2);
            },
            // Two forms have two tags, and the tags are equal.
            (ArgData::Ptr { .. }, _) | (ArgData::Scalar { .. }, _) | (ArgData::Null, _) => {},
        }
    }
}

pub(super) fn put_event(out: &mut Vec<Tok>, e: &EventData)
    ensures
        final(out)@ == old(out)@ + enc(tree_event(*e)),
{
    let ghost start = out@;
    put_open(out);
    proof {
        lemma_open(start, out@);
    }
    let ghost acc0 = Seq::<KeyTree>::empty();
    let ghost b0 = out@;
    put_launches(out, &e.launches);
    proof {
        lemma_push_step(start, acc0, trees_launch(e.launches@), b0, out@);
    }
    let ghost acc1 = acc0.push(trees_launch(e.launches@));
    let ghost b1 = out@;
    put_u64s(out, &e.preds);
    proof {
        lemma_push_step(start, acc1, trees_u64(e.preds@), b1, out@);
    }
    let ghost acc2 = acc1.push(trees_u64(e.preds@));
    let ghost b2 = out@;
    put_views(out, &e.reads);
    proof {
        lemma_push_step(start, acc2, trees_view(e.reads@), b2, out@);
    }
    let ghost acc3 = acc2.push(trees_view(e.reads@));
    let ghost b3 = out@;
    put_views(out, &e.writes);
    proof {
        lemma_push_step(start, acc3, trees_view(e.writes@), b3, out@);
    }
    let ghost acc4 = acc3.push(trees_view(e.writes@));
    let ghost b4 = out@;
    put_asserts(out, &e.int_pre);
    proof {
        lemma_push_step(start, acc4, trees_assert(e.int_pre@), b4, out@);
    }
    let ghost acc5 = acc4.push(trees_assert(e.int_pre@));
    let ghost b5 = out@;
    put_asserts(out, &e.int_post);
    proof {
        lemma_push_step(start, acc5, trees_assert(e.int_post@), b5, out@);
    }
    let ghost acc6 = acc5.push(trees_assert(e.int_post@));
    put_close(out);
    proof {
        lemma_node_bytes(start, acc6, enc_from(acc6, 0));
        assert(acc6 =~= seq![
            trees_launch(e.launches@),
            trees_u64(e.preds@),
            trees_view(e.reads@),
            trees_view(e.writes@),
            trees_assert(e.int_pre@),
            trees_assert(e.int_post@),
        ]);
        assert(out@ =~= start + enc(KeyTree::Node(acc6)));
    }
}

pub(super) proof fn lemma_event_den(a: EventData, b: EventData)
    requires
        tree_event(a) == tree_event(b),
    ensures
        a.den() == b.den(),
{
    reveal(EventData::den);
    let sa = seq![
        trees_launch(a.launches@),
        trees_u64(a.preds@),
        trees_view(a.reads@),
        trees_view(a.writes@),
        trees_assert(a.int_pre@),
        trees_assert(a.int_post@),
    ];
    let sb = seq![
        trees_launch(b.launches@),
        trees_u64(b.preds@),
        trees_view(b.reads@),
        trees_view(b.writes@),
        trees_assert(b.int_pre@),
        trees_assert(b.int_post@),
    ];
    assert(sa[0] == sb[0] && sa[1] == sb[1] && sa[2] == sb[2] && sa[3] == sb[3] && sa[4] == sb[4]
        && sa[5] == sb[5]);
    lemma_launches(a.launches@, b.launches@);
    assert(a.launches@.map_values(|l: LaunchData| l.den()) =~= b.launches@.map_values(
        |l: LaunchData| l.den(),
    ));
    lemma_u64s(a.preds@, b.preds@);
    assert(a.preds@.map_values(|p: u64| EventId(p as nat)) =~= b.preds@.map_values(
        |p: u64| EventId(p as nat),
    ));
    lemma_views(a.reads@, b.reads@);
    assert(views_den(a.reads@) =~= views_den(b.reads@));
    lemma_views(a.writes@, b.writes@);
    assert(views_den(a.writes@) =~= views_den(b.writes@));
    lemma_asserts(a.int_pre@, b.int_pre@);
    assert(asserts_den(a.int_pre@) =~= asserts_den(b.int_pre@));
    lemma_asserts(a.int_post@, b.int_post@);
    assert(asserts_den(a.int_post@) =~= asserts_den(b.int_post@));
}

// ---------------------------------------------------------------- Operands, ports, body, outputs
/// An operand that goes on from the item before: its port and body node, and its term.
fn put_carry(out: &mut Vec<Tok>, init: u64, body: u64, cont: &AffineData)
    ensures
        final(out)@ == old(out)@ + enc(
            tree_operand(OperandData::Carry { init, body, cont: *cont }),
        ),
{
    let ghost start = out@;
    put_open(out);
    put_leaf(out, 2);
    put_leaf(out, init);
    put_leaf(out, body);
    put_affine(out, cont);
    put_close(out);
    proof {
        lemma_node4(
            start,
            KeyTree::Number(2),
            KeyTree::Number(init),
            KeyTree::Number(body),
            tree_affine(*cont),
            out@,
        );
    }
}

/// The items of an extended operand: the last one, and how far apart they stand.
fn put_own_items(out: &mut Vec<Tok>, own: &OwnItemsData)
    ensures
        final(out)@ == old(out)@ + enc(tree_own_items(*own)),
{
    let ghost start = out@;
    put_open(out);
    put_affine(out, &own.last);
    put_leaf(out, own.every);
    put_close(out);
    proof {
        lemma_node2(start, tree_affine(own.last), KeyTree::Number(own.every), out@);
    }
}

/// An extended operand: its port and body node, its count and its items.
fn put_extended(out: &mut Vec<Tok>, init: u64, body: u64, count: &AffineData, own: &OwnItemsData)
    ensures
        final(out)@ == old(out)@ + enc(
            tree_operand(OperandData::Extended { init, body, count: *count, own: *own }),
        ),
{
    let ghost start = out@;
    put_open(out);
    put_leaf(out, 3);
    put_leaf(out, init);
    put_leaf(out, body);
    put_affine(out, count);
    put_own_items(out, own);
    put_close(out);
    proof {
        lemma_node5(
            start,
            KeyTree::Number(3),
            KeyTree::Number(init),
            KeyTree::Number(body),
            tree_affine(*count),
            tree_own_items(*own),
            out@,
        );
    }
}

pub(super) fn put_operand(out: &mut Vec<Tok>, o: &OperandData)
    ensures
        final(out)@ == old(out)@ + enc(tree_operand(*o)),
{
    let ghost start = out@;
    let (tag, x): (u64, u64) = match o {
        OperandData::Input(p) => (0, *p),
        OperandData::Body(b) => (1, *b),
        OperandData::Carry { init, body, cont } => {
            put_carry(out, *init, *body, cont);
            return;
        },
        OperandData::Extended { init, body, count, own } => {
            put_extended(out, *init, *body, count, own);
            return;
        },
    };
    put_open(out);
    put_leaf(out, tag);
    put_leaf(out, x);
    put_close(out);
    proof {
        lemma_node2(start, KeyTree::Number(tag), KeyTree::Number(x), out@);
        assert(tree_operand(*o) == KeyTree::Node(seq![KeyTree::Number(tag), KeyTree::Number(x)]));
    }
}

proof fn lemma_own_items_den(a: OwnItemsData, b: OwnItemsData)
    requires
        tree_own_items(a) == tree_own_items(b),
    ensures
        a.den() == b.den(),
{
    if let (KeyTree::Node(sa), KeyTree::Node(sb)) = (tree_own_items(a), tree_own_items(b)) {
        assert(sa[0] == sb[0] && sa[1] == sb[1]);
        lemma_affine_den(a.last, b.last);
    }
}

pub(super) proof fn lemma_operand_den(a: OperandData, b: OperandData)
    requires
        tree_operand(a) == tree_operand(b),
    ensures
        a.den() == b.den(),
{
    if let (KeyTree::Node(sa), KeyTree::Node(sb)) = (tree_operand(a), tree_operand(b)) {
        assert(sa == sb);
        assert(sa[0] == sb[0] && sa[1] == sb[1]);
        if let (OperandData::Carry { cont: ca, .. }, OperandData::Carry { cont: cb, .. }) = (a, b) {
            assert(sa[2] == sb[2] && sa[3] == sb[3]);
            lemma_affine_den(ca, cb);
        }
        if let (
            OperandData::Extended { init: _, body: _, count: ca, own: oa },
            OperandData::Extended { init: _, body: _, count: cb, own: ob },
        ) = (a, b) {
            assert(sa[2] == sb[2] && sa[3] == sb[3] && sa[4] == sb[4]);
            lemma_affine_den(ca, cb);
            lemma_own_items_den(oa, ob);
        }
    }
}

pub(super) fn put_port(out: &mut Vec<Tok>, p: &PortData)
    ensures
        final(out)@ == old(out)@ + enc(tree_port(*p)),
{
    let ghost start = out@;
    put_open(out);
    put_view(out, &p.view);
    put_affine(out, &p.members);
    put_affines(out, &p.zero);
    put_opt_u64(out, &p.mirror);
    put_opt_pin(out, &p.pin);
    put_close(out);
    proof {
        lemma_node5(
            start,
            tree_view(p.view),
            tree_affine(p.members),
            trees_affine(p.zero@),
            tree_opt_u64(p.mirror),
            tree_opt_pin(p.pin),
            out@,
        );
    }
}

pub(super) proof fn lemma_port_den(a: PortData, b: PortData)
    requires
        tree_port(a) == tree_port(b),
    ensures
        a.den() == b.den(),
{
    let sa = seq![
        tree_view(a.view),
        tree_affine(a.members),
        trees_affine(a.zero@),
        tree_opt_u64(a.mirror),
        tree_opt_pin(a.pin),
    ];
    let sb = seq![
        tree_view(b.view),
        tree_affine(b.members),
        trees_affine(b.zero@),
        tree_opt_u64(b.mirror),
        tree_opt_pin(b.pin),
    ];
    assert(sa[0] == sb[0] && sa[1] == sb[1] && sa[2] == sb[2] && sa[3] == sb[3] && sa[4] == sb[4]);
    lemma_view_den(a.view, b.view);
    lemma_affine_den(a.members, b.members);
    lemma_affines_eq(a.zero@, b.zero@);
    lemma_opt_u64_den(a.mirror, b.mirror);
    lemma_opt_pin_den(a.pin, b.pin);
}

pub(super) fn put_body(out: &mut Vec<Tok>, b: &BodyNodeData)
    ensures
        final(out)@ == old(out)@ + enc(tree_body(*b)),
{
    let ghost start = out@;
    put_open(out);
    put_index(out, K_OP, b.op);
    put_operands(out, &b.args);
    put_affine(out, &b.len);
    put_close(out);
    proof {
        lemma_node3(
            start,
            KeyTree::Index(K_OP, b.op),
            trees_operand(b.args@),
            tree_affine(b.len),
            out@,
        );
    }
}

pub(super) proof fn lemma_body_den(a: BodyNodeData, b: BodyNodeData)
    requires
        tree_body(a) == tree_body(b),
    ensures
        a.den() == b.den(),
{
    let sa = seq![KeyTree::Index(K_OP, a.op), trees_operand(a.args@), tree_affine(a.len)];
    let sb = seq![KeyTree::Index(K_OP, b.op), trees_operand(b.args@), tree_affine(b.len)];
    assert(sa[0] == sb[0] && sa[1] == sb[1] && sa[2] == sb[2]);
    lemma_operands(a.args@, b.args@);
    assert(a.args@.map_values(|o: OperandData| o.den()) =~= b.args@.map_values(
        |o: OperandData| o.den(),
    ));
    lemma_affine_den(a.len, b.len);
}

pub(super) fn put_output(out: &mut Vec<Tok>, o: &OutputData)
    ensures
        final(out)@ == old(out)@ + enc(tree_output(*o)),
{
    let ghost start = out@;
    put_open(out);
    put_view(out, &o.view);
    put_operand(out, &o.source);
    put_affines(out, &o.live);
    put_opt_pin(out, &o.pin);
    put_close(out);
    proof {
        lemma_node4(
            start,
            tree_view(o.view),
            tree_operand(o.source),
            trees_affine(o.live@),
            tree_opt_pin(o.pin),
            out@,
        );
    }
}

pub(super) proof fn lemma_output_den(a: OutputData, b: OutputData)
    requires
        tree_output(a) == tree_output(b),
    ensures
        a.den() == b.den(),
{
    let sa = seq![
        tree_view(a.view),
        tree_operand(a.source),
        trees_affine(a.live@),
        tree_opt_pin(a.pin),
    ];
    let sb = seq![
        tree_view(b.view),
        tree_operand(b.source),
        trees_affine(b.live@),
        tree_opt_pin(b.pin),
    ];
    assert(sa[0] == sb[0] && sa[1] == sb[1] && sa[2] == sb[2] && sa[3] == sb[3]);
    lemma_view_den(a.view, b.view);
    lemma_operand_den(a.source, b.source);
    lemma_affines_eq(a.live@, b.live@);
    lemma_opt_pin_den(a.pin, b.pin);
}

} // verus!
