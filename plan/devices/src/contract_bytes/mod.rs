//! A contract's key bytes (`key_bytes`): the contract's normal form, written as bytes. Nothing
//! reads them back.
//!
//! Form: each contract part maps to a tree (`tree_*`), whose leaves are `u64`s, whose index leaves
//! are plan-local numbers of a kind (`K_*`: buffers, parameters, graph nodes, devices, ranks, ops,
//! codecs, kernels, communicators), whose position leaves are places in a buffer, and whose nodes
//! list their children. A struct is a node of its fields in declaration order; a `Vec` is a node of
//! its items; an `Option` is a node of zero or one child; an enum is a node whose first child is
//! the variant's tag. Signed and narrow integers enter as their `u64` value (`i64` by its bit
//! pattern). A tree's tokens (`enc`) are its leaves and its nodes' start and end markers; end
//! markers instead of counts mean no length needs a bound.
//!
//! The normal form (`normal`, `key`) renumbers each kind by first appearance, replaces op and codec
//! numbers by their rows, drops kernel numbers and moves each buffer's positions by one multiple of
//! 256 (`shift`), then adds each buffer's device and the rows. Proof: tokens are prefix-free
//! (`lemma_enc_prefix`) and the token bytes are injective (`lemma_flat_inj`), so equal key bytes
//! give equal normal trees (`lemma_key_bytes_differ`); equal contract trees denote the same
//! contract (`lemma_contract_den`).
#![allow(
    clippy::ptr_arg,
    reason = "the list writers state their bytes over the Vec's view"
)]
use coral_graph_ir::data::*;
use coral_plan_ir::data::*;
use coral_plan_ir::ids::*;
use vstd::prelude::*;

pub mod contract;
pub mod enc;
pub mod events;
pub mod key;
pub mod leaves;
pub mod normal;
pub mod placed;
pub mod views;

pub use key::{key_bytes, normal_rows, same_contract};
pub use enc::*;
use events::*;
use leaves::*;
use views::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::value::WordKindData;

verus! {

// ---------------------------------------------------------------- Kinds of index leaves
/// A frame buffer (`BufferIx`).
pub const K_BUFFER: u64 = 0;

/// A step parameter (`ParamIx`).
pub const K_PARAM: u64 = 1;

/// A graph node's base (`NodeIx`).
pub const K_NODE: u64 = 2;

/// A device.
pub const K_DEVICE: u64 = 3;

/// A rank.
pub const K_RANK: u64 = 4;

/// An op number (a row of the plan's op table).
pub const K_OP: u64 = 5;

/// A codec number (a row of the plan's codec table).
pub const K_CODEC: u64 = 6;

/// A kernel number (dropped by the normal form: the launch's digest names the code).
pub const K_KERNEL: u64 = 7;

/// A collective's communicator.
pub const K_COMM: u64 = 8;

// ---------------------------------------------------------------- Trees of the contract parts
pub closed spec fn tree_i64(x: i64) -> KeyTree {
    KeyTree::Number(x as u64)
}

pub closed spec fn tree_var(v: VarData) -> KeyTree {
    match v {
        VarData::Dim(d) => KeyTree::Node(seq![KeyTree::Number(0), KeyTree::Number(d)]),
        VarData::Param(p) => KeyTree::Node(seq![KeyTree::Number(1), KeyTree::Index(K_PARAM, p.0)]),
        VarData::ItemDiv(m) => KeyTree::Node(seq![KeyTree::Number(2), KeyTree::Number(m)]),
        VarData::ItemMod(m) => KeyTree::Node(seq![KeyTree::Number(3), KeyTree::Number(m)]),
    }
}

pub closed spec fn tree_term(t: (i64, VarData)) -> KeyTree {
    KeyTree::Node(seq![tree_i64(t.0), tree_var(t.1)])
}

pub closed spec fn tree_stride(t: (u64, u64)) -> KeyTree {
    KeyTree::Node(seq![KeyTree::Number(t.0), KeyTree::Index(K_PARAM, t.1)])
}

pub closed spec fn tree_kind(k: WordKindData) -> KeyTree {
    match k {
        WordKindData::U8 => KeyTree::Number(0),
        WordKindData::U32 => KeyTree::Number(1),
        WordKindData::I32 => KeyTree::Number(2),
        WordKindData::U64 => KeyTree::Number(3),
        WordKindData::I64 => KeyTree::Number(4),
    }
}

pub closed spec fn tree_u64(x: u64) -> KeyTree {
    KeyTree::Number(x)
}

pub closed spec fn tree_u8(x: u8) -> KeyTree {
    KeyTree::Number(x as u64)
}

pub closed spec fn tree_linear(l: LinearData) -> KeyTree {
    let LinearData { constant, terms, stride_terms } = l;
    KeyTree::Node(seq![tree_i64(constant), trees_term(terms@), trees_stride(stride_terms@)])
}

/// The width in bytes of a word of kind `k` (a word index counts in it).
pub closed spec fn kind_width(k: WordKindData) -> u64 {
    match k {
        WordKindData::U8 => 1,
        WordKindData::U32 | WordKindData::I32 => 4,
        WordKindData::U64 | WordKindData::I64 => 8,
    }
}

/// A linear form that is a position in buffer `b` counted in units of `w` bytes: its constant is a
/// position leaf.
pub closed spec fn tree_linear_at(b: u64, w: u64, l: LinearData) -> KeyTree {
    let LinearData { constant, terms, stride_terms } = l;
    KeyTree::Node(
        seq![
            KeyTree::Position(b, w, constant as u64),
            trees_term(terms@),
            trees_stride(stride_terms@),
        ],
    )
}

/// An affine form that is a byte offset in buffer `b`.
pub closed spec fn tree_affine_at(b: u64, a: AffineData) -> KeyTree {
    let AffineData { linear, words } = a;
    KeyTree::Node(seq![tree_linear_at(b, 1, linear), trees_word_term(words@)])
}

pub closed spec fn tree_word(w: WordData) -> KeyTree {
    let WordData { buffer, index, kind } = w;
    KeyTree::Node(
        seq![
            KeyTree::Index(K_BUFFER, buffer.0),
            tree_linear_at(buffer.0, kind_width(kind), index),
            tree_kind(kind),
        ],
    )
}

pub closed spec fn tree_word_term(t: (i64, WordData)) -> KeyTree {
    KeyTree::Node(seq![tree_i64(t.0), tree_word(t.1)])
}

pub closed spec fn tree_affine(a: AffineData) -> KeyTree {
    let AffineData { linear, words } = a;
    KeyTree::Node(seq![tree_linear(linear), trees_word_term(words@)])
}

pub closed spec fn tree_cell(c: CellData) -> KeyTree {
    let CellData { buffer, offset, width } = c;
    KeyTree::Node(
        seq![
            KeyTree::Index(K_BUFFER, buffer.0),
            tree_affine_at(buffer.0, offset),
            KeyTree::Number(width),
        ],
    )
}

pub closed spec fn tree_view(v: ViewData) -> KeyTree {
    let ViewData { rank, bounds, guards, cells, write_units, codec, lane } = v;
    KeyTree::Node(
        seq![
            KeyTree::Number(rank),
            trees_linear(bounds@),
            trees_affine(guards@),
            trees_cell(cells@),
            trees_cell(write_units@),
            KeyTree::Index(K_CODEC, codec),
            tree_linear(lane),
        ],
    )
}

pub closed spec fn tree_pin(p: PinData) -> KeyTree {
    let PinData { guards, count } = p;
    KeyTree::Node(seq![trees_affine(guards@), tree_linear(count)])
}

pub closed spec fn tree_opt_pin(o: Option<PinData>) -> KeyTree {
    match o {
        None => KeyTree::Node(Seq::empty()),
        Some(p) => KeyTree::Node(seq![tree_pin(p)]),
    }
}

pub closed spec fn tree_opt_u64(o: Option<u64>) -> KeyTree {
    match o {
        None => KeyTree::Node(Seq::empty()),
        Some(x) => KeyTree::Node(seq![KeyTree::Number(x)]),
    }
}

/// An optional index of kind `k`: a node of zero or one index leaf.
pub closed spec fn tree_opt_index(k: u64, o: Option<u64>) -> KeyTree {
    match o {
        None => KeyTree::Node(Seq::empty()),
        Some(x) => KeyTree::Node(seq![KeyTree::Index(k, x)]),
    }
}

pub closed spec fn tree_node_id(n: NodeIdData) -> KeyTree {
    let NodeIdData { base, sub } = n;
    KeyTree::Node(seq![KeyTree::Index(K_NODE, base.0), KeyTree::Number(sub)])
}

pub closed spec fn tree_target(t: TargetData) -> KeyTree {
    let TargetData { node, group, index, element, pin } = t;
    KeyTree::Node(
        seq![
            tree_node_id(node),
            tree_affine(group),
            tree_affine(index),
            tree_affine(element),
            tree_opt_pin(pin),
        ],
    )
}

/// One family of an `Apart` fact: a node of its fields in declaration order.
pub closed spec fn tree_family(f: FamilyData) -> KeyTree {
    let FamilyData { rank, bounds, guards, value } = f;
    KeyTree::Node(
        seq![
            KeyTree::Number(rank),
            trees_linear(bounds@),
            trees_affine(guards@),
            tree_affine(value),
        ],
    )
}

pub closed spec fn tree_assert(a: AssertData) -> KeyTree {
    match a {
        AssertData::Stores { view, target } => KeyTree::Node(
            seq![KeyTree::Number(0), tree_view(view), tree_target(target)],
        ),
        AssertData::AllHold { rank, bounds, guards, conclusion } => KeyTree::Node(
            seq![
                KeyTree::Number(1),
                KeyTree::Number(rank),
                trees_linear(bounds@),
                trees_affine(guards@),
                tree_affine(conclusion),
            ],
        ),
        AssertData::Distinct { rank, bounds, guards, value } => KeyTree::Node(
            seq![
                KeyTree::Number(2),
                KeyTree::Number(rank),
                trees_linear(bounds@),
                trees_affine(guards@),
                tree_affine(value),
            ],
        ),
        AssertData::Apart { left, right } => KeyTree::Node(
            seq![KeyTree::Number(3), tree_family(left), tree_family(right)],
        ),
    }
}

pub closed spec fn tree_launch(l: LaunchData) -> KeyTree {
    let LaunchData { kernel, rank, device, digest, grid, block, peer, args, comm } = l;
    KeyTree::Node(
        seq![
            KeyTree::Index(K_KERNEL, kernel),
            KeyTree::Index(K_RANK, rank),
            KeyTree::Index(K_DEVICE, device),
            trees_u8(digest@),
            trees_affine(grid@),
            trees_affine(block@),
            tree_opt_index(K_DEVICE, peer),
            trees_arg(args@),
            tree_opt_index(K_COMM, comm),
        ],
    )
}

pub closed spec fn tree_arg(a: ArgData) -> KeyTree {
    match a {
        ArgData::Ptr { buffer, offset } => KeyTree::Node(
            seq![
                KeyTree::Number(0),
                KeyTree::Index(K_BUFFER, buffer.0),
                tree_affine_at(buffer.0, offset),
            ],
        ),
        ArgData::Scalar { value, width } => KeyTree::Node(
            seq![KeyTree::Number(1), tree_affine(value), KeyTree::Number(width)],
        ),
        ArgData::Null => KeyTree::Node(seq![KeyTree::Number(2)]),
    }
}

pub closed spec fn tree_event(e: EventData) -> KeyTree {
    let EventData { launches, preds, reads, writes, int_pre, int_post } = e;
    KeyTree::Node(
        seq![
            trees_launch(launches@),
            trees_u64(preds@),
            trees_view(reads@),
            trees_view(writes@),
            trees_assert(int_pre@),
            trees_assert(int_post@),
        ],
    )
}

pub closed spec fn tree_own_items(o: OwnItemsData) -> KeyTree {
    let OwnItemsData { last, every } = o;
    KeyTree::Node(seq![tree_affine(last), KeyTree::Number(every)])
}

pub closed spec fn tree_operand(o: OperandData) -> KeyTree {
    match o {
        OperandData::Input(p) => KeyTree::Node(seq![KeyTree::Number(0), KeyTree::Number(p)]),
        OperandData::Body(b) => KeyTree::Node(seq![KeyTree::Number(1), KeyTree::Number(b)]),
        OperandData::Carry { init, body, cont } => KeyTree::Node(
            seq![
                KeyTree::Number(2),
                KeyTree::Number(init),
                KeyTree::Number(body),
                tree_affine(cont),
            ],
        ),
        OperandData::Extended { init, body, count, own } => KeyTree::Node(
            seq![
                KeyTree::Number(3),
                KeyTree::Number(init),
                KeyTree::Number(body),
                tree_affine(count),
                tree_own_items(own),
            ],
        ),
    }
}

pub closed spec fn tree_port(p: PortData) -> KeyTree {
    let PortData { view, members, zero, mirror, pin } = p;
    KeyTree::Node(
        seq![
            tree_view(view),
            tree_affine(members),
            trees_affine(zero@),
            tree_opt_u64(mirror),
            tree_opt_pin(pin),
        ],
    )
}

pub closed spec fn tree_body(b: BodyNodeData) -> KeyTree {
    let BodyNodeData { op, args, len } = b;
    KeyTree::Node(seq![KeyTree::Index(K_OP, op), trees_operand(args@), tree_affine(len)])
}

pub closed spec fn tree_output(o: OutputData) -> KeyTree {
    let OutputData { view, source, live, pin } = o;
    KeyTree::Node(
        seq![tree_view(view), tree_operand(source), trees_affine(live@), tree_opt_pin(pin)],
    )
}

/// **The tree of a contract.**
pub closed spec fn tree_contract(c: ContractData) -> KeyTree {
    let ContractData { events, items, inputs, body, outputs } = c;
    KeyTree::Node(
        seq![
            trees_event(events@),
            tree_affine(items),
            trees_port(inputs@),
            trees_body(body@),
            trees_output(outputs@),
        ],
    )
}

pub closed spec fn trees_term(s: Seq<(i64, VarData)>) -> KeyTree {
    KeyTree::Node(s.map_values(|e: (i64, VarData)| tree_term(e)))
}

pub closed spec fn trees_word_term(s: Seq<(i64, WordData)>) -> KeyTree {
    KeyTree::Node(s.map_values(|e: (i64, WordData)| tree_word_term(e)))
}

} // verus!
// ---------------------------------------------------------------- Lists: a tree, a writer and a
// den lemma per item type
/// `$trees(s)` is the node of `s`'s item trees, and `$put_all` writes it with `$put` per item.
macro_rules! list_put {
    ($trees:ident, $put_all:ident, $elem:ty, $tree:ident, $put:ident) => {
        verus! {
            pub closed spec fn $trees(s: Seq<$elem>) -> KeyTree {
                KeyTree::Node(s.map_values(|e: $elem| $tree(e)))
            }

            fn $put_all(out: &mut Vec<Tok>, v: &Vec<$elem>)
                ensures
                    final(out)@ == old(out)@ + enc($trees(v@)),
            {
                hide($tree);
                let ghost start = out@;
                let ghost m = v@.map_values(|e: $elem| $tree(e));
                put_open(out);
                let mut i: usize = 0;
                proof {
                    lemma_from_unfold(m.subrange(0, 0), 0);
                }
                while i < v.len()
                    invariant
                        i <= v@.len(),
                        m == v@.map_values(|e: $elem| $tree(e)),
                        out@ == start + seq![Tok::Open] + enc_from(m.subrange(0, i as int), 0),
                    decreases v@.len() - i,
                {
                    $put(out, &v[i]);
                    proof {
                        assert(m[i as int] == $tree(v@[i as int]));
                        lemma_from_push(m.subrange(0, i as int), m[i as int], 0);
                        assert(m.subrange(0, i + 1) =~= m.subrange(0, i as int).push(m[i as int]));
                        assert(out@ =~= start + seq![Tok::Open] + enc_from(m.subrange(0, i + 1), 0));
                    }
                    i += 1;
                }
                put_close(out);
                proof {
                    assert(m.subrange(0, v@.len() as int) =~= m);
                    lemma_node_bytes(start, m, enc_from(m, 0));
                    assert(out@ =~= start + seq![Tok::Open] + enc_from(m, 0) + seq![Tok::Close]);
                }
            }
        }
    };
}

/// `list_put!` plus `$lemma_all`: lists with equal trees have items that denote the same, by
/// `$lemma` per item.
macro_rules! list_of {
    ($trees:ident, $put_all:ident, $lemma_all:ident, $elem:ty, $tree:ident, $put:ident, $lemma:ident) => {
        list_put!($trees, $put_all, $elem, $tree, $put);
        verus! {
            proof fn $lemma_all(a: Seq<$elem>, b: Seq<$elem>)
                requires
                    $trees(a) == $trees(b),
                ensures
                    a.len() == b.len(),
                    forall|i: int| 0 <= i < a.len() ==> #[trigger] a[i].den() == b[i].den(),
            {
                let ma = a.map_values(|e: $elem| $tree(e));
                let mb = b.map_values(|e: $elem| $tree(e));
                assert(ma == mb);
                assert(ma.len() == a.len() && mb.len() == b.len());
                assert forall|i: int| 0 <= i < a.len() implies #[trigger] a[i].den() == b[i].den() by {
                    assert(ma[i] == mb[i]);
                    $lemma(a[i], b[i]);
                }
            }
        }
    };
}

/// The same for items that are pairs or plain integers (their den is spelled at the use site).
macro_rules! list_raw {
    ($trees:ident, $put_all:ident, $lemma_all:ident, $elem:ty, $tree:ident, $put:ident, $lemma:ident) => {
        list_put!($trees, $put_all, $elem, $tree, $put);
        verus! {
            proof fn $lemma_all(a: Seq<$elem>, b: Seq<$elem>)
                requires
                    $trees(a) == $trees(b),
                ensures
                    a.len() == b.len(),
                    forall|i: int| 0 <= i < a.len() ==> #[trigger] a[i] == b[i],
            {
                let ma = a.map_values(|e: $elem| $tree(e));
                let mb = b.map_values(|e: $elem| $tree(e));
                assert(ma == mb);
                assert(ma.len() == a.len() && mb.len() == b.len());
                assert forall|i: int| 0 <= i < a.len() implies #[trigger] a[i] == b[i] by {
                    assert(ma[i] == mb[i]);
                    $lemma(a[i], b[i]);
                }
            }
        }
    };
}

list_raw!(
    trees_stride,
    put_strides,
    lemma_strides,
    (u64, u64),
    tree_stride,
    put_stride,
    lemma_stride
);
list_raw!(
    trees_u64,
    put_u64s,
    lemma_u64s,
    u64,
    tree_u64,
    put_u64_ref,
    lemma_u64
);
list_raw!(trees_u8, put_u8s, lemma_u8s, u8, tree_u8, put_u8_ref, lemma_u8);
list_of!(
    trees_linear,
    put_linears,
    lemma_linears,
    LinearData,
    tree_linear,
    put_linear,
    lemma_linear_den
);
list_of!(
    trees_affine,
    put_affines,
    lemma_affines,
    AffineData,
    tree_affine,
    put_affine,
    lemma_affine_den
);
list_of!(
    trees_cell,
    put_cells,
    lemma_cells,
    CellData,
    tree_cell,
    put_cell,
    lemma_cell_den
);
list_of!(
    trees_view,
    put_views,
    lemma_views,
    ViewData,
    tree_view,
    put_view,
    lemma_view_den
);
list_of!(
    trees_assert,
    put_asserts,
    lemma_asserts,
    AssertData,
    tree_assert,
    put_assert,
    lemma_assert_den
);
list_of!(
    trees_arg,
    put_args,
    lemma_args,
    ArgData,
    tree_arg,
    put_arg,
    lemma_arg_den
);
list_of!(
    trees_launch,
    put_launches,
    lemma_launches,
    LaunchData,
    tree_launch,
    put_launch,
    lemma_launch_den
);
list_of!(
    trees_operand,
    put_operands,
    lemma_operands,
    OperandData,
    tree_operand,
    put_operand,
    lemma_operand_den
);
list_of!(
    trees_event,
    put_events,
    lemma_events,
    EventData,
    tree_event,
    put_event,
    lemma_event_den
);
list_of!(
    trees_port,
    put_ports,
    lemma_ports,
    PortData,
    tree_port,
    put_port,
    lemma_port_den
);
list_of!(
    trees_body,
    put_bodies,
    lemma_bodies,
    BodyNodeData,
    tree_body,
    put_body,
    lemma_body_den
);
list_of!(
    trees_output,
    put_outputs,
    lemma_outputs,
    OutputData,
    tree_output,
    put_output,
    lemma_output_den
);
