//! How a step's client inputs reach the devices: each rank's host copies them from the step's inbox
//! block into that rank's own pinned staging memory, and a device copy takes them from there to the
//! rank.
//!
//! Three values take this way: the input row `x`, the sampler's words and its position. Every unit
//! is a plain copy (no body node): it names the client's value itself, in and out, so the graph
//! gains no node. Each value has, for each rank, one host copy (`inbox_copy`) and one device copy
//! (`stage_copy`), the latter enqueued on that rank's stream.
//!
//! Staging is per rank because each rank has its own upload memory and fills it from the step
//! record that rank 0 broadcasts. No host buffer is shared by two ranks' uploads.
//!
//! The inbox block stands for that one record. So "both ranks see the same words and position",
//! which the replicated sampler needs, rests on two duties of the engine that this file does not
//! discharge: every rank holds rank 0's record (the trusted broadcast), and every rank's host
//! writes its staging from it (the host copies' contracts, which are trusted). The engine also owes
//! the inbox itself: block `k` holds record `k`'s inputs, and only the host copies read it.
//!
//! The sampler asks that no position is negative (`pos_fact`). The device's copy promises it of the
//! rank's table, word for word what the sampler asks, and asks nothing: no contract states a fact
//! about a word in host memory. The engine writes the positions itself and checks the bytes it
//! staged before it submits the copy. A copy faults only on a value that is missing or not finite,
//! however large: a word or a position may lie outside the range of the logits' format
//! (`ingress_meets`).
//!
//! The inbox and staging buffers are arguments like any other: record `k`'s launch points the inbox
//! buffers into block `k`.
#[cfg(verus_keep_ghost)]
use crate::block::{block_read, block_write, whole_of};
use crate::copy::*;
#[cfg(verus_keep_ghost)]
use crate::deploy::{p_posb, p_rowb, p_wdb};
use crate::joint::*;
use crate::local::*;
use crate::model::*;
#[cfg(verus_keep_ghost)]
use crate::ranks::{p_h, p_xrow, row_elem_bytes, step_id, t_x};
use crate::same_text::*;
use crate::sampler::*;
use crate::table::*;
use crate::tile::*;
use crate::unit::*;
use crate::units::*;
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::*;
use coral_spec::model::graph::*;
use coral_spec::execution::memory::View;
use coral_spec::execution::memory::*;
use crate::terms::*;
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- One value's way in
/// A client value of a step: its node, its length, and its rows in the inbox, in each rank's
/// staging and on each rank.
pub struct Feed {
    pub node: GraphNodeId,
    pub len: nat,
    pub inbox: View,
    pub stage: spec_fn(nat) -> View,
    pub on_rank: spec_fn(nat) -> View,
    /// The buffer of the inbox, of rank `r`'s staging, and rank `r`'s own.
    pub places: spec_fn(nat) -> (BufferId, BufferId, BufferId),
    /// The size of each, in bytes.
    pub bytes: ParamId,
    /// The kernel ids of the host copy and of the device copies.
    pub host_kernel: nat,
    pub rank_kernel: nat,
}

/// The three client values.
pub enum Client {
    Row,
    Words,
    Pos,
}

/// Rank `r`'s staging buffer of value `v`, in host memory.
pub open spec fn b_stage(v: Client, r: nat) -> BufferId {
    match v {
        Client::Row => BufferId(74 + r),
        Client::Words => BufferId(76 + r),
        Client::Pos => BufferId(78 + r),
    }
}

/// The inbox buffer of value `v`, in host memory: its part of the step's block.
pub open spec fn b_inbox(v: Client) -> BufferId {
    match v {
        Client::Row => BufferId(80),
        Client::Words => BufferId(81),
        Client::Pos => BufferId(82),
    }
}

/// The input rows in buffer `b`, laid out as on a rank.
pub open spec fn t_row(b: BufferId) -> Tile {
    Tile { buffer: b, width: row_elem_bytes(), items: Some(p_b()), stride: p_xrow(), len: p_h() }
}

/// The view of value `v` over buffer `b`, wherever on its way in the buffer is.
pub open spec fn feed_at(v: Client, b: BufferId, c: SampleCodecs) -> View {
    match v {
        Client::Row => tile_view(t_row(b), c.word),
        Client::Words => table_view(b, 4, words(), c.word),
        Client::Pos => table_view(b, 8, 1, c.long),
    }
}

/// Value `v`'s node, its length (an input row has `h` elements) and its place among the copies'
/// kernel ids.
pub open spec fn feed_value(v: Client, h: nat) -> (GraphNodeId, nat, nat) {
    match v {
        Client::Row => (n_x(), h, 0),
        Client::Words => (n_words(), words(), 1),
        Client::Pos => (n_pos(), 1, 2),
    }
}

/// The size of value `v`'s buffers, in bytes.
pub open spec fn feed_bytes(v: Client) -> ParamId {
    match v {
        Client::Row => p_rowb(),
        Client::Words => p_wdb(),
        Client::Pos => p_posb(),
    }
}

/// The three values' feeds; an input row has `h` elements.
pub open spec fn feed(v: Client, h: nat, c: SampleCodecs) -> Feed {
    let (node, len, k) = feed_value(v, h);
    let stage = |r: nat| feed_at(v, b_stage(v, r), c);
    let on_rank = |r: nat| feed_at(v, b_rank(v, r), c);
    Feed {
        node,
        len,
        inbox: feed_at(v, b_inbox(v), c),
        stage,
        on_rank,
        places: |r: nat| (b_inbox(v), b_stage(v, r), b_rank(v, r)),
        bytes: feed_bytes(v),
        host_kernel: 14 + k,
        rank_kernel: 17 + k,
    }
}

// ---------------------------------------------------------------- The units
/// The host's copy of the step's inbox block into rank `r`'s staging.
pub open spec fn inbox_copy(f: Feed, r: nat) -> Copy {
    let (from, to) = ((f.places)(r).0, (f.places)(r).1);
    Copy {
        launch: copying(launch(f.host_kernel, r, 2), from, to, param(f.bytes)),
        items: param(p_b()),
        src: f.inbox,
        dst: (f.stage)(r),
        read: block_read(whole_of(from, f.bytes)),
        write: block_write(whole_of(to, f.bytes)),
    }
}

/// Rank `r`'s copy of its staging into its own memory.
pub open spec fn stage_copy(f: Feed, r: nat) -> Copy {
    let (from, to) = ((f.places)(r).1, (f.places)(r).2);
    Copy {
        launch: upload_launch(f.rank_kernel, r, from, to, f.bytes),
        items: param(p_b()),
        src: (f.stage)(r),
        dst: (f.on_rank)(r),
        read: block_read(whole_of(from, f.bytes)),
        write: block_write(whole_of(to, f.bytes)),
    }
}

// ---------------------------------------------------------------- A copy that promises an integer
// fact
/// The contract of the copy `c` that promises the facts `post` of what it wrote: `copy_contract(c)`
/// but for them. Opaque: `lemma_fact_copy`.
#[verifier::opaque]
pub open spec fn fact_copy(c: Copy, post: Seq<MemAssert>) -> KernelContract {
    KernelContract {
        events: seq![
            AtomicEvent {
                launches: seq![c.launch],
                preds: seq![],
                reads: seq![c.read],
                writes: seq![c.write],
                int_pre: seq![],
                int_post: post,
            },
        ],
        ..copy_contract(c)
    }
}

pub proof fn lemma_fact_copy(c: Copy, post: Seq<MemAssert>)
    ensures
        fact_copy(c, post).events == seq![
            AtomicEvent {
                launches: seq![c.launch],
                preds: seq![],
                reads: seq![c.read],
                writes: seq![c.write],
                int_pre: seq![],
                int_post: post,
            },
        ],
        copy_contract(c).events.len() == 1,
        copy_contract(c).events[0].writes == seq![c.write],
        fact_copy(c, post).items == copy_contract(c).items,
        fact_copy(c, post).inputs == copy_contract(c).inputs,
        fact_copy(c, post).body == copy_contract(c).body,
        fact_copy(c, post).outputs == copy_contract(c).outputs,
{
    reveal(fact_copy);
    reveal(copy_contract);
}

/// The facts change neither ports nor outputs.
proof fn lemma_fact_text(c: Copy, post: Seq<MemAssert>)
    ensures
        same_text(copy_contract(c), fact_copy(c, post)),
{
    lemma_fact_copy(c, post);
    lemma_copy_contract(c);
}

/// **The facts change nothing a binding must show.**
pub proof fn lemma_fact_binding(
    w: EvaluationContext,
    c: Copy,
    post: Seq<MemAssert>,
    t: TargetName,
    args: Args,
    names: Names,
    m: Mem,
)
    requires
        binding_ok(w, copy_contract(c), copy_binding(t), args, names, m),
    ensures
        binding_ok(w, fact_copy(c, post), copy_binding(t), args, names, m),
{
    hide(binding_ok);
    lemma_fact_text(c, post);
    lemma_same_text_binds(w, copy_contract(c), fact_copy(c, post), copy_binding(t), args, names, m);
}

/// Nor what the copy must leave unwritten.
pub proof fn lemma_fact_words(c: Copy, post: Seq<MemAssert>, t: TargetName, ev: UnitEvent)
    requires
        copy_no_index_words(ev.args, c, t),
    ensures
        words_stable(fact_copy(c, post), copy_binding(t), ev),
{
    let (k1, k2, bd) = (copy_contract(c), fact_copy(c, post), copy_binding(t));
    lemma_fact_copy(c, post);
    lemma_copy_contract(c);
    lemma_copy_words(c, t, ev);
    assert(ints_hold(k1.events[0].int_pre, ev.events[0].m0, ev.args));
    assert(unit_index_words(entry(ev), ev.args, k2, bd) =~= unit_index_words(
        entry(ev),
        ev.args,
        k1,
        bd,
    ));
}

// ---------------------------------------------------------------- The client values' contracts
/// No position in the table `b` is negative: one `i64` word a row. On a rank's own table this is
/// `pos_fact`.
pub open spec fn long_fact(b: BufferId) -> MemAssert {
    MemAssert::AllHold {
        rank: 1,
        bounds: seq![param(p_b())],
        guards: seq![],
        conclusion: aff(
            lin(0, seq![]),
            seq![
                (
                    1int,
                    Word { buffer: b, index: lin(0, seq![(1int, dim(0))]), kind: WordKind::I64 },
                ),
            ],
        ),
    }
}

pub proof fn lemma_long_fact(q: nat)
    ensures
        long_fact(b_pos(q)) == pos_fact(q),
{
}

/// What the device's copy of value `v` promises of the buffer `to`: positions are not negative.
pub open spec fn feed_facts(v: Client, to: BufferId) -> Seq<MemAssert> {
    match v {
        Client::Pos => seq![long_fact(to)],
        _ => seq![],
    }
}

/// Rank `r`'s own buffer of value `v`.
pub open spec fn b_rank(v: Client, r: nat) -> BufferId {
    match v {
        Client::Row => t_x(r).buffer,
        Client::Words => b_words(r),
        Client::Pos => b_pos(r),
    }
}

/// The host's copy of value `v` into rank `r`'s staging. `stage_contract` is rank `r`'s copy of it
/// from there.
pub open spec fn inbox_contract(v: Client, r: nat, h: nat, c: SampleCodecs) -> KernelContract {
    copy_contract(inbox_copy(feed(v, h, c), r))
}

pub open spec fn stage_contract(v: Client, r: nat, h: nat, c: SampleCodecs) -> KernelContract {
    fact_copy(stage_copy(feed(v, h, c), r), feed_facts(v, b_rank(v, r)))
}

// ---------------------------------------------------------------- What a step supplies
/// The batch's items name different steps, and the value has `n` elements, at least one, at each.
#[verifier::opaque]
pub open spec fn feed_names(
    w: EvaluationContext,
    names: Names,
    node: GraphNodeId,
    n: nat,
    b: nat,
) -> bool {
    &&& 0 < n
    &&& forall|i: int|
        #![trigger names.contains_key(ItemKey { group: -2, index: i })]
        0 <= i < b ==> names.contains_key(ItemKey { group: -2, index: i }) && (
        w.operator_graph.lens)(step_id(names, i, node)) == n
    &&& forall|i: int, j: int|
        0 <= i < b && 0 <= j < b && i != j ==> #[trigger] names[ItemKey { group: -2, index: i }]
            != #[trigger] names[ItemKey { group: -2, index: j }]
}

/// `v` holds a row of `n` elements an item, in bytes of its own, and reads no index word.
#[verifier::opaque]
pub open spec fn feed_view(m: Mem, args: Args, v: View, n: nat, b: nat) -> bool {
    &&& view_shaped(v) && view_no_index_words(v) && view_single(v, args, m)
    &&& joint_owned(args, m, v, b)
    &&& forall|i: int| 0 <= i < b ==> #[trigger] joint_stored(args, m, v, i, n)
}

/// A tile's rows are such a view.
pub proof fn lemma_feed_tile(m: Mem, args: Args, t: Tile, codec: CodecId, n: nat, b: nat)
    requires
        tile_packed(args, t, b, n),
    ensures
        feed_view(m, args, tile_view(t, codec), n, b),
{
    reveal(feed_view);
    lemma_tile_view(t, codec);
    lemma_view_single_plain(tile_view(t, codec), args, m);
    lemma_tile_no_index_words(t, codec);
    lemma_tile_within(m, args, t, codec, b, n);
    lemma_tile_injective(m, args, t, codec, b, n);
    lemma_tile_defined(m, args, t, codec, b, n);
    assert forall|i: int| 0 <= i < b implies #[trigger] joint_stored(
        args,
        m,
        tile_view(t, codec),
        i,
        n,
    ) by {
        lemma_tile_row(m, args, t, codec, b, n, i);
    }
}

/// So is a packed integer table.
pub proof fn lemma_feed_table(
    m: Mem,
    args: Args,
    t: BufferId,
    width: nat,
    n: nat,
    codec: CodecId,
    b: nat,
)
    requires
        table_ok(args, t, b),
    ensures
        feed_view(m, args, table_view(t, width, n, codec), n, b),
{
    reveal(feed_view);
    lemma_table_view(t, width, n, codec);
    lemma_view_single_plain(table_view(t, width, n, codec), args, m);
    lemma_table_plain(t, width, n, codec);
    lemma_table_owned(m, args, t, width, n, codec, b);
    assert forall|i: int| 0 <= i < b implies #[trigger] joint_stored(
        args,
        m,
        table_view(t, width, n, codec),
        i,
        n,
    ) by {
        lemma_table_row(m, args, t, width, n, codec, b, i);
    }
}

// ---------------------------------------------------------------- The binding
/// Item `i` of a client value's copy is step `names[(-2, i)]`.
proof fn lemma_feed_key(m: Mem, args: Args, names: Names, node: GraphNodeId, i: int)
    requires
        names.contains_key(ItemKey { group: -2, index: i }),
    ensures
        item_step(m, args, names, copy_binding(item_target(node)), i) == Some(
            names[ItemKey { group: -2, index: i }],
        ),
        member_id(m, args, names, item_target(node), i, 0) == Some(step_id(names, i, node)),
{
    lemma_copy_bound(item_target(node));
    lemma_item_target(node);
    lemma_item_key(m, args, seq![i], node);
    lemma_item_key(m, args, seq![i, 0], node);
}

/// **A copy of a client value between two such views is a valid unit**: it moves the value under
/// its own name.
pub proof fn lemma_feed_copy_ok(
    w: EvaluationContext,
    c: Copy,
    node: GraphNodeId,
    args: Args,
    names: Names,
    m: Mem,
    n: nat,
    b: nat,
)
    requires
        c.items == param(p_b()),
        args.ints.contains_key(p_b()) && args.ints[p_b()] == b,
        feed_view(m, args, c.src, n, b),
        feed_view(m, args, c.dst, n, b),
        feed_names(w, names, node, n, b),
    ensures
        copy_ok(w, c, item_target(node), args, names, m, b),
        copy_no_index_words(args, c, item_target(node)),
        binding_ok(w, copy_contract(c), copy_binding(item_target(node)), args, names, m),
{
    let t = item_target(node);
    lemma_item_target(node);
    lemma_lin_var(args, Seq::empty(), Var::Param(p_b()), b as int);
    reveal(feed_view);
    lemma_view_reads_no_index_words(args, c.src, t);
    lemma_view_reads_no_index_words(args, c.dst, t);
    assert forall|i: int| 0 <= i < b implies #[trigger] copy_item(w, c, t, args, names, m, i) by {
        lemma_feed_item(w, c, node, args, names, m, n, b, i);
    }
    assert forall|i1: int, i2: int|
        0 <= i1 < b && 0 <= i2 < b && i1 != i2 implies #[trigger] item_step(
        m,
        args,
        names,
        copy_binding(t),
        i1,
    ) != #[trigger] item_step(m, args, names, copy_binding(t), i2) by {
        reveal(feed_names);
        let (k1, k2) = (ItemKey { group: -2, index: i1 }, ItemKey { group: -2, index: i2 });
        assert(names[k1] != names[k2]);
        lemma_feed_key(m, args, names, node, i1);
        lemma_feed_key(m, args, names, node, i2);
    }
    lemma_copy_intro(w, c, t, args, names, m, b);
    lemma_copy_binding(w, c, t, args, names, m, b);
}

/// Its item `i`: the value, whole, on both sides.
proof fn lemma_feed_item(
    w: EvaluationContext,
    c: Copy,
    node: GraphNodeId,
    args: Args,
    names: Names,
    m: Mem,
    n: nat,
    b: nat,
    i: int,
)
    requires
        0 <= i < b,
        feed_view(m, args, c.src, n, b),
        feed_view(m, args, c.dst, n, b),
        feed_names(w, names, node, n, b),
    ensures
        copy_item(w, c, item_target(node), args, names, m, i),
{
    reveal(feed_names);
    reveal(feed_view);
    let k = ItemKey { group: -2, index: i };
    assert(names.contains_key(k));
    assert((w.operator_graph.lens)(step_id(names, i, node)) == n);
    lemma_feed_key(m, args, names, node, i);
    assert(joint_stored(args, m, c.src, i, n) && joint_stored(args, m, c.dst, i, n));
    reveal(copy_item);
}

// ---------------------------------------------------------------- The three values
/// The step's buffers for the client values are placed, with `b` rows, and an input row has `h`
/// elements.
#[verifier::opaque]
pub open spec fn feeds_placed(args: Args, h: nat, b: nat) -> bool {
    &&& args.ints.contains_key(p_b()) && args.ints[p_b()] == b
    &&& tile_packed(args, t_row(b_inbox(Client::Row)), b, h)
    &&& tile_packed(args, t_row(b_stage(Client::Row, 0)), b, h) && tile_packed(
        args,
        t_row(b_stage(Client::Row, 1)),
        b,
        h,
    )
    &&& tile_packed(args, t_x(0), b, h) && tile_packed(args, t_x(1), b, h)
    &&& table_ok(args, b_inbox(Client::Words), b)
    &&& table_ok(args, b_stage(Client::Words, 0), b) && table_ok(args, b_stage(Client::Words, 1), b)
    &&& table_ok(args, b_words(0), b) && table_ok(args, b_words(1), b)
    &&& table_ok(args, b_inbox(Client::Pos), b)
    &&& table_ok(args, b_stage(Client::Pos, 0), b) && table_ok(args, b_stage(Client::Pos, 1), b)
    &&& table_ok(args, b_pos(0), b) && table_ok(args, b_pos(1), b)
}

/// Every view of a value's way in holds its rows.
pub proof fn lemma_feed_views(
    v: Client,
    c: SampleCodecs,
    m: Mem,
    args: Args,
    h: nat,
    b: nat,
    r: nat,
)
    requires
        feeds_placed(args, h, b),
        r < 2,
    ensures
        feed_view(m, args, feed(v, h, c).inbox, feed(v, h, c).len, b),
        feed_view(m, args, (feed(v, h, c).stage)(r), feed(v, h, c).len, b),
        feed_view(m, args, (feed(v, h, c).on_rank)(r), feed(v, h, c).len, b),
{
    reveal(feeds_placed);
    assert(t_x(r) == t_row(t_x(r).buffer));
    match v {
        Client::Row => {
            lemma_feed_tile(m, args, t_row(b_inbox(v)), c.word, h, b);
            lemma_feed_tile(m, args, t_row(b_stage(v, r)), c.word, h, b);
            lemma_feed_tile(m, args, t_x(r), c.word, h, b);
        },
        Client::Words => {
            lemma_feed_table(m, args, b_inbox(v), 4, words(), c.word, b);
            lemma_feed_table(m, args, b_stage(v, r), 4, words(), c.word, b);
            lemma_feed_table(m, args, b_words(r), 4, words(), c.word, b);
        },
        Client::Pos => {
            lemma_feed_table(m, args, b_inbox(v), 8, 1, c.long, b);
            lemma_feed_table(m, args, b_stage(v, r), 8, 1, c.long, b);
            lemma_feed_table(m, args, b_pos(r), 8, 1, c.long, b);
        },
    }
}

/// **The host's copy of each client value into each rank's staging is a valid unit.**
pub proof fn lemma_inbox_copy_ok(
    w: EvaluationContext,
    v: Client,
    r: nat,
    c: SampleCodecs,
    args: Args,
    names: Names,
    m: Mem,
    h: nat,
    b: nat,
)
    requires
        r < 2,
        feeds_placed(args, h, b),
        feed_names(w, names, feed(v, h, c).node, feed(v, h, c).len, b),
    ensures
        copy_ok(
            w,
            inbox_copy(feed(v, h, c), r),
            item_target(feed(v, h, c).node),
            args,
            names,
            m,
            b,
        ),
        copy_no_index_words(args, inbox_copy(feed(v, h, c), r), item_target(feed(v, h, c).node)),
        binding_ok(
            w,
            inbox_contract(v, r, h, c),
            copy_binding(item_target(feed(v, h, c).node)),
            args,
            names,
            m,
        ),
{
    let f = feed(v, h, c);
    lemma_feed_views(v, c, m, args, h, b, r);
    assert(args.ints.contains_key(p_b()) && args.ints[p_b()] == b) by {
        reveal(feeds_placed);
    }
    lemma_feed_copy_ok(w, inbox_copy(f, r), f.node, args, names, m, f.len, b);
}

/// **Each rank's copy of each client value is a valid unit.**
pub proof fn lemma_stage_copy_ok(
    w: EvaluationContext,
    v: Client,
    r: nat,
    c: SampleCodecs,
    args: Args,
    names: Names,
    m: Mem,
    h: nat,
    b: nat,
)
    requires
        r < 2,
        feeds_placed(args, h, b),
        feed_names(w, names, feed(v, h, c).node, feed(v, h, c).len, b),
    ensures
        copy_ok(
            w,
            stage_copy(feed(v, h, c), r),
            item_target(feed(v, h, c).node),
            args,
            names,
            m,
            b,
        ),
        copy_no_index_words(args, stage_copy(feed(v, h, c), r), item_target(feed(v, h, c).node)),
        binding_ok(
            w,
            stage_contract(v, r, h, c),
            copy_binding(item_target(feed(v, h, c).node)),
            args,
            names,
            m,
        ),
{
    let f = feed(v, h, c);
    lemma_feed_views(v, c, m, args, h, b, r);
    assert(args.ints.contains_key(p_b()) && args.ints[p_b()] == b) by {
        reveal(feeds_placed);
    }
    lemma_feed_copy_ok(w, stage_copy(f, r), f.node, args, names, m, f.len, b);
    lemma_fact_binding(
        w,
        stage_copy(f, r),
        feed_facts(v, b_rank(v, r)),
        item_target(f.node),
        args,
        names,
        m,
    );
}

} // verus!
