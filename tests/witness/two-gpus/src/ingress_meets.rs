//! The copies of a step's client inputs (`ingress_copy`) meet their contracts, on any execution of
//! one item whose bytes hold the value before and after.
#[cfg(verus_keep_ghost)]
use crate::block::{block_read, word_of};
use crate::copy::*;
#[cfg(verus_keep_ghost)]
use crate::deploy::{b_readback, read_contract};
use crate::ingress_copy::*;
use crate::one_item::*;
use crate::packed_rows::*;
use crate::ranks::*;
use crate::sampler::*;
use crate::table::*;
use crate::terms::*;
use crate::tile::*;
use crate::unit::*;
use crate::units::*;
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::*;
use coral_spec::model::graph::*;
use coral_spec::execution::memory::View; // explicit: vstd's prelude also exports a `View` trait
use coral_spec::execution::memory::*;
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- Any copy with facts
/// **A copy of one item meets its contract** when its launch touched only its event's two views,
/// left its promised facts true, and its port and its output hold `x`.
pub proof fn lemma_fact_copy_meets(
    c: Copy,
    post: Seq<MemAssert>,
    sem: Sem,
    ev: UnitEvent,
    x: Tensor,
)
    requires
        ev.events.len() == 1,
        event_confined(fact_copy(c, post), ev, 0),
        eval_linear(ev.args, Seq::empty(), c.items) == Some(1int),
        row_reads(sem.codecs, entry(ev), ev.args, c.src, x),
        row_stores(sem.codecs, exit(ev), ev.args, c.dst, x),
    ensures
        meets(fact_copy(c, post), sem, ev),
        no_item_faulted(sem.codecs, fact_copy(c, post), ev),
{
    let k = fact_copy(c, post);
    lemma_fact_copy(c, post);
    lemma_copy_contract(c);
    lemma_aff_without_words(entry(ev), ev.args, Seq::empty(), c.items);
    lemma_events_safe(k, ev);
    assert(one_item(k, ev)) by {
        reveal(one_item);
    }
    assert(copies_port(k)) by {
        reveal(copies_port);
    }
    lemma_copy_meets(k, sem, ev, x);
}

/// **A plain copy of one item meets its contract** when its launch touched only its event's two
/// views, and its port and its output hold `x`.
pub proof fn lemma_plain_copy_meets(c: Copy, sem: Sem, ev: UnitEvent, x: Tensor)
    requires
        ev.events.len() == 1,
        event_confined(copy_contract(c), ev, 0),
        eval_linear(ev.args, Seq::empty(), c.items) == Some(1int),
        row_reads(sem.codecs, entry(ev), ev.args, c.src, x),
        row_stores(sem.codecs, exit(ev), ev.args, c.dst, x),
    ensures
        meets(copy_contract(c), sem, ev),
        no_item_faulted(sem.codecs, copy_contract(c), ev),
{
    let k = copy_contract(c);
    lemma_copy_contract(c);
    lemma_aff_without_words(entry(ev), ev.args, Seq::empty(), c.items);
    lemma_events_safe(k, ev);
    assert(one_item(k, ev)) by {
        reveal(one_item);
    }
    assert(copies_port(k)) by {
        reveal(copies_port);
    }
    lemma_copy_meets(k, sem, ev, x);
}

// ---------------------------------------------------------------- The three values
/// The width of an element of value `v`, and its codec.
pub open spec fn feed_width(v: Client) -> nat {
    match v {
        Client::Row => row_elem_bytes(),
        Client::Words => 4,
        Client::Pos => 8,
    }
}

/// See `feed_width`.
pub open spec fn feed_codec(v: Client, c: SampleCodecs) -> CodecId {
    match v {
        Client::Row => c.word,
        Client::Words => c.word,
        Client::Pos => c.long,
    }
}

/// Buffer `b` holds `x` as the one row of value `v`.
pub open spec fn feed_held(
    cx: CodecEnv,
    v: Client,
    c: SampleCodecs,
    m: Mem,
    args: Args,
    b: BufferId,
    x: Tensor,
) -> bool {
    row_decodes(cx, feed_codec(v, c), m, args.base[b], feed_width(v), x)
}

/// Such a view reads and stores what its bytes hold.
pub proof fn lemma_feed_at_holds(
    cx: CodecEnv,
    v: Client,
    c: SampleCodecs,
    m: Mem,
    args: Args,
    b: BufferId,
    x: Tensor,
)
    requires
        feed_held(cx, v, c, m, args, b, x),
        v is Row ==> tile_ok(args, t_row(b), 1, x.len()),
        !(v is Row) ==> table_ok(args, b, 1),
        v is Words ==> x.len() == words(),
        v is Pos ==> x.len() == 1,
    ensures
        row_reads(cx, m, args, feed_at(v, b, c), x),
        row_stores(cx, m, args, feed_at(v, b, c), x),
{
    match v {
        Client::Row => lemma_tile_holds(cx, m, args, t_row(b), c.word, x),
        Client::Words => lemma_table_holds(cx, m, args, b, 4, c.word, x),
        Client::Pos => lemma_table_holds(cx, m, args, b, 8, c.long, x),
    }
}

/// The three buffers of value `v` for rank `r` are placed for one row, and `feed`'s views are those
/// over them.
proof fn lemma_feed_placed(v: Client, c: SampleCodecs, args: Args, h: nat, r: nat)
    requires
        feeds_placed(args, h, 1),
        r < 2,
    ensures
        eval_linear(args, Seq::empty(), param(p_b())) == Some(1int),
        feed(v, h, c).inbox == feed_at(v, b_inbox(v), c),
        (feed(v, h, c).stage)(r) == feed_at(v, b_stage(v, r), c),
        (feed(v, h, c).on_rank)(r) == feed_at(v, b_rank(v, r), c),
        v is Row ==> tile_ok(args, t_row(b_inbox(v)), 1, h) && tile_ok(
            args,
            t_row(b_stage(v, r)),
            1,
            h,
        ) && tile_ok(args, t_row(b_rank(v, r)), 1, h),
        !(v is Row) ==> table_ok(args, b_inbox(v), 1) && table_ok(args, b_stage(v, r), 1)
            && table_ok(args, b_rank(v, r), 1),
{
    reveal(feeds_placed);
    lemma_lin_var(args, Seq::empty(), Var::Param(p_b()), 1);
    assert(t_x(r) == t_row(t_x(r).buffer));
}

/// **The host's copy of a client value into rank `r`'s staging meets its contract.**
pub proof fn lemma_inbox_meets(
    v: Client,
    r: nat,
    h: nat,
    c: SampleCodecs,
    sem: Sem,
    ev: UnitEvent,
    x: Tensor,
)
    requires
        feeds_placed(ev.args, h, 1),
        r < 2,
        x.len() == feed(v, h, c).len,
        ev.events.len() == 1,
        event_confined(inbox_contract(v, r, h, c), ev, 0),
        feed_held(sem.codecs, v, c, entry(ev), ev.args, b_inbox(v), x),
        feed_held(sem.codecs, v, c, exit(ev), ev.args, b_stage(v, r), x),
    ensures
        meets(inbox_contract(v, r, h, c), sem, ev),
        no_item_faulted(sem.codecs, inbox_contract(v, r, h, c), ev),
{
    lemma_feed_placed(v, c, ev.args, h, r);
    lemma_feed_at_holds(sem.codecs, v, c, entry(ev), ev.args, b_inbox(v), x);
    lemma_feed_at_holds(sem.codecs, v, c, exit(ev), ev.args, b_stage(v, r), x);
    lemma_plain_copy_meets(inbox_copy(feed(v, h, c), r), sem, ev, x);
}

/// **Rank `r`'s copy of a client value from its staging meets its contract.**
pub proof fn lemma_stage_meets(
    v: Client,
    r: nat,
    h: nat,
    c: SampleCodecs,
    sem: Sem,
    ev: UnitEvent,
    x: Tensor,
)
    requires
        feeds_placed(ev.args, h, 1),
        r < 2,
        x.len() == feed(v, h, c).len,
        ev.events.len() == 1,
        event_confined(stage_contract(v, r, h, c), ev, 0),
        feed_held(sem.codecs, v, c, entry(ev), ev.args, b_stage(v, r), x),
        feed_held(sem.codecs, v, c, exit(ev), ev.args, b_rank(v, r), x),
    ensures
        meets(stage_contract(v, r, h, c), sem, ev),
        no_item_faulted(sem.codecs, stage_contract(v, r, h, c), ev),
{
    lemma_feed_placed(v, c, ev.args, h, r);
    lemma_feed_at_holds(sem.codecs, v, c, entry(ev), ev.args, b_stage(v, r), x);
    lemma_feed_at_holds(sem.codecs, v, c, exit(ev), ev.args, b_rank(v, r), x);
    lemma_fact_copy_meets(stage_copy(feed(v, h, c), r), feed_facts(v, b_rank(v, r)), sem, ev, x);
}

// ---------------------------------------------------------------- The host's read
/// The host's read of the tokens meets its contract on any execution that loads only the token
/// buffer's first word and stores nothing: it has no item, so nothing else is asked of it.
pub proof fn lemma_read_meets(codec: CodecId, sem: Sem, ev: UnitEvent)
    requires
        ev.events.len() == 1,
        ev.events[0].loads.subset_of(
            view_footprint(ev.events[0].m0, ev.args, block_read(word_of(b_readback()))),
        ),
        ev.events[0].stores == ISet::<Addr>::empty(),
        same_outside(ev.events[0].m0, ev.events[0].m1, ev.events[0].stores),
    ensures
        meets(read_contract(codec), sem, ev),
        no_item_faulted(sem.codecs, read_contract(codec), ev),
{
    reveal(no_item_faulted);
    let (k, e) = (read_contract(codec), ev.events[0]);
    lemma_read_no_item(codec, entry(ev), ev.args);
    assert(k.events[0].reads[0] == block_read(word_of(b_readback())));
    assert(e.loads.subset_of(views_footprint(e.m0, ev.args, k.events[0].reads)));
    assert(event_ok(k.events[0], ev.args, e));
}

/// The read has no item.
proof fn lemma_read_no_item(codec: CodecId, m: Mem, args: Args)
    ensures
        item_count(m, args, read_contract(codec)) == 0,
{
    lemma_lin_const(args, Seq::empty(), 0);
    lemma_aff_without_words(m, args, Seq::empty(), lin(0, seq![]));
}

} // verus!
