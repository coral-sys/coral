//! **The engine's side, generic**: one launch over two stores in one piece of memory, as a hybrid
//! model has them. Each store writes its index tables, one per request and table; the engine
//! uploads each where the store's kind reads it (`place_of_table`) and builds each store's record
//! from the plan's facts over the memory that the uploads leave (`record_of`), which holds every
//! table there (`lemma_upload_tables`). The clock moves once, each store commits once, then the
//! launch is sent; a session whose send failed is `broken`. A store's own call keeps the other's
//! regions (`call_kept`, `lemma_other_kept`).
//! The engine carries each store's invariant across the other's moves (`lemma_inv_kept`): the two
//! stores own regions apart. It names neither store.
use coral_plan_dataflow::kept_cells::PlanStore;
use coral_runtime_plugin::plugin::step_state::{StepOwnership, StepStateBinding};
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::step_state::{
    entry_fact_lent, exit_fact_written, stays_for, store_owns, tables_in, units_named_lent,
    StoreRecord,
};
#[cfg(verus_keep_ghost)]
use coral_slot_ownership::SlotRegion;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::{addr_plus, read_bytes, Addr, BufferId, Mem};
use coral_spec::execution::memory::{Args, Names};
use vstd::prelude::*;

verus! {

/// Why a send failed.
#[derive(Debug, PartialEq, Eq)]
pub enum SendError {
    /// The queue took no launch.
    Refused,
}

/// The queue that takes a launch: the words of each table, uploaded where the store's kind reads
/// them, then the launch. A device implements it; the tests have one that keeps what it was sent.
pub trait LaunchQueue {
    /// Uploads `words` from word `first` of buffer `buffer` on.
    fn upload(&mut self, buffer: u64, first: u64, words: &[u32]);

    /// Starts the launch.
    fn send(&mut self) -> Result<(), SendError>;
}

/// What the engine knows of a store's record before the upload: the store as the plans see it, the
/// plan, the launch's arguments and the names of its keys.
pub ghost struct RecordPlan {
    /// The store as the plans see it.
    pub store: PlanStore,
    /// The plan.
    pub plan: int,
    /// The launch's arguments.
    pub args: Args,
    /// Which step each key means.
    pub names: Names,
}

/// Byte `o` of the image of `words`, four bytes a word, little-endian.
#[verifier::opaque]
pub open spec fn byte_of(words: Seq<int>, o: int) -> u8 {
    let w = words[o / 4];
    let b = if o % 4 == 0 {
        w % 256
    } else if o % 4 == 1 {
        (w / 256) % 256
    } else if o % 4 == 2 {
        ((w / 256) / 256) % 256
    } else {
        (((w / 256) / 256) / 256) % 256
    };
    b as u8
}

/// The byte offset of address `a` past the start of table place `p`.
pub open spec fn offset_in(args: Args, p: (BufferId, int, int), a: Addr) -> int {
    a.offset - args.base[p.0].offset - 4 * p.1
}

/// Address `a` lies in the block of place `p` that the tables of `n` requests fill.
pub open spec fn in_block(args: Args, p: (BufferId, int, int), n: int, a: Addr) -> bool {
    a.device == args.base[p.0].device && 0 <= offset_in(args, p, a) < 4 * (n * p.2)
}

/// The blocks of different tables do not overlap.
pub open spec fn blocks_apart(args: Args, places: Seq<(BufferId, int, int)>, n: int) -> bool {
    forall|t: int, u: int, a: Addr|
        0 <= t < places.len() && 0 <= u < places.len() && t != u && #[trigger] in_block(
            args,
            places[t],
            n,
            a,
        ) ==> !#[trigger] in_block(args, places[u], n, a)
}

/// The table whose block holds address `a`.
pub open spec fn block_of(args: Args, places: Seq<(BufferId, int, int)>, n: int, a: Addr) -> int {
    choose|t: int| 0 <= t < places.len() && in_block(args, places[t], n, a)
}

/// **The memory that the uploads leave**: table `t` of request `q` from word
/// `first_t + q * stride_t` of buffer `buffer_t` on.
#[verifier::opaque]
pub open spec fn upload_mem(
    args: Args,
    places: Seq<(BufferId, int, int)>,
    n: int,
    tabs: spec_fn(int, int) -> Seq<int>,
) -> Mem {
    Mem {
        bytes: IMap::new(
            |a: Addr|
                {
                    let t = block_of(args, places, n, a);
                    let o = offset_in(args, places[t], a);
                    (exists|u: int| 0 <= u < places.len() && in_block(args, places[u], n, a)) && (o
                        / 4) % places[t].2 < tabs((o / 4) / places[t].2, t).len()
                },
            |a: Addr|
                {
                    let t = block_of(args, places, n, a);
                    let o = offset_in(args, places[t], a);
                    byte_of(tabs((o / 4) / places[t].2, t), 4 * ((o / 4) % places[t].2) + o % 4)
                },
        ),
    }
}

/// **A store's record of the launch**: the plan's facts over the memory that the uploads of its
/// batch's tables leave.
pub open spec fn record_of<S: StepStateBinding>(
    s: S,
    batch: S::Batch,
    p: RecordPlan,
) -> StoreRecord {
    StoreRecord {
        store: p.store,
        plan: p.plan,
        args: p.args,
        tables: upload_mem(
            p.args,
            s.table_place(p.plan),
            S::requests(batch) as int,
            |q: int, t: int| s.index_table(batch, q, t),
        ),
        names: p.names,
    }
}

/// The store's tables fit their places: each place's buffer is an argument, its stride holds each
/// table, its block ends within the 32-bit word range, and the blocks are apart.
pub open spec fn tables_fit<S: StepStateBinding>(
    s: S,
    batch: S::Batch,
    plan: int,
    args: Args,
) -> bool {
    let (places, n) = (s.table_place(plan), S::requests(batch) as int);
    &&& blocks_apart(args, places, n)
    &&& forall|t: int|
        0 <= t < places.len() ==> args.base.contains_key((#[trigger] places[t]).0) && 0
            < places[t].2 && places[t].1 + n * places[t].2 < 4294967296 && 0 <= places[t].1
    &&& forall|q: int, t: int|
        0 <= q < n && 0 <= t < places.len() ==> (#[trigger] s.index_table(batch, q, t)).len()
            <= places[t].2
}

/// A word's four bytes, little-endian, add up to it.
proof fn lemma_word_bytes(w: int)
    requires
        0 <= w < 4294967296,
    ensures
        w % 256 + 256 * ((w / 256) % 256) + 65536 * (((w / 256) / 256) % 256) + 16777216 * ((((w
            / 256) / 256) / 256) % 256) == w,
{
    let (q0, q1, q2) = (w / 256, (w / 256) / 256, ((w / 256) / 256) / 256);
    assert(w == 256 * q0 + w % 256);
    assert(q0 == 256 * q1 + q0 % 256);
    assert(q1 == 256 * q2 + q1 % 256);
    assert(q2 < 256 && q2 % 256 == q2);
}

/// Byte `j` of word `k` of table `t` of request `q` lies in the memory that the uploads leave.
proof fn lemma_upload_byte(
    args: Args,
    places: Seq<(BufferId, int, int)>,
    n: int,
    tabs: spec_fn(int, int) -> Seq<int>,
    q: int,
    t: int,
    k: int,
    j: int,
)
    requires
        0 <= q < n && 0 <= t < places.len() && blocks_apart(args, places, n),
        args.base.contains_key(places[t].0) && 0 < places[t].2,
        0 <= k < tabs(q, t).len() <= places[t].2 && 0 <= j < 4,
    ensures
        ({
            let (m, p) = (upload_mem(args, places, n, tabs), places[t]);
            let a = addr_plus(addr_plus(args.base[p.0], 4 * ((p.1 + q * p.2) + k)), j);
            &&& m.bytes.contains_key(a)
            &&& m.bytes[a] == byte_of(tabs(q, t), 4 * k + j)
        }),
{
    let (b, f, stride) = places[t];
    let a = addr_plus(addr_plus(args.base[b], 4 * ((f + q * stride) + k)), j);
    vstd::arithmetic::div_mod::lemma_fundamental_div_mod_converse(q * stride + k, stride, q, k);
    vstd::arithmetic::mul::lemma_mul_inequality(q + 1, n, stride);
    vstd::arithmetic::mul::lemma_mul_is_distributive_add_other_way(stride, q, 1);
    assert(q * stride + k < n * stride);
    let o = offset_in(args, places[t], a);
    assert(o == 4 * (q * stride + k) + j);
    vstd::arithmetic::div_mod::lemma_fundamental_div_mod_converse(o, 4, q * stride + k, j);
    assert(in_block(args, places[t], n, a));
    assert(block_of(args, places, n, a) == t);
    assert((o / 4) / stride == q && (o / 4) % stride == k && o % 4 == j);
    assert(exists|u: int| 0 <= u < places.len() && in_block(args, places[u], n, a));
    reveal(upload_mem);
}

/// Word `k` of table `t` of request `q` reads back from the memory that the uploads leave.
proof fn lemma_upload_word(
    args: Args,
    places: Seq<(BufferId, int, int)>,
    n: int,
    tabs: spec_fn(int, int) -> Seq<int>,
    q: int,
    t: int,
    k: int,
)
    requires
        0 <= q < n && 0 <= t < places.len() && blocks_apart(args, places, n),
        args.base.contains_key(places[t].0) && 0 < places[t].2,
        0 <= k < tabs(q, t).len() <= places[t].2 && 0 <= tabs(q, t)[k] < 4294967296,
    ensures
        read_bytes(
            upload_mem(args, places, n, tabs),
            addr_plus(args.base[places[t].0], 4 * ((places[t].1 + q * places[t].2) + k)),
            4,
        ) matches Some(bs) && coral_spec::execution::memory::le_u32(bs) == tabs(q, t)[k],
{
    let m = upload_mem(args, places, n, tabs);
    let (b, f, stride) = places[t];
    let a = addr_plus(args.base[b], 4 * ((f + q * stride) + k));
    let words = tabs(q, t);
    lemma_upload_byte(args, places, n, tabs, q, t, k, 0);
    lemma_upload_byte(args, places, n, tabs, q, t, k, 1);
    lemma_upload_byte(args, places, n, tabs, q, t, k, 2);
    lemma_upload_byte(args, places, n, tabs, q, t, k, 3);
    assert forall|j: int| 0 <= j < 4 implies #[trigger] m.bytes.contains_key(addr_plus(a, j)) by {}
    let bs = Seq::new(4, |j: int| m.bytes[addr_plus(a, j)]);
    assert(read_bytes(m, a, 4) == Some(bs));
    assert forall|j: int| 0 <= j < 4 implies #[trigger] bs[j] == byte_of(words, 4 * k + j) by {}
    lemma_bytes_le(words, k, bs);
}

/// Four bytes that are the image of word `k` of `words` read back as that word.
proof fn lemma_bytes_le(words: Seq<int>, k: int, bs: Seq<u8>)
    requires
        0 <= k < words.len() && 0 <= words[k] < 4294967296 && bs.len() == 4,
        forall|j: int| 0 <= j < 4 ==> #[trigger] bs[j] == byte_of(words, 4 * k + j),
    ensures
        coral_spec::execution::memory::le_u32(bs) == words[k],
{
    reveal(byte_of);
    let w = words[k];
    assert((4 * k + 0) / 4 == k && (4 * k + 0) % 4 == 0);
    assert((4 * k + 1) / 4 == k && (4 * k + 1) % 4 == 1);
    assert((4 * k + 2) / 4 == k && (4 * k + 2) % 4 == 2);
    assert((4 * k + 3) / 4 == k && (4 * k + 3) % 4 == 3);
    assert(bs[0] == byte_of(words, 4 * k + 0) && bs[1] == byte_of(words, 4 * k + 1));
    assert(bs[2] == byte_of(words, 4 * k + 2) && bs[3] == byte_of(words, 4 * k + 3));
    assert(bs[0] as int == w % 256);
    assert(bs[1] as int == (w / 256) % 256);
    assert(bs[2] as int == ((w / 256) / 256) % 256);
    assert(bs[3] as int == (((w / 256) / 256) / 256) % 256);
    lemma_word_bytes(w);
}

/// **The memory that the uploads leave holds table `t` of request `q` where it was put.**
proof fn lemma_upload_tables(
    args: Args,
    places: Seq<(BufferId, int, int)>,
    n: int,
    tabs: spec_fn(int, int) -> Seq<int>,
    q: int,
    t: int,
)
    requires
        0 <= q < n && 0 <= t < places.len() && blocks_apart(args, places, n),
        args.base.contains_key(places[t].0) && 0 < places[t].2,
        tabs(q, t).len() <= places[t].2,
        forall|k: int| 0 <= k < tabs(q, t).len() ==> 0 <= #[trigger] tabs(q, t)[k] < 4294967296,
    ensures
        tables_in(
            upload_mem(args, places, n, tabs),
            args,
            places[t].0,
            places[t].1 + q * places[t].2,
            tabs(q, t),
        ),
{
    reveal(tables_in);
    let m = upload_mem(args, places, n, tabs);
    let (b, f, stride) = places[t];
    assert forall|k: int| 0 <= k < tabs(q, t).len() implies (#[trigger] read_bytes(
        m,
        addr_plus(args.base[b], 4 * ((f + q * stride) + k)),
        4,
    ) matches Some(bs) && coral_spec::execution::memory::le_u32(bs) == tabs(q, t)[k]) by {
        lemma_upload_word(args, places, n, tabs, q, t, k);
    }
}

/// Writes and uploads every table of every batched request, at its place.
fn upload_store<S: StepStateBinding, Q: LaunchQueue>(
    s: &S,
    batch: &S::Batch,
    plan: u64,
    args: Ghost<Args>,
    queue: &mut Q,
)
    requires
        s.keeps(*batch) && tables_fit(*s, *batch, plan as int, args@),
    ensures
        forall|q: int, t: int, k: int|
            0 <= q < S::requests(*batch) && 0 <= t < s.table_place(plan as int).len() && 0 <= k
                < s.index_table(*batch, q, t).len() ==> 0 <= #[trigger] s.index_table(
                *batch,
                q,
                t,
            )[k] < 4294967296,
{
    let n = S::request_count(batch);
    let tables = s.table_count(plan);
    let ghost places = s.table_place(plan as int);
    let mut t: usize = 0;
    while t < tables
        invariant
            t <= tables && tables == places.len() && n == S::requests(*batch),
            s.keeps(*batch) && tables_fit(*s, *batch, plan as int, args@),
            places == s.table_place(plan as int),
            forall|q: int, u: int, k: int|
                0 <= q < n && 0 <= u < t && 0 <= k < s.index_table(*batch, q, u).len() ==> 0
                    <= #[trigger] s.index_table(*batch, q, u)[k] < 4294967296,
        decreases tables - t,
    {
        let (b, f, stride) = s.place_of_table(plan, t);
        assert(0 <= places[t as int].1 && places[t as int].1 + n * places[t as int].2 < 4294967296);
        let mut q: usize = 0;
        while q < n
            invariant
                q <= n && t < tables && tables == places.len() && n == S::requests(*batch),
                s.keeps(*batch) && tables_fit(*s, *batch, plan as int, args@),
                places == s.table_place(plan as int),
                (BufferId(b as nat), f as int, stride as int) == places[t as int],
                f + n * stride < 4294967296,
                forall|x: int, u: int, k: int|
                    0 <= x < n && 0 <= u < t && 0 <= k < s.index_table(*batch, x, u).len() ==> 0
                        <= #[trigger] s.index_table(*batch, x, u)[k] < 4294967296,
                forall|x: int, k: int|
                    0 <= x < q && 0 <= k < s.index_table(*batch, x, t as int).len() ==> 0
                        <= #[trigger] s.index_table(*batch, x, t as int)[k] < 4294967296,
            decreases n - q,
        {
            let mut words: Vec<u32> = Vec::new();
            s.write_index_table(batch, q, t, &mut words);
            assert(words@.map_values(|w: u32| w as int) =~= s.index_table(
                *batch,
                q as int,
                t as int,
            ));
            assert forall|k: int| 0 <= k < s.index_table(*batch, q as int, t as int).len() implies 0
                <= #[trigger] s.index_table(*batch, q as int, t as int)[k] < 4294967296 by {
                assert(s.index_table(*batch, q as int, t as int)[k] == words@[k] as int);
            }
            proof {
                vstd::arithmetic::mul::lemma_mul_inequality(q as int, n as int, stride as int);
            }
            assert(q * stride <= n * stride);
            queue.upload(b, f + (q as u64) * stride, words.as_slice());
            q += 1;
        }
        t += 1;
    }
}

/// Two places of stores apart own no region together.
proof fn lemma_places_apart(p: (bool, int), r: (bool, int), g: SlotRegion)
    requires
        p != r,
    ensures
        !(store_owns(p, g) && store_owns(r, g)),
{
    reveal(store_owns);
    if store_owns(p, g) && store_owns(r, g) {
        let u = choose|u: int|
            g == if p.0 {
                SlotRegion::host(p.1, u)
            } else {
                SlotRegion::device(p.1, u)
            };
        let v = choose|v: int|
            g == if r.0 {
                SlotRegion::host(r.1, v)
            } else {
                SlotRegion::device(r.1, v)
            };
        SlotRegion::lemma_apart(p.1, u, r.1, v);
        SlotRegion::lemma_apart(r.1, v, p.1, u);
    }
}

/// **What a store's own call keeps**: the authority's clock, completion evidence and transfers'
/// outcomes, its log (which only grows, by transfer records), and every region the store does not
/// own.
pub open spec fn call_kept(place: (bool, int), was: StepOwnership, now: StepOwnership) -> bool {
    &&& now.inv() && now.id() == was.id() && now.evidence() == was.evidence()
    &&& now.log().len() >= was.log().len() && now.log().take(was.log().len() as int) == was.log()
    &&& forall|k: int|
        was.log().len() <= k < now.log().len() ==> (#[trigger] now.log()[k]).launch == 0
    &&& forall|g: SlotRegion|
        #![trigger now.share_count(g)]
        #![trigger now.has_region(g)]
        !store_owns(place, g) ==> now.share_count(g) == was.share_count(g) && now.has_region(g)
            == was.has_region(g)
}

/// **A commit of the store at `place` keeps the regions of the store at `other`**: it frames every
/// region its own store does not own, and the two own regions apart.
proof fn lemma_commit_kept(
    place: (bool, int),
    other: (bool, int),
    was: StepOwnership,
    now: StepOwnership,
)
    requires
        place != other && now.id() == was.id(),
        was.launched() == now.launched() && was.completed() == now.completed(),
        was.log().len() <= now.log().len() && now.log().take(was.log().len() as int) == was.log(),
        forall|g: SlotRegion|
            #![trigger now.share_count(g)]
            #![trigger now.has_region(g)]
            !store_owns(place, g) ==> now.share_count(g) == was.share_count(g) && now.has_region(g)
                == was.has_region(g),
    ensures
        stays_for(other, was, now),
{
    reveal(stays_for);
    assert forall|g: SlotRegion|
        #![trigger now.share_count(g)]
        #![trigger now.has_region(g)]
        store_owns(other, g) implies now.share_count(g) == was.share_count(g) && now.has_region(g)
        == was.has_region(g) by {
        lemma_places_apart(place, other, g);
    }
}

/// **Another store's own call leaves a store's invariant as it was**: the two own regions apart.
pub proof fn lemma_other_kept<B: StepStateBinding>(
    b: B,
    place: (bool, int),
    was: StepOwnership,
    now: StepOwnership,
)
    requires
        call_kept(place, was, now) && b.inv(was) && place != b.store_place(),
    ensures
        b.inv(now),
{
    reveal(stays_for);
    assert forall|g: SlotRegion|
        #![trigger now.share_count(g)]
        #![trigger now.has_region(g)]
        store_owns(b.store_place(), g) implies now.share_count(g) == was.share_count(g)
        && now.has_region(g) == was.has_region(g) by {
        lemma_places_apart(place, b.store_place(), g);
        assert(!store_owns(place, g));
    }
    b.lemma_inv_kept(was, now);
}

/// Two stores in one piece of memory, under one authority with one step clock and one log.
pub struct HybridSession<A: StepStateBinding, B: StepStateBinding> {
    /// The first store.
    pub first: A,
    /// The second store.
    pub second: B,
    /// The authority over the regions of both.
    pub owner: Tracked<StepOwnership>,
    /// How many launches were recorded: the session's one clock, at run time.
    pub launched: u64,
    /// A send failed: nobody hears of an end any more, so no region in use is given out again.
    pub broken: bool,
}

impl<A: StepStateBinding, B: StepStateBinding> HybridSession<A, B> {
    /// Both stores hold leases of the one authority, own regions apart, and no launch completed
    /// that was not recorded.
    pub open spec fn inv(self) -> bool {
        &&& self.owner@.inv() && self.owner@.completed() <= self.owner@.launched()
        &&& self.launched == self.owner@.launched()
        &&& self.first.inv(self.owner@) && self.second.inv(self.owner@)
        &&& self.first.store_place() != self.second.store_place()
    }

    /// **One launch of both stores**: each store writes its tables, the engine uploads them where
    /// the store's kind reads them, the clock moves once, each store commits once over the record
    /// the plan describes on the memory the uploads leave, then the launch is sent. A failed send
    /// leaves the session broken. No completion of an earlier launch is asked for.
    pub fn launch<Q: LaunchQueue>(
        &mut self,
        x: &A::Batch,
        y: &B::Batch,
        plan: u64,
        px: Ghost<RecordPlan>,
        py: Ghost<RecordPlan>,
        queue: &mut Q,
    ) -> (e: Result<(), SendError>)
        requires
            old(self).inv() && !old(self).broken && old(self).launched < u64::MAX,
            px@.plan == plan && py@.plan == plan,
            old(self).first.keeps(*x) && old(self).second.keeps(*y),
            tables_fit(old(self).first, *x, plan as int, px@.args),
            tables_fit(old(self).second, *y, plan as int, py@.args),
            old(self).first.can_bind(*x, record_of(old(self).first, *x, px@)),
            old(self).second.can_bind(*y, record_of(old(self).second, *y, py@)),
        ensures
            final(self).inv() && final(self).broken == (e is Err),
            final(self).owner@.id() == old(self).owner@.id(),
            final(self).owner@.launched() == old(self).owner@.launched() + 1,
            final(self).owner@.completed() == old(self).owner@.completed(),
            final(self).owner@.log().len() == old(self).owner@.log().len() + 2,
            final(self).owner@.log().take(old(self).owner@.log().len() as int) == old(
                self,
            ).owner@.log(),
            ({
                let (n, log) = (old(self).owner@.log().len() as int, final(self).owner@.log());
                let (rx, ry) = (
                    record_of(old(self).first, *x, px@),
                    record_of(old(self).second, *y, py@),
                );
                &&& log[n].launch == final(self).owner@.launched() && entry_fact_lent(rx, log[n])
                    && exit_fact_written(rx, log[n]) && units_named_lent(rx, log[n])
                &&& log[n + 1].launch == final(self).owner@.launched() && entry_fact_lent(
                    ry,
                    log[n + 1],
                ) && exit_fact_written(ry, log[n + 1]) && units_named_lent(ry, log[n + 1])
            }),
            old(self).first.commit_effect(
                *x,
                record_of(old(self).first, *x, px@),
                final(self).first,
            ),
            old(self).second.commit_effect(
                *y,
                record_of(old(self).second, *y, py@),
                final(self).second,
            ),
    {
        let ghost log0 = self.owner@.log();
        let ghost (rx, ry) = (record_of(self.first, *x, px@), record_of(self.second, *y, py@));
        upload_store(&self.first, x, plan, Ghost(px@.args), queue);
        upload_store(&self.second, y, plan, Ghost(py@.args), queue);
        proof {
            let (a, b) = (self.first, self.second);
            assert forall|q: int, t: int|
                0 <= q < A::requests(*x) && 0 <= t < a.table_place(rx.plan).len() implies {
                let (buffer, first, stride) = a.table_place(rx.plan)[t];
                tables_in(
                    rx.tables,
                    rx.args,
                    buffer,
                    first + q * stride,
                    #[trigger] a.index_table(*x, q, t),
                )
            } by {
                lemma_upload_tables(
                    px@.args,
                    a.table_place(plan as int),
                    A::requests(*x) as int,
                    |q: int, t: int| a.index_table(*x, q, t),
                    q,
                    t,
                );
            }
            assert forall|q: int, t: int|
                0 <= q < B::requests(*y) && 0 <= t < b.table_place(ry.plan).len() implies {
                let (buffer, first, stride) = b.table_place(ry.plan)[t];
                tables_in(
                    ry.tables,
                    ry.args,
                    buffer,
                    first + q * stride,
                    #[trigger] b.index_table(*y, q, t),
                )
            } by {
                lemma_upload_tables(
                    py@.args,
                    b.table_place(plan as int),
                    B::requests(*y) as int,
                    |q: int, t: int| b.index_table(*y, q, t),
                    q,
                    t,
                );
            }
            a.lemma_written_before(self.owner@);
            b.lemma_written_before(self.owner@);
        }
        let ghost o0 = self.owner@;
        let launch = self.launched + 1;
        let tracked ticket = self.owner.borrow_mut().record_launch(launch as nat);
        self.launched = launch;
        let ghost ot = self.owner@;
        proof {
            reveal(stays_for);
            assert(self.owner@.log().take(o0.log().len() as int) =~= o0.log());
            self.first.lemma_inv_kept(o0, self.owner@);
            self.second.lemma_inv_kept(o0, self.owner@);
        }
        self.first.commit_step(
            x,
            launch,
            Ghost(rx),
            Tracked(&ticket),
            Tracked(self.owner.borrow_mut()),
        );
        let ghost log1 = self.owner@.log();
        let ghost o1 = self.owner@;
        proof {
            assert(o1.log().take(ot.log().len() as int) =~= ot.log());
            lemma_commit_kept(self.first.store_place(), self.second.store_place(), ot, o1);
            self.second.lemma_inv_kept(ot, o1);
        }
        self.second.commit_step(
            y,
            launch,
            Ghost(ry),
            Tracked(&ticket),
            Tracked(self.owner.borrow_mut()),
        );
        proof {
            assert(self.owner@.log().take(o1.log().len() as int) =~= o1.log());
            lemma_commit_kept(self.second.store_place(), self.first.store_place(), o1, self.owner@);
            reveal(stays_for);
            let n0 = log0.len() as int;
            assert(self.owner@.log()[n0] == log1[n0]) by {
                assert(self.owner@.log().take(n0 + 1)[n0] == log1[n0]);
            }
            assert(self.owner@.log().take(n0) =~= log0) by {
                assert(log1.take(n0) =~= log0);
                assert(self.owner@.log().take(n0 + 1) =~= log1);
            }
            assert(self.owner@.log().take(o1.log().len() as int) =~= o1.log());
            self.first.lemma_inv_kept(o1, self.owner@);
        }
        let e = queue.send();
        self.broken = e.is_err();
        e
    }

    /// The device was seen to finish every launch up to `n`.
    pub fn mark_complete(&mut self, n: Ghost<nat>)
        requires
            old(self).inv() && !old(self).broken,
            old(self).owner@.completed() <= n@ <= old(self).owner@.launched(),
        ensures
            final(self).inv() && !final(self).broken && final(self).owner@.completed() == n@,
            final(self).owner@.launched() == old(self).owner@.launched(),
            final(self).first == old(self).first && final(self).second == old(self).second,
    {
        let ghost o0 = self.owner@;
        proof {
            self.owner.borrow_mut().mark_complete(n@);
            reveal(stays_for);
            assert(self.owner@.log().take(o0.log().len() as int) =~= o0.log());
            self.first.lemma_inv_kept(o0, self.owner@);
            self.second.lemma_inv_kept(o0, self.owner@);
        }
    }
}

} // verus!
