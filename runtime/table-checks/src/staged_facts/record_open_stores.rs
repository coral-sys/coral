//! **A store's tables lie where the plan's own copies put them**, checked once for each plan at
//! open (`open_stores`). The kind of a store names its tables once in the host's inbox
//! (`StoreTables`), and once in the copy of each GPU whose kernels read them (`StoreCopy`). The
//! record check compares the words in the inbox (`record_states`), and the kernels read a copy.
//! This check ties the two, for each copy by itself: one chain of the plan's copies links it with
//! the inbox, each table stands at the same place in both and inside the copied words, and the
//! event named as the upload is the chain's. No two copies are compared, since each has the inbox's
//! words from its own upload on. A name that does not agree with the plan is refused, so the kind
//! is never simply believed.
use super::record_check::InvocationPlaces;
use super::copy_chains::CopyChains;
use super::record_open::{kind_eq, check_is_part, check_within_pairs, UploadChain};
#[cfg(verus_keep_ghost)]
use super::record_states::StoreTableSet;
use super::record_states::{CellBuffers, StoreCopies, StoreCopy, StoreTables};
use coral_plan_ir::data::DeploymentData;
use coral_plan_ir::ids::BufferIx;
use coral_plan_units::paged_read::TableAt;
use coral_spec::model::value::WordKindData;
use vstd::prelude::*;
#[cfg(verus_keep_ghost)]
use {
    super::cell_facts::lemma_word_copied,
    super::equal::bytes_equal,
    super::record_check::InboxPart,
    coral_math::index::lemma_table_entry,
    super::record_open::{chain_ok, lemma_place_copied, part_of, places_opened, within_pairs},
    super::page_words::table_word,
    super::record_states::{
        cuts_there, part_word_in_memory, starts_copy, starts_there, state_read_written, unit_at,
        units_there, state_read_at, words_there, SpecUnitWords,
    },
    crate::frame_names::{first_token_index, BatchedRequest},
    coral_plan_ir::bounds::input_bounds_ok,
    coral_spec::execution::memory::{Args, Mem},
};

verus! {

/// Why a store's tables are refused at open.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum StoreOpenFault {
    /// The plan has the store, and no copy of its tables is named. Then a statement about each copy
    /// would be about none.
    NoCopy,
    /// A copy is named for a store that the plan does not have.
    NoStore,
    /// The lists of tables, of copies and of cells are for different numbers of stores.
    Rows,
    /// The tables of a copy do not lie in a GPU buffer that one upload fills from an inbox.
    NoChain,
    /// The event named as a copy's upload is not the one that fills it.
    Upload,
    /// A copy's tables have other kinds of words, or are for another number of batched requests,
    /// than the inbox's.
    Shape,
    /// A table stands at one place in the inbox and at another in a copy, or in another inbox than
    /// the one that is copied, or past the copied words.
    Place,
    /// The inbox is no part of the record's block.
    Outside,
    /// The parameter named as the count of the live rows counts neither the batched requests nor,
    /// on a plan without a table of starts, the batch tokens.
    Live,
    /// The upload of a copy does not send the table of starts whole, so the copy could have other
    /// starts than the inbox.
    Starts,
    /// A GPU has cells of the store, and no copy of its tables is named there. Nothing would judge
    /// the words that its kernels read.
    OtherGpu,
}

/// Table `x` of the inbox and table `y` of the copy, `n` words each, stand at the same place in the
/// two ends of chain `c`, inside the words that it copies.
#[verifier::opaque]
pub open spec fn table_sent(
    x: TableAt,
    y: TableAt,
    kind: WordKindData,
    n: int,
    c: UploadChain,
) -> bool {
    &&& x.buf == c.inbox.0 && y.buf == c.dev.0 && x.at == y.at
    &&& within_pairs(x.at as int, n, kind, c.up as int) && within_pairs(
        x.at as int,
        n,
        kind,
        c.fill as int,
    )
}

/// Chain `c` sends all tables of a store whole: one word for each batched request, and for the
/// units that are written `keeps` words, at least one.
#[verifier::opaque]
pub open spec fn tables_sent(x: StoreTableSet, y: StoreTableSet, c: UploadChain) -> bool {
    &&& y.requests == x.requests && y.keeps == x.keeps && 0 < x.keeps && y.kind == x.kind
        && y.has_kind == x.has_kind
    &&& table_sent(x.from, y.from, x.kind, x.requests as int, c)
    &&& table_sent(x.to, y.to, x.kind, x.requests * x.keeps, c)
    &&& match (x.cell, y.cell) {
        (Some(a), Some(b)) => table_sent(a, b, x.kind, x.requests as int, c),
        (None, None) => true,
        _ => false,
    }
    &&& table_sent(x.has, y.has, x.has_kind, x.requests as int, c)
    &&& match (x.cut, y.cut) {
        (Some(a), Some(b)) => a.1 == b.1 && table_sent(a.0, b.0, a.1, x.requests + 1, c),
        (None, None) => true,
        _ => false,
    }
}

/// Chain `c` sends all tables of a store to copy `y`, and with them the starts, one word more than
/// there are rows, to the same place in the copy (`starts_copy`).
#[verifier::opaque]
pub open spec fn store_sent(t: StoreTables, y: StoreCopy, c: UploadChain) -> bool {
    &&& tables_sent(t.inbox, y.at, c)
    &&& t.starts matches Some(s) ==> table_sent(
        s.0,
        TableAt { buf: y.at.to.buf, at: s.0.at },
        s.1,
        t.inbox.requests + 1,
        c,
    )
}

/// **The copy `y` of one store's tables `t` is plan `q`'s**: the plan's chain `c` sends them from
/// an inbox, a part of the block, by the event `y.upload`. It also sends the table of starts, one
/// word more than there are rows, if the plan has one. Without that table each batched request runs
/// one step. That `t.live` counts the batched requests is said of each record (`lives_counted`).
#[verifier::opaque]
pub open spec fn store_opened(
    d: DeploymentData,
    q: int,
    r: InvocationPlaces,
    t: StoreTables,
    y: StoreCopy,
    c: UploadChain,
) -> bool {
    &&& chain_ok(d, q, c) && part_of(r.parts@, c.inbox.0) && store_sent(t, y, c)
    &&& y.upload.0 == c.by.0 && y.upload.1 == c.by.1
}

/// Parameter `t.live` counts the rows of the store that the kernels run. It is the plan's count of
/// batched requests, or, if there is no table of starts, its count of batch tokens, `tokens`, since
/// each batched request then runs one step. With a table of starts there may be more batch tokens
/// than rows of the store.
// verus-lint: allow(no-new-open-spec): two parameters compared, read by verified startup's caller
pub open spec fn live_named(requests_param: Option<u64>, tokens: u64, t: StoreTables) -> bool {
    requests_param == Some(t.live) || t.live == tokens && t.starts is None
}

/// Plan `q` has the buffers `a` and `b` on one device.
#[verifier::opaque]
pub open spec fn same_device(d: DeploymentData, q: int, a: u64, b: u64) -> bool {
    let f = d.plans@[q].frame;
    &&& a < f.buffers@.len() && b < f.buffers@.len() && f.buffers@[a as int].alloc < f.allocs@.len()
        && f.buffers@[b as int].alloc < f.allocs@.len()
    &&& f.allocs@[f.buffers@[a as int].alloc as int].device
        == f.allocs@[f.buffers@[b as int].alloc as int].device
}

/// Whether plan `q` has the buffers `a` and `b` on one device (`same_device`).
fn check_same_device(d: &DeploymentData, q: usize, a: u64, b: u64) -> (r: bool)
    requires
        q < d.plans@.len(),
    ensures
        r == same_device(*d, q as int, a, b),
{
    proof {
        reveal(same_device);
    }
    let f = &d.plans[q].frame;
    let n = f.buffers.len() as u64;
    if a >= n || b >= n {
        return false;
    }
    let (x, y, m) = (
        f.buffers[a as usize].alloc,
        f.buffers[b as usize].alloc,
        f.allocs.len() as u64,
    );
    x < m && y < m && f.allocs[x as usize].device == f.allocs[y as usize].device
}

/// One of the copies `ys` lies on the device where plan `q` has buffer `b`.
#[verifier::opaque]
pub open spec fn copy_beside(d: DeploymentData, q: int, b: u64, ys: Seq<StoreCopy>) -> bool {
    exists|y: int| 0 <= y < ys.len() && same_device(d, q, b, (#[trigger] ys[y]).at.to.buf)
}

/// **Each GPU that has cells of the store has a copy of its tables.** `cells` are the buffers of
/// the cells that entry facts read, as the store's kind names them. A GPU that only writes cells is
/// not among them. No proof of what a request reads rests on this: a kind that forgets a GPU cannot
/// show that its facts have a source. This check gives the refusal that says why.
#[verifier::opaque]
pub open spec fn gpus_have_tables(
    d: DeploymentData,
    q: int,
    cells: Seq<u64>,
    ys: Seq<StoreCopy>,
) -> bool {
    forall|i: int| 0 <= i < cells.len() ==> copy_beside(d, q, #[trigger] cells[i], ys)
}

/// Whether each GPU that has cells of the store has a copy of its tables (`gpus_have_tables`).
fn check_gpus_have_tables(d: &DeploymentData, q: usize, cells: &[u64], ys: &[StoreCopy]) -> (r:
    bool)
    requires
        q < d.plans@.len(),
    ensures
        r ==> gpus_have_tables(*d, q as int, cells@, ys@),
{
    let mut i: usize = 0;
    while i < cells.len()
        invariant
            q < d.plans@.len() && i <= cells@.len(),
            forall|x: int| 0 <= x < i ==> copy_beside(*d, q as int, #[trigger] cells@[x], ys@),
        decreases cells@.len() - i,
    {
        let mut y: usize = 0;
        while y < ys.len() && !check_same_device(d, q, cells[i], ys[y].at.to.buf)
            invariant
                q < d.plans@.len() && i < cells@.len() && y <= ys@.len(),
            decreases ys@.len() - y,
        {
            y += 1;
        }
        if y == ys.len() {
            return false;
        }
        assert(copy_beside(*d, q as int, cells@[i as int], ys@)) by {
            reveal(copy_beside);
            assert(same_device(*d, q as int, cells@[i as int], ys@[y as int].at.to.buf));
        }
        i += 1;
    }
    proof {
        reveal(gpus_have_tables);
    }
    true
}

/// Some chain of the plan sends copy `y`.
#[verifier::opaque]
pub open spec fn copy_opened(
    d: DeploymentData,
    q: int,
    r: InvocationPlaces,
    t: StoreTables,
    y: StoreCopy,
) -> bool {
    exists|c: UploadChain| store_opened(d, q, r, t, y, c)
}

/// **Every copy of store `g`'s tables is plan `q`'s**, and there is at least one. A store that the
/// plan does not have has no copies.
#[verifier::opaque]
pub open spec fn copies_opened(d: DeploymentData, q: int, r: InvocationPlaces, g: int) -> bool {
    let ys = r.copies@[g];
    match r.recurrent_states@[g] {
        Some(t) => ys.len() > 0 && forall|y: int|
            0 <= y < ys.len() ==> copy_opened(d, q, r, t, #[trigger] ys[y]),
        None => ys.len() == 0,
    }
}

/// **The tables of every store are plan `q`'s**, in every copy. The two lists have one entry for
/// each store.
#[verifier::opaque]
pub open spec fn stores_opened(d: DeploymentData, q: int, r: InvocationPlaces) -> bool {
    r.copies@.len() == r.recurrent_states@.len() && forall|g: int|
        0 <= g < r.recurrent_states@.len() ==> #[trigger] copies_opened(d, q, r, g)
}

/// Whether chain `c` sends table `x` to `y` (`table_sent`).
fn check_table_sent(x: &TableAt, y: &TableAt, kind: WordKindData, n: u32, c: &UploadChain) -> (r:
    bool)
    ensures
        r ==> table_sent(*x, *y, kind, n as int, *c),
{
    proof {
        reveal(table_sent);
    }
    x.buf == c.inbox.0 && y.buf == c.dev.0 && x.at == y.at && check_within_pairs(
        x.at,
        n as i64,
        kind,
        c.up,
    ) && check_within_pairs(x.at, n as i64, kind, c.fill)
}

/// Checks one store's tables against the chain that fills copy `to`.
fn check_store(
    r: &InvocationPlaces,
    t: &StoreTables,
    to: &StoreCopy,
    c: &UploadChain,
    tokens: u64,
) -> (o: Result<(), StoreOpenFault>)
    ensures
        o is Ok ==> live_named(r.requests_param, tokens, *t) && forall|d: DeploymentData, q: int|
         #[trigger]
            chain_ok(d, q, *c) ==> store_opened(d, q, *r, *t, *to, *c),
{
    let (x, y) = (&t.inbox, &to.at);
    if to.upload.0 as u64 != c.by.0 as u64 || to.upload.1 as u64 != c.by.1 as u64 {
        return Err(StoreOpenFault::Upload);
    }
    if x.requests != y.requests || x.keeps != y.keeps || x.keeps == 0 || !kind_eq(y.kind, x.kind)
        || !kind_eq(y.has_kind, x.has_kind) {
        return Err(StoreOpenFault::Shape);
    }
    let Some(units) = x.requests.checked_mul(x.keeps) else { return Err(StoreOpenFault::Shape) };
    if !check_table_sent(&x.from, &y.from, x.kind, x.requests, c) || !check_table_sent(
        &x.to,
        &y.to,
        x.kind,
        units,
        c,
    ) || !check_table_sent(&x.has, &y.has, x.has_kind, x.requests, c) {
        return Err(StoreOpenFault::Place);
    }
    match (&x.cell, &y.cell) {
        (Some(a), Some(b)) => if !check_table_sent(a, b, x.kind, x.requests, c) {
            return Err(StoreOpenFault::Place);
        },
        (None, None) => {},
        _ => return Err(StoreOpenFault::Shape),
    }
    match (&x.cut, &y.cut) {
        (Some(a), Some(b)) => match x.requests.checked_add(1) {
            Some(n) if kind_eq(a.1, b.1) && check_table_sent(&a.0, &b.0, a.1, n, c) => {},
            _ => return Err(StoreOpenFault::Place),
        },
        (None, None) => {},
        _ => return Err(StoreOpenFault::Shape),
    }
    if !check_is_part(r.parts.as_slice(), c.inbox.0) {
        return Err(StoreOpenFault::Outside);
    }
    if let Some(s) = &t.starts {
        let copy = TableAt { buf: y.to.buf, at: s.0.at };
        match x.requests.checked_add(1) {
            Some(n) if check_table_sent(&s.0, &copy, s.1, n, c) => {},
            _ => return Err(StoreOpenFault::Starts),
        }
    }
    match r.requests_param {
        Some(p) if p == t.live => {},
        _ => if t.live != tokens || t.starts.is_some() {
            return Err(StoreOpenFault::Live);
        },
    }
    proof {
        reveal(tables_sent);
        reveal(store_sent);
        reveal(store_opened);
    }
    Ok(())
}

/// Checks the copies `of.1` of one store's tables `of.0`, each against the chain that fills it.
/// `of.2` is the parameter that counts the plan's batch tokens. `cs`: what the plan's copies say.
fn check_copies(
    d: &DeploymentData,
    q: usize,
    r: &InvocationPlaces,
    of: (&StoreTables, &[StoreCopy], u64),
    cs: &mut CopyChains,
    steps: &mut u64,
) -> (o: Result<(), StoreOpenFault>)
    requires
        input_bounds_ok(*d),
        q < d.plans@.len(),
        old(cs).of(*d, q as int),
    ensures
        final(cs).of(*d, q as int),
        o is Ok ==> {
            &&& of.1@.len() > 0 && live_named(r.requests_param, of.2, *of.0)
            &&& forall|y: int|
                0 <= y < of.1@.len() ==> copy_opened(*d, q as int, *r, *of.0, #[trigger] of.1@[y])
        },
{
    let (t, ys, tokens) = of;
    if ys.is_empty() {
        return Err(StoreOpenFault::NoCopy);
    }
    let mut y: usize = 0;
    while y < ys.len()
        invariant
            input_bounds_ok(*d),
            q < d.plans@.len(),
            y <= ys@.len(),
            cs.of(*d, q as int),
            y > 0 ==> live_named(r.requests_param, tokens, *t),
            forall|x: int| 0 <= x < y ==> copy_opened(*d, q as int, *r, *t, #[trigger] ys@[x]),
        decreases ys@.len() - y,
    {
        let c = match cs.chain(d, q, BufferIx(ys[y].at.from.buf), steps) {
            Ok(c) => c,
            Err(_) => return Err(StoreOpenFault::NoChain),
        };
        check_store(r, t, &ys[y], &c, tokens)?;
        assert(copy_opened(*d, q as int, *r, *t, ys@[y as int])) by {
            reveal(copy_opened);
            assert(store_opened(*d, q as int, *r, *t, ys@[y as int], c));
        }
        y += 1;
    }
    Ok(())
}

/// What the kinds of the stores say of a plan.
pub struct StoresNamed<'a> {
    /// For each store its tables in the inbox; `None` where the plan does not have the store.
    pub tables: Vec<Option<StoreTables>>,
    /// For each store the copies of its tables.
    pub copies: StoreCopies,
    /// For each store the buffers of its cells, on whatever GPU. They are the same in every plan.
    pub cells: &'a CellBuffers,
}

/// **Puts the stores' tables among plan `q`'s places**, after `open_places`. `tokens` is the
/// parameter that counts the plan's batch tokens. A refusal names the store and what is wrong.
pub fn open_stores(
    d: &DeploymentData,
    q: usize,
    places: InvocationPlaces,
    named: StoresNamed<'_>,
    tokens: u64,
    cs: &mut CopyChains,
    steps: &mut u64,
) -> (r: Result<InvocationPlaces, (usize, StoreOpenFault)>)
    requires
        input_bounds_ok(*d),
        q < d.plans@.len(),
        old(cs).of(*d, q as int),
        places_opened(*d, q as int, places),
    ensures
        final(cs).of(*d, q as int),
        r matches Ok(p) ==> {
            &&& places_opened(*d, q as int, p) && stores_opened(*d, q as int, p)
            &&& p == InvocationPlaces {
                recurrent_states: named.tables,
                copies: named.copies,
                ..places
            } && named.cells@.len() == named.tables@.len()
            &&& forall|g: int|
                0 <= g < p.recurrent_states@.len() ==> (
                #[trigger] p.recurrent_states@[g] matches Some(t) ==> live_named(
                    p.requests_param,
                    tokens,
                    t,
                ) && gpus_have_tables(*d, q as int, named.cells@[g], p.copies@[g]))
        },
{
    let cells = named.cells;
    let r = InvocationPlaces { recurrent_states: named.tables, copies: named.copies, ..places };
    let n = r.recurrent_states.len();
    if r.copies.rows() != n || cells.rows() != n {
        return Err((n, StoreOpenFault::Rows));
    }
    let mut g: usize = 0;
    while g < r.recurrent_states.len()
        invariant
            input_bounds_ok(*d),
            q < d.plans@.len(),
            g <= r.recurrent_states@.len() && r.copies@.len() == r.recurrent_states@.len()
                && cells@.len() == r.recurrent_states@.len(),
            cs.of(*d, q as int),
            forall|h: int| 0 <= h < g ==> #[trigger] copies_opened(*d, q as int, r, h),
            forall|h: int|
                0 <= h < g ==> (#[trigger] r.recurrent_states@[h] matches Some(t) ==> live_named(
                    r.requests_param,
                    tokens,
                    t,
                ) && gpus_have_tables(*d, q as int, cells@[h], r.copies@[h])),
        decreases r.recurrent_states@.len() - g,
    {
        let ys = r.copies.row(g);
        if let Some(t) = &r.recurrent_states[g] {
            if let Err(why) = check_copies(d, q, &r, (t, ys, tokens), cs, steps) {
                return Err((g, why));
            }
            if !check_gpus_have_tables(d, q, cells.row(g), ys) {
                return Err((g, StoreOpenFault::OtherGpu));
            }
        } else if !ys.is_empty() {
            return Err((g, StoreOpenFault::NoStore));
        }
        assert(copies_opened(*d, q as int, r, g as int)) by {
            reveal(copies_opened);
        }
        g += 1;
    }
    proof {
        reveal(stores_opened);
        reveal(places_opened);
    }
    Ok(r)
}

/// **Where the copy has the inbox's bytes, it has the store's words**, for every row of the class.
pub proof fn lemma_store_copied(
    m: Mem,
    args: Args,
    x: StoreTableSet,
    y: StoreTableSet,
    c: UploadChain,
    w: SpecUnitWords,
)
    requires
        tables_sent(x, y, c),
        4 * c.up <= c.len,
        bytes_equal(m, args, c.inbox.0, c.dev.0, c.len as int),
        words_there(m, args, x, w),
    ensures
        words_there(m, args, y, w),
{
    reveal(tables_sent);
    reveal(table_sent);
    reveal(words_there);
    let (n, k) = (x.requests as int, x.requests * x.keeps);
    lemma_place_copied(x.from, y.from, x.kind, n, c);
    lemma_place_copied(x.has, y.has, x.has_kind, n, c);
    if x.cell is Some {
        lemma_place_copied(x.cell->0, y.cell->0, x.kind, n, c);
    }
    assert forall|b: int| 0 <= b < y.requests implies #[trigger] state_read_written(
        m,
        args,
        y,
        state_read_at(w.reads, b),
        b,
    ) by {
        assert(state_read_written(m, args, x, state_read_at(w.reads, b), b));
        reveal(state_read_written);
        lemma_word_copied(m, args, x.from, y.from, (x.kind, n, c.len as int), b);
        lemma_word_copied(m, args, x.has, y.has, (x.has_kind, n, c.len as int), b);
        if x.cell is Some {
            lemma_word_copied(m, args, x.cell->0, y.cell->0, (x.kind, n, c.len as int), b);
        }
    }
    assert(units_there(m, args, y, w.writes)) by {
        reveal(units_there);
        lemma_place_copied(x.to, y.to, x.kind, k, c);
        if x.cut is Some {
            assert forall|b: int, j: int|
                0 <= b < y.requests && 0 <= j < y.keeps implies #[trigger] part_word_in_memory(
                m,
                args,
                y,
                w.writes,
                b,
                j,
            ) by {
                assert(part_word_in_memory(m, args, x, w.writes, b, j));
                lemma_table_entry(n, j, b, x.keeps as int);
                vstd::arithmetic::mul::lemma_mul_is_commutative(n, j);
                lemma_word_copied(m, args, x.to, y.to, (x.kind, k, c.len as int), b + j * n);
            }
        } else {
            assert forall|i: int| 0 <= i < y.requests * y.keeps implies #[trigger] table_word(
                m,
                args,
                y.to,
                y.kind,
                i,
            ) == Some(unit_at(w.writes, i)) by {
                assert(table_word(m, args, x.to, x.kind, i) == Some(unit_at(w.writes, i)));
                lemma_word_copied(m, args, x.to, y.to, (x.kind, k, c.len as int), i);
            }
        }
    }
    assert(cuts_there(m, args, y, w.cuts)) by {
        reveal(cuts_there);
        if let (Some(a), Some(b)) = (x.cut, y.cut) {
            lemma_place_copied(a.0, b.0, a.1, n + 1, c);
            assert forall|r: int| 0 <= r <= y.requests implies #[trigger] table_word(
                m,
                args,
                b.0,
                b.1,
                r,
            ) == Some(w.cuts[r] as int) by {
                assert(table_word(m, args, a.0, a.1, r) == Some(w.cuts[r] as int));
                lemma_word_copied(m, args, a.0, b.0, (a.1, n + 1, c.len as int), r);
            }
        }
    }
}

/// **Copy `y` has the inbox's starts too.** Without a table of starts, `starts_there` speaks of the
/// batch alone.
pub proof fn lemma_starts_copied(
    m: Mem,
    args: Args,
    t: StoreTables,
    y: StoreCopy,
    c: UploadChain,
    batch: Seq<BatchedRequest>,
)
    requires
        store_sent(t, y, c),
        4 * c.up <= c.len,
        bytes_equal(m, args, c.inbox.0, c.dev.0, c.len as int),
        starts_there(m, args, t.starts, t.inbox.requests, batch),
    ensures
        starts_there(m, args, starts_copy(t, y), t.inbox.requests, batch),
{
    reveal(starts_there);
    reveal(store_sent);
    if let Some(s) = t.starts {
        reveal(table_sent);
        let (copy, n) = (TableAt { buf: y.at.to.buf, at: s.0.at }, t.inbox.requests + 1);
        lemma_place_copied(s.0, copy, s.1, n, c);
        assert forall|b: int| 0 <= b <= t.inbox.requests implies #[trigger] table_word(
            m,
            args,
            copy,
            s.1,
            b,
        ) == Some(
            first_token_index(
                batch,
                if b < batch.len() {
                    b
                } else {
                    batch.len() as int
                },
            ),
        ) by {
            assert(table_word(m, args, s.0, s.1, b) == Some(
                first_token_index(
                    batch,
                    if b < batch.len() {
                        b
                    } else {
                        batch.len() as int
                    },
                ),
            ));
            lemma_word_copied(m, args, s.0, copy, (s.1, n, c.len as int), b);
        }
    }
}

} // verus!
#[cfg(test)]
mod tests {
    use super::{check_store, StoreOpenFault};
    use crate::staged_facts::record_check::{InboxPart, InvocationPlaces};
    use crate::staged_facts::record_open::UploadChain;
    use crate::staged_facts::record_states::{StoreTableSet, StoreCopy, StoreTables};
    use coral_collections::ragged::Ragged;
    use coral_plan_ir::ids::BufferIx;
    use coral_plan_units::paged_read::TableAt;
    use coral_spec::model::value::WordKindData;

    /// A store's tables, and one copy of them.
    struct Named {
        tables: StoreTables,
        copy: StoreCopy,
    }

    /// Checks tables for 4 batched requests, after `change`. `from`, `to` and `has` lie one after
    /// the other in inbox 5, and unit 2 sends its 20 words by slot 6 to GPU buffer 7. Parameter 1
    /// counts the batched requests, parameter 3 the batch tokens.
    fn check(
        change: impl FnOnce(&mut Named, &mut UploadChain, &mut InvocationPlaces),
    ) -> Result<(), StoreOpenFault> {
        let at = |buf| StoreTableSet {
            from: TableAt { buf, at: 0 },
            to: TableAt { buf, at: 4 },
            has: TableAt { buf, at: 8 },
            cell: None,
            kind: WordKindData::I32,
            has_kind: WordKindData::I32,
            requests: 4,
            keeps: 1,
            cut: None,
        };
        let mut t = Named {
            tables: StoreTables {
                inbox: at(5),
                live: 1,
                starts: None,
                pieces: false,
            },
            copy: StoreCopy {
                at: at(7),
                upload: (2, 0),
            },
        };
        let mut c = UploadChain {
            dev: BufferIx(7),
            slot: BufferIx(6),
            inbox: BufferIx(5),
            up: 20,
            fill: 20,
            by: (2, 0),
            from: 1,
            len: 80,
        };
        let mut r = InvocationPlaces {
            parts: vec![InboxPart {
                buffer: BufferIx(5),
                start: 0,
                end: 80,
            }],
            cells: vec![],
            picks: None,
            gives: true,
            every_step: false,
            aux_inputs: None,
            requests_param: Some(1),
            picks_param: None,
            feed: None,
            recurrent_states: Vec::new(),
            copies: Ragged::new(),
        };
        change(&mut t, &mut c, &mut r);
        check_store(&r, &t.tables, &t.copy, &c, 3)
    }

    #[test]
    fn the_plans_tables_pass_and_each_other_one_is_refused() {
        assert_eq!(check(|_, _, _| {}), Ok(()));
        assert_eq!(
            check(|t, _, _| t.copy.upload = (3, 0)),
            Err(StoreOpenFault::Upload),
            "the copy would still have the words of the record before"
        );
        assert_eq!(
            check(|t, _, _| t.copy.upload = (2, 1)),
            Err(StoreOpenFault::Upload)
        );
        assert_eq!(
            check(|t, _, _| t.copy.at.requests = 5),
            Err(StoreOpenFault::Shape)
        );
        assert_eq!(
            check(|t, _, _| t.copy.at.has_kind = WordKindData::U8),
            Err(StoreOpenFault::Shape)
        );
        assert_eq!(
            check(|t, _, _| t.copy.at.from.at = 4),
            Err(StoreOpenFault::Place),
            "the kernel would read `to` for `from`"
        );
        assert_eq!(
            check(|t, _, _| t.tables.inbox.to.buf = 9),
            Err(StoreOpenFault::Place),
            "another inbox"
        );
        assert_eq!(
            check(|_, c, _| c.up = 11),
            Err(StoreOpenFault::Place),
            "the last word of `has` is not sent"
        );
        assert_eq!(check(|_, c, _| c.fill = 11), Err(StoreOpenFault::Place));
        assert_eq!(
            check(|_, _, r| r.parts[0].buffer = BufferIx(8)),
            Err(StoreOpenFault::Outside)
        );
        // The starts of 4 batched requests are 5 words, and 20 words are sent. From word 15 on, the
        // total is the last word sent.
        let starts = |buf, at| Some((TableAt { buf, at }, WordKindData::I32));
        assert_eq!(check(|t, _, _| t.tables.starts = starts(5, 15)), Ok(()));
        assert_eq!(
            check(|t, _, _| t.tables.starts = starts(9, 15)),
            Err(StoreOpenFault::Starts),
            "another inbox"
        );
        assert_eq!(
            check(|t, _, _| t.tables.starts = starts(5, 16)),
            Err(StoreOpenFault::Starts),
            "the total is not sent"
        );
        assert_eq!(
            check(|t, c, _| (t.tables.starts, c.fill) = (starts(5, 15), 19)),
            Err(StoreOpenFault::Starts)
        );
        assert_eq!(
            check(|t, _, _| t.tables.live = 0),
            Err(StoreOpenFault::Live)
        );
        assert_eq!(
            check(|_, _, r| r.requests_param = None),
            Err(StoreOpenFault::Live)
        );
    }

    /// Each of the 4 batched requests writes 2 units: 8 words from word 12 on, which end with the
    /// last one that is sent.
    #[test]
    fn the_units_of_every_row_and_the_cells_are_sent() {
        let several = |t: &mut Named, keeps, at| {
            for x in [&mut t.tables.inbox, &mut t.copy.at] {
                (x.keeps, x.to.at) = (keeps, at);
            }
        };
        assert_eq!(check(|t, _, _| several(t, 2, 12)), Ok(()));
        assert_eq!(
            check(|t, _, _| several(t, 2, 13)),
            Err(StoreOpenFault::Place),
            "the last row's second unit"
        );
        assert_eq!(
            check(|t, _, _| several(t, u32::MAX, 0)),
            Err(StoreOpenFault::Shape)
        );
        assert_eq!(
            check(|t, _, _| t.copy.at.keeps = 2),
            Err(StoreOpenFault::Shape)
        );
        assert_eq!(
            check(|t, _, _| several(t, 0, 4)),
            Err(StoreOpenFault::Shape),
            "no row is told where it writes"
        );
        let cell = |t: &mut Named, at| {
            t.tables.inbox.cell = Some(TableAt { buf: 5, at });
            t.copy.at.cell = Some(TableAt { buf: 7, at });
        };
        assert_eq!(check(|t, _, _| cell(t, 16)), Ok(()));
        assert_eq!(
            check(|t, _, _| cell(t, 17)),
            Err(StoreOpenFault::Place),
            "the last row's cell"
        );
        assert_eq!(
            check(|t, _, _| t.tables.inbox.cell = Some(TableAt { buf: 5, at: 16 })),
            Err(StoreOpenFault::Shape)
        );
    }

    #[test]
    fn a_store_is_counted_by_the_batch_rows_or_the_token_rows() {
        let several = Some((TableAt { buf: 5, at: 12 }, WordKindData::I32));
        let of_several = |t: &mut Named| (t.tables.live, t.tables.starts) = (3, several);
        assert_eq!(
            check(|t, _, _| of_several(t)),
            Err(StoreOpenFault::Live),
            "a row may run several steps"
        );
        assert_eq!(check(|t, _, _| t.tables.live = 3), Ok(()));
        assert_eq!(
            check(|t, _, r| (t.tables.live, r.requests_param) = (3, None)),
            Ok(()),
            "no fact by the batched request"
        );
        assert_eq!(
            check(|t, _, _| t.tables.live = 2),
            Err(StoreOpenFault::Live),
            "a parameter that counts something else"
        );
    }
}
