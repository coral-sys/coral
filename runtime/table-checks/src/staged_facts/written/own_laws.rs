//! **The laws of a plugin's words among those of the plan** (`with_own`). Verified startup looks up
//! a plan's facts once in the laws of its tables, so no step reads a word of its block back. Facts
//! about the tables that a plugin writes are looked up in the plugin's laws, which stand after the
//! engine's own.
//!
//! The plugin promises its laws for a block with its words and the engine's, and for a batch whose
//! units the owner gives (`laws_promised`). That a step's block is such a block is proved here: the
//! writer gives the plugin's words, the tables as written give the engine's, and the step's check
//! gives the batch.
use super::super::{
    kept_block::writer::{PluginTableWriter, WriterClaims},
    record_check::InvocationPlaces,
    record_open::kind_eq,
    record_writer::PlanBlockWriter,
    unit_rows::own_tables,
};
#[cfg(verus_keep_ghost)]
use super::super::{
    unit_rows::{lemma_given_by_owner, lemma_own_words, are_own_tables, seen_of},
};
#[cfg(verus_keep_ghost)]
use super::{
    cell_laws::cells_given,
    plan::{block_written, StepGives},
    plan_laws::{
        asks_fit, asks_met, asks_ready, block_meets, laws_given, lemma_laws_given, lemma_way_known,
        store_met,
    },
    uploads::laws_hold,
    ways::{way_given, way_known},
};
use super::{plan_laws::PlanAsks, uploads::Laws};
use coral_plan_dataflow::guarded_words::GuardedLaw;
#[cfg(verus_keep_ghost)]
use coral_plan_dataflow::{
    guarded_words::guarded_holds,
    table_writer::{
        own_words, own_words_say, owner_gives, rows_counted, start_of, WriterBatchCounts,
    },
};
use coral_plan_dataflow::table_writer::{OwnTables, TableOf, TableWriter};
use vstd::prelude::*;

verus! {

/// A plugin's writer for tables of a plan, on loan, with the laws that its words meet.
pub type WriterAndLaws<'a, W> = (&'a PluginTableWriter<W>, Vec<GuardedLaw>);

/// **What the writer promises of `ls`**: each law is true of a block with its words and the
/// engine's, for a batch whose units the owner gives.
#[verifier::opaque]
pub open spec fn laws_promised(s: WriterClaims, ls: Seq<GuardedLaw>) -> bool {
    forall|i: int, b: Seq<u8>, params: Seq<i64>, v: WriterBatchCounts|
        0 <= i < ls.len() && b.len() == s.plan.len && (s.written)(b, v) && own_words_say(
            own_words(b, s.plan.own),
            s.plan.own.rows as int,
            v,
        ) && rows_counted(params, s.plan.own, v) && #[trigger] owner_gives(
            v,
            s.plan.page as int,
            s.plan.units as int,
        ) && start_of(v, v.ways.len() as int) <= s.plan.most ==> #[trigger] guarded_holds(
            b,
            params,
            ls[i],
        )
}

/// Store `i` of those with a mid-prompt state has the tables, the place and the units that the
/// writer was found for.
// verus-lint: allow(no-new-open-spec): the term that `writer_fits` is matched on
pub open spec fn way_fits_own(s: WriterClaims, k: PlanAsks, i: int) -> bool {
    let of = k.ways@[i].of;
    are_own_tables(of, s.plan.own) && of.of.w.store == s.store && of.of.most == s.plan.units
}

/// **The writer was found for the plan with these asks**: for one of its stores, its page size and
/// its batch tokens.
#[verifier::opaque]
pub open spec fn writer_fits(s: WriterClaims, k: PlanAsks) -> bool {
    &&& exists|i: int| 0 <= i < k.ways@.len() && #[trigger] way_fits_own(s, k, i)
    &&& k.cells@.len() > 0 && k.cells@[0].w.cells == s.plan.page && k.cells@[0].w.tokens
        <= s.plan.most && 0 < s.plan.page
}

/// The writer's words in `b` are what it writes for the batch of `r`. Without a writer this asks
/// nothing.
// verus-lint: allow(bytes): the block's bytes, which a writer fills
#[verifier::opaque]
pub open spec fn own_wrote(own: Option<WriterClaims>, b: Seq<u8>, r: StepGives) -> bool {
    own matches Some(s) ==> (s.written)(b, s.seen(r.words, r.batch))
}

/// **All of `l` are true of a block that meets the asks and has the writer's words.**
#[verifier::opaque]
pub open spec fn laws_from(
    k: PlanAsks,
    w: PlanBlockWriter,
    t: InvocationPlaces,
    own: Option<WriterClaims>,
    l: Laws,
) -> bool {
    forall|b: Seq<u8>, params: Seq<i64>, r: StepGives| #[trigger]
        block_meets(k, w, t, b, params, r) && own_wrote(own, b, r) ==> laws_hold(b, params, l)
}

/// All of `l` are true of the block `x.0`, if it meets the asks and has the writer's words.
// verus-lint: allow(bytes): the block's bytes, which a writer fills
pub(in crate::staged_facts) proof fn lemma_laws_from(
    k: PlanAsks,
    w: PlanBlockWriter,
    t: InvocationPlaces,
    own: Option<WriterClaims>,
    l: Laws,
    x: (Seq<u8>, Seq<i64>, StepGives),
)
    requires
        laws_from(k, w, t, own, l) && block_meets(k, w, t, x.0, x.1, x.2) && own_wrote(
            own,
            x.0,
            x.2,
        ),
    ensures
        laws_hold(x.0, x.1, l),
{
    reveal(laws_from);
}

/// **The batch of a step that meets the asks has what the writer asks of the owner of the units.**
/// `i`: the store that the writer was found for.
pub(in crate::staged_facts) proof fn lemma_batch_owned(
    s: WriterClaims,
    k: PlanAsks,
    w: PlanBlockWriter,
    params: Seq<i64>,
    r: StepGives,
    i: int,
)
    requires
        writer_fits(s, k) && 0 <= i < k.ways@.len() && way_fits_own(s, k, i) && asks_ready(
            k,
            w,
            params,
            r,
        ),
    ensures
        ({
            let (said, n) = (r.words[s.store as int], r.batch.requests@.len() as int);
            let v = seen_of(said, r.batch);
            &&& s.store < r.words.len() && way_given(k.ways@[i].of, params, said, r.batch)
                && said.writes.len() == n * 2 && v.ways.len() == n <= s.plan.own.rows
            &&& owner_gives(v, s.plan.page as int, s.plan.units as int) && start_of(v, n)
                <= s.plan.most
        }),
{
    reveal(writer_fits);
    reveal(asks_ready);
    assert(super::plan_laws::way_met(k, params, r, i) && store_met(k, params, r, 0));
    reveal(cells_given);
    lemma_given_by_owner(
        k.ways@[i].of,
        params,
        r.words[s.store as int],
        r.batch,
        s.plan.page as int,
    );
}

/// **The writer's laws are true of its block**: its words are there, the engine's own tables hold
/// the same numbers, and the owner of the units gives them.
// verus-lint: allow(bytes): the block's bytes, which a writer fills
proof fn lemma_own_true(
    k: PlanAsks,
    w: PlanBlockWriter,
    t: InvocationPlaces,
    s: WriterClaims,
    ls: Seq<GuardedLaw>,
    x: (Seq<u8>, Seq<i64>, StepGives),
)
    requires
        asks_fit(k, w) && writer_fits(s, k) && laws_promised(s, ls) && s.plan.len == w.block_len,
        block_meets(k, w, t, x.0, x.1, x.2) && own_wrote(Some(s), x.0, x.2),
    ensures
        forall|j: int| 0 <= j < ls.len() ==> guarded_holds(x.0, x.1, #[trigger] ls[j]),
{
    let (b, params, r) = x;
    let v = s.seen(r.words, r.batch);
    let i = choose|i: int| 0 <= i < k.ways@.len() && #[trigger] way_fits_own(s, k, i);
    assert(0 <= i < k.ways@.len() && way_fits_own(s, k, i)) by {
        reveal(writer_fits);
    }
    assert(asks_ready(k, w, params, r) && b.len() == w.block_len) by {
        reveal(block_meets);
        reveal(asks_met);
        reveal(block_written);
    }
    lemma_way_known(k, w, t, i, x);
    lemma_batch_owned(s, k, w, params, r, i);
    lemma_own_words(k.ways@[i].of, b, params, r.words[s.store as int], r.batch, s.plan.own);
    assert((s.written)(b, v)) by {
        reveal(own_wrote);
    }
    assert forall|j: int| 0 <= j < ls.len() implies guarded_holds(b, params, #[trigger] ls[j]) by {
        reveal(laws_promised);
        assert(owner_gives(v, s.plan.page as int, s.plan.units as int));
    }
}

/// **The laws `all` of the plan's tables, and after them those of its writer**, once, at verified
/// startup.
pub(super) fn with_own(
    all: Laws,
    own: Vec<GuardedLaw>,
    Ghost(x): Ghost<(PlanAsks, PlanBlockWriter, InvocationPlaces)>,
    Ghost(s): Ghost<Option<WriterClaims>>,
) -> (r: Laws)
    requires
        asks_fit(x.0, x.1) && laws_given(x.0, x.1, x.2, all),
        s matches Some(s) ==> writer_fits(s, x.0) && laws_promised(s, own@) && s.plan.len
            == x.1.block_len,
        s is None ==> own@.len() == 0,
    ensures
        laws_from(x.0, x.1, x.2, s, r),
{
    let (mut all, mut own) = (all, own);
    let ghost (a, ls) = (all, own@);
    all.guarded.append(&mut own);
    proof {
        let (k, w, t) = x;
        reveal(laws_from);
        assert forall|b: Seq<u8>, params: Seq<i64>, r: StepGives| #[trigger]
            block_meets(k, w, t, b, params, r) && own_wrote(s, b, r) implies laws_hold(
            b,
            params,
            all,
        ) by {
            lemma_laws_given(k, w, t, a, (b, params), r);
            if let Some(s) = s {
                lemma_own_true(k, w, t, s, ls, (b, params, r));
            }
            reveal(laws_hold);
            assert forall|j: int| 0 <= j < all.guarded@.len() implies guarded_holds(
                b,
                params,
                #[trigger] all.guarded@[j],
            ) by {
                if j < a.guarded@.len() {
                    assert(all.guarded@[j] == a.guarded@[j]);
                } else {
                    assert(all.guarded@[j] == ls[j - a.guarded@.len()]);
                }
            }
        }
    }
    all
}

/// Whether both are the same table.
fn same_table(a: &TableOf, b: &TableOf) -> (r: bool)
    ensures
        r ==> *a == *b,
{
    a.0 == b.0 && kind_eq(a.1, b.1)
}

/// Whether both are the same tables, of the same size and counted by the same parameters.
fn same_tables(a: &OwnTables, b: &OwnTables) -> (r: bool)
    ensures
        r ==> *a == *b,
{
    same_table(&a.starts, &b.starts) && same_table(&a.cuts, &b.cuts) && same_table(&a.kept, &b.kept)
        && same_table(&a.last, &b.last) && a.rows == b.rows && a.live == b.live && a.steps
        == b.steps
}

/// `writer_fits`, decided by the numbers, once, at verified startup.
pub(super) fn fits<W: TableWriter>(x: &PluginTableWriter<W>, k: &PlanAsks) -> (r: bool)
    requires
        x.right(),
    ensures
        r ==> writer_fits(x.says(), *k),
{
    let (own, store, page, most, units) = x.numbers();
    if k.cells.is_empty() || k.cells[0].w.cells != page || k.cells[0].w.tokens > most {
        return false;
    }
    let mut i: usize = 0;
    while i < k.ways.len()
        invariant
            i <= k.ways@.len() && x.right() && (own, store, page, most, units)
                == x.says().numbers(),
            k.cells@.len() > 0 && k.cells@[0].w.cells == page && k.cells@[0].w.tokens <= most && 0
                < page,
        decreases k.ways@.len() - i,
    {
        let of = &k.ways[i].of;
        if let Some(t) = own_tables(of) {
            if same_tables(&t, &own) && of.of.w.store == store && of.of.most == units {
                proof {
                    assert(way_fits_own(x.says(), *k, i as int));
                    reveal(writer_fits);
                }
                return true;
            }
        }
        i += 1;
    }
    false
}

} // verus!
