//! **What an update plan states of the block table, for every run of pages that the engine may send
//! it** (`updates_keep`).
//!
//! An upload states integer facts after it, and the plan verifier leaves those to the engine: they
//! are about bytes that the engine stages. The words of a run are the engine's own, and each is a
//! page of its pool. So one look at the plan when the session opens (`check_update`) covers every
//! run: it reads no word, and no step repeats it.
//!
//! A fact is accepted when it is one of the facts of the upload's start, has no guard, and says
//! that one word of the table times a constant, plus a constant, is at least 0. That is linear in
//! the word, with no remainder and no wrap-around. So if it holds of page 0 and of the pool's last
//! page, it holds of every page between (with a guard it could hold at the two ends alone), and a
//! word that the run leaves alone keeps what it had at the start. Any fact of another form is
//! refused by its number: one with a guard, one that reads two words or one word twice, one whose
//! factor is a parameter, and each `Distinct` and `Apart`.
use super::super::record_open::{check_fill_states, check_slot_whole};
#[cfg(verus_keep_ghost)]
use super::super::{
    eval::params_are,
    facts_in,
    page_words::{buffer_word, lemma_buffer_word, lemma_word_of_bytes},
    record_open::{fill_states, slot_whole},
    table_open::{contract_at, run_copy, run_ints, update_opened},
    whole_write::reads_whole,
};
use super::super::table_open::UpdatePlan;
#[cfg(verus_keep_ghost)]
use coral_plan_verifier::staged_copy::{moves, staged_copy};
use coral_plan_verifier::staged_copy::StagedCopy;
use super::super::whole_write::check_reads_whole;
use super::{bound_of, known_before};
#[cfg(verus_keep_ghost)]
use super::{holds_at_point, in_fact_box, lemma_fact_points, lemma_one_word};
use coral_plan_analysis::args::mul_add;
use coral_plan_ir::data::{AssertData, DeploymentData, EventData};
use coral_spec::model::value::WordKindData;
use coral_plan_ir::facts::check_tiles_apart;
use coral_plan_ir::ids::BufferIx;
use vstd::prelude::*;
#[cfg(verus_keep_ghost)]
use {
    super::super::fact_in,
    coral_plan_analysis::args::pt_den,
    coral_plan_ir::bounds::input_bounds_ok,
    coral_plan_ir::data::{AffineData, WordData},
    coral_plan_ir::place::tiles_apart,
    coral_spec::execution::memory::{
        Addr, Args, BufferId, Mem, Point, addr_plus, agree_on, byte_range, eval_affine,
        eval_linear, word_value, word_width,
    },
    vstd::arithmetic::mul::{
        lemma_mul_inequality, lemma_mul_is_commutative, lemma_mul_nonnegative,
        lemma_mul_unary_negation,
    },
};
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::memory::frame_proof::lemma_read_agree;

pub use refused::CopyRefused;

/// Why a copy is refused, in a module of its own: Verus generates undocumented accessors for a
/// variant that carries data, so the module allows that and holds nothing else.
mod refused {
    #![allow(
        missing_docs,
        reason = "Verus generates undocumented accessors for variants that carry data"
    )]
    use super::RunFactCause;
    use vstd::prelude::*;

    verus! {

/// Why an update plan's copy to one GPU is refused.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum CopyRefused {
    /// The unit that fills the staging slot does not bring the inbox's words there and say so
    /// (`run_filled`).
    Fill,
    /// This integer fact, which the upload states, is refused.
    Fact(usize, RunFactCause),
}

} // verus!
}

verus! {

/// Why a fact that an update plan's upload states is refused.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum RunFactCause {
    /// It is not one of the facts of the upload's start, or it has a guard: a word that the run
    /// leaves alone may break it.
    Before,
    /// It is not one word of the table that the upload writes, times a constant, plus a constant.
    Form,
    /// A page of the pool breaks it.
    Page,
}

/// Words `first .. first + words` of buffer `buffer`, four bytes each: the part of a table that one
/// run writes.
pub ghost struct RunPlace {
    /// The table.
    pub buffer: BufferIx,
    /// Its first word that the run writes.
    pub first: int,
    /// How many words the run has.
    pub words: int,
}

impl RunPlace {
    /// The addresses of the run's words.
    // verus-lint: allow(no-new-open-spec): the bytes of the words, which the statement and its users read as stated
    pub open spec fn addrs(self, args: Args) -> ISet<Addr> {
        byte_range(
            addr_plus(args.base[BufferId(self.buffer.0 as nat)], 4 * self.first),
            (4 * self.words) as nat,
        )
    }
}

/// Each word of the run is a page of a pool of `pool` pages, in memory `m`.
#[verifier::opaque]
pub open spec fn run_below(m: Mem, args: Args, run: RunPlace, pool: int) -> bool {
    forall|i: int|
        run.first <= i < run.first + run.words ==> (#[trigger] buffer_word(
            m,
            args,
            run.buffer,
            WordKindData::I32,
            i,
        ) matches Some(x) && 0 <= x < pool)
}

/// **The facts after event `e` hold wherever a run was written to `run`**, at the parameters
/// `ints`: from every memory that meets the facts before it, whichever pages of a pool of `pool`
/// pages the run's words are.
#[verifier::opaque]
pub open spec fn facts_hold_after_run_write(
    e: EventData,
    ints: Seq<i64>,
    run: RunPlace,
    pool: int,
) -> bool {
    &&& forall|i: int| 0 <= i < e.int_post@.len() ==> !(#[trigger] e.int_post@[i] is Stores)
    &&& forall|m0: Mem, m1: Mem, args: Args|
        #![trigger facts_in(m0, args, e.int_pre@), facts_in(m1, args, e.int_post@)]
        params_are(ints, args) && facts_in(m0, args, e.int_pre@) && agree_on(
            m0,
            m1,
            run.addrs(args).complement(),
        ) && run_below(m1, args, run, pool) ==> facts_in(m1, args, e.int_post@)
}

/// **The fill of copy `c` of plan `q` brings the inbox's words to the slot**: it reads the first
/// `words` words of the inbox and nothing else, writes the whole slot, which shares no byte with
/// the inbox, and states that their words are equal. Only a host kernel's contract says what it
/// leaves in its slot, so without this nothing would tie the slot's bytes to the run's. That no
/// other event writes either buffer is part of `staged_copy`.
#[verifier::opaque]
pub open spec fn run_filled(d: DeploymentData, q: int, c: StagedCopy, words: int) -> bool {
    &&& reads_whole(contract_at(d, q, c.fill as int), c.inbox, 4 * words)
    &&& slot_whole(d, q, c.fill as int, c.slot, 4 * words)
    &&& tiles_apart(d.plans@[q].frame.den(), BufferId(c.inbox.0 as nat), BufferId(c.slot.0 as nat))
    &&& fill_states(d, q, c.fill as int, c.slot, c.inbox, words)
}

/// **Copy `c` of update plan `u`**, of a table of `size` = rows and words a row: its fill brings
/// the run to the slot (`run_filled`), and its upload's facts hold wherever a run of the plan may
/// be written, at the integers of the record that sends it (`facts_hold_after_run_write`).
#[verifier::opaque]
pub open spec fn copy_keeps(
    d: DeploymentData,
    u: UpdatePlan,
    c: StagedCopy,
    size: (int, int),
    pool: int,
) -> bool {
    let words = size.1 * u.rows;
    &&& run_filled(d, u.plan as int, c, words)
    &&& forall|row: int|
        0 <= row && row + u.rows <= size.0 ==> facts_hold_after_run_write(
            contract_at(d, u.plan as int, c.upload as int).events@[0],
            #[trigger] run_ints(u, size.1, row),
            RunPlace { buffer: c.dst, first: size.1 * row, words },
            pool,
        )
}

/// `copy_keeps` of every copy of update plan `u`.
#[verifier::opaque]
pub open spec fn update_keeps(
    d: DeploymentData,
    u: UpdatePlan,
    size: (int, int),
    pool: int,
) -> bool {
    forall|c: int|
        0 <= c < u.copies@.len() ==> copy_keeps(d, u, #[trigger] u.copies@[c], size, pool)
}

/// **Every update plan states of the table only what each run of pages leaves true, on every GPU**
/// (`copy_keeps`). `size`: the table's rows and words a row; without a table there is nothing to
/// say.
#[verifier::opaque]
pub open spec fn updates_keep(
    d: DeploymentData,
    us: Seq<UpdatePlan>,
    size: Option<(int, int)>,
    pool: int,
) -> bool {
    size matches Some(x) ==> forall|i: int|
        0 <= i < us.len() ==> update_keeps(d, #[trigger] us[i], x, pool)
}

/// What `updates_keep` says of one copy.
pub proof fn lemma_copy_keeps(
    d: DeploymentData,
    us: Seq<UpdatePlan>,
    size: (int, int),
    pool: int,
    i: int,
    c: int,
)
    requires
        updates_keep(d, us, Some(size), pool),
        0 <= i < us.len() && 0 <= c < us[i].copies@.len(),
    ensures
        copy_keeps(d, us[i], us[i].copies@[c], size, pool),
{
    reveal(updates_keep);
    reveal(update_keeps);
    assert(update_keeps(d, us[i], size, pool));
}

// ---------------------------------------------------------------- One word
/// A word of kind `kind` at index `i` of the table, after the run was written: a page, or the word
/// that was there.
proof fn lemma_word_run(
    m0: Mem,
    m1: Mem,
    args: Args,
    run: RunPlace,
    pool: int,
    kind: WordKindData,
    i: int,
)
    requires
        (kind is I32 || kind is U32) && 0 <= run.words,
        agree_on(m0, m1, run.addrs(args).complement()),
        run_below(m1, args, run, pool),
        buffer_word(m0, args, run.buffer, kind, i) is Some,
    ensures
        buffer_word(m1, args, run.buffer, kind, i) matches Some(x) && (0 <= x < pool || Some(x)
            == buffer_word(m0, args, run.buffer, kind, i)),
{
    let b = run.buffer;
    lemma_word_of_bytes(m0, args, b, kind, i);
    lemma_word_of_bytes(m1, args, b, kind, i);
    if run.first <= i < run.first + run.words {
        reveal(run_below);
        lemma_word_of_bytes(m1, args, b, WordKindData::I32, i);
        assert(buffer_word(m1, args, b, WordKindData::I32, i) is Some);
    } else {
        let a = addr_plus(args.base[BufferId(b.0 as nat)], 4 * i);
        assert forall|x: Addr| #[trigger] byte_range(a, 4).contains(x) implies run.addrs(
            args,
        ).complement().contains(x) by {
            assert(!run.addrs(args).contains(x));
        }
        assert(agree_on(m0, m1, byte_range(a, 4)));
        lemma_read_agree(m0, m1, a, 4);
    }
}

/// A word of the fact that has a value is one word of the buffer, the same in both memories.
proof fn lemma_same_place(m0: Mem, m1: Mem, args: Args, q: Point, w: WordData)
    requires
        word_value(m0, args, q, w.den()) is Some,
    ensures
        ({
            let i = eval_linear(args, q, w.index.den())->Some_0;
            &&& word_value(m0, args, q, w.den()) == buffer_word(m0, args, w.buffer, w.kind, i)
            &&& word_value(m1, args, q, w.den()) == buffer_word(m1, args, w.buffer, w.kind, i)
        }),
{
    let i = eval_linear(args, q, w.index.den())->Some_0;
    assert(eval_linear(args, q, w.index.den()) == Some(i));
    lemma_buffer_word(m0, args, q, w.index.den(), w.buffer, w.kind, i);
    lemma_buffer_word(m1, args, q, w.index.den(), w.buffer, w.kind, i);
}

/// The term at one point: `k + c * x` of a word `x` that is a page or was there before.
proof fn lemma_term_run(
    ms: (Mem, Mem),
    args: Args,
    run: RunPlace,
    pool: int,
    term: AffineData,
    k: int,
    q: Point,
)
    requires
        term.words@.len() == 1 && term.words@[0].1.buffer == run.buffer && (
        term.words@[0].1.kind is I32 || term.words@[0].1.kind is U32),
        eval_linear(args, pt_den(Seq::empty()), term.linear.den()) == Some(k),
        pages_fit(k, term.words@[0].0 as int, pool) && 0 <= run.words,
        agree_on(ms.0, ms.1, run.addrs(args).complement()),
        run_below(ms.1, args, run, pool),
        eval_affine(ms.0, args, q, term.den()) matches Some(v) && v >= 0,
    ensures
        eval_affine(ms.1, args, q, term.den()) matches Some(v) && v >= 0,
{
    let (c, w) = (term.words@[0].0 as int, term.words@[0].1);
    lemma_one_word(ms.0, args, q, term, k);
    lemma_one_word(ms.1, args, q, term, k);
    lemma_same_place(ms.0, ms.1, args, q, w);
    let i = eval_linear(args, q, w.index.den())->Some_0;
    lemma_word_run(ms.0, ms.1, args, run, pool, w.kind, i);
    let x = buffer_word(ms.1, args, w.buffer, w.kind, i)->Some_0;
    if 0 <= x < pool {
        reveal(pages_fit);
        assert(k + c * x >= 0);
    }
}

/// The fact at one point (`lemma_term_run`).
proof fn lemma_point_run(
    ms: (Mem, Mem),
    args: Args,
    run: RunPlace,
    pool: int,
    fact: AssertData,
    k: int,
    q: Point,
)
    requires
        fact_form(fact, args, run.buffer, k, pool) && 0 <= run.words,
        agree_on(ms.0, ms.1, run.addrs(args).complement()),
        run_below(ms.1, args, run, pool),
        holds_at_point(ms.0, args, fact, q),
    ensures
        holds_at_point(ms.1, args, fact, q),
{
    lemma_term_run(ms, args, run, pool, fact->AllHold_conclusion, k, q);
}

/// `k + c * x` is at least 0 for every page `x` of the pool.
#[verifier::opaque]
spec fn pages_fit(k: int, c: int, pool: int) -> bool {
    forall|x: int| 0 <= x < pool ==> k + #[trigger] (c * x) >= 0
}

/// The fact is `k + c * word` for a word of buffer `b`, without a guard, and every page of the pool
/// fits it.
spec fn fact_form(fact: AssertData, args: Args, b: BufferIx, k: int, pool: int) -> bool {
    fact matches AssertData::AllHold { guards, conclusion, .. } && {
        let w = conclusion.words@[0];
        &&& guards@.len() == 0 && conclusion.words@.len() == 1 && w.1.buffer == b && (
        w.1.kind is I32 || w.1.kind is U32)
        &&& eval_linear(args, pt_den(Seq::empty()), conclusion.linear.den()) == Some(k)
        &&& pages_fit(k, w.0 as int, pool)
    }
}

/// `pages_fit`, decided at the first and the last page: `k + c * x` is linear in `x`.
fn check_pages_fit(k: i64, c: i64, pool: u32) -> (r: bool)
    requires
        0 < pool,
    ensures
        r ==> pages_fit(k as int, c as int, pool as int),
{
    let last = match mul_add(k, c, pool as i64 - 1) {
        Some(v) => v,
        None => return false,
    };
    if k < 0 || last < 0 {
        return false;
    }
    proof {
        reveal(pages_fit);
        assert forall|x: int| 0 <= x < pool implies k + #[trigger] (c * x) >= 0 by {
            if c >= 0 {
                lemma_mul_nonnegative(c as int, x);
            } else {
                lemma_mul_inequality(x, pool - 1, -(c as int));
                lemma_mul_is_commutative(x, -(c as int));
                lemma_mul_is_commutative(pool - 1, -(c as int));
                lemma_mul_unary_negation(c as int, x);
                lemma_mul_unary_negation(c as int, pool - 1);
            }
        }
    }
    true
}

// ---------------------------------------------------------------- One fact, one event
/// The fact has the form `fact_form` with the constant `k`, at the parameters `ints`.
#[verifier::opaque]
spec fn form_at(fact: AssertData, ints: Seq<i64>, b: BufferIx, k: int, pool: int) -> bool {
    forall|args: Args| #[trigger] params_are(ints, args) ==> fact_form(fact, args, b, k, pool)
}

/// One fact that a run cannot break, at the parameters `ints`: it held at the start, and has the
/// form `fact_form`.
#[verifier::opaque]
spec fn fact_kept(
    fact: AssertData,
    before: Seq<AssertData>,
    ints: Seq<i64>,
    b: BufferIx,
    pool: int,
) -> bool {
    &&& exists|i: int| 0 <= i < before.len() && (#[trigger] before[i]).den() == fact.den()
    &&& exists|k: int| #[trigger] form_at(fact, ints, b, k, pool)
}

/// `fact_kept`, decided.
fn check_fact(fact: &AssertData, before: &[AssertData], ints: &[i64], b: BufferIx, pool: u32) -> (r:
    Result<(), RunFactCause>)
    requires
        0 < pool,
    ensures
        r is Ok ==> fact_kept(*fact, before@, ints@, b, pool as int),
{
    if !known_before(fact, before) {
        return Err(RunFactCause::Before);
    }
    let k = match bound_of(fact, ints) {
        Some(k) => k,
        None => return Err(RunFactCause::Form),
    };
    let term = match fact {
        AssertData::AllHold { conclusion, .. } => conclusion,
        _ => return Err(RunFactCause::Form),
    };
    let (c, w) = (term.words[0].0, &term.words[0].1);
    if w.buffer.0 != b.0 || !matches!(w.kind, WordKindData::I32 | WordKindData::U32) {
        return Err(RunFactCause::Form);
    }
    if !check_pages_fit(k, c, pool) {
        return Err(RunFactCause::Page);
    }
    proof {
        reveal(fact_kept);
        reveal(form_at);
        assert(form_at(*fact, ints@, b, k as int, pool as int));
    }
    Ok(())
}

/// A fact that is kept holds after the run.
proof fn lemma_fact_kept(
    fact: AssertData,
    before: Seq<AssertData>,
    ints: Seq<i64>,
    run: RunPlace,
    pool: int,
    ms: (Mem, Mem),
    args: Args,
)
    requires
        0 <= run.words,
        fact_kept(fact, before, ints, run.buffer, pool),
        params_are(ints, args),
        facts_in(ms.0, args, before),
        agree_on(ms.0, ms.1, run.addrs(args).complement()),
        run_below(ms.1, args, run, pool),
    ensures
        fact_in(ms.1, args, fact),
{
    let (m0, m1) = ms;
    reveal(fact_kept);
    let i = choose|i: int| 0 <= i < before.len() && (#[trigger] before[i]).den() == fact.den();
    let k = choose|k: int| #[trigger] form_at(fact, ints, run.buffer, k, pool);
    reveal(form_at);
    assert(fact_form(fact, args, run.buffer, k, pool));
    assert(fact_in(m0, args, fact)) by {
        reveal(facts_in);
        assert(fact_in(m0, args, before[i]));
        reveal(fact_in);
    }
    lemma_fact_points(m0, args, fact);
    lemma_fact_points(m1, args, fact);
    assert forall|q: Point| #[trigger] in_fact_box(args, fact, q) implies holds_at_point(
        m1,
        args,
        fact,
        q,
    ) by {
        lemma_point_run((m0, m1), args, run, pool, fact, k, q);
    }
}

/// `facts_hold_after_run_write`, decided for a run of any place in table `b`; the first fact that a
/// run may break.
fn check_event(e: &EventData, ints: &[i64], b: BufferIx, pool: u32) -> (r: Result<
    (),
    (usize, RunFactCause),
>)
    requires
        0 < pool,
    ensures
        r is Ok ==> forall|run: RunPlace|
            run.buffer == b && 0 <= run.words ==> #[trigger] facts_hold_after_run_write(
                *e,
                ints@,
                run,
                pool as int,
            ),
{
    let mut i: usize = 0;
    while i < e.int_post.len()
        invariant
            i <= e.int_post@.len(),
            0 < pool,
            forall|x: int|
                0 <= x < i ==> fact_kept(
                    #[trigger] e.int_post@[x],
                    e.int_pre@,
                    ints@,
                    b,
                    pool as int,
                ),
        decreases e.int_post@.len() - i,
    {
        if let Err(why) = check_fact(&e.int_post[i], e.int_pre.as_slice(), ints, b, pool) {
            return Err((i, why));
        }
        i += 1;
    }
    proof {
        assert forall|run: RunPlace|
            run.buffer == b && 0 <= run.words implies #[trigger] facts_hold_after_run_write(
            *e,
            ints@,
            run,
            pool as int,
        ) by {
            lemma_event_kept(*e, ints@, run, pool as int);
        }
    }
    Ok(())
}

/// Every fact of the event is kept, so the event is.
proof fn lemma_event_kept(e: EventData, ints: Seq<i64>, run: RunPlace, pool: int)
    requires
        0 <= run.words,
        forall|x: int|
            0 <= x < e.int_post@.len() ==> fact_kept(
                #[trigger] e.int_post@[x],
                e.int_pre@,
                ints,
                run.buffer,
                pool,
            ),
    ensures
        facts_hold_after_run_write(e, ints, run, pool),
{
    reveal(facts_hold_after_run_write);
    assert forall|i: int| 0 <= i < e.int_post@.len() implies !(
    #[trigger] e.int_post@[i] is Stores) by {
        assert(fact_kept(e.int_post@[i], e.int_pre@, ints, run.buffer, pool));
        reveal(fact_kept);
        reveal(form_at);
        reveal(AssertData::den);
        let args = Args { ints: coral_plan_analysis::args::ints_den(ints), base: IMap::empty() };
        assert(params_are(ints, args)) by {
            reveal(params_are);
        }
        let k = choose|k: int| #[trigger] form_at(e.int_post@[i], ints, run.buffer, k, pool);
        assert(fact_form(e.int_post@[i], args, run.buffer, k, pool));
    }
    assert forall|m0: Mem, m1: Mem, args: Args|
        #![trigger facts_in(m0, args, e.int_pre@), facts_in(m1, args, e.int_post@)]
        params_are(ints, args) && facts_in(m0, args, e.int_pre@) && agree_on(
            m0,
            m1,
            run.addrs(args).complement(),
        ) && run_below(m1, args, run, pool) implies facts_in(m1, args, e.int_post@) by {
        reveal(facts_in);
        assert forall|i: int| 0 <= i < e.int_post@.len() implies fact_in(
            m1,
            args,
            #[trigger] e.int_post@[i],
        ) by {
            assert(facts_in(m0, args, e.int_pre@));
            lemma_fact_kept(e.int_post@[i], e.int_pre@, ints, run, pool, (m0, m1), args);
        }
    }
}

// ---------------------------------------------------------------- One plan
/// `run_filled`, decided.
fn check_fill(d: &DeploymentData, q: usize, c: &StagedCopy, words: usize) -> (r: bool)
    requires
        input_bounds_ok(*d),
        q < d.plans@.len(),
        c.fill < d.plans@[q as int].units@.len(),
        4 * words <= usize::MAX && words <= i64::MAX,
    ensures
        r ==> run_filled(*d, q as int, *c, words as int),
{
    proof {
        coral_plan_ir::bounds::lemma_bounds_unit(*d, q as int, c.fill as int);
        reveal(run_filled);
    }
    let k = d.plans[q].units[c.fill].contract.0;
    let nk = d.contracts.len();
    assert(k < nk as u64);
    check_reads_whole(&d.contracts[k as usize], c.inbox, 4 * words) && check_slot_whole(
        d,
        q,
        c.fill,
        c.slot,
        4 * words,
    ).is_ok() && check_tiles_apart(&d.plans[q].frame, c.inbox.0, c.slot.0) && check_fill_states(
        d,
        q,
        c.fill,
        c.slot,
        c.inbox,
        words as i64,
    )
}

/// The two units of copy `x` of `u` are the plan's, and the upload's contract has one event.
proof fn lemma_copy_units(d: DeploymentData, u: UpdatePlan, x: int, size: (int, int))
    requires
        update_opened(d, u, size.0, size.1),
        0 <= x < u.copies@.len(),
    ensures
        ({
            let c = u.copies@[x];
            &&& u.plan < d.plans@.len() && c.fill < c.upload < d.plans@[u.plan as int].units@.len()
            &&& contract_at(d, u.plan as int, c.upload as int).events@.len() == 1
        }),
{
    reveal(update_opened);
    reveal(run_copy);
    reveal(staged_copy);
    reveal(moves);
    assert(run_copy(
        d,
        u.plan as int,
        u.copies@[x],
        u.first,
        4 * (size.1 * u.rows),
        4 * (size.1 * size.0),
    ));
}

/// `copy_keeps` of the plan's copy number `x`, decided.
fn check_copy(d: &DeploymentData, u: &UpdatePlan, x: usize, size: (usize, usize), pool: u32) -> (r:
    Result<(), CopyRefused>)
    requires
        input_bounds_ok(*d),
        update_opened(*d, *u, size.0 as int, size.1 as int),
        x < u.copies@.len(),
        0 < pool,
    ensures
        r is Ok ==> copy_keeps(
            *d,
            *u,
            u.copies@[x as int],
            (size.0 as int, size.1 as int),
            pool as int,
        ),
{
    let c = &u.copies[x];
    let ghost sz = (size.0 as int, size.1 as int);
    proof {
        reveal(update_opened);
        lemma_copy_units(*d, *u, x as int, (size.0 as int, size.1 as int));
        coral_plan_ir::bounds::lemma_bounds_unit(*d, u.plan as int, c.upload as int);
        lemma_mul_nonnegative(size.1 as int, u.rows as int);
    }
    let words = match size.1.checked_mul(u.rows) {
        Some(n) if n <= usize::MAX / 4 && n as u64 <= i64::MAX as u64 => n,
        _ => return Err(CopyRefused::Fill),
    };
    if !check_fill(d, u.plan, c, words) {
        return Err(CopyRefused::Fill);
    }
    let k = d.plans[u.plan].units[c.upload].contract.0;
    let nk = d.contracts.len();
    assert(k < nk as u64);
    let e = &d.contracts[k as usize].events[0];
    let last = size.0 - u.rows;
    let mut row: usize = 0;
    loop
        invariant
            0 < pool,
            sz == (size.0 as int, size.1 as int),
            update_opened(*d, *u, size.0 as int, size.1 as int),
            *e == contract_at(*d, u.plan as int, c.upload as int).events@[0],
            row <= last == size.0 - u.rows,
            forall|x: int|
                0 <= x < row ==> facts_hold_after_run_write(
                    *e,
                    #[trigger] run_ints(*u, sz.1, x),
                    RunPlace { buffer: c.dst, first: sz.1 * x, words: sz.1 * u.rows },
                    pool as int,
                ),
        ensures
            forall|x: int|
                0 <= x <= last ==> facts_hold_after_run_write(
                    *e,
                    #[trigger] run_ints(*u, sz.1, x),
                    RunPlace { buffer: c.dst, first: sz.1 * x, words: sz.1 * u.rows },
                    pool as int,
                ),
        decreases last - row,
    {
        let ints = u.ints_at(row, size, Ghost(*d));
        if let Err((i, why)) = check_event(e, ints.as_slice(), c.dst, pool) {
            return Err(CopyRefused::Fact(i, why));
        }
        proof {
            let run = RunPlace { buffer: c.dst, first: sz.1 * row, words: sz.1 * u.rows };
            assert(facts_hold_after_run_write(*e, ints@, run, pool as int));
        }
        if row == last {
            break;
        }
        row += 1;
    }
    proof {
        reveal(copy_keeps);
    }
    Ok(())
}

/// **`update_keeps`, decided.** A refusal names the unit that fills or uploads.
pub fn check_update(d: &DeploymentData, u: &UpdatePlan, size: (usize, usize), pool: u32) -> (r:
    Result<(), (usize, CopyRefused)>)
    requires
        input_bounds_ok(*d),
        update_opened(*d, *u, size.0 as int, size.1 as int),
        0 < pool,
    ensures
        r is Ok ==> update_keeps(*d, *u, (size.0 as int, size.1 as int), pool as int),
{
    let n = u.copies.len();
    let mut c: usize = 0;
    while c < n
        invariant
            c <= n <= u.copies@.len(),
            input_bounds_ok(*d),
            update_opened(*d, *u, size.0 as int, size.1 as int),
            0 < pool,
            forall|x: int|
                0 <= x < c ==> copy_keeps(
                    *d,
                    *u,
                    #[trigger] u.copies@[x],
                    (size.0 as int, size.1 as int),
                    pool as int,
                ),
        decreases n - c,
    {
        if let Err(why) = check_copy(d, u, c, size, pool) {
            let x = &u.copies[c];
            let unit = if let CopyRefused::Fill = why {
                x.fill
            } else {
                x.upload
            };
            return Err((unit, why));
        }
        c += 1;
    }
    proof {
        reveal(update_keeps);
    }
    Ok(())
}

} // verus!
