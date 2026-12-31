//! **The integer facts that an upload of a table update states about its result hold**, whichever
//! pages the words of the run name (`lemma_update_checked`). Verified startup checks the update
//! plans once (`table_facts::updates_keep`, called by `open_table`), and the path keeps the result
//! beside `table_opened`. For the uploads of the load plan see `load_ints`.
#[cfg(verus_keep_ghost)]
use {
    crate::session::upload_checks::upload_checked,
    coral_runtime_table_checks::staged_facts::{
        block_table::words_below,
        carried::table_facts::{
            copy_keeps, lemma_copy_keeps, run_below, facts_hold_after_run_write, updates_keep,
            RunPlace,
        },
        device_table::{holds_words, run_right, TableRun},
        fact_in, facts_in,
        page_words::{buffer_word, lemma_word_of_bytes},
        params_are,
        table_open::{contract_at, run_ints, UpdatePlan},
    },
    coral_plan_ir::data::{AssertData, DeploymentData, EventData},
    coral_runtime_plugin::plugin::backend::DevRange,
    coral_spec::execution::kernel_contract::ints_hold,
    coral_spec::model::eval::no_codecs,
    coral_spec::execution::memory::{
        addr_plus, agree_on, holds, read_bytes, same_outside, Addr, Args, BufferId, Mem,
    },
};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::host::holds_at;
#[cfg(verus_keep_ghost)]
use coral_spec::model::value::WordKindData;
use vstd::prelude::*;

verus! {

/// **The upload of `run` by copy `at.1` of update plan `us[at.0]` is checked**
/// (`upload_checks::upload_checked`), at the integers of the record that submits it. `words`: the
/// table's words after the update, each a page of the pool. `of`: the plans, the update plans, the
/// table's rows and words per row, and the number of pages in the pool. `ranges`: the slot, and the
/// place of the run in the table on the device. `held`: whatever the log left on the device before
/// the upload.
pub proof fn lemma_update_checked(
    of: (DeploymentData, Seq<UpdatePlan>, (int, int), int),
    at: (int, int),
    run: TableRun,
    words: Seq<u32>,
    args: Args,
    ranges: (DevRange, DevRange),
    held: Mem,
)
    requires
        updates_keep(of.0, of.1, Some(of.2), of.3),
        0 <= at.0 < of.1.len() && 0 <= at.1 < of.1[at.0].copies@.len(),
        run.spec_row_count() == of.1[at.0].rows && 0 <= run.spec_first_row() && run.spec_first_row()
            + run.spec_row_count() <= of.2.0,
        run_right(run, of.2.1, words) && words_below(words, of.3),
        params_are(run_ints(of.1[at.0], of.2.1, run.spec_first_row()), args),
        ({
            let b = BufferId(of.1[at.0].copies@[at.1].table.0 as nat);
            args.base.contains_key(b) && addr_plus(
                args.base[b],
                4 * (of.2.1 * run.spec_first_row()),
            ) == ranges.1.addr()
        }),
    ensures
        upload_checked(
            contract_at(
                of.0,
                of.1[at.0].plan as int,
                of.1[at.0].copies@[at.1].upload as int,
            ).events@[0].den(),
            args,
            ranges.0,
            ranges.1,
            run.spec_bytes(),
            held,
        ),
{
    let (d, us, size, pool) = of;
    let (u, c) = (us[at.0], us[at.0].copies@[at.1]);
    let e = contract_at(d, u.plan as int, c.upload as int).events@[0];
    let ints = run_ints(u, size.1, run.spec_first_row());
    let place = RunPlace {
        buffer: c.table,
        first: size.1 * run.spec_first_row(),
        words: size.1 * run.spec_row_count(),
    };
    assert(facts_hold_after_run_write(e, ints, place, pool)) by {
        lemma_copy_keeps(d, us, size, pool, at.0, at.1);
        reveal(copy_keeps);
    }
    lemma_run_checked(e, ints, (place, pool), words, args, ranges, (run.spec_bytes(), held));
}

/// `lemma_update_checked` for the one event. `to`: the place of the run, and the pool. `mem`: the
/// run's bytes, and what the device held.
proof fn lemma_run_checked(
    e: EventData,
    ints: Seq<i64>,
    to: (RunPlace, int),
    words: Seq<u32>,
    args: Args,
    ranges: (DevRange, DevRange),
    mem: (Seq<u8>, Mem),
)
    requires
        facts_hold_after_run_write(e, ints, to.0, to.1),
        holds_words(mem.0, to.0.first, to.0.words, words) && words_below(words, to.1),
        params_are(ints, args),
        args.base.contains_key(BufferId(to.0.buffer.0 as nat)),
        addr_plus(args.base[BufferId(to.0.buffer.0 as nat)], 4 * to.0.first) == ranges.1.addr(),
    ensures
        upload_checked(e.den(), args, ranges.0, ranges.1, mem.0, mem.1),
{
    let ((run, pool), (bytes, held)) = (to, mem);
    reveal(upload_checked);
    let (slot, dst) = ranges;
    assert forall|m0: Mem, m1: Mem|
        #![trigger ints_hold(e.den().int_pre, m0, args), ints_hold(e.den().int_post, m1, args)]
        ints_hold(e.den().int_pre, m0, args) && same_outside(m0, m1, dst.addrs()) && holds_at(
            m1,
            dst@,
            bytes,
        ) implies ints_hold(e.den().int_post, m1, args) by {
        assert(run.addrs(args) == dst.addrs()) by {
            reveal(holds_words);
            reveal(holds_at);
        }
        lemma_run_below(m1, args, run, pool, words, dst, bytes);
        lemma_facts_from(e, m0, args);
        assert(facts_in(m1, args, e.int_post@)) by {
            reveal(facts_hold_after_run_write);
        }
        assert forall|i: int| 0 <= i < e.int_post@.len() implies !(
        #[trigger] e.int_post@[i] is Stores) by {
            reveal(facts_hold_after_run_write);
        }
        lemma_facts_to(e, m1, args);
    }
}

/// If memory holds the bytes of a range, reading four of them gives those four.
proof fn lemma_four_read(m: Mem, dst: DevRange, bytes: Seq<u8>, from: int)
    requires
        holds_at(m, dst@, bytes),
        0 <= from && from + 4 <= bytes.len(),
    ensures
        read_bytes(m, addr_plus(dst.addr(), from), 4) == Some(bytes.subrange(from, from + 4)),
{
    reveal(holds_at);
    assert(dst.device() == dst@.device() && dst.base() == dst@.base());
    let (a, had) = (addr_plus(dst.addr(), from), bytes.subrange(from, from + 4));
    assert forall|j: int| 0 <= j < 4 implies #[trigger] m.bytes.contains_key(addr_plus(a, j))
        && m.bytes[addr_plus(a, j)] == had[j] by {
        let y = Addr { device: dst.device(), offset: dst.base() + (from + j) };
        assert(addr_plus(a, j) == y);
        assert(m.bytes[y] == bytes[from + j]);
    }
    let got = Seq::new(4, |j: int| m.bytes[addr_plus(a, j)]);
    assert forall|j: int| 0 <= j < 4 implies got[j] == had[j] by {
        assert(m.bytes.contains_key(addr_plus(a, j)));
    }
    assert(got =~= had);
}

/// If memory holds a run, its words are pages of the pool.
proof fn lemma_run_below(
    m: Mem,
    args: Args,
    run: RunPlace,
    pool: int,
    words: Seq<u32>,
    dst: DevRange,
    bytes: Seq<u8>,
)
    requires
        holds_words(bytes, run.first, run.words, words) && words_below(words, pool),
        holds_at(m, dst@, bytes),
        args.base.contains_key(BufferId(run.buffer.0 as nat)),
        addr_plus(args.base[BufferId(run.buffer.0 as nat)], 4 * run.first) == dst.addr(),
    ensures
        run_below(m, args, run, pool),
{
    reveal(run_below);
    let base = args.base[BufferId(run.buffer.0 as nat)];
    assert forall|i: int| run.first <= i < run.first + run.words implies (#[trigger] buffer_word(
        m,
        args,
        run.buffer,
        WordKindData::I32,
        i,
    ) matches Some(x) && 0 <= x < pool) by {
        let k = i - run.first;
        lemma_word_of_bytes(m, args, run.buffer, WordKindData::I32, i);
        assert(bytes.len() == 4 * run.words) by {
            reveal(holds_words);
        }
        assert(addr_plus(base, 4 * i) == addr_plus(dst.addr(), 4 * k));
        lemma_four_read(m, dst, bytes, 4 * k);
        reveal(holds_words);
        reveal(words_below);
        assert(words[run.first + k] < pool);
    }
}

/// The facts before the event, translated from the core's form to that of the checks.
proof fn lemma_facts_from(e: EventData, m: Mem, args: Args)
    requires
        ints_hold(e.den().int_pre, m, args),
    ensures
        facts_in(m, args, e.int_pre@),
{
    reveal(facts_in);
    reveal(EventData::den);
    assert forall|i: int| 0 <= i < e.int_pre@.len() implies fact_in(
        m,
        args,
        #[trigger] e.int_pre@[i],
    ) by {
        assert(e.den().int_pre[i] == e.int_pre@[i].den());
        assert(!(e.int_pre@[i] is Stores)) by {
            reveal(AssertData::den);
        }
        coral_runtime_table_checks::staged_facts::lemma_fact_in(
            no_codecs(),
            m,
            args,
            IMap::empty(),
            e.int_pre@[i],
            IMap::empty(),
        );
    }
}

/// The facts after the event, translated from the form of the checks to the core's.
proof fn lemma_facts_to(e: EventData, m: Mem, args: Args)
    requires
        facts_in(m, args, e.int_post@),
        forall|i: int| 0 <= i < e.int_post@.len() ==> !(#[trigger] e.int_post@[i] is Stores),
    ensures
        ints_hold(e.den().int_post, m, args),
{
    reveal(facts_in);
    reveal(EventData::den);
    assert forall|i: int| 0 <= i < e.den().int_post.len() implies !(e.den().int_post[i] is Stores)
        && holds(
        no_codecs(),
        m,
        args,
        IMap::empty(),
        #[trigger] e.den().int_post[i],
        IMap::empty(),
    ) by {
        assert(e.den().int_post[i] == e.int_post@[i].den());
        assert(fact_in(m, args, e.int_post@[i]));
        reveal(fact_in);
        reveal(AssertData::den);
    }
}

} // verus!
