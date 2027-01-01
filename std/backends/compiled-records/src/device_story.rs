//! **The one writer of a compiled device's log** ([`DeviceStory`]). It owns the driver, the
//! device's log and the story beside the log. Nothing else calls `record_op`, `record_saw` or
//! `observe_done` for such a device.
//!
//! These three ask for no evidence. So the evidence is asked here, and it is the driver's: the list
//! of the calls that it got, which only the driver's own promises lengthen.
//!
//! - **One record for each call, before the next one.** The invariant (`keeps`) says that the
//!   driver's programs and reads are the calls that the entries name, all of them and in the same
//!   order (`run_calls`, `named_calls`). The driver is lent (`ask`) only while it holds. So a call
//!   that was not written down blocks the next one. The reads of one read-back are the one case of
//!   several calls for one record: between them the driver is lent for the next read (`ask_more`),
//!   and for nothing else is there a way on. Bytes that go to a chip and ends that are seen have no
//!   entry (`quiet`).
//! - An entry joins the log only if it is what the driver was asked, over the memory of the story
//!   (`entry_right`).
//! - The end of an entry is told only once the driver told of it and of all before it (`may_tell`).
//! - The log is retired only when nothing of the device runs any more, by the driver's own word
//!   (`at_rest`).
//! - A call that the driver refused is not in its list, and there is nothing to write down. A call
//!   of which nobody can say whether it ran ends the invariant for good: the driver is lent no
//!   more, and nothing is written, told or retired.
use core::marker::PhantomData;
use coral_backend_compiled_model::calls::*;
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_model::declared::table_taken;
use coral_backend_compiled_model::laid::*;
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_model::noted::*;
use coral_backend_compiled_model::story::*;
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_model::told::*;
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_model::whole::*;
use coral_runtime_plugin::plugin::backend::HandleView;
use coral_runtime_plugin::plugin::records::BorrowedRecords;
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::records::{records_are, records_say};
use coral_runtime_submission::grants::Grants;
use coral_runtime_submission::in_flight::MaybeRunning;
use coral_runtime_submission::tokens::{
    observe_done, record_op, record_saw, Captures, Done, Held, Log, Submitted,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_submission::tokens::{held_in, held_known, held_waits, num_after, recorded};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::{Addr, DeviceId, Mem, MemRange};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::SubmitLog;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::{entry_num, Know, Sent, SessionId, Submission};
use coral_spec::execution::run::EventRef;
#[cfg(verus_keep_ghost)]
use crate::grows::*;
use vstd::prelude::*;

verus! {

/// **The log of a device of driver `D`, and the story that it tells.** Specifications read it; only
/// this file writes in it.
#[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "ghost fields, read only by specifications"))]
pub struct LogBook<D> {
    log: Log,
    story: Ghost<Story>,
    table: Ghost<Seq<ProgramData>>,
    retired: Ghost<nat>,
    of: PhantomData<D>,
}

/// **A device of driver `D`: the driver, and the book of its calls.** Nobody else has the log, and
/// nobody gets the driver while a call of it is not written down.
pub struct DeviceStory<D: KeepsCalls> {
    driver: D,
    book: LogBook<D>,
}

/// What driver `D` says that a file does.
// verus-lint: allow(no-new-open-spec): a function of the driver's trait, as the value that the model asks for
// verus-lint: allow(bytes): a file is named by the bytes of its digest
pub open spec fn file_does<D: KeepsCalls>() -> spec_fn(Seq<u8>, RanLists) -> bool {
    |file: Seq<u8>, ran: RanLists| D::file_ran(file, ran)
}

/// The entry of an upload of `bytes` over the range `to`, whose call received `sent`.
// verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
// verus-lint: allow(bytes): what an upload brings is bytes
pub open spec fn upload_of(to: MemRange, bytes: Seq<u8>, sent: Sent) -> StoryEntry {
    StoryEntry { sent, note: EntryNote::Upload { to: Laid { at: to, bytes } } }
}

/// The op of entry `e`, numbered `num`: occurrence `at` on `stream`, by a call that held `held`.
/// These are the words of `record_op`, and of the promises of the traits (`pushed`).
// verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
pub open spec fn op_of(
    num: nat,
    at: EventRef,
    stream: u32,
    e: StoryEntry,
    held: Held,
) -> Submission {
    Submission::Op {
        at,
        num,
        stream: stream as nat,
        sent: seq![e.sent],
        staged: staged_by(e.note),
        waits: held_waits(held.tickets@, held.dones@),
        known: held_known(held.tickets@, held.dones@),
    }
}

impl<D: KeepsCalls> LogBook<D> {
    /// The log.
    pub closed spec fn log(&self) -> Log {
        self.log
    }

    /// The story.
    pub closed spec fn story(&self) -> Story {
        self.story@
    }

    /// The programs of the device.
    pub closed spec fn table(&self) -> Seq<ProgramData> {
        self.table@
    }

    /// How many entries of the log are retired, from the first on: nothing of them runs any more.
    pub closed spec fn retired(&self) -> nat {
        self.retired@
    }

    /// The session.
    // verus-lint: allow(no-new-open-spec): a name for a field of the log
    pub open spec fn sid(&self) -> SessionId {
        self.log().sid()
    }

    /// The device.
    // verus-lint: allow(no-new-open-spec): a name for a field of the log
    pub open spec fn dev(&self) -> DeviceId {
        self.log().dev()
    }

    /// The memory of the device behind the last entry.
    // verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
    pub open spec fn memory(&self) -> Mem {
        mem_of(laid_at(self.story(), self.story().entries.len() as int))
    }

    /// What the device did, by the calls `calls` of its driver.
    // verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
    pub open spec fn told(&self, calls: Seq<CallMade>) -> ToldDevice {
        ToldDevice { dev: self.dev(), table: self.table(), calls, story: self.story() }
    }

    /// What holds of the book also while a call waits to be written down: the log is the story, a
    /// number names one entry, no call is open, and what is retired is over.
    #[verifier::opaque]
    pub open spec fn stands(&self, calls: Seq<CallMade>) -> bool {
        let log = self.log().entries();
        &&& self.log().wf() && numbers_rise(log)
        &&& log_tells(self.told(calls), log)
        &&& ops_before(log, log.len() as int) == self.story().entries.len()
        &&& table_taken(self.table())
        &&& ends_mean(calls, file_does::<D>())
        &&& ends_of_calls(calls) && nothing_open(calls)
        &&& self.retired() <= log.len()
        &&& over_until(calls, self.story(), ops_before(log, self.retired() as int))
    }

    /// **The book is written up to the calls `calls`**: the story is right by them, and the calls
    /// that ran something are those that its entries name, in the same order.
    #[verifier::opaque]
    pub open spec fn written_to(&self, calls: Seq<CallMade>) -> bool {
        &&& self.stands(calls)
        &&& story_right(self.table(), calls, self.dev(), self.story())
        &&& run_calls(calls) == named_calls(self.story().entries)
    }

    /// **Ticket `t` is of entry `n` of the story**: it is of this log, and it has the number of the
    /// op that is the entry. `DeviceStory::lemma_one_entry` says that it is of no other.
    #[verifier::opaque]
    pub open spec fn is_of(&self, t: Submitted, n: int) -> bool {
        &&& t.sid() == self.sid() && t.dev() == self.dev()
        &&& exists|i: int| #[trigger] entry_of(self.log().entries(), t, n, i)
    }

    /// It is `before`, and may have a longer log.
    // verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
    pub open spec fn goes_on(&self, before: Self) -> bool {
        &&& self.sid() == before.sid() && self.dev() == before.dev()
        &&& self.table() == before.table() && self.retired() == before.retired()
        &&& before.log().entries().is_prefix_of(self.log().entries())
    }

    /// **Entry `e` joined the story of `before`, and its op joined the log**, as `record_op` says
    /// it, by a call that held `held`. Ticket `t` is of this entry.
    // verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
    pub open spec fn joined(
        &self,
        before: Self,
        at: EventRef,
        stream: u32,
        e: StoryEntry,
        held: Held,
        t: Option<Submitted>,
    ) -> bool {
        &&& self.goes_on(before) && self.op_joined(before, at, stream, e, held, t)
        &&& self.story() == (Story { entries: before.story().entries.push(e), ..before.story() })
        &&& t matches Some(t) ==> self.is_of(t, before.story().entries.len() as int)
    }

    /// The op of entry `e` joined the log of `before`, in the words of `record_op`.
    #[verifier::opaque]
    pub open spec fn op_joined(
        &self,
        before: Self,
        at: EventRef,
        stream: u32,
        e: StoryEntry,
        held: Held,
        t: Option<Submitted>,
    ) -> bool {
        recorded(
            before.log().entries(),
            &self.log(),
            before.sid(),
            before.dev(),
            held_known(held.tickets@, held.dones@),
            op_of(entry_num(self.log().entries().last()), at, stream, e, held),
            t is Some,
            t,
        )
    }

    /// The book is written up to the same calls when the host's evidence of ends joined its log.
    proof fn lemma_saw(&self, before: Self, calls: Seq<CallMade>, known: ISet<Know>)
        requires
            before.written_to(calls),
            self.goes_on(before) && self.story() == before.story() && self.log().wf(),
            self.log().entries() == before.log().entries().push(self.log().entries().last()),
            self.log().entries().last() is Saw,
            num_after(before.log().entries(), known, entry_num(self.log().entries().last())),
        ensures
            self.written_to(calls),
    {
        reveal(LogBook::stands);
        reveal(LogBook::written_to);
        let (log, longer) = (before.log().entries(), self.log().entries());
        lemma_log_grows(before.told(calls), self.told(calls), log, longer.last());
        lemma_numbers_grow(log, known, longer.last());
        lemma_ops_prefix(log, longer, self.retired() as int);
    }

    /// The book stands as well when the driver got one more call, which it said to have run or not,
    /// and of an end what the file did.
    proof fn lemma_stands(&self, calls: Seq<CallMade>, c: CallMade)
        requires
            self.stands(calls),
            !(c is MayHaveRun),
            c matches CallMade::Ended { call } ==> 0 <= call < calls.len() && (
            calls[call] matches CallMade::RanFile { file, ran } ==> D::file_ran(file, ran)),
        ensures
            self.stands(calls.push(c)),
    {
        reveal(LogBook::stands);
        let (log, all) = (self.log().entries(), calls.push(c));
        lemma_log_tells_same(self.told(calls), self.told(all), log);
        lemma_ends_of_calls_grow(calls, c);
        assert(ends_mean(all, file_does::<D>())) by {
            reveal(ends_of_calls);
            lemma_ends_grow(calls, c, file_does::<D>());
        }
        assert(nothing_open(all)) by {
            reveal(nothing_open);
        }
        let gone = ops_before(log, self.retired() as int);
        lemma_over_until_stays(calls, all, self.story(), self.story(), gone);
    }

    /// Reads that began and stand in no entry yet leave the story right, and so do calls that ran
    /// nothing. Of them the entries lack the reads alone.
    pub proof fn lemma_reads(&self, written: Seq<CallMade>, calls: Seq<CallMade>)
        requires
            self.written_to(written),
            reads_on(written, calls, file_does::<D>()),
        ensures
            self.stands(calls),
            story_right(self.table(), calls, self.dev(), self.story()),
            run_calls(calls) == named_calls(self.story().entries) + reads_from(
                calls,
                written.len() as int,
            ),
        decreases calls.len(),
    {
        reveal(LogBook::written_to);
        let (from, to, all) = (
            written.len() as int,
            calls.len() as int,
            named_calls(self.story().entries),
        );
        assert(written.is_prefix_of(calls)) by {
            reveal(reads_on);
        }
        if from == to {
            assert(calls =~= written);
            assert(run_calls(calls) =~= all + reads_from(calls, from));
        } else {
            let (front, c) = (calls.drop_last(), calls.last());
            assert(front.push(c) =~= calls);
            assert(reads_on(written, front, file_does::<D>()) && !(c is RanFile) && !(
            c is MayHaveRun) && (c matches CallMade::Ended { call } ==> 0 <= call < front.len() && (
            front[call] matches CallMade::RanFile { file, ran } ==> D::file_ran(file, ran)))) by {
                reveal(reads_on);
                assert(calls[to - 1] == c);
                assert forall|k: int| from <= k < front.len() implies match #[trigger] front[k] {
                    CallMade::Read { .. } => true,
                    CallMade::Sent { .. } => true,
                    CallMade::Ended { call } => 0 <= call < k && (
                    front[call] matches CallMade::RanFile { file, ran } ==> file_does::<D>()(
                        file,
                        ran,
                    )),
                    _ => false,
                } by {
                    assert(front[k] == calls[k]);
                }
            }
            self.lemma_reads(written, front);
            self.lemma_stands(front, c);
            lemma_no_program_ran(self.table(), front, c, self.dev(), self.story());
            lemma_run_push(front, c);
            assert(run_calls(calls) =~= all + reads_from(calls, from));
        }
    }

    /// **The book is written up to the longer list as well** when only calls that ran nothing came
    /// behind.
    pub proof fn lemma_went_on(&self, written: Seq<CallMade>, calls: Seq<CallMade>)
        requires
            self.written_to(written),
            quiet(written, calls, file_does::<D>()),
        ensures
            self.written_to(calls),
    {
        lemma_quiet_reads_on(written, calls, file_does::<D>());
        self.lemma_reads(written, calls);
        assert(run_calls(calls) =~= named_calls(self.story().entries));
        reveal(LogBook::written_to);
    }

    /// **Writes entry `e` down**: the one call of `record_op`. Who calls it shows that the longer
    /// story is right by the calls `calls`.
    fn note(
        &mut self,
        calls: Ghost<Seq<CallMade>>,
        at: Ghost<EventRef>,
        stream: u32,
        e: Ghost<StoryEntry>,
        held: Held,
        record: bool,
    ) -> (t: Tracked<Option<Submitted>>)
        requires
            old(self).stands(calls@),
            story_right(
                old(self).table(),
                calls@,
                old(self).dev(),
                Story { entries: old(self).story().entries.push(e@), ..old(self).story() },
            ),
            run_calls(calls@) == named_calls(old(self).story().entries) + named_by(e@.note),
            held_in(old(self).sid(), held.tickets@, held.dones@),
        ensures
            final(self).written_to(calls@),
            t@ is Some <==> record,
            final(self).joined(*old(self), at@, stream, e@, held, t@),
    {
        let ghost known = held_known(held.tickets@, held.dones@);
        let ghost before = *self;
        let ghost (sent, staged) = (seq![e@.sent], staged_by(e@.note));
        proof {
            reveal(LogBook::stands);
        }
        let t = record_op(&mut self.log, at, stream, Ghost(sent), Ghost(staged), held, record);
        proof {
            let was = self.story@;
            self.story@ = Story { entries: was.entries.push(e@), ..was };
            let (log, longer) = (before.log().entries(), self.log().entries());
            let op = longer.last();
            assert(longer == log.push(op) && self.log().wf() && num_after(log, known, entry_num(op))
                && self.sid() == before.sid() && self.dev() == before.dev() && op == op_of(
                entry_num(op),
                at@,
                stream,
                e@,
                held,
            ) && (t@ is Some <==> record)) by {
                reveal(recorded);
            }
            lemma_log_grows(before.told(calls@), self.told(calls@), log, op);
            lemma_numbers_grow(log, known, op);
            let gone = self.retired() as int;
            lemma_ops_prefix(log, longer, gone);
            lemma_over_until_stays(calls@, calls@, was, self.story(), ops_before(log, gone));
            lemma_named_push(was.entries, e@);
            assert(self.stands(calls@));
            reveal(LogBook::written_to);
            reveal(LogBook::op_joined);
            if let Some(t) = t@ {
                let i = log.len() as int;
                assert(entry_of(longer, t, was.entries.len() as int, i) && t.sid() == self.sid()
                    && t.dev() == self.dev()) by {
                    reveal(recorded);
                    reveal(entry_of);
                    lemma_ops_prefix(log, longer, i);
                }
                reveal(LogBook::is_of);
            }
        }
        t
    }
}

/// **A driver that can be asked to come to rest**: it waits until nothing of the device runs any
/// more, and hands nothing over.
pub trait ComesToRest: Sized + KeepsCalls {
    /// Its answer.
    type Rest;

    /// It may be asked.
    spec fn may_rest(&self) -> bool;

    /// The answer says that nothing runs any more.
    spec fn came_to_rest(r: &Self::Rest) -> bool;

    /// Waits for all that runs.
    fn rest(&mut self) -> (r: Self::Rest)
        requires
            old(self).may_rest(),
        ensures
            final(self).may_rest(),
            old(self).calls().is_prefix_of(final(self).calls()),
            Self::came_to_rest(&r) ==> at_rest(final(self).calls()) && quiet(
                old(self).calls(),
                final(self).calls(),
                file_does::<Self>(),
            ),
    ;
}

impl<D: ComesToRest> DeviceStory<D> {
    /// **Asks the driver to come to rest**, also after a call that nobody wrote down. The driver is
    /// lent to nobody for it, so nothing new can run by it.
    pub fn rest(&mut self) -> (r: D::Rest)
        requires
            old(self).kept_once(),
            old(self).driver().may_rest(),
        ensures
            final(self).kept_once(),
            final(self).book() == old(self).book(),
            final(self).driver().may_rest(),
            old(self).calls().is_prefix_of(final(self).calls()),
            D::came_to_rest(&r) ==> at_rest(final(self).calls()) && (old(self).keeps()
                ==> final(self).keeps()),
    {
        let ghost before = *self;
        let r = self.driver.rest();
        proof {
            self.lemma_kept_on(before);
            if before.keeps() && D::came_to_rest(&r) {
                self.driver_went_on(before);
            }
        }
        r
    }
}

impl<D: KeepsCalls> DeviceStory<D> {
    /// The driver.
    pub closed spec fn driver(&self) -> D {
        self.driver
    }

    /// The log and the story.
    pub closed spec fn book(&self) -> LogBook<D> {
        self.book
    }

    /// The calls that the driver got: the driver's own list.
    // verus-lint: allow(no-new-open-spec): a name for the driver's list
    pub open spec fn calls(&self) -> Seq<CallMade> {
        self.driver().calls()
    }

    /// The story.
    // verus-lint: allow(no-new-open-spec): a name for a part of the book
    pub open spec fn story(&self) -> Story {
        self.book().story()
    }

    /// **The invariant: every program and every read of the driver is written down**, in its order,
    /// and is what its entry says.
    // verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
    pub open spec fn keeps(&self) -> bool {
        self.book().written_to(self.calls())
    }

    /// **What holds for ever, also once a call failed or was not written down**: the book was
    /// written up to the first calls of the driver, some or all. Nothing can be written after such
    /// a call, so the book stays the one that was right then (`lemma_kept_story`): what was told
    /// before the fault stays true.
    #[verifier::opaque]
    pub open spec fn kept_once(&self) -> bool {
        exists|n: int|
            0 <= n <= self.calls().len() && #[trigger] self.book().written_to(self.calls().take(n))
    }

    /// The first `n` calls are written down. Since then the driver began reads and ran nothing
    /// else.
    // verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
    pub open spec fn reads_since(&self, n: int) -> bool {
        &&& 0 <= n <= self.calls().len() && self.book().written_to(self.calls().take(n))
        &&& reads_on(self.calls().take(n), self.calls(), file_does::<D>())
    }

    /// **A device that did nothing yet**: its driver got no call, its log is new. `start` are the
    /// arrays that lie there.
    pub fn new(driver: D, log: Log, start: Ghost<Seq<Laid>>, table: Ghost<Seq<ProgramData>>) -> (r:
        Self)
        requires
            driver.calls().len() == 0,
            log.wf(),
            log.entries().len() == 0,
            table_taken(table@),
        ensures
            r.keeps(),
            r.driver() == driver,
            r.book().log() == log,
            r.book().table() == table@ && r.book().retired() == 0,
            r.story() == (Story { start: start@, entries: Seq::empty() }),
    {
        let story = Ghost(Story { start: start@, entries: Seq::empty() });
        let r = DeviceStory {
            driver,
            book: LogBook { log, story, table, retired: Ghost(0), of: PhantomData },
        };
        proof {
            reveal(LogBook::stands);
            reveal(LogBook::written_to);
            reveal(story_right);
            reveal(ends_mean);
            reveal(log_tells);
            reveal(ends_of_calls);
            reveal(nothing_open);
            reveal(numbers_rise);
            reveal(over_until);
        }
        r
    }

    /// **Gives the driver up**, for its close. The book ends with it, so nothing is written or told
    /// afterwards. It asks for nothing: a device that has ended closes too.
    pub fn into_driver(self) -> (d: D)
        ensures
            d == self.driver(),
    {
        self.driver
    }

    /// **Lends the driver**, for a call: all that it did before is written down.
    pub fn ask(&mut self) -> (d: &mut D)
        requires
            old(self).keeps(),
        ensures
            *d == old(self).driver(),
            final(self).driver() == *final(d),
            final(self).book() == old(self).book(),
    {
        &mut self.driver
    }

    /// Lends the driver for one more read of a read-back whose first ones began behind call `n`.
    pub fn ask_more(&mut self, n: Ghost<int>) -> (d: &mut D)
        requires
            old(self).reads_since(n@),
        ensures
            *d == old(self).driver(),
            final(self).driver() == *final(d),
            final(self).book() == old(self).book(),
    {
        &mut self.driver
    }

    /// **The driver got calls that ran nothing**: bytes that were sent, ends that were seen. The
    /// invariant stays.
    pub proof fn driver_went_on(&self, before: Self)
        requires
            before.keeps(),
            self.book() == before.book(),
            quiet(before.calls(), self.calls(), file_does::<D>()),
        ensures
            self.keeps(),
    {
        self.book().lemma_went_on(before.calls(), self.calls());
    }

    /// The same of one such call. Of an end, the driver said what the file did.
    pub proof fn driver_called(&self, before: Self, c: CallMade)
        requires
            before.keeps(),
            self.book() == before.book(),
            self.calls() == before.calls().push(c),
            c is Sent || c is Ended,
            c matches CallMade::Ended { call } ==> 0 <= call < before.calls().len() && (
            before.calls()[call] matches CallMade::RanFile { file, ran } ==> D::file_ran(
                file,
                ran,
            )),
        ensures
            self.keeps(),
    {
        reveal(quiet);
        assert(quiet(before.calls(), self.calls(), file_does::<D>()));
        self.driver_went_on(before);
    }

    /// **The driver ran a program**, maybe behind calls that ran nothing. This is what
    /// `note_launch` asks for.
    pub proof fn driver_ran(&self, before: Self)
        requires
            before.keeps(),
            self.book() == before.book(),
            self.calls().len() > 0,
            quiet(before.calls(), self.calls().drop_last(), file_does::<D>()),
        ensures
            self.book().written_to(self.calls().drop_last()),
    {
        self.book().lemma_went_on(before.calls(), self.calls().drop_last());
    }

    /// **The driver goes on with a read-back** whose first read began behind call `n`: it began
    /// reads, maybe with calls among them that ran nothing. This is what `note_read` asks for.
    pub proof fn driver_reads(&self, before: Self, n: int)
        requires
            before.keeps() && n == before.calls().len() || before.reads_since(n),
            self.book() == before.book(),
            reads_on(before.calls(), self.calls(), file_does::<D>()),
        ensures
            self.reads_since(n),
    {
        let (was, now) = (before.calls(), self.calls());
        assert(was.is_prefix_of(now)) by {
            reveal(reads_on);
        }
        assert(now.take(n) =~= was.take(n));
        if before.reads_since(n) {
            lemma_reads_on_twice(was.take(n), was, now, file_does::<D>());
        } else {
            assert(was.take(n) =~= was);
        }
    }

    /// **Writes a launch down**: the driver's last call, and the only one that is not written down.
    /// It ran the program that the entry names, on what the memory has where the launch points.
    pub fn note_launch(
        &mut self,
        at: Ghost<EventRef>,
        stream: u32,
        e: Ghost<StoryEntry>,
        held: Held,
        record: bool,
    ) -> (t: Tracked<Option<Submitted>>)
        requires
            old(self).calls().len() > 0 && old(self).calls().last() is RanFile,
            old(self).book().written_to(old(self).calls().drop_last()),
            e@.note matches EntryNote::Launch(l) && l.call == old(self).calls().len() - 1,
            entry_right(
                old(self).book().table(),
                old(self).calls(),
                old(self).book().dev(),
                old(self).book().memory(),
                e@,
            ),
            held_in(old(self).book().sid(), held.tickets@, held.dones@),
        ensures
            final(self).keeps(),
            final(self).driver() == old(self).driver(),
            t@ is Some <==> record,
            final(self).book().joined(old(self).book(), at@, stream, e@, held, t@),
    {
        let ghost calls = self.driver.calls();
        proof {
            let (front, ran) = (calls.drop_last(), calls.last());
            assert(front.push(ran) =~= calls);
            reveal(LogBook::written_to);
            self.book.lemma_stands(front, ran);
            lemma_launch_joins(
                self.book.table(),
                front,
                ran,
                self.book.dev(),
                self.book.story(),
                e@,
            );
            lemma_run_push(front, ran);
            assert(run_calls(calls) =~= named_calls(self.book.story().entries) + named_by(e@.note));
        }
        self.book.note(Ghost(calls), at, stream, e, held, record)
    }

    /// **Writes an upload down**: the bytes of the entry lie over its range from now on, and they
    /// are what the log says that was staged (`lemma_staged`). That they are the slot's is the
    /// caller's own promise (the trait's `upload`). It is no call of the driver: they go to the
    /// chips with the first launch that takes them.
    pub fn note_upload(
        &mut self,
        at: Ghost<EventRef>,
        stream: u32,
        e: Ghost<StoryEntry>,
        held: Held,
    ) -> (t: Tracked<Submitted>)
        requires
            old(self).keeps(),
            e@.note is Upload,
            entry_right(
                old(self).book().table(),
                old(self).calls(),
                old(self).book().dev(),
                old(self).book().memory(),
                e@,
            ),
            held_in(old(self).book().sid(), held.tickets@, held.dones@),
        ensures
            final(self).keeps(),
            final(self).driver() == old(self).driver(),
            final(self).book().joined(old(self).book(), at@, stream, e@, held, Some(t@)),
    {
        let ghost calls = self.driver.calls();
        proof {
            reveal(LogBook::written_to);
            lemma_copy_joins(self.book.table(), calls, self.book.dev(), self.book.story(), e@);
            assert(run_calls(calls) =~= named_calls(self.book.story().entries) + named_by(e@.note));
        }
        let t = self.book.note(Ghost(calls), at, stream, e, held, true);
        Tracked(t.get().tracked_unwrap())
    }

    /// **Writes a read-back down**: it brings the bytes that the memory has on its range, by the
    /// reads that began behind call `n`, all of them. Where the host has the bytes there is none.
    pub fn note_read(
        &mut self,
        n: Ghost<int>,
        at: Ghost<EventRef>,
        stream: u32,
        e: Ghost<StoryEntry>,
        held: Held,
    ) -> (t: Tracked<Submitted>)
        requires
            old(self).reads_since(n@),
            e@.note matches EntryNote::ReadBack { calls: by, .. } && by == reads_from(
                old(self).calls(),
                n@,
            ),
            entry_right(
                old(self).book().table(),
                old(self).calls(),
                old(self).book().dev(),
                old(self).book().memory(),
                e@,
            ),
            held_in(old(self).book().sid(), held.tickets@, held.dones@),
        ensures
            final(self).keeps(),
            final(self).driver() == old(self).driver(),
            final(self).book().joined(old(self).book(), at@, stream, e@, held, Some(t@)),
    {
        let ghost calls = self.driver.calls();
        proof {
            self.book.lemma_reads(calls.take(n@), calls);
            lemma_copy_joins(self.book.table(), calls, self.book.dev(), self.book.story(), e@);
        }
        let t = self.book.note(Ghost(calls), at, stream, e, held, true);
        Tracked(t.get().tracked_unwrap())
    }

    /// Writes down that the host held the evidence `dones` at this point. It is no work of the
    /// device: the story stays. So it may be written also when nobody can speak for the device any
    /// more.
    pub fn note_saw(&mut self, dones: Tracked<Seq<&Done>>)
        requires
            old(self).kept_once(),
            held_in(old(self).book().sid(), Seq::empty(), dones@),
        ensures
            final(self).kept_once(),
            old(self).keeps() ==> final(self).keeps(),
            final(self).driver() == old(self).driver(),
            final(self).book().goes_on(old(self).book()),
            final(self).story() == old(self).story(),
            recorded(
                old(self).book().log().entries(),
                &final(self).book().log(),
                old(self).book().sid(),
                old(self).book().dev(),
                held_known(Seq::empty(), dones@),
                Submission::Saw {
                    refs: ISet::empty(),
                    num: entry_num(final(self).book().log().entries().last()),
                    known: held_known(Seq::empty(), dones@),
                },
                false,
                None,
            ),
    {
        let ghost (was, before, calls) = (*self, self.book, self.driver.calls());
        proof {
            self.lemma_kept_log();
        }
        record_saw(&mut self.book.log, dones);
        proof {
            let known = held_known(Seq::empty(), dones@);
            reveal(recorded);
            reveal(DeviceStory::kept_once);
            let n = was.lemma_good_part();
            self.book.lemma_saw(before, calls.take(n), known);
            assert(self.book().written_to(self.calls().take(n)));
            if was.keeps() {
                self.book.lemma_saw(before, calls, known);
            }
        }
    }

    /// **The evidence that the work of ticket `t`, which is entry `n`, has ended**: the one call of
    /// `observe_done`. The driver told of its end, and of the end of every entry before it.
    pub fn tell_end(&self, t: Tracked<&Submitted>, n: Ghost<int>) -> (d: Tracked<Done>)
        requires
            self.keeps(),
            self.book().is_of(*t@, n@),
            may_tell(self.calls(), self.story(), n@),
        ensures
            d@.sid() == t@.sid() && d@.num() == t@.num() && d@.dev() == t@.dev(),
            d@.refs() == t@.refs(),
            forall|s: SessionId, k: nat, e: EventRef, x: DeviceId| #[trigger]
                d@.tokens().contains(Know::Done(s, k, e, x)) <==> t@.tokens().contains(
                    Know::Submitted(s, k, e, x),
                ),
            forall|k: Know| #[trigger] d@.tokens().contains(k) ==> k is Done,
    {
        proof {
            reveal(LogBook::is_of);
        }
        observe_done(&self.book.log, t)
    }

    /// **Shows the log with the handle's other records**, by a borrow that gives none of them out.
    /// The log itself is lent to nobody: with it and a ticket anybody could say that work is done.
    pub fn records<'a>(
        &'a self,
        captures: &'a Captures,
        grants: &'a Grants,
        in_flight: &'a MaybeRunning,
        v: Ghost<HandleView>,
    ) -> (r: BorrowedRecords<'a>)
        requires
            records_say(self.book().log(), *captures, *grants, *in_flight, v@),
        ensures
            records_are(r, v@),
    {
        BorrowedRecords::of(&self.book.log, captures, grants, in_flight, v)
    }

    /// **Retires the whole log**: nothing of the device runs any more, by the driver's own word. It
    /// is what a drain that ended well says of the entries.
    pub fn retire_all(&mut self)
        requires
            old(self).keeps(),
            at_rest(old(self).calls()),
        ensures
            final(self).keeps(),
            final(self).driver() == old(self).driver(),
            final(self).book().retired() == final(self).book().log().entries().len(),
            final(self).book().log() == old(self).book().log(),
            final(self).book().table() == old(self).book().table(),
            final(self).story() == old(self).story(),
    {
        proof {
            reveal(LogBook::stands);
            reveal(LogBook::written_to);
            let calls = self.driver.calls();
            lemma_rest_is_over(self.book.table(), calls, self.book.dev(), self.book.story());
            self.book.retired@ = self.book.log().entries().len();
        }
    }

    /// What is retired may be told: the first entries of the story, as many as the retired part of
    /// the log has.
    pub proof fn lemma_retired_may_be_told(&self, n: int)
        requires
            self.keeps(),
            0 <= n < ops_before(self.book().log().entries(), self.book().retired() as int),
        ensures
            may_tell(self.calls(), self.story(), n),
    {
        reveal(LogBook::stands);
        reveal(LogBook::written_to);
        reveal(over_until);
        reveal(may_tell);
    }

    /// A book that is written up is one that holds for ever.
    pub proof fn lemma_keeps_once(&self)
        requires
            self.keeps(),
        ensures
            self.kept_once(),
    {
        reveal(DeviceStory::kept_once);
        assert(self.calls().take(self.calls().len() as int) =~= self.calls());
    }

    /// It holds on, whatever the driver was called for since.
    pub proof fn lemma_kept_on(&self, before: Self)
        requires
            before.kept_once(),
            self.book() == before.book(),
            before.calls().is_prefix_of(self.calls()),
        ensures
            self.kept_once(),
    {
        reveal(DeviceStory::kept_once);
        let n = choose|n: int|
            0 <= n <= before.calls().len() && #[trigger] before.book().written_to(
                before.calls().take(n),
            );
        assert(self.calls().take(n) =~= before.calls().take(n));
    }

    /// How many of the first calls such a book is written up to; there may be more than one answer.
    proof fn lemma_good_part(&self) -> (n: int)
        requires
            self.kept_once(),
        ensures
            0 <= n <= self.calls().len() && self.book().written_to(self.calls().take(n)),
    {
        reveal(DeviceStory::kept_once);
        choose|n: int|
            0 <= n <= self.calls().len() && #[trigger] self.book().written_to(self.calls().take(n))
    }

    /// The log of such a device is whole, and no more of it is retired than there is.
    pub proof fn lemma_kept_log(&self)
        requires
            self.kept_once(),
        ensures
            self.book().log().wf(),
            self.book().retired() <= self.book().log().entries().len(),
    {
        reveal(DeviceStory::kept_once);
        reveal(LogBook::written_to);
        reveal(LogBook::stands);
    }

    /// **How many of the driver's calls the book is written up to**: the most of which that is
    /// true. Every end that was told was told while the book was written up to all calls, so it is
    /// among these.
    pub closed spec fn good_calls(&self) -> int {
        self.last_good(self.calls().len() as int)
    }

    /// The most of the first `upto` calls that the book is written up to, and none if there are
    /// none.
    spec fn last_good(&self, upto: int) -> int
        decreases upto,
    {
        if upto <= 0 || self.book().written_to(self.calls().take(upto)) {
            upto
        } else {
            self.last_good(upto - 1)
        }
    }

    /// The book is written up to the first `n` calls, and to no more of them.
    #[verifier::opaque]
    pub open spec fn is_last_good(&self, n: int) -> bool {
        &&& 0 <= n <= self.calls().len() && self.book().written_to(self.calls().take(n))
        &&& forall|m: int|
            n < m <= self.calls().len() ==> !#[trigger] self.book().written_to(self.calls().take(m))
    }

    /// There is a last one behind each good one.
    proof fn lemma_last_good(&self, n: int, upto: int)
        requires
            0 <= n <= upto <= self.calls().len(),
            self.book().written_to(self.calls().take(n)),
            forall|m: int|
                upto < m <= self.calls().len() ==> !#[trigger] self.book().written_to(
                    self.calls().take(m),
                ),
        ensures
            n <= self.last_good(upto) && self.is_last_good(self.last_good(upto)),
        decreases upto - n,
    {
        if self.book().written_to(self.calls().take(upto)) {
            reveal(DeviceStory::is_last_good);
        } else {
            self.lemma_last_good(n, upto - 1);
        }
    }

    /// **What the claim asks of a device, also of one that has ended**: the story is right by the
    /// driver's first calls, as many as `good_calls` says. No good part of the calls is longer.
    pub proof fn lemma_kept_story(&self)
        requires
            self.kept_once(),
        ensures
            0 <= self.good_calls() <= self.calls().len(),
            keeps_story(
                self.book().told(self.calls().take(self.good_calls())),
                self.book().log().entries(),
                file_does::<D>(),
            ),
            forall|m: int|
                0 <= m <= self.calls().len() && #[trigger] self.book().written_to(
                    self.calls().take(m),
                ) ==> m <= self.good_calls(),
            self.keeps() ==> self.good_calls() == self.calls().len(),
    {
        let n = self.lemma_good_part();
        self.lemma_last_good(n, self.calls().len() as int);
        assert(self.is_last_good(self.good_calls()));
        reveal(DeviceStory::is_last_good);
        assert(self.calls().take(self.calls().len() as int) =~= self.calls());
        reveal(LogBook::stands);
        reveal(LogBook::written_to);
        reveal(keeps_story);
    }

    /// The same with what a failed call may have left behind the log
    /// (`HandleView::maybe_in_flight`).
    pub proof fn lemma_kept_story_and_more(&self, more: SubmitLog)
        requires
            self.kept_once(),
            forall|i: int| 0 <= i < more.len() ==> !(#[trigger] more[i] is Replay),
        ensures
            keeps_story(
                self.book().told(self.calls().take(self.good_calls())),
                self.book().log().entries() + more,
                file_does::<D>(),
            ),
    {
        self.lemma_kept_story();
        assert(ops_before(self.book().log().entries(), self.book().log().entries().len() as int)
            == self.book().story().entries.len()) by {
            reveal(DeviceStory::kept_once);
            reveal(LogBook::written_to);
            reveal(LogBook::stands);
        }
        reveal(keeps_story);
        lemma_log_and_more(
            self.book().told(self.calls().take(self.good_calls())),
            self.book().log().entries(),
            more,
        );
    }

    /// What the claim asks of the backend of such a device (`theorem_told_device`).
    pub proof fn lemma_keeps_story(&self)
        requires
            self.keeps(),
        ensures
            keeps_story(
                self.book().told(self.calls()),
                self.book().log().entries(),
                file_does::<D>(),
            ),
    {
        reveal(LogBook::stands);
        reveal(LogBook::written_to);
        let (book, t) = (self.book(), self.book().told(self.calls()));
        assert(table_taken(t.table));
        assert(story_right(t.table, t.calls, t.dev, t.story));
        assert(ends_mean(t.calls, file_does::<D>()));
        assert(log_tells(t, book.log().entries()));
        reveal(keeps_story);
    }

    /// **A ticket is of one entry**: whoever names another for it is refused.
    pub proof fn lemma_one_entry(&self, t: Submitted, n: int, n2: int)
        requires
            self.keeps(),
            self.book().is_of(t, n),
            self.book().is_of(t, n2),
        ensures
            n == n2,
    {
        reveal(LogBook::stands);
        reveal(LogBook::written_to);
        reveal(LogBook::is_of);
        let log = self.book().log().entries();
        let i = choose|i: int| #[trigger] entry_of(log, t, n, i);
        let i2 = choose|i: int| #[trigger] entry_of(log, t, n2, i);
        lemma_one_entry(log, t, n, i, n2, i2);
    }
}

/// A ticket stays the one of its entry while the log grows.
pub proof fn lemma_is_of_stays<D: KeepsCalls>(
    before: LogBook<D>,
    after: LogBook<D>,
    t: Submitted,
    n: int,
)
    requires
        before.is_of(t, n),
        after.goes_on(before),
    ensures
        after.is_of(t, n),
{
    reveal(LogBook::is_of);
    let (log, longer) = (before.log().entries(), after.log().entries());
    let i = choose|i: int| #[trigger] entry_of(log, t, n, i);
    lemma_entry_of_stays(log, longer, t, n, i);
}

/// What an upload staged, byte by byte, as the promise of the trait's `upload` says it
/// (`staged_mem`).
pub proof fn lemma_staged(to: MemRange, bytes: Seq<u8>, sent: Sent)
    ensures
        staged_by(upload_of(to, bytes, sent).note) matches Some(m) && forall|x: Addr|
            (#[trigger] m.bytes.contains_key(x) <==> to.addrs().contains(x)) && (
            to.addrs().contains(x) ==> m.bytes[x] == bytes[x.offset - to.base]),
{
    let a = Laid { at: to, bytes };
    assert forall|x: Addr|
        (#[trigger] mem_of(seq![a]).bytes.contains_key(x) <==> to.addrs().contains(x)) && (
        to.addrs().contains(x) ==> mem_of(seq![a]).bytes[x] == bytes[x.offset - to.base]) by {
        lemma_newest(seq![a], x);
        if covers(a, x) {
            lemma_newest_is(seq![a], x, 0);
        }
    }
}

} // verus!
