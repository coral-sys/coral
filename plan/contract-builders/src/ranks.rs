//! **One launch, or one value, over several GPUs.** A contract over GPUs has each of its buffers
//! once a GPU, side by side, GPU 0's first. A call of a library that all GPUs make together is one
//! event.
use crate::across::buffers_of;
#[cfg(verus_keep_ghost)]
use crate::across::spoken_of;
use crate::boxes::*;
use crate::buffer::*;
use crate::contract::*;
use crate::num::{add, mul};
use crate::num::*;
use crate::rows_told::has_cell;
#[cfg(verus_keep_ghost)]
use crate::rows_told::cells_have;
#[cfg(verus_keep_ghost)]
use crate::said::*;
use coral_plan_analysis::copies::copy_affine;
use coral_plan_ir::data::*;
use coral_plan_ir::ids::BufferIx;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::*;
use coral_spec::execution::memory::View;
use coral_spec::execution::memory::*;
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::div_mod::lemma_fundamental_div_mod;
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::mul::{
    lemma_mul_inequality, lemma_mul_is_associative, lemma_mul_is_commutative,
    lemma_mul_is_distributive_add,
};
use vstd::prelude::*;
use vstd::view::View as _;

verus! {

/// GPU `q`'s own buffer, where `b` is GPU 0's. None for a GPU that is not there, of `gpus`.
pub fn buffer_on(b: BufferIx, gpus: u64, q: usize) -> (r: Option<BufferIx>)
    ensures
        r matches Some(x) ==> q < gpus && x.0 == b.0 + q,
        q < gpus && b.0 + q <= u64::MAX ==> r is Some,
{
    if (q as u64) < gpus {
        Some(BufferIx(b.0.checked_add(q as u64)?))
    } else {
        None
    }
}

/// GPU `q`'s launch in a call that all GPUs make together, on the contract's one communicator.
// verus-lint: allow(no-new-open-spec): the statement of `call_together`, read by people
pub open spec fn called_on(l: LaunchData, q: int) -> Launch {
    Launch { rank: RankId(q as nat), comm: Some(CommId(0)), ..l.den() }
}

/// **The one event in which every GPU makes its launch**: `each[q]` is GPU `q`'s. It waits for
/// nothing yet, and says no view and no fact. None for fewer than two GPUs.
pub fn call_together(each: Vec<LaunchData>) -> (r: Option<EventData>)
    ensures
        r matches Some(e) ==> each@.len() > 1 && e.den() == (AtomicEvent {
            launches: Seq::new(each@.len(), |q: int| called_on(each@[q], q)),
            preds: Seq::empty(),
            reads: Seq::empty(),
            writes: Seq::empty(),
            int_pre: Seq::empty(),
            int_post: Seq::empty(),
        }),
{
    if each.len() < 2 {
        return None;
    }
    let ghost given = each@;
    let mut launches = each;
    let mut q: usize = 0;
    while q < launches.len()
        invariant
            q <= launches@.len() == given.len(),
            forall|i: int| 0 <= i < q ==> (#[trigger] launches@[i]).den() == called_on(given[i], i),
            forall|i: int| q <= i < given.len() ==> #[trigger] launches@[i] == given[i],
        decreases launches@.len() - q,
    {
        proof {
            reveal(LaunchData::den);
        }
        launches[q].rank = q as u64;
        launches[q].comm = Some(0);
        q += 1;
    }
    let e = EventData {
        launches,
        preds: Vec::new(),
        reads: Vec::new(),
        writes: Vec::new(),
        int_pre: Vec::new(),
        int_post: Vec::new(),
    };
    proof {
        reveal(EventData::den);
        assert(e.den().launches =~= Seq::new(given.len(), |q: int| called_on(given[q], q)));
        assert(e.den().preds =~= Seq::empty());
        assert(e.den().reads =~= Seq::empty());
        assert(e.den().writes =~= Seq::empty());
        assert(e.den().int_pre =~= Seq::empty());
        assert(e.den().int_post =~= Seq::empty());
    }
    Some(e)
}

/// What a contract over several GPUs has beside the others.
pub struct AcrossGpus {
    /// Every buffer is there once a GPU, and not on the one that the contract is built for.
    pub(crate) over: bool,
    /// A call of all GPUs is being said, GPU by GPU.
    pub(crate) calls_all: bool,
    /// The buffers that are no value on a GPU: each by its place, with the GPU.
    pub(crate) idle: Vec<(u64, u64)>,
    /// The operation whose values the contract's gathers copy.
    pub(crate) covered: Option<u64>,
}

/// None of it.
pub(crate) fn no_ranks() -> (r: AcrossGpus)
    ensures
        r.idle@.len() == 0 && !r.over,
{
    AcrossGpus { over: false, calls_all: false, idle: Vec::new(), covered: None }
}

/// The buffer that GPU `q` has where `x` stands on its own: `x` in all but its number.
// verus-lint: allow(no-new-open-spec): the statement of `Buf::on`, read by people
pub open spec fn own_of(x: Buf, q: usize) -> Buf {
    Buf {
        ix: BufferIx((x.ix.0 - x.gpu.this + q) as u64),
        gpu: OnGpu { this: q as u64, of: x.gpu.of },
        ..x
    }
}

impl Buf {
    /// **GPU `q`'s own.** Of a GPU that is not there it is none, which every use of it refuses.
    pub fn on(self, q: usize) -> (r: Buf)
        ensures
            r == own_of(self, q) || r.ix.0 == u64::MAX,
            self.gpu.this <= self.ix.0 && q < self.gpu.of && self.ix.0 - self.gpu.this + q
                <= u64::MAX ==> r == own_of(self, q),
    {
        let first = Buf { gpu: OnGpu { this: 0, ..self.gpu }, ..self };
        match (self.ix.0.checked_sub(self.gpu.this), self.gpu.of) {
            (Some(n), of) => match buffer_on(BufferIx(n), of, q) {
                Some(ix) => Buf { ix, gpu: OnGpu { this: q as u64, of }, ..first },
                None => Buf { ix: BufferIx(u64::MAX), ..first },
            },
            _ => Buf { ix: BufferIx(u64::MAX), ..first },
        }
    }
}

/// The same operations, but for the length that is said of one's value.
// verus-lint: allow(no-new-open-spec): what a word means, which a reader of a contract reads
#[verifier::opaque]
pub open spec fn same_ops(a: Seq<OpSaid>, b: Seq<OpSaid>) -> bool {
    a.len() == b.len() && forall|i: int|
        0 <= i < a.len() ==> #[trigger] b[i] == (OpSaid { len: b[i].len, ..a[i] })
}

/// The event of GPU `q` alone in a call of the library `build`.
// verus-lint: allow(no-new-open-spec): what a word means, which a reader of a contract reads
pub open spec fn call_of(
    s: Said,
    build: LaunchBuild,
    slots: Seq<NamedSlot>,
    q: int,
) -> AtomicEvent {
    event_of(OnGpu { this: q as u64, ..s.gpu }, Seq::empty(), build, slots)
}

/// What one GPU gives a call that all make together.
pub struct SlotsOfGpu {
    /// Its slots.
    pub slots: Vec<NamedSlot>,
}

/// What the first `n` GPUs read in such a call, or write, one behind another.
// verus-lint: allow(no-new-open-spec): what a word means, which a reader of a contract reads
pub open spec fn views_on_all(each: Seq<SlotsOfGpu>, n: nat, written: bool) -> Seq<View>
    decreases n,
{
    if n == 0 {
        Seq::empty()
    } else {
        views_on_all(each, (n - 1) as nat, written) + views_beside(each[n - 1].slots@, written)
    }
}

/// The one event of the call: each GPU's launch, on one communicator, with all that they read and
/// write.
// verus-lint: allow(no-new-open-spec): what a word means, which a reader of a contract reads
// verus-lint: allow(closed-by-default-owed): one event written out: long by its fields alone, without a quantifier
pub open spec fn call_of_all(s: Said, build: LaunchBuild, each: Seq<SlotsOfGpu>) -> AtomicEvent {
    AtomicEvent {
        launches: Seq::new(
            each.len(),
            |q: int|
                Launch {
                    rank: RankId(q as nat),
                    comm: Some(CommId(0)),
                    ..call_of(s, build, each[q].slots@, q).launches[0]
                },
        ),
        preds: Seq::empty(),
        reads: views_on_all(each, each.len(), false),
        writes: views_on_all(each, each.len(), true),
        int_pre: Seq::empty(),
        int_post: Seq::empty(),
    }
}

/// The launches so far are those of the first `n` GPUs.
spec fn are_calls(
    s: Said,
    build: LaunchBuild,
    each: Seq<SlotsOfGpu>,
    n: int,
    made: Seq<LaunchData>,
) -> bool {
    made.len() == n && forall|q: int|
        0 <= q < n ==> all_given(words_given((#[trigger] each[q]).slots@), build) && made[q].den()
            == call_of(s, build, each[q].slots@, q).launches[0]
}

/// `b` is `a` without its last event.
proof fn lemma_last_event(a: ContractData, b: ContractData)
    requires
        a.events@.len() > 0,
        b == (ContractData { events: b.events, ..a }),
        b.events@ == a.events@.drop_last(),
    ensures
        a.den().events.len() > 0,
        a.den().events.last() == a.events@.last().den(),
        b.den() == (KernelContract { events: a.den().events.drop_last(), ..a.den() }),
{
    reveal(ContractData::den);
    assert(b.den().events =~= a.den().events.drop_last());
}

/// `b` is `a` with the event `e` behind the others.
proof fn lemma_next_event(a: ContractData, b: ContractData, e: EventData)
    requires
        b == (ContractData { events: b.events, ..a }),
        b.events@ == a.events@.push(e),
    ensures
        b.den() == (KernelContract { events: a.den().events.push(e.den()), ..a.den() }),
{
    reveal(ContractData::den);
    assert(b.den().events =~= a.den().events.push(e.den()));
}

/// `one`, which is `e` with all that the GPUs read and write, is the event of the whole call.
proof fn lemma_call(
    s: Said,
    build: LaunchBuild,
    each: Seq<SlotsOfGpu>,
    made: Seq<LaunchData>,
    e: EventData,
    one: EventData,
)
    requires
        are_calls(s, build, each, each.len() as int, made),
        e.den() == (AtomicEvent {
            launches: Seq::new(made.len(), |q: int| called_on(made[q], q)),
            preds: Seq::empty(),
            reads: Seq::empty(),
            writes: Seq::empty(),
            int_pre: Seq::empty(),
            int_post: Seq::empty(),
        }),
        one == (EventData { reads: one.reads, writes: one.writes, ..e }),
        views_den(one.reads@) == views_on_all(each, each.len(), false),
        views_den(one.writes@) == views_on_all(each, each.len(), true),
    ensures
        one.den() == call_of_all(s, build, each),
{
    reveal(EventData::den);
    let all = call_of_all(s, build, each);
    assert forall|q: int| 0 <= q < made.len() implies #[trigger] called_on(made[q], q)
        == all.launches[q] by {
        assert(all_given(words_given(each[q].slots@), build));
    }
    assert(one.den().launches =~= all.launches);
}

/// What the event `e` launches, reads and writes.
proof fn lemma_views(e: EventData)
    ensures
        e.den().launches.len() == e.launches@.len(),
        forall|k: int|
            0 <= k < e.launches@.len() ==> (#[trigger] e.launches@[k]).den() == e.den().launches[k],
        e.den().reads == views_den(e.reads@),
        e.den().writes == views_den(e.writes@),
{
    reveal(EventData::den);
}

/// The next GPU's event `one` behind what the GPUs before it launch, read and write: as many as are
/// `made`.
proof fn lemma_next_call(
    s: Said,
    build: LaunchBuild,
    each: Seq<SlotsOfGpu>,
    made: Seq<LaunchData>,
    read: Seq<ViewData>,
    written_before: Seq<ViewData>,
    one: EventData,
)
    requires
        made.len() < each.len(),
        are_calls(s, build, each, made.len() as int, made),
        views_den(read) == views_on_all(each, made.len(), false),
        views_den(written_before) == views_on_all(each, made.len(), true),
        all_given(words_given(each[made.len() as int].slots@), build),
        one.den() == call_of(s, build, each[made.len() as int].slots@, made.len() as int),
    ensures
        are_calls(s, build, each, made.len() as int + 1, made + one.launches@),
        views_den(read + one.reads@) == views_on_all(each, (made.len() + 1) as nat, false),
        views_den(written_before + one.writes@) == views_on_all(
            each,
            (made.len() + 1) as nat,
            true,
        ),
{
    lemma_views(one);
    assert(views_den(read + one.reads@) =~= views_den(read) + one.den().reads);
    assert(views_den(written_before + one.writes@) =~= views_den(written_before)
        + one.den().writes);
}

impl Builder {
    /// The contract runs on `gpus` GPUs, each with buffers of its own. It stands in front of every
    /// buffer.
    pub fn together(&mut self, gpus: usize)
        ensures
            final(self).ok() ==> old(self).ok() && gpus >= 2,
            final(self).said() == (Said {
                gpu: OnGpu { this: 0, of: gpus as u64 },
                over: true,
                ..old(self).said()
            }),
    {
        if gpus < 2 || self.buffers.len() > 0 {
            self.refuse(
                "a contract of several GPUs together says how many, two or more, in front of its buffers",
            );
        }
        self.gpu = OnGpu { this: 0, of: gpus as u64 };
        self.ranks.over = true;
    }

    /// The operation whose values the contract gathers.
    pub closed spec fn covered(self) -> Option<u64> {
        self.ranks.covered
    }

    /// GPU `q` alone makes the launch.
    pub fn launch_on(
        &mut self,
        q: usize,
        grid: Vec<Num>,
        build: &LaunchBuild,
        slots: Vec<NamedSlot>,
    ) -> (r: LaunchRef)
        ensures
            r.event == old(self).said().contract.events.len(),
            final(self).ok() ==> old(self).ok() && q < old(self).said().gpu.of && all_given(
                words_given(slots@),
                *build,
            ) && forall|j: int|
                0 <= j < slots@.len() ==> (#[trigger] slots@[j]).given().views_fine(),
            final(self).ok() ==> final(self).said() == launched(
                old(self).said(),
                event_of(OnGpu { this: q as u64, ..old(self).said().gpu }, grid@, *build, slots@),
                *build,
            ),
    {
        let gpu = self.gpu;
        if !self.ranks.over || q as u64 >= gpu.of {
            self.refuse("a launch on a GPU that the contract does not have");
        }
        self.gpu = OnGpu { this: q as u64, of: gpu.of };
        let r = self.launch(grid, build, slots);
        self.gpu = gpu;
        r
    }

    /// What GPU `q` does in a call of the library `build`, as an event that the contract does not
    /// have yet.
    fn own_call(&mut self, q: usize, build: &LaunchBuild, slots: Vec<NamedSlot>) -> (r: Option<
        EventData,
    >)
        ensures
            final(self).ok() ==> old(self).ok() && all_given(words_given(slots@), *build)
                && !build.masks && final(self).said() == (Said {
                builds: old(self).said().builds.push(build.entry),
                ..old(self).said()
            }) && (r matches Some(e) && e.den() == call_of(
                old(self).said(),
                *build,
                slots@,
                q as int,
            )),
    {
        let ghost s = self.said();
        if build.masks {
            self.refuse("a call that all GPUs make together loads nothing in vain");
        }
        self.launch_on(q, Vec::new(), build, slots);
        let ghost after = self.contract;
        let one = self.contract.events.pop();
        if one.is_none() {
            self.refuse("a launch is an event");
        }
        proof {
            if self.ok() {
                lemma_last_event(after, self.contract);
                assert(self.contract.den().events =~= s.contract.events);
            }
        }
        one
    }

    /// What each GPU does in the call: the launches, all that is read, and all that is written.
    fn own_calls(&mut self, build: &LaunchBuild, each: Vec<SlotsOfGpu>) -> (r: (
        Vec<LaunchData>,
        Vec<ViewData>,
        Vec<ViewData>,
    ))
        ensures
            final(self).ok() ==> old(self).ok() && final(self).said() == (Said {
                builds: old(self).said().builds + Seq::new(each@.len(), |q: int| build.entry),
                ..old(self).said()
            }) && are_calls(old(self).said(), *build, each@, each@.len() as int, r.0@) && views_den(
                r.1@,
            ) == views_on_all(each@, each@.len(), false) && views_den(r.2@) == views_on_all(
                each@,
                each@.len(),
                true,
            ),
    {
        let ghost s = self.said();
        let ghost all = each@;
        let mut launches: Vec<LaunchData> = Vec::new();
        let mut reads: Vec<ViewData> = Vec::new();
        let mut writes: Vec<ViewData> = Vec::new();
        let mut q: usize = 0;
        proof {
            assert(self.said().builds =~= s.builds + Seq::new(0, |k: int| build.entry));
            assert(views_den(reads@) =~= Seq::empty());
            assert(views_den(writes@) =~= Seq::empty());
        }
        for slots in it: each
            invariant
                it.seq() == all,
                self.ok() ==> q == it.index@ && old(self).ok() && self.said() == (Said {
                    builds: s.builds + Seq::new(q as nat, |k: int| build.entry),
                    ..s
                }),
                self.ok() ==> are_calls(s, *build, all, q as int, launches@),
                self.ok() ==> views_den(reads@) == views_on_all(all, q as nat, false),
                self.ok() ==> views_den(writes@) == views_on_all(all, q as nat, true),
        {
            let ghost (made, read, written_before) = (launches@, reads@, writes@);
            if let Some(e) = self.own_call(q, build, slots.slots) {
                let ghost one = e;
                let EventData { launches: mut l, reads: mut r, writes: mut w, .. } = e;
                launches.append(&mut l);
                reads.append(&mut r);
                writes.append(&mut w);
                proof {
                    if self.ok() {
                        lemma_next_call(s, *build, all, made, read, written_before, one);
                        assert(self.said().builds =~= s.builds + Seq::new(
                            (q + 1) as nat,
                            |k: int| build.entry,
                        ));
                    }
                }
            } else {
                self.refuse("a launch is an event");
            }
            if q < usize::MAX {
                q += 1;
            } else {
                self.refuse("a call of more GPUs than a size counts");
            }
        }
        (launches, reads, writes)
    }

    /// **One event in which every GPU calls the library `build`**: `each[q]` are the slots of GPU
    /// `q`.
    pub fn call_on_all(&mut self, build: &LaunchBuild, each: Vec<SlotsOfGpu>) -> (r: LaunchRef)
        ensures
            r.event == old(self).said().contract.events.len(),
            final(self).ok() ==> old(self).ok() && build.together && each@.len() == old(
                self,
            ).said().gpu.of && each@.len() > 1 && forall|q: int|
                0 <= q < each@.len() ==> all_given(
                    words_given((#[trigger] each@[q]).slots@),
                    *build,
                ),
            final(self).ok() ==> final(self).said() == (Said {
                contract: KernelContract {
                    events: old(self).said().contract.events.push(
                        call_of_all(old(self).said(), *build, each@),
                    ),
                    ..old(self).said().contract
                },
                builds: old(self).said().builds + Seq::new(each@.len(), |q: int| build.entry),
                ..old(self).said()
            }),
    {
        let ghost s = self.said();
        let ghost all = each@;
        if !build.together || each.len() as u64 != self.gpu.of {
            self.refuse(
                "a call that all GPUs make together is one of a collective, by each of them",
            );
        }
        proof {
            events_counted(self.contract);
        }
        let event = self.contract.events.len();
        self.ranks.calls_all = true;
        let (launches, reads, writes) = self.own_calls(build, each);
        self.ranks.calls_all = false;
        let ghost was = self.contract;
        let ghost given = launches@;
        match call_together(launches) {
            Some(e) => {
                let one = EventData { reads, writes, ..e };
                self.contract.events.push(one);
                proof {
                    lemma_next_event(was, self.contract, one);
                    if self.ok() {
                        lemma_call(s, *build, all, given, e, one);
                    }
                }
            },
            None => self.refuse("a call that all GPUs make together needs two of them"),
        }
        LaunchRef { event }
    }

    /// The next input holds the values of the input `of`, on another GPU.
    pub fn mirror(&mut self, v: ViewOf, of: ValueRef) -> (r: ValueRef)
        ensures
            r == ValueRef::Port(old(self).said().contract.inputs.len() as u64),
            final(self).ok() ==> old(self).ok() && v.ok() && (of matches ValueRef::Port(n) && n
                < old(self).said().contract.inputs.len() && old(
                self,
            ).said().contract.inputs[n as int].mirror is None && final(self).said() == with_input(
                old(self).said(),
                v,
                Some(n as nat),
            )),
    {
        proof {
            reveal(ContractData::den);
        }
        let first = match of {
            ValueRef::Port(n) if n < self.contract.inputs.len() as u64
                && self.contract.inputs[n as usize].mirror.is_none() => Some(n),
            _ => None,
        };
        if first.is_none() {
            self.refuse("an input holds the values of one that stands before it");
        }
        self.input(v, first)
    }

    /// The values that the contract gathers are those of the operation `name`: it copies them and
    /// computes no node of it.
    pub fn covers_gather(&mut self, name: &'static str, words: Vec<Option<Num>>)
        ensures
            final(self).ok() ==> old(self).ok() && exists|at: nat, o: OpSaid|
                is_op(o, OpDoes::Gather, name, words@) && stands_at(old(self).said().ops, at, o)
                    && final(self).covered() == Some(at as u64) && final(self).said() == (Said {
                    ops: #[trigger] with_op(old(self).said().ops, at, o),
                    ..old(self).said()
                }),
    {
        if self.ranks.covered.is_some() {
            self.refuse("a contract says of one operation what it gathers");
        }
        let op = self.ops.len() as u64;
        let ghost s = self.said();
        self.operation(OpDoes::Gather, name, words, None);
        self.ranks.covered = Some(op);
        assert(self.said().ops == with_op(s.ops, s.ops.len(), self.said().ops.last()));
    }

    /// The operation that [`Builder::covers_gather`] names has the length `len`, if `of` is a value
    /// that the contract computes itself.
    fn length_of_covered(&mut self, of: ValueRef, len: Option<usize>)
        ensures
            final(self).ok() ==> old(self).ok() && old(self).covered() is Some,
            final(self).covered() == old(self).covered(),
            same_ops(old(self).said().ops, final(self).said().ops),
            final(self).said() == (Said { ops: final(self).said().ops, ..old(self).said() }),
    {
        proof {
            reveal(same_ops);
        }
        let covered = self.ranks.covered;
        match (covered, of, len) {
            (None, _, _) => self.refuse("the part gathers a value that no covers! names"),
            (Some(op), ValueRef::Node(_), Some(len)) if op < self.ops.len() as u64 => {
                self.ops[op as usize].len = Some(len as u64);
            },
            _ => {},
        }
        self.ranks.covered = covered;
    }

    /// The next output holds the value `of`, a copy of what [`Builder::covers_gather`] names; of a
    /// value that the contract computes itself the operation gets the length.
    pub fn gather(&mut self, v: ViewOf, of: ValueRef)
        ensures
            final(self).ok() ==> old(self).ok() && v.ok() && is_said(old(self).said().carries, of)
                && old(self).covered() is Some && same_ops(
                old(self).said().ops,
                final(self).said().ops,
            ) && final(self).said() == (Said {
                ops: final(self).said().ops,
                ..with_output(old(self).said(), v, of, old(self).covered())
            }),
            final(self).covered() == old(self).covered(),
    {
        let covered = self.ranks.covered;
        self.length_of_covered(of, v.elements());
        let ghost s = self.said();
        self.output(v, of);
        self.copies.push(covered);
        self.ranks.covered = covered;
        assert(self.said().copies =~= s.copies.push(covered) || !self.ok());
    }

    /// The next output holds the value `of`, a copy of the value of the operation `name`.
    pub fn gather_as(
        &mut self,
        v: ViewOf,
        name: &'static str,
        words: Vec<Option<Num>>,
        of: ValueRef,
    )
        ensures
            final(self).ok() ==> old(self).ok() && v.ok() && is_said(old(self).said().carries, of),
            final(self).ok() ==> exists|at: nat, o: OpSaid|
                is_op(o, OpDoes::Gather, name, words@) && stands_at(old(self).said().ops, at, o)
                    && final(self).said() == #[trigger] with_copy(old(self).said(), v, at, o, of),
    {
        self.copy(OpDoes::Gather, v, name, words, of);
    }

    /// Nothing is said of what `x` holds.
    pub fn idle(&mut self, x: Buf)
        ensures
            final(self).ok() ==> old(self).ok(),
            final(self).said() == (Said {
                idle: old(self).said().idle.push((x.place, x.gpu.this)),
                ..old(self).said()
            }),
    {
        self.keep(x.absent());
        self.ranks.idle.push((x.place, x.gpu.this));
    }
}

/// Buffer `b` is an input of the contract `k`.
pub closed spec fn input_of(k: ContractData, b: u64) -> bool {
    exists|i: int| 0 <= i < k.inputs@.len() && cells_have((#[trigger] k.inputs@[i]).view.cells@, b)
}

/// Buffer `b` is an output of `k`.
pub closed spec fn output_of(k: ContractData, b: u64) -> bool {
    exists|i: int|
        0 <= i < k.outputs@.len() && cells_have((#[trigger] k.outputs@[i]).view.cells@, b)
}

/// A fact among `all` speaks of buffer `b`.
pub closed spec fn some_speaks(all: Seq<AssertData>, b: u64) -> bool {
    exists|i: int| 0 <= i < all.len() && spoken_of(#[trigger] all[i]).contains(b)
}

/// A launch of the event `e` asks for a fact about buffer `b`, or leaves one.
pub closed spec fn event_speaks(e: EventData, b: u64) -> bool {
    some_speaks(e.int_pre@, b) || some_speaks(e.int_post@, b)
}

/// Some event of `k` speaks of buffer `b`.
pub closed spec fn fact_of(k: ContractData, b: u64) -> bool {
    exists|n: int| 0 <= n < k.events@.len() && event_speaks(#[trigger] k.events@[n], b)
}

/// GPU `q` makes a launch of the event `e`.
pub closed spec fn launches_on(e: EventData, q: u64) -> bool {
    exists|i: int| 0 <= i < e.launches@.len() && (#[trigger] e.launches@[i]).rank == q
}

/// What a text says of one GPU's own buffer: it is an input, an output, in a fact.
#[derive(Clone, Copy)]
pub struct SaidOf {
    /// An input.
    pub input: bool,
    /// An output.
    pub output: bool,
    /// In a fact.
    pub spoken: bool,
}

/// What `k` says of the buffer that GPU `q` has where `b` is GPU 0's.
pub closed spec fn said_on(k: ContractData, b: Buf, q: u64) -> SaidOf {
    let x = (b.ix.0 + q) as u64;
    SaidOf { input: input_of(k, x), output: output_of(k, x), spoken: fact_of(k, x) }
}

/// Some GPU has the buffer `b` as an output.
pub closed spec fn some_output(k: ContractData, b: Buf, gpus: u64) -> bool {
    exists|q: u64| q < gpus && (#[trigger] said_on(k, b, q)).output
}

/// Some GPU has the buffer `b` as an input.
pub closed spec fn some_input(k: ContractData, b: Buf, gpus: u64) -> bool {
    exists|q: u64| q < gpus && (#[trigger] said_on(k, b, q)).input
}

/// A fact speaks of `b` on some GPU; of a buffer that facts alone name, on another than GPU 0.
pub closed spec fn some_fact(k: ContractData, b: Buf, gpus: u64) -> bool {
    exists|q: u64| q < gpus && (q > 0 || !(b.usage is Fact)) && (#[trigger] said_on(k, b, q)).spoken
}

/// **What GPU `q` says of its own `b` is what the others say of theirs**: an output where one has
/// an output, else an input where one has an input, else in a fact; and nothing at all where the
/// text names it idle. A buffer that facts alone name may stand on GPU 0 alone.
pub closed spec fn as_the_others(
    k: ContractData,
    b: Buf,
    gpus: u64,
    idle: Seq<(u64, u64)>,
    q: u64,
) -> bool {
    let s = said_on(k, b, q);
    if idle.contains((b.place, q)) {
        !s.input && !s.output && !s.spoken
    } else if some_output(k, b, gpus) {
        s.output
    } else if some_input(k, b, gpus) {
        s.input
    } else {
        s.spoken || b.usage is Fact && !some_fact(k, b, gpus)
    }
}

/// A fact that the event `e` speaks about a GPU's own `b` is one at a launch of that GPU: nothing
/// else orders the two.
pub closed spec fn spoken_at_home(e: EventData, b: Buf, gpus: u64) -> bool {
    b.usage is Fact || forall|q: u64|
        q < gpus && #[trigger] event_speaks(e, (b.ix.0 + q) as u64) ==> launches_on(e, q)
}

/// What the contract says of `b`, it says of each GPU's own, and its facts stand at home.
pub closed spec fn held_for(k: ContractData, b: Buf, gpus: u64, idle: Seq<(u64, u64)>) -> bool {
    &&& forall|n: int| 0 <= n < k.events@.len() ==> spoken_at_home(#[trigger] k.events@[n], b, gpus)
    &&& is_named(b.usage) ==> forall|q: u64|
        q < gpus ==> #[trigger] as_the_others(k, b, gpus, idle, q)
}

/// **All that a contract over `gpus` GPUs says of its buffers, it says of each GPU's.** `idle` are
/// the buffers that the text names idle, by their place and GPU.
pub closed spec fn held_on_each(
    k: ContractData,
    buffers: Seq<BufferSaid>,
    gpus: u64,
    idle: Seq<(u64, u64)>,
) -> bool {
    forall|i: int|
        0 <= i < buffers.len() ==> held_for(k, (#[trigger] buffers[i]).buffer, gpus, idle)
}

/// A buffer of this use is a value or is spoken of: no scratch, no pool, and none that is written
/// for nobody.
pub closed spec fn is_named(u: Usage) -> bool {
    u is Read || u is Write || u is Left || u is Both || u is Fact
}

/// Whether buffer `x` is an input.
fn is_input(k: &ContractData, x: &BufferIx) -> (r: bool)
    ensures
        r == input_of(*k, x.0),
{
    for i in 0..k.inputs.len()
        invariant
            forall|j: int| 0 <= j < i ==> !cells_have((#[trigger] k.inputs@[j]).view.cells@, x.0),
    {
        if has_cell(&k.inputs[i].view.cells, x) {
            return true;
        }
    }
    false
}

/// Whether buffer `x` is an output.
fn is_output(k: &ContractData, x: &BufferIx) -> (r: bool)
    ensures
        r == output_of(*k, x.0),
{
    for i in 0..k.outputs.len()
        invariant
            forall|j: int| 0 <= j < i ==> !cells_have((#[trigger] k.outputs@[j]).view.cells@, x.0),
    {
        if has_cell(&k.outputs[i].view.cells, x) {
            return true;
        }
    }
    false
}

/// Whether `f` speaks of buffer `x`.
fn speaks(f: &AssertData, x: &BufferIx) -> (r: bool)
    ensures
        r == spoken_of(*f).contains(x.0),
{
    let Some(of) = buffers_of(f) else {
        return false;
    };
    for j in 0..of.len()
        invariant
            of@ == spoken_of(*f),
            forall|i: int| 0 <= i < j ==> of@[i] != x.0,
    {
        if of[j] == x.0 {
            assert(of@.contains(x.0));
            return true;
        }
    }
    false
}

/// Whether a fact among `all` speaks of buffer `x`.
fn is_spoken(all: &Vec<AssertData>, x: &BufferIx) -> (r: bool)
    ensures
        r == some_speaks(all@, x.0),
{
    for i in 0..all.len()
        invariant
            forall|j: int| 0 <= j < i ==> !spoken_of(#[trigger] all@[j]).contains(x.0),
    {
        if speaks(&all[i], x) {
            return true;
        }
    }
    false
}

/// Whether the event `e` speaks of buffer `x`.
fn is_in_event(e: &EventData, x: &BufferIx) -> (r: bool)
    ensures
        r == event_speaks(*e, x.0),
{
    is_spoken(&e.int_pre, x) || is_spoken(&e.int_post, x)
}

/// Whether a launch asks for a fact about buffer `x`, or leaves one.
pub(crate) fn is_in_fact(k: &ContractData, x: &BufferIx) -> (r: bool)
    ensures
        r == fact_of(*k, x.0),
{
    for i in 0..k.events.len()
        invariant
            forall|j: int| 0 <= j < i ==> !event_speaks(#[trigger] k.events@[j], x.0),
    {
        if is_in_event(&k.events[i], x) {
            return true;
        }
    }
    false
}

/// Whether the text names buffer `b` idle on GPU `q`.
fn is_idle(idle: &Vec<(u64, u64)>, b: &Buf, q: u64) -> (r: bool)
    ensures
        r == idle@.contains((b.place, q)),
{
    for j in 0..idle.len()
        invariant
            forall|i: int| 0 <= i < j ==> idle@[i] != (b.place, q),
    {
        if idle[j].0 == b.place && idle[j].1 == q {
            assert(idle@[j as int] == (b.place, q));
            return true;
        }
    }
    false
}

/// What the text says of the buffer that GPU `q` has for `b`; none for a number past 64 bits.
fn said_of(k: &ContractData, b: &Buf, q: u64) -> (r: Option<SaidOf>)
    ensures
        r matches Some(s) ==> b.ix.0 + q <= u64::MAX && s == said_on(*k, *b, q),
{
    let x = BufferIx(b.ix.0.checked_add(q)?);
    Some(SaidOf { input: is_input(k, &x), output: is_output(k, &x), spoken: is_in_fact(k, &x) })
}

/// What some of the first `q + 1` GPUs says of `b`, one of the first `q` says or GPU `q`.
proof fn lemma_some_of_next(k: ContractData, b: Buf, q: u64)
    requires
        q < u64::MAX,
    ensures
        ({
            let (s, next) = (said_on(k, b, q), (q + 1) as u64);
            &&& some_output(k, b, next) == (some_output(k, b, q) || s.output)
            &&& some_input(k, b, next) == (some_input(k, b, q) || s.input)
            &&& some_fact(k, b, next) == (some_fact(k, b, q) || s.spoken && (q > 0 || !(
            b.usage is Fact)))
        }),
{
    let (s, next) = (said_on(k, b, q), (q + 1) as u64);
    if some_output(k, b, next) {
        let p = choose|p: u64| p < next && (#[trigger] said_on(k, b, p)).output;
        assert(p < q || p == q);
    }
    if some_input(k, b, next) {
        let p = choose|p: u64| p < next && (#[trigger] said_on(k, b, p)).input;
        assert(p < q || p == q);
    }
    if some_fact(k, b, next) {
        let p = choose|p: u64|
            p < next && (p > 0 || !(b.usage is Fact)) && (#[trigger] said_on(k, b, p)).spoken;
        assert(p < q || p == q);
    }
}

/// What some GPU says of `b`; none where one that the text names idle says something, or a number
/// passes 64 bits.
fn said_by_some(k: &ContractData, b: &Buf, gpus: u64, idle: &Vec<(u64, u64)>) -> (r: Result<
    SaidOf,
    WhyNot,
>)
    ensures
        r matches Ok(any) ==> any.output == some_output(*k, *b, gpus) && any.input == some_input(
            *k,
            *b,
            gpus,
        ) && any.spoken == some_fact(*k, *b, gpus) && forall|q: u64|
            q < gpus && idle@.contains((b.place, q)) ==> {
                let s = #[trigger] said_on(*k, *b, q);
                !s.input && !s.output && !s.spoken
            },
{
    let fact = matches!(b.usage, Usage::Fact);
    let mut any = SaidOf { input: false, output: false, spoken: false };
    let mut q: u64 = 0;
    while q < gpus
        invariant
            q <= gpus,
            fact == (b.usage is Fact),
            any.output == some_output(*k, *b, q),
            any.input == some_input(*k, *b, q),
            any.spoken == some_fact(*k, *b, q),
            forall|p: u64|
                p < q && idle@.contains((b.place, p)) ==> {
                    let s = #[trigger] said_on(*k, *b, p);
                    !s.input && !s.output && !s.spoken
                },
        decreases gpus - q,
    {
        let Some(s) = said_of(k, b, q) else {
            return Err("the contract has more buffers than 64 bits count");
        };
        if is_idle(idle, b, q) && (s.input || s.output || s.spoken) {
            return Err("a buffer that the text names idle on a GPU is a value or in a fact there");
        }
        any =
        SaidOf {
            input: any.input || s.input,
            output: any.output || s.output,
            spoken: any.spoken || s.spoken && (q > 0 || !fact),
        };
        proof {
            lemma_some_of_next(*k, *b, q);
        }
        q += 1;
    }
    Ok(any)
}

/// Why `b` is refused, of which one GPU says something else than the others.
fn refuses_buffer(k: &ContractData, b: &Buf, gpus: u64, idle: &Vec<(u64, u64)>) -> (r: Option<
    WhyNot,
>)
    ensures
        r is None ==> forall|q: u64| q < gpus ==> #[trigger] as_the_others(*k, *b, gpus, idle@, q),
{
    let any = match said_by_some(k, b, gpus, idle) {
        Ok(any) => any,
        Err(why) => return Some(why),
    };
    let fact = matches!(b.usage, Usage::Fact);
    let mut q: u64 = 0;
    while q < gpus
        invariant
            q <= gpus,
            fact == (b.usage is Fact),
            any.output == some_output(*k, *b, gpus),
            any.input == some_input(*k, *b, gpus),
            any.spoken == some_fact(*k, *b, gpus),
            forall|p: u64|
                p < gpus && idle@.contains((b.place, p)) ==> {
                    let s = #[trigger] said_on(*k, *b, p);
                    !s.input && !s.output && !s.spoken
                },
            forall|p: u64| p < q ==> #[trigger] as_the_others(*k, *b, gpus, idle@, p),
        decreases gpus - q,
    {
        let Some(s) = said_of(k, b, q) else {
            return Some("the contract has more buffers than 64 bits count");
        };
        let there = if any.output {
            s.output
        } else if any.input {
            s.input
        } else {
            s.spoken || fact && !any.spoken
        };
        if !there && !is_idle(idle, b, q) {
            return Some("a buffer is no value on some GPU, and nothing says so");
        }
        assert(as_the_others(*k, *b, gpus, idle@, q));
        q += 1;
    }
    None
}

/// Whether GPU `q` makes a launch of the event `e`.
fn has_launch(e: &EventData, q: u64) -> (r: bool)
    ensures
        r == launches_on(*e, q),
{
    for i in 0..e.launches.len()
        invariant
            forall|j: int| 0 <= j < i ==> (#[trigger] e.launches@[j]).rank != q,
    {
        if e.launches[i].rank == q {
            return true;
        }
    }
    false
}

/// Whether each fact of the event `e` about a GPU's own `b` is one at a launch of that GPU.
fn is_at_home(e: &EventData, b: &Buf, gpus: u64) -> (r: bool)
    ensures
        r ==> spoken_at_home(*e, *b, gpus),
{
    if matches!(b.usage, Usage::Fact) {
        return true;
    }
    let mut q: u64 = 0;
    while q < gpus
        invariant
            q <= gpus,
            forall|p: u64|
                p < q && #[trigger] event_speaks(*e, (b.ix.0 + p) as u64) ==> launches_on(*e, p),
        decreases gpus - q,
    {
        let Some(n) = b.ix.0.checked_add(q) else {
            return false;
        };
        if !has_launch(e, q) && is_in_event(e, &BufferIx(n)) {
            return false;
        }
        q += 1;
    }
    true
}

/// Why a contract of `gpus` GPUs together is refused for its buffer `b`.
fn refuses_for(k: &ContractData, b: &Buf, gpus: u64, idle: &Vec<(u64, u64)>) -> (r: Option<WhyNot>)
    ensures
        r is None ==> held_for(*k, *b, gpus, idle@),
{
    if matches!(b.usage, Usage::Scratch) && (b.rows.most() == 0 || b.len == Some(0)) {
        return Some("the scratch of a contract of several GPUs has no element");
    }
    for n in 0..k.events.len()
        invariant
            forall|m: int| 0 <= m < n ==> spoken_at_home(#[trigger] k.events@[m], *b, gpus),
    {
        if !is_at_home(&k.events[n], b, gpus) {
            return Some("a fact at a launch of one GPU is about a buffer of another");
        }
    }
    if matches!(b.usage, Usage::Read | Usage::Write | Usage::Left | Usage::Both | Usage::Fact) {
        return refuses_buffer(k, b, gpus, idle);
    }
    None
}

/// Why a contract of `gpus` GPUs together is refused, by one of its buffers.
pub(crate) fn refuses(
    k: &ContractData,
    buffers: &Vec<BufferSaid>,
    gpus: u64,
    idle: &Vec<(u64, u64)>,
) -> (r: Option<WhyNot>)
    ensures
        r is None ==> held_on_each(*k, buffers@, gpus, idle@),
{
    for i in 0..buffers.len()
        invariant
            forall|j: int|
                0 <= j < i ==> held_for(*k, (#[trigger] buffers@[j]).buffer, gpus, idle@),
    {
        let why = refuses_for(k, &buffers[i].buffer, gpus, idle);
        if why.is_some() {
            return why;
        }
    }
    None
}

/// What stands for an entry that a list does not have; every use of it is refused.
pub trait Missing: Sized {
    /// It.
    fn missing() -> Self;
}

impl Missing for ValueRef {
    fn missing() -> ValueRef {
        ValueRef::Refused
    }
}

impl Missing for LaunchRef {
    fn missing() -> LaunchRef {
        LaunchRef { event: usize::MAX }
    }
}

impl Missing for Buf {
    fn missing() -> Buf {
        Buf::none(
            NumFormat {
                bits: 8,
                codec: 0,
                word: None,
                code: None,
                elem: None,
                scaled: None,
                own: None,
            },
        )
    }
}

impl<T> Missing for Vec<T> {
    fn missing() -> Vec<T> {
        Vec::new()
    }
}

/// The entries of a list by their place, from 0.
pub trait Nth<T> {
    /// Entry `i`.
    fn nth(&self, i: usize) -> T;
}

impl<T: Clone + Missing> Nth<T> for Vec<T> {
    fn nth(&self, i: usize) -> (r: T)
        ensures
            i < self@.len() ==> cloned(self@[i as int], r),
    {
        if i < self.len() {
            self[i].clone()
        } else {
            T::missing()
        }
    }
}

/// The view `v` shows element `e` of row `from + t` of `x` at the point `[t, 0, e]`, over `n` rows,
/// and nothing else.
// verus-lint: allow(no-new-open-spec): the statement of `rows_from`, read by people
#[verifier::opaque]
pub open spec fn shows_rows_from<N: IntoNum>(v: View, x: Buf, from: int, n: N) -> bool {
    &&& v.rank == 3 && v.bounds.len() == 3 && v.guards.len() == 0 && v.cells.len() == 1
    &&& v.cells[0].buffer == BufferId(x.ix.0 as nat) && v.cells[0].dtype.width == x.format.bits / 8
    &&& forall|m: Mem, args: Args, pt: Point| #[trigger]
        n.val(m, args, pt) == eval_linear(args, pt, v.bounds[0])
    &&& forall|args: Args, pt: Point| #[trigger] eval_linear(args, pt, v.bounds[1]) == Some(1int)
    &&& forall|args: Args, pt: Point| #[trigger]
        eval_linear(args, pt, v.bounds[2]) == Some(x.len.unwrap_or(1) as int)
    &&& forall|m: Mem, args: Args, pt: Point|
        pt.len() == 3 && pt[2] < x.len.unwrap_or(1) && 0 <= pt[2] ==> #[trigger] eval_affine(
            m,
            args,
            pt,
            v.cells[0].offset,
        ) == Some(element_at(x, from + pt[0], pt[2]))
}

/// The view `v` with each element `by` bytes further on.
fn moved(v: ViewOf, by: Num) -> (r: ViewOf)
    ensures
        r.ok() ==> v.ok() && by.ok() && ({
            let (a, b) = (v.view(false), r.view(false));
            &&& a.cells.len() == 1 && b.cells.len() == 1
            &&& b == (View { cells: b.cells, ..a })
            &&& b.cells[0] == (Cell { offset: b.cells[0].offset, ..a.cells[0] })
            &&& forall|m: Mem, args: Args, pt: Point| #[trigger]
                eval_affine(m, args, pt, b.cells[0].offset) == plus(
                    by.says(m, args, pt),
                    eval_affine(m, args, pt, a.cells[0].offset),
                )
        }),
{
    let ghost was = v;
    let mut v = v;
    if v.cells.len() != 1 {
        v.refused = first(v.refused, Some("a view of one cell an element is moved, and no other"));
        return v;
    }
    let (buffer, width) = (v.cells[0].buffer, v.cells[0].width);
    let old = Num::of(copy_affine(&v.cells[0].offset));
    let at = add(by, old.again());
    v.refused = first(v.refused, at.why());
    let ghost sum = at;
    match at.data() {
        Ok(offset) => {
            v.cells.set(0, CellData { buffer, offset, width });
        },
        Err(why) => {
            v.refused = first(v.refused, Some(why));
        },
    }
    proof {
        if v.ok() {
            let (a, b) = (was.view(false), v.view(false));
            reveal(CellData::den);
            assert(a.cells[0] == was.cells@[0].den());
            assert(b.cells[0] == v.cells@[0].den());
            assert(b.cells =~= seq![b.cells[0]]);
            assert(b.cells[0].offset == sum.sum());
            assert forall|m: Mem, args: Args, pt: Point| #[trigger]
                eval_affine(m, args, pt, b.cells[0].offset) == plus(
                    by.says(m, args, pt),
                    eval_affine(m, args, pt, a.cells[0].offset),
                ) by {
                assert(sum.says(m, args, pt) == plus(by.val(m, args, pt), old.val(m, args, pt)));
            }
        }
    }
    v
}

/// The byte at which row `from` of `x` begins.
fn row_start<M: IntoNum>(x: Buf, from: M) -> (r: Num)
    ensures
        r.ok() ==> from.fine() && forall|m: Mem, args: Args, pt: Point|
            from.val(m, args, pt) is Some ==> #[trigger] r.says(m, args, pt) == Some(
                element_at(x, from.val(m, args, pt)->Some_0, 0),
            ),
{
    proof {
        reveal(always::<usize>);
    }
    let width = size(x.format);
    let wide = mul(width, x.stride);
    let r = mul(wide.again(), from);
    proof {
        if r.ok() {
            let (w, s) = ((x.format.bits / 8) as int, x.stride as int);
            assert forall|m: Mem, args: Args, pt: Point|
                from.val(m, args, pt) is Some implies #[trigger] r.says(m, args, pt) == Some(
                element_at(x, from.val(m, args, pt)->Some_0, 0),
            ) by {
                let f = from.val(m, args, pt)->Some_0;
                assert(width.val(m, args, pt) == Some(w));
                assert(wide.says(m, args, pt) == Some(w * s));
                assert(r.says(m, args, pt) == Some((w * s) * f));
                lemma_mul_is_associative(w, s, f);
            }
        }
    }
    r
}

/// Element `e` of row `f + t` lies as far behind the beginning of row `f` as that of row `t` behind
/// the buffer's.
proof fn lemma_rows_on(x: Buf, f: int, t: int, e: int)
    ensures
        element_at(x, f, 0) + element_at(x, t, e) == element_at(x, f + t, e),
{
    let (w, s) = ((x.format.bits / 8) as int, x.stride as int);
    lemma_mul_is_distributive_add(w, s * f, s * t + e);
    lemma_mul_is_distributive_add(s, f, t);
}

/// [`rows`] from row `from` on.
pub fn rows_from<M: IntoNum, N: IntoNum>(x: Buf, from: M, n: N) -> (r: ViewOf)
    ensures
        r.ok() ==> from.fine() && n.fine() && forall|f: int| #[trigger]
            always(from, f) ==> shows_rows_from(r.view(false), x, f, n),
{
    proof {
        reveal(always::<usize>);
        reveal(shows_rows::<usize>);
        reveal(shows_rows_from::<usize>);
    }
    let by = row_start(x, from);
    let v = rows(x, n);
    let ghost whole = v;
    let ghost far = by;
    let r = moved(v, by);
    proof {
        if r.ok() {
            let (a, b) = (whole.view(false), r.view(false));
            assert forall|f: int| #[trigger] always(from, f) implies shows_rows_from(
                b,
                x,
                f,
                n,
            ) by {
                assert forall|m: Mem, args: Args, pt: Point|
                    pt.len() == 3 && pt[2] < x.len.unwrap_or(1) && 0
                        <= pt[2] implies #[trigger] eval_affine(m, args, pt, b.cells[0].offset)
                    == Some(element_at(x, f + pt[0], pt[2])) by {
                    assert(eval_affine(m, args, pt, a.cells[0].offset) == Some(
                        element_at(x, pt[0], pt[2]),
                    ));
                    assert(from.val(m, args, pt) == Some(f));
                    assert(far.says(m, args, pt) == Some(element_at(x, f, 0)));
                    lemma_rows_on(x, f, pt[0], pt[2]);
                }
            }
        }
    }
    r
}

/// All rows of `x` as `n` blocks of as many rows, a view each: what `n` GPUs give one behind
/// another.
pub fn blocks(x: Buf, n: usize) -> (r: Vec<ViewOf>)
    ensures
        r@.len() == n,
        forall|i: int|
            0 <= i < n && (#[trigger] r@[i]).ok() ==> x.rows.most_spec() % (n as int) == 0
                && shows_rows_from(
                r@[i].view(false),
                x,
                i * (x.rows.most_spec() / (n as int)),
                (x.rows.most_spec() / (n as int)) as usize,
            ),
{
    let mut r: Vec<ViewOf> = Vec::new();
    let most = x.rows.most();
    if n == 0 || most % n != 0 {
        let mut i = 0;
        while i < n
            invariant
                i <= n,
                r@.len() == i,
                forall|j: int| 0 <= j < i ==> !(#[trigger] r@[j]).ok(),
            decreases n - i,
        {
            r.push(rows(x, refused("the rows of the buffer are no whole number of blocks")));
            i += 1;
        }
        return r;
    }
    let one = most / n;
    let mut i = 0;
    while i < n
        invariant
            i <= n,
            n > 0,
            most == x.rows.most_spec(),
            one == most / n,
            r@.len() == i,
            forall|j: int|
                0 <= j < i && (#[trigger] r@[j]).ok() ==> shows_rows_from(
                    r@[j].view(false),
                    x,
                    j * one,
                    one,
                ),
        decreases n - i,
    {
        proof {
            reveal(always::<usize>);
            reveal(shows_rows_from::<usize>);
        }
        assert(i * one <= n * one <= most) by {
            lemma_mul_inequality(i as int, n as int, one as int);
            lemma_fundamental_div_mod(most as int, n as int);
            lemma_mul_is_commutative(n as int, one as int);
        }
        let from = i * one;
        let v = rows_from(x, from, one);
        assert(from as int == i * one);
        assert(always(from, from as int));
        assert(v.ok() ==> shows_rows_from(v.view(false), x, from as int, one));
        r.push(v);
        i += 1;
    }
    r
}

/// `x` with rows `n` times as long.
// verus-lint: allow(no-new-open-spec): the statement of `wide_rows`, read by people
pub open spec fn widened(x: Buf, n: usize) -> Buf {
    Buf {
        len: Some((n * x.len.unwrap_or(1)) as usize),
        stride: (n * x.len.unwrap_or(1)) as usize,
        ..x
    }
}

/// All of `x` as rows `n` times as long: the numbers of [`blocks`], of which an item of each lies
/// together or not.
pub fn wide_rows(x: Buf, n: usize) -> (r: ViewOf)
    ensures
        r.ok() ==> n > 0 && x.rows.most_spec() % (n as int) == 0 && x.stride == x.len.unwrap_or(1)
            && shows_rows(r.view(false), widened(x, n), (x.rows.most_spec() / (n as int)) as usize),
{
    let len = x.len.unwrap_or(1);
    let most = x.rows.most();
    match n.checked_mul(len) {
        Some(wide) if n > 0 && most % n == 0 && x.stride == len => rows(
            Buf { len: Some(wide), stride: wide, ..x },
            most / n,
        ),
        _ => rows(x, refused("the rows of the buffer do not lie side by side in whole blocks")),
    }
}

/// These words, then those.
pub fn with_words(a: Vec<Option<Num>>, b: Vec<Option<Num>>) -> (r: Vec<Option<Num>>)
    ensures
        r@ == a@ + b@,
{
    let (mut r, mut b) = (a, b);
    r.append(&mut b);
    r
}

/// The word `x`, `n` times.
pub fn times_word<X: IntoNum>(x: X, n: usize) -> (r: Vec<Option<Num>>)
    ensures
        r@.len() == n,
        forall|i: int|
            0 <= i < n ==> ((#[trigger] r@[i]) matches Some(y) && (y.ok() ==> x.fine() && forall|
                m: Mem,
                args: Args,
                pt: Point,
            | #[trigger]
                y.says(m, args, pt) == x.val(m, args, pt))),
{
    let ghost was = x;
    let x = x.num();
    let mut r: Vec<Option<Num>> = Vec::new();
    let mut i = 0;
    while i < n
        invariant
            i <= n,
            r@.len() == i,
            x.ok() ==> was.fine() && forall|m: Mem, args: Args, pt: Point| #[trigger]
                x.says(m, args, pt) == was.val(m, args, pt),
            forall|j: int|
                0 <= j < i ==> ((#[trigger] r@[j]) matches Some(y) && y.ok() == x.ok() && y.sum()
                    == x.sum()),
        decreases n - i,
    {
        r.push(Some(x.again()));
        i += 1;
    }
    proof {
        assert forall|j: int| 0 <= j < n implies ((#[trigger] r@[j]) matches Some(y) && (y.ok()
            ==> was.fine() && forall|m: Mem, args: Args, pt: Point| #[trigger]
            y.says(m, args, pt) == was.val(m, args, pt))) by {
            let y = r@[j]->Some_0;
            assert(y.sum() == x.sum());
            assert forall|m: Mem, args: Args, pt: Point| y.ok() implies #[trigger] y.says(
                m,
                args,
                pt,
            ) == was.val(m, args, pt) by {
                assert(x.says(m, args, pt) == was.val(m, args, pt));
            }
        }
    }
    r
}

} // verus!
