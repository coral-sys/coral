//! The contract as a text builds it, one word after the other. What is said stands in the order
//! said; nothing is worked out.
use crate::fields::FieldAt;
use crate::boxes::*;
use crate::buffer::*;
use crate::key::PortKey;
use crate::known::Known;
use crate::num::mul;
use crate::num::*;
use crate::marks::*;
#[cfg(verus_keep_ghost)]
use crate::masks::masks_ask_more;
use crate::mirrors::*;
use crate::own_row::*;
use crate::picked::*;
use crate::pin::ViewPlace;
use crate::ops::*;
#[cfg(verus_keep_ghost)]
use crate::order::as_declared;
#[cfg(verus_keep_ghost)]
use crate::ranks::held_on_each;
use crate::said::*;
pub use crate::slots::*;
#[cfg(verus_keep_ghost)]
use crate::twice::said_once;
use crate::table::{BuildTable, MapElem};
use coral_plan_ir::data::*;
use coral_plan_ir::ids::{BufferIx, ParamIx};
#[cfg(verus_keep_ghost)]
use coral_graph_ir::data::opt_nat;
pub use crate::ids::LaunchRef;
use crate::ids::PickedSize;
use coral_graph_ir::plugin::text::same_text;
use coral_spec::execution::kernel_contract::*;
use coral_spec::execution::memory::View;
use coral_spec::execution::memory::*;
use vstd::prelude::*;
use vstd::string::*;
use vstd::view::View as _;

verus! {

/// What the caller gives a contract: the sizes that its launches are captured at and the plan's
/// numbers of its live counts, both in the order of the header.
pub struct AskedSizes {
    /// The sizes, each once.
    pub sizes: Vec<usize>,
    /// The numbers.
    pub params: Vec<ParamIx>,
}

/// A parameter of a build, as its table has it.
#[derive(Clone, Copy)]
pub struct BuildParam {
    /// Its name.
    pub name: &'static str,
    /// What it takes.
    pub takes: ParamTakes,
    /// What the compiler took it for a multiple of.
    pub multiple_of: u64,
    /// The build keeps a byte's distance from this pointer in 32 bits.
    pub range32: bool,
    /// Where it lies, for a field of a struct passed by value.
    pub field: Option<FieldAt>,
}

/// What a parameter of a build takes.
#[derive(Clone, Copy)]
pub enum ParamTakes {
    /// A pointer, to elements of the format with this codec if the table says so.
    Pointer(Option<u64>),
    /// Nothing: it is always null.
    Null,
    /// A whole number of so many bytes, `most` at the most.
    Number {
        /// Its bytes.
        width: u64,
        /// The largest that fits.
        most: i64,
    },
    /// A word of so many bytes, given as it is.
    Bits(u64),
    /// A tensor map over such elements; a size 0 is one that the launch says.
    Map(MapElem, &'static [usize]),
    /// Something that no slot of a contract gives yet.
    Other,
}

/// A build of a kernel.
#[derive(Clone)]
pub struct LaunchBuild {
    /// Its name in the manifest.
    pub entry: &'static str,
    /// Threads a block; none for a call of a library.
    pub block: Option<(usize, usize, usize)>,
    /// Its parameters, in order.
    pub params: Vec<BuildParam>,
    /// The numbers, among the binary's own parameters, of the structs of which the kernel reads no
    /// byte: they have no parameter here.
    pub unread: Vec<u32>,
    /// A block of it loads positions that it masks.
    pub masks: bool,
    /// It is a call that all GPUs of the contract make together.
    pub together: bool,
    /// In that call no GPU's part ends before every GPU began its own.
    pub waits: bool,
    /// What it was compiled with.
    pub table: BuildTable,
    /// It was picked from a list by the rows of the launch.
    pub chosen: bool,
}

/// A value of the contract: a port or a node.
#[derive(Clone, Copy)]
pub enum ValueRef {
    /// An input port, by its number.
    Port(u64),
    /// A node, by its number.
    Node(u64),
    /// What an item goes on from ([`Builder::carry`]), by its number.
    Carried(u64),
    /// A value that was refused.
    Refused,
}

/// `n` as a number, with what it stands for.
pub(crate) fn num_of<N: IntoNum>(n: N) -> (r: Num)
    ensures
        r.ok() ==> stands_for(n, r.sum()),
{
    proof {
        reveal(stands_for::<usize>);
    }
    let r = n.num();
    proof {
        if r.ok() {
            assert forall|m: Mem, args: Args, pt: Point| #[trigger]
                eval_affine(m, args, pt, r.sum()) == n.val(m, args, pt) by {
                assert(r.says(m, args, pt) == n.val(m, args, pt));
            }
        }
    }
    r
}

/// One view, or several.
pub trait IntoViews: Sized {
    /// Them, in order.
    spec fn in_order(self) -> Seq<ViewOf>;

    /// Them, in order.
    fn views(self) -> (r: Vec<ViewOf>)
        ensures
            r@ == self.in_order(),
    ;
}

impl IntoViews for ViewOf {
    // verus-lint: allow(no-new-open-spec): what a word means, which a reader of a contract reads
    open spec fn in_order(self) -> Seq<ViewOf> {
        seq![self]
    }

    fn views(self) -> Vec<ViewOf> {
        let mut r = Vec::new();
        r.push(self);
        assert(r@ =~= seq![self]);
        r
    }
}

impl IntoViews for Vec<ViewOf> {
    // verus-lint: allow(no-new-open-spec): what a word means, which a reader of a contract reads
    open spec fn in_order(self) -> Seq<ViewOf> {
        self@
    }

    fn views(self) -> Vec<ViewOf> {
        self
    }
}

/// One launch, or several.
pub trait IntoLaunches: Sized {
    /// Them, in order.
    spec fn in_order(self) -> Seq<LaunchRef>;

    /// Them, in order.
    fn launches(self) -> (r: Vec<LaunchRef>)
        ensures
            r@ == self.in_order(),
    ;
}

impl IntoLaunches for LaunchRef {
    // verus-lint: allow(no-new-open-spec): what a word means, which a reader of a contract reads
    open spec fn in_order(self) -> Seq<LaunchRef> {
        seq![self]
    }

    fn launches(self) -> Vec<LaunchRef> {
        let mut r = Vec::new();
        r.push(self);
        assert(r@ =~= seq![self]);
        r
    }
}

impl IntoLaunches for Vec<LaunchRef> {
    // verus-lint: allow(no-new-open-spec): what a word means, which a reader of a contract reads
    open spec fn in_order(self) -> Seq<LaunchRef> {
        self@
    }

    fn launches(self) -> Vec<LaunchRef> {
        self
    }
}

/// What the contract does with an operation's value.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum OpDoes {
    /// It computes it.
    Compute,
    /// It keeps it in state, once in so many rows.
    Store(u64),
    /// It copies it into a buffer of the rows that emit.
    Gather,
}

/// An operation of the contract.
#[derive(Clone)]
pub struct OpSaid {
    /// What is done with its value.
    pub does: OpDoes,
    /// Its name.
    pub name: &'static str,
    /// Its words.
    pub words: Vec<Option<u64>>,
    /// The elements of its value, where the text says it.
    pub len: Option<u64>,
}

/// A buffer of the contract, as the contract's data does not have it.
#[derive(Clone, Copy)]
pub struct BufferSaid {
    /// The buffer.
    pub buffer: Buf,
    /// Its name.
    pub name: &'static str,
    /// Its bytes at the captured sizes; of a table those of a row; none for a pool.
    pub bytes: Option<u64>,
    /// The most rows of a table; 0 for any other.
    pub most: u64,
}

/// A contract in the making.
pub struct Builder {
    pub(crate) gpu: OnGpu,
    pub(crate) asked: AskedSizes,
    pub(crate) names: Vec<&'static str>,
    /// The sizes that the caller picks.
    pub(crate) picked: Vec<PickedSize>,
    pub(crate) lives: Vec<LiveCount>,
    pub(crate) params: Vec<&'static str>,
    pub(crate) buffers: Vec<BufferSaid>,
    pub(crate) contract: ContractData,
    pub(crate) items: bool,
    pub(crate) builds: Vec<&'static str>,
    pub(crate) ops: Vec<OpSaid>,
    pub(crate) copies: Vec<Option<u64>>,
    pub(crate) masked: Vec<ViewData>,
    pub(crate) places: Vec<u64>,
    pub(crate) keyed: Vec<BufferIx>,
    pub(crate) once: usize,
    /// The facts that `once!` says, each by its launch and its place among what that launch leaves.
    pub(crate) once_facts: Vec<(usize, usize)>,
    pub(crate) keys: Vec<(u64, PortKey)>,
    pub(crate) stores: Vec<BufferIx>,
    pub(crate) rows_by: Vec<crate::rows_told::RowsBy>,
    pub(crate) carries: Vec<OperandData>,
    /// The pools at pointers of builds that keep a byte's distance in 32 bits.
    pub(crate) near: Vec<crate::checks::NearPool>,
    /// A build that masks was launched, so the text has to say what it masks.
    pub(crate) masks: bool,
    /// The text says that no launch loads a cell in vain.
    pub(crate) masked_none: bool,
    /// The builds, and what was said of each.
    pub(crate) known: Vec<Known>,
    /// The list that the row picked a build from first, and the place of that build.
    pub(crate) list: Option<(Vec<BuildTable>, usize)>,
    pub(crate) ranks: crate::ranks::AcrossGpus,
    pub(crate) refused: Option<WhyNot>,
}

/// A finished contract, and what stands beside it.
pub struct BuiltContract {
    /// The contract.
    pub contract: ContractData,
    /// The build of each launch.
    pub builds: Vec<&'static str>,
    /// The operations.
    pub ops: Vec<OpSaid>,
    /// For each output that stores or gathers a value the operation that says so.
    pub copies: Vec<Option<u64>>,
    /// The buffers.
    pub buffers: Vec<BufferSaid>,
    /// The names of the parameters.
    pub params: Vec<&'static str>,
    /// The cells that a launch loads and that count for nothing.
    pub masked: Vec<ViewData>,
    /// The inputs whose numbers place other rows.
    pub places: Vec<u64>,
    /// The tables that name the items.
    pub keyed: Vec<BufferIx>,
    /// How many launches, the first ones, run once in a step.
    pub once: usize,
    /// The inputs with a key of their own.
    pub keys: Vec<(u64, PortKey)>,
    /// How many GPUs, of a contract that several make together.
    pub together: Option<u64>,
    /// The buffers that are no value on a GPU, each by its place, with the GPU.
    pub idle: Vec<(u64, u64)>,
}

/// Keeps the first refusal.
pub(crate) fn keep_in(why: &mut Option<WhyNot>, more: Option<WhyNot>)
    ensures
        *final(why) is None <==> *old(why) is None && more is None,
{
    *why = first(*why, more);
}

/// Keeps the refusal `more`, if none stands before it.
pub(crate) fn refuse_in(why: &mut Option<WhyNot>, more: WhyNot)
    ensures
        *final(why) is Some,
{
    *why = first(*why, Some(more));
}

/// The sum that is `n` everywhere.
pub(crate) fn whole(n: i64) -> (r: AffineData)
    ensures
        r.den() == constant(n as int),
{
    let r = AffineData {
        linear: LinearData { constant: n, terms: Vec::new(), stride_terms: Vec::new() },
        words: Vec::new(),
    };
    proof {
        assert(r.den().linear.terms =~= Seq::empty());
        assert(r.den().linear.stride_terms =~= Seq::empty());
        assert(r.den().words =~= Seq::empty());
    }
    r
}

/// The sum of `n`.
pub(crate) fn number(why: &mut Option<WhyNot>, n: Num) -> (r: AffineData)
    ensures
        *final(why) is None ==> *old(why) is None && n.ok() && r.den() == n.sum(),
{
    match n.data() {
        Ok(d) => d,
        Err(e) => {
            refuse_in(why, e);
            nothing()
        },
    }
}

/// The core's views, in order.
pub(crate) fn views_of(why: &mut Option<WhyNot>, v: &Vec<ViewOf>, written: bool) -> (r: Vec<
    ViewData,
>)
    ensures
        views_den(r@) == cores(v@, written),
        *final(why) is None ==> *old(why) is None && all_fine(v@),
{
    proof {
        reveal(all_fine);
    }
    let mut r: Vec<ViewData> = Vec::new();
    let mut i = 0;
    while i < v.len()
        invariant
            i <= v@.len(),
            r@.len() == i,
            *why is None ==> *old(why) is None && forall|k: int|
                0 <= k < i ==> (#[trigger] v@[k]).ok(),
            forall|k: int| 0 <= k < i ==> (#[trigger] r@[k]).den() == v@[k].view(written),
        decreases v.len() - i,
    {
        keep_in(why, v[i].why());
        r.push(v[i].data(written));
        i += 1;
    }
    assert(views_den(r@) =~= cores(v@, written));
    r
}

/// The value `v` as an operand; `carries` are the values that an item goes on from.
fn operand(why: &mut Option<WhyNot>, carries: &Vec<OperandData>, v: ValueRef) -> (r: OperandData)
    ensures
        *final(why) is None ==> *old(why) is None && is_said(operands_den(carries@), v) && r.den()
            == operand_of(operands_den(carries@), v),
{
    match v {
        ValueRef::Port(n) => OperandData::Input(n),
        ValueRef::Node(n) => OperandData::Body(n),
        ValueRef::Carried(n) => match crate::carry::operand(carries, n) {
            Some(o) => o,
            None => {
                refuse_in(why, "the contract keeps no such value");
                OperandData::Input(0)
            },
        },
        ValueRef::Refused => {
            refuse_in(why, "a value that was refused is used");
            OperandData::Input(0)
        },
    }
}

/// The values `of` as operands.
fn operands(why: &mut Option<WhyNot>, carries: &Vec<OperandData>, of: &Vec<ValueRef>) -> (r: Vec<
    OperandData,
>)
    ensures
        *final(why) is None ==> *old(why) is None && all_said(operands_den(carries@), of@)
            && operands_den(r@) == operands_of(operands_den(carries@), of@),
{
    proof {
        reveal(all_said);
    }
    let ghost c = operands_den(carries@);
    let mut r: Vec<OperandData> = Vec::new();
    let mut i = 0;
    while i < of.len()
        invariant
            i <= of@.len(),
            r@.len() == i,
            c == operands_den(carries@),
            *why is None ==> *old(why) is None && forall|k: int|
                0 <= k < i ==> is_said(c, #[trigger] of@[k]) && r@[k].den() == operand_of(
                    c,
                    of@[k],
                ),
        decreases of.len() - i,
    {
        r.push(operand(why, carries, of[i]));
        i += 1;
    }
    proof {
        if *why is None {
            assert forall|k: int| 0 <= k < of@.len() implies operands_den(r@)[k] == operands_of(
                c,
                of@,
            )[k] by {
                assert(is_said(c, of@[k]));
            }
            assert(operands_den(r@) =~= operands_of(c, of@));
        }
    }
    r
}

/// The operation `name` with these words.
fn operation(
    why: &mut Option<WhyNot>,
    does: OpDoes,
    name: &'static str,
    words: Vec<Option<Num>>,
    len: Option<u64>,
) -> (r: OpSaid)
    ensures
        *final(why) is None ==> *old(why) is None && is_op(r, does, name, words@),
        r.len == len,
{
    proof {
        reveal(always::<usize>);
        reveal(is_op);
    }
    let mut out: Vec<Option<u64>> = Vec::new();
    let mut i = 0;
    while i < words.len()
        invariant
            i <= words@.len(),
            out@.len() == i,
            *why is None ==> *old(why) is None && forall|k: int|
                0 <= k < i ==> match #[trigger] words@[k] {
                    Some(n) => out@[k] matches Some(k) && n.ok() && always(n, k as int),
                    None => out@[k] is None,
                },
        decreases words.len() - i,
    {
        proof {
            reveal(always::<usize>);
            reveal(is_op);
        }
        let w = match &words[i] {
            None => None,
            Some(n) => {
                keep_in(why, n.why());
                match n.size() {
                    Some(n) => Some(n as u64),
                    None => {
                        refuse_in(why, "a word of an operation is a constant of 0 or more");
                        None
                    },
                }
            },
        };
        out.push(w);
        i += 1;
    }
    OpSaid { does, name, words: out, len }
}

/// An event that does nothing.
fn no_event() -> (r: EventData) {
    EventData {
        launches: Vec::new(),
        preds: Vec::new(),
        reads: Vec::new(),
        writes: Vec::new(),
        int_pre: Vec::new(),
        int_post: Vec::new(),
    }
}

/// `l[i]` is named before.
fn named_before(l: &Vec<LaunchRef>, i: usize) -> (r: bool)
    requires
        i < l@.len(),
    ensures
        !r ==> forall|k: int| 0 <= k < i ==> (#[trigger] l@[k]).event != l@[i as int].event,
{
    let mut k = 0;
    while k < i
        invariant
            i < l@.len(),
            k <= i,
            forall|j: int| 0 <= j < k ==> (#[trigger] l@[j]).event != l@[i as int].event,
        decreases i - k,
    {
        if l[k].event == l[i].event {
            return true;
        }
        k += 1;
    }
    false
}

// ---------------------------------------------------------------- One entry more
/// Two contracts that differ in their events alone.
// verus-lint: allow(no-new-open-spec): what a word means, for the proofs of the other modules of this crate
pub(crate) open spec fn but_events(a: ContractData, b: ContractData) -> bool {
    a.items == b.items && a.inputs == b.inputs && a.body == b.body && a.outputs == b.outputs
}

pub(crate) proof fn event_pushed(a: ContractData, b: ContractData, e: EventData)
    requires
        but_events(a, b),
        b.events@ == a.events@.push(e),
    ensures
        b.den() == (KernelContract { events: a.den().events.push(e.den()), ..a.den() }),
{
    reveal(ContractData::den);
    assert(b.den().events =~= a.den().events.push(e.den()));
}

proof fn event_set(a: ContractData, b: ContractData, i: int, e: EventData)
    requires
        but_events(a, b),
        0 <= i < a.events@.len(),
        b.events@ == a.events@.update(i, e),
    ensures
        a.den().events[i] == a.events@[i].den(),
        a.den().events.len() == a.events@.len(),
        b.den() == (KernelContract { events: a.den().events.update(i, e.den()), ..a.den() }),
{
    reveal(ContractData::den);
    assert(b.den().events =~= a.den().events.update(i, e.den()));
}

pub(crate) proof fn events_counted(a: ContractData)
    ensures
        a.den().events.len() == a.events@.len(),
        a.den().inputs.len() == a.inputs@.len(),
        a.den().body.len() == a.body@.len(),
        a.den().outputs.len() == a.outputs@.len(),
{
    reveal(ContractData::den);
}

/// `f` at the launches named so far.
proof fn at_one_more(s: Said, l: Seq<LaunchRef>, i: int, f: spec_fn(AtomicEvent) -> AtomicEvent)
    requires
        0 <= i < l.len(),
        l[i].event < s.contract.events.len(),
        forall|k: int| 0 <= k < i ==> (#[trigger] l[k]).event != l[i].event,
    ensures
        ({
            let e = l[i].event as int;
            let before = at(s, l.take(i), f);
            &&& before.contract.events[e] == s.contract.events[e]
            &&& at(s, l.take(i + 1), f) == Said {
                contract: KernelContract {
                    events: before.contract.events.update(e, f(s.contract.events[e])),
                    ..s.contract
                },
                ..s
            }
        }),
{
    reveal(at);
    let e = l[i].event as int;
    let before = at(s, l.take(i), f);
    let after = at(s, l.take(i + 1), f);
    assert(l.take(i + 1)[i] == l[i]);
    assert forall|x: int| 0 <= x < s.contract.events.len() implies after.contract.events[x]
        == before.contract.events.update(e, f(s.contract.events[e]))[x] by {
        if x != e {
            if exists|k: int| 0 <= k < i + 1 && (#[trigger] l.take(i + 1)[k]).event == x {
                let k = choose|k: int| 0 <= k < i + 1 && (#[trigger] l.take(i + 1)[k]).event == x;
                assert(l.take(i)[k].event == x);
            }
            if exists|k: int| 0 <= k < i && (#[trigger] l.take(i)[k]).event == x {
                let k = choose|k: int| 0 <= k < i && (#[trigger] l.take(i)[k]).event == x;
                assert(l.take(i + 1)[k].event == x);
            }
        }
    }
    assert(after.contract.events =~= before.contract.events.update(e, f(s.contract.events[e])));
}

proof fn at_none(s: Said, l: Seq<LaunchRef>, f: spec_fn(AtomicEvent) -> AtomicEvent)
    requires
        l.len() == 0,
    ensures
        at(s, l, f) == s,
{
    reveal(at);
    assert(at(s, l, f).contract.events =~= s.contract.events);
}

/// Two events that differ in what they wait for alone.
spec fn but_preds(a: EventData, b: EventData) -> bool {
    &&& a.launches == b.launches
    &&& a.reads == b.reads
    &&& a.writes == b.writes
    &&& a.int_pre == b.int_pre
    &&& a.int_post == b.int_post
}

/// `x` is one of the first `n` launches of `l`, or one that it waits for.
spec fn waited_by(events: Seq<EventData>, l: Seq<LaunchRef>, n: int, x: u64) -> bool {
    exists|k: int|
        0 <= k < n && (#[trigger] l[k]).event < events.len() && (l[k].event == x
            || events[l[k].event as int].preds@.contains(x))
}

/// `k` is in `p`, once.
fn wait_for(p: &mut Vec<u64>, k: u64)
    ensures
        final(p)@ == old(p)@ || final(p)@ == old(p)@.push(k),
        final(p)@.contains(k),
        old(p)@.is_prefix_of(final(p)@),
{
    let mut i = 0;
    while i < p.len()
        invariant
            *p == *old(p),
        decreases p.len() - i,
    {
        if p[i] == k {
            assert(p@[i as int] == k);
            return;
        }
        i += 1;
    }
    p.push(k);
    assert(p@.last() == k);
}

proof fn waits_said(
    was: ContractData,
    s: Said,
    l: LaunchRef,
    before: Seq<LaunchRef>,
    a: EventData,
    b: EventData,
    p: Seq<EventId>,
)
    requires
        s.contract == was.den(),
        l.event < was.events@.len(),
        was.events@[l.event as int] == a,
        but_preds(b, a),
        a.preds@.is_prefix_of(b.preds@),
        p == b.preds@.map_values(|p: u64| EventId(p as nat)),
        forall|k: int|
            0 <= k < before.len() ==> #[trigger] before[k].event < l.event && b.preds@.contains(
                before[k].event as u64,
            ),
        forall|j: int|
            a.preds@.len() <= j < b.preds@.len() ==> waited_by(
                was.events@,
                before,
                before.len() as int,
                #[trigger] b.preds@[j],
            ),
    ensures
        is_wait(s, l, before, p),
        b.den() == waits(p)(a.den()),
        at(s, seq![l], waits(p)) == (Said {
            contract: KernelContract {
                events: s.contract.events.update(l.event as int, waits(p)(a.den())),
                ..s.contract
            },
            ..s
        }),
{
    reveal(is_behind);
    reveal(is_wait);
    let e = l.event as int;
    reveal(EventData::den);
    reveal(ContractData::den);
    assert(b.den() == waits(p)(a.den()));
    let old_p = s.contract.events[e].preds;
    assert(old_p =~= a.preds@.map_values(|p: u64| EventId(p as nat)));
    assert(old_p =~= p.take(old_p.len() as int));
    assert forall|k: int| 0 <= k < before.len() implies p.contains(
        EventId((#[trigger] before[k]).event as nat),
    ) by {
        let j = choose|j: int| 0 <= j < b.preds@.len() && b.preds@[j] == before[k].event as u64;
        assert(p[j] == EventId(before[k].event as nat));
    }
    assert forall|j: int| old_p.len() <= j < p.len() implies is_behind(
        s,
        before,
        #[trigger] p[j],
    ) by {
        assert(waited_by(was.events@, before, before.len() as int, b.preds@[j]));
        let x = b.preds@[j];
        let k = choose|k: int|
            0 <= k < before.len() && (#[trigger] before[k]).event < was.events@.len() && (
            before[k].event == x || was.events@[before[k].event as int].preds@.contains(x));
        if before[k].event != x {
            let q = was.events@[before[k].event as int].preds@;
            let i = choose|i: int| 0 <= i < q.len() && q[i] == x;
            assert(s.contract.events[before[k].event as int].preds[i] == p[j]);
        }
    }
    let none = seq![l].take(0);
    at_none(s, none, waits(p));
    assert(seq![l].take(1) =~= seq![l]);
    at_one_more(s, seq![l], 0, waits(p));
}

/// What grows at an event.
enum More {
    Views(Vec<ViewOf>, bool),
    Facts(Facts, bool),
}

impl More {
    spec fn fine(self) -> bool {
        match self {
            More::Views(v, _) => all_fine(v@),
            More::Facts(f, _) => f.ok(),
        }
    }

    spec fn grown(self) -> spec_fn(AtomicEvent) -> AtomicEvent {
        match self {
            More::Views(v, written) => more_views(cores(v@, written), written),
            More::Facts(f, left) => more_facts(f.asserts(), left),
        }
    }

    /// Why it was refused.
    fn why(&self) -> (r: Option<WhyNot>)
        ensures
            r is None ==> self.fine(),
    {
        proof {
            reveal(all_fine);
        }
        match self {
            More::Views(v, _) => {
                let mut r: Option<WhyNot> = None;
                let mut i = 0;
                while i < v.len()
                    invariant
                        i <= v@.len(),
                        r is None ==> forall|k: int| 0 <= k < i ==> (#[trigger] v@[k]).ok(),
                    decreases v.len() - i,
                {
                    r = first(r, v[i].why());
                    i += 1;
                }
                r
            },
            More::Facts(f, _) => f.why(),
        }
    }

    /// `e` with it.
    fn onto(&self, why: &mut Option<WhyNot>, e: &mut EventData)
        ensures
            *final(why) is None ==> *old(why) is None && final(e).den() == self.grown()(
                old(e).den(),
            ),
    {
        proof {
            reveal(EventData::den);
        }
        match self {
            More::Views(v, written) => {
                let mut more = views_of(why, v, *written);
                let ghost all = more@;
                if *written {
                    e.writes.append(&mut more);
                    assert(views_den(e.writes@) =~= views_den(old(e).writes@) + views_den(all));
                } else {
                    e.reads.append(&mut more);
                    assert(views_den(e.reads@) =~= views_den(old(e).reads@) + views_den(all));
                }
            },
            More::Facts(f, left) => {
                keep_in(why, f.why());
                match f.again() {
                    Some(more) => {
                        let mut more = more;
                        let ghost all = more@;
                        if *left {
                            e.int_post.append(&mut more);
                            assert(asserts_den(e.int_post@) =~= asserts_den(old(e).int_post@)
                                + asserts_den(all));
                        } else {
                            e.int_pre.append(&mut more);
                            assert(asserts_den(e.int_pre@) =~= asserts_den(old(e).int_pre@)
                                + asserts_den(all));
                        }
                    },
                    None => refuse_in(why, "a stored value is no fact over integers"),
                }
            },
        }
    }
}

/// `r` is the next buffer.
// verus-lint: allow(no-new-open-spec): what a word means, which a reader of a contract reads
pub open spec fn is_next(r: Buf, s: Said) -> bool {
    r.place == s.buffers.len() && r.gpu == s.gpu && r.ix.0 == r.place * s.gpu.of + s.gpu.this
}

/// The buffer `r` of the name `name` is said, and nothing else.
// verus-lint: allow(no-new-open-spec): what a word means, which a reader of a contract reads
pub open spec fn with_buffer(
    s: Said,
    buffer: Buf,
    name: &'static str,
    bytes: Option<int>,
    most: u64,
) -> Said {
    let bytes = match bytes {
        Some(n) => Some(n as u64),
        None => None,
    };
    Said { buffers: s.buffers.push(BufferSaid { buffer, name, bytes, most }), ..s }
}

/// The live count lies between its least and its captured size.
fn range(n: LiveCount) -> (r: Cond)
    ensures
        r.ok() ==> forall|m: Mem, args: Args, pt: Point| #[trigger]
            r.holds(m, args, pt) == in_range(n, m, args, pt),
{
    let r = and(le(n.least, n), le(n, n.size));
    proof {
        if r.ok() {
            assert forall|m: Mem, args: Args, pt: Point| #[trigger]
                r.holds(m, args, pt) == in_range(n, m, args, pt) by {}
        }
    }
    r
}

/// Each live count lies between its least and its captured size.
fn ranges(lives: &Vec<LiveCount>) -> (r: Facts)
    ensures
        r.ok() ==> in_ranges(lives@, r.asserts()),
{
    proof {
        reveal(in_first_ranges);
        reveal(in_ranges);
    }
    let mut all = Cond::nothing_asked();
    let mut i = 0;
    while i < lives.len()
        invariant
            i <= lives@.len(),
            all.ok() ==> all.guards().len() == 0,
            all.ok() ==> forall|m: Mem, args: Args, pt: Point| #[trigger]
                all.holds(m, args, pt) == in_first_ranges(lives@, i as int, m, args, pt),
        decreases lives.len() - i,
    {
        proof {
            reveal(in_first_ranges);
        }
        let one = range(lives[i]);
        let ghost (before, this) = (all, one);
        all = and(all, one);
        proof {
            if all.ok() {
                assert forall|m: Mem, args: Args, pt: Point| #[trigger]
                    all.holds(m, args, pt) == in_first_ranges(lives@, i + 1, m, args, pt) by {
                    assert(before.holds(m, args, pt) == in_first_ranges(
                        lives@,
                        i as int,
                        m,
                        args,
                        pt,
                    ));
                    assert(this.holds(m, args, pt) == in_range(lives@[i as int], m, args, pt));
                }
            }
        }
        i += 1;
    }
    let ghost asked = all;
    let r = all.into_facts();
    proof {
        if r.ok() {
            assert(r.asserts() == asked.says());
        }
    }
    r
}

impl Builder {
    /// What is said so far.
    // verus-lint: allow(no-new-open-spec): what a word means, for the proofs of the other modules of this crate; outside it stays closed
    // verus-lint: allow(closed-by-default-owed): the fields of a contract side by side, without a quantifier: the solver has nothing to look for in it
    pub open(crate) spec fn said(self) -> Said {
        Said {
            contract: self.contract.den(),
            builds: self.builds@,
            ops: self.ops@,
            copies: self.copies@,
            buffers: self.buffers@,
            params: self.params@,
            numbers: self.asked.params@,
            names: self.names@,
            sizes: self.asked.sizes@,
            lives: self.lives@,
            gpu: self.gpu,
            carries: operands_den(self.carries@),
            once: self.once as nat,
            masked: views_den(self.masked@),
            none_masked: self.masked_none,
            masks: self.masks,
            places: self.places@,
            keyed: self.keyed@,
            keys: self.keys@,
            idle: self.ranks.idle@,
            over: self.ranks.over,
        }
    }

    /// Nothing was refused so far.
    // verus-lint: allow(no-new-open-spec): what a word means, for the proofs of the other modules of this crate; outside it stays closed
    pub open(crate) spec fn ok(self) -> bool {
        self.refused is None
    }

    /// An empty contract for what the caller asked.
    pub fn new(asked: AskedSizes, gpu: OnGpu) -> (r: Builder)
        ensures
            r.said() == nothing_said(asked, gpu),
    {
        let r = Builder {
            gpu,
            asked,
            names: Vec::new(),
            picked: Vec::new(),
            lives: Vec::new(),
            params: Vec::new(),
            buffers: Vec::new(),
            contract: ContractData {
                events: Vec::new(),
                items: whole(0),
                inputs: Vec::new(),
                body: Vec::new(),
                outputs: Vec::new(),
            },
            items: false,
            builds: Vec::new(),
            ops: Vec::new(),
            copies: Vec::new(),
            masked: Vec::new(),
            places: Vec::new(),
            keyed: Vec::new(),
            once: 0,
            once_facts: Vec::new(),
            keys: Vec::new(),
            stores: Vec::new(),
            rows_by: Vec::new(),
            carries: Vec::new(),
            near: Vec::new(),
            masks: false,
            masked_none: false,
            known: Vec::new(),
            list: None,
            ranks: crate::ranks::no_ranks(),
            refused: None,
        };
        proof {
            let s = nothing_said(asked, gpu);
            reveal(ContractData::den);
            assert(r.said().carries =~= s.carries);
            assert(r.said().masked =~= s.masked);
            assert(r.said().idle =~= s.idle);
            assert(r.said().contract.events =~= s.contract.events);
            assert(r.said().contract.inputs =~= s.contract.inputs);
            assert(r.said().contract.body =~= s.contract.body);
            assert(r.said().contract.outputs =~= s.contract.outputs);
        }
        r
    }

    /// Something of it was refused, so [`Builder::finish`] gives no contract.
    // verus-lint: allow(no-new-open-spec): what a word means, for the proofs of the other modules of this crate; outside it stays closed
    pub open(crate) spec fn is_refused(self) -> bool {
        self.refused is Some
    }

    /// Keeps the first refusal.
    pub fn refuse(&mut self, why: WhyNot)
        ensures
            final(self).said() == old(self).said(),
            !final(self).ok() && final(self).is_refused(),
    {
        self.refused = first(self.refused, Some(why));
    }

    /// Keeps the refusal `why`, if it is one.
    pub fn keep(&mut self, why: Option<WhyNot>)
        ensures
            final(self).said() == old(self).said(),
            final(self).ok() <==> old(self).ok() && why is None,
    {
        self.refused = first(self.refused, why);
    }

    /// Where the size `size` stands among the names of the sizes: behind the others if none has it
    /// yet.
    fn name_at(&mut self, size: &'static str) -> (at: usize)
        ensures
            at < final(self).said().names.len() && final(self).said().names[at as int]@ == size@,
            old(self).said().names.is_prefix_of(final(self).said().names),
            final(self).said() == (Said { names: final(self).said().names, ..old(self).said() }),
            final(self).ok() == old(self).ok() && final(self).asked == old(self).asked,
    {
        for i in 0..self.names.len()
            invariant
                *self == *old(self),
        {
            if same_text(self.names[i], size) {
                return i;
            }
        }
        self.names.push(size);
        self.names.len() - 1
    }

    /// The live count `name`, at least `least`, whose launches are captured for the size `size`.
    pub fn live(&mut self, name: &'static str, size: &'static str, least: usize) -> (r: LiveCount)
        ensures
            final(self).ok() ==> old(self).ok() && is_number(r, old(self).said()),
            final(self).ok() ==> r.least == least && is_size(r.size, size, final(self).said()),
            final(self).said() == (Said {
                params: old(self).said().params.push(name),
                lives: old(self).said().lives.push(r),
                names: final(self).said().names,
                ..old(self).said()
            }),
            old(self).said().names.is_prefix_of(final(self).said().names),
    {
        proof {
            reveal(is_size);
        }
        let at = self.name_at(size);
        let n = if at < self.asked.sizes.len() {
            self.asked.sizes[at]
        } else {
            self.refuse("the caller gives fewer sizes than the header has");
            0
        };
        let r = LiveCount { param: self.next_number(name), size: n, least };
        self.lives.push(r);
        proof {
            let s = self.said();
            if self.ok() {
                assert(s.names[at as int]@ == size@ && s.sizes[at as int] == n);
            }
        }
        r
    }

    /// The plan's number `name`.
    pub fn param(&mut self, name: &'static str) -> (r: LiveCount)
        ensures
            final(self).ok() ==> old(self).ok() && is_number(r, old(self).said()),
            final(self).said() == (Said {
                params: old(self).said().params.push(name),
                ..old(self).said()
            }),
    {
        LiveCount { param: self.next_number(name), size: 0, least: 0 }
    }

    fn next_number(&mut self, name: &'static str) -> (r: ParamIx)
        ensures
            final(self).ok() ==> old(self).ok() && old(self).params@.len() < old(
                self,
            ).asked.params@.len() && r == old(self).asked.params@[old(self).params@.len() as int],
            final(self).said() == (Said {
                params: old(self).said().params.push(name),
                ..old(self).said()
            }),
    {
        let at = self.params.len();
        let r = if at < self.asked.params.len() {
            self.asked.params[at]
        } else {
            self.refuse("the caller gives fewer numbers than the header has");
            ParamIx(0)
        };
        self.params.push(name);
        r
    }

    /// The next buffer.
    fn buffer(
        &mut self,
        name: &'static str,
        format: NumFormat,
        usage: Usage,
        rows: RowCount,
        len: Option<usize>,
        stride: usize,
    ) -> (r: Buf)
        ensures
            final(self).ok() ==> old(self).ok() && is_next(r, old(self).said()),
            r == (Buf { ix: r.ix, place: r.place, gpu: r.gpu, format, usage, rows, len, stride }),
            final(self).said() == with_buffer(old(self).said(), r, name, None, 0),
    {
        let place = self.buffers.len() as u64;
        let gpu = self.gpu;
        let ix = match place.checked_mul(gpu.of) {
            Some(n) => n.checked_add(gpu.this),
            None => None,
        };
        let ix = match ix {
            Some(n) => n,
            None => {
                self.refuse("the number of a buffer does not fit 64 bits");
                0
            },
        };
        let r = Buf { ix: BufferIx(ix), place, gpu, format, usage, rows, len, stride };
        self.buffers.push(BufferSaid { buffer: r, name, bytes: None, most: 0 });
        r
    }

    /// The last buffer has `bytes` bytes, a table `most` rows at the most.
    fn bytes_of_last(&mut self, bytes: Num, most: u64, Ghost(n): Ghost<int>)
        requires
            old(self).buffers@.len() > 0,
            bytes.ok() ==> always(bytes, n),
        ensures
            final(self).ok() ==> old(self).ok(),
            final(self).ok() ==> ({
                let last = old(self).buffers@.last();
                final(self).said() == with_buffer(
                    Said { buffers: old(self).buffers@.drop_last(), ..old(self).said() },
                    last.buffer,
                    last.name,
                    Some(n),
                    most,
                )
            }),
    {
        proof {
            reveal(always::<usize>);
        }
        let ghost before = self.buffers@;
        self.keep(bytes.why());
        let bytes = match bytes.size() {
            Some(k) => {
                proof {
                    let (m, args, pt) = arbitrary::<(Mem, Args, Point)>();
                    if bytes.ok() {
                        assert(bytes.says(m, args, pt) == Some(k as int));
                        assert(bytes.val(m, args, pt) == Some(n));
                    }
                }
                Some(k as u64)
            },
            None => {
                self.refuse("the bytes of a buffer are a constant of 0 or more");
                None
            },
        };
        let at = self.buffers.len() - 1;
        let BufferSaid { buffer, name, .. } = self.buffers[at];
        self.buffers.set(at, BufferSaid { buffer, name, bytes, most });
        assert(self.buffers@ =~= before.drop_last().push(self.buffers@.last()));
    }

    /// A buffer of `rows` rows of `len` elements, `stride` apart.
    pub fn rows_of(
        &mut self,
        name: &'static str,
        format: NumFormat,
        usage: Usage,
        rows: RowCount,
        len: Option<usize>,
        stride: usize,
    ) -> (r: Buf)
        ensures
            final(self).ok() ==> old(self).ok() && is_next(r, old(self).said()),
            r == (Buf { ix: r.ix, place: r.place, gpu: r.gpu, format, usage, rows, len, stride }),
            final(self).ok() ==> final(self).said() == with_buffer(
                old(self).said(),
                r,
                name,
                Some(bytes_of(r)),
                0,
            ),
    {
        proof {
            reveal(always::<usize>);
        }
        let r = self.buffer(name, format, usage, rows, len, stride);
        assert(self.buffers@.drop_last() =~= old(self).buffers@);
        self.bytes_of_last(all_bytes(r), 0, Ghost(bytes_of(r)));
        r
    }

    /// A pool of `pages` pages, a number of the plan.
    pub fn pool(&mut self, name: &'static str, format: NumFormat, pages: LiveCount) -> (r: Buf)
        ensures
            final(self).ok() ==> old(self).ok() && is_next(r, old(self).said()),
            r.format == format && r.usage == Usage::Pool && r.rows == RowCount::Live(pages)
                && r.len is None && r.stride == 1,
            final(self).said() == with_buffer(old(self).said(), r, name, None, 0),
    {
        self.buffer(name, format, Usage::Pool, RowCount::Live(pages), None, 1)
    }

    /// A table with a row of `len` words for each request that the plan holds, `most` rows at the
    /// most.
    pub fn table(
        &mut self,
        name: &'static str,
        format: NumFormat,
        requests: usize,
        most: usize,
        len: usize,
    ) -> (r: Buf)
        ensures
            final(self).ok() ==> old(self).ok() && is_next(r, old(self).said()),
            r.format == format && r.usage == Usage::Fact && r.rows == RowCount::Known(requests)
                && r.len == Some(len) && r.stride == len,
            final(self).ok() ==> most > 0,
            final(self).ok() ==> final(self).said() == with_buffer(
                old(self).said(),
                r,
                name,
                Some((format.bits / 8) * len),
                most as u64,
            ),
    {
        proof {
            reveal(always::<usize>);
        }
        let r = self.buffer(name, format, Usage::Fact, RowCount::Known(requests), Some(len), len);
        if most == 0 {
            self.refuse("a table has a row for one request at least");
        }
        assert(self.buffers@.drop_last() =~= old(self).buffers@);
        self.bytes_of_last(mul(size(format), len), most as u64, Ghost((format.bits / 8) * len));
        r
    }

    /// The launches read the views too.
    pub fn reads_at<L: IntoLaunches, V: IntoViews>(&mut self, l: L, v: V)
        ensures
            final(self).ok() ==> old(self).ok() && all_fine(v.in_order()) && final(self).said()
                == at(
                old(self).said(),
                l.in_order(),
                more_views(cores(v.in_order(), false), false),
            ),
            final(self).ok() ==> all_fit(v.in_order(), ViewPlace::Read),
    {
        let v = v.views();
        self.keep(why_all_at(&v, ViewPlace::Read));
        self.grow(l.launches(), More::Views(v, false))
    }

    /// The launches write the views too.
    pub fn writes_at<L: IntoLaunches, V: IntoViews>(&mut self, l: L, v: V)
        ensures
            final(self).ok() ==> old(self).ok() && all_fine(v.in_order()) && final(self).said()
                == at(old(self).said(), l.in_order(), more_views(cores(v.in_order(), true), true)),
            final(self).ok() ==> all_fit(v.in_order(), ViewPlace::Written),
    {
        let v = v.views();
        self.keep(why_all_at(&v, ViewPlace::Written));
        self.grow(l.launches(), More::Views(v, true))
    }

    /// The launches ask for the facts.
    pub fn requires_at<L: IntoLaunches, F: IntoFacts>(&mut self, l: L, f: F)
        ensures
            final(self).ok() ==> old(self).ok() && f.fine() && final(self).said() == at(
                old(self).said(),
                l.in_order(),
                more_facts(f.says(), false),
            ),
    {
        let f = f.into_facts();
        self.keep(f.why());
        self.grow(l.launches(), More::Facts(f, false))
    }

    /// The launches leave the facts.
    pub fn ensures_at<L: IntoLaunches, F: IntoFacts>(&mut self, l: L, f: F)
        ensures
            final(self).ok() ==> old(self).ok() && f.fine() && final(self).said() == at(
                old(self).said(),
                l.in_order(),
                more_facts(f.says(), true),
            ),
    {
        let f = f.into_facts();
        self.keep(f.why());
        self.grow(l.launches(), More::Facts(f, true))
    }

    /// The launch `l` waits for the launches `before`, and for all that these wait for.
    pub fn after<L: IntoLaunches>(&mut self, l: LaunchRef, before: L)
        ensures
            final(self).ok() ==> old(self).ok() && exists|p: Seq<EventId>|
                is_wait(old(self).said(), l, before.in_order(), p) && final(self).said() == at(
                    old(self).said(),
                    seq![l],
                    #[trigger] waits(p),
                ),
    {
        proof {
            events_counted(self.contract);
        }
        if l.event >= self.contract.events.len() {
            self.refuse("the contract has no such launch");
            return;
        }
        let ghost was = self.contract;
        let ghost s = self.said();
        let mut why: Option<WhyNot> = None;
        let mut one = no_event();
        self.contract.events.set_and_swap(l.event, &mut one);
        let ghost old_one = one;
        let ghost n = l.event as int;
        let all = before.launches();
        let mut i = 0;
        let ghost mut p = one.preds@;
        while i < all.len()
            invariant
                i <= all@.len(),
                n == l.event,
                n < was.events@.len(),
                self.contract.events@.len() == was.events@.len(),
                forall|k: int| 0 <= k < n ==> self.contract.events@[k] == was.events@[k],
                old_one.preds@.is_prefix_of(one.preds@),
                but_preds(one, old_one),
                why is None ==> forall|k: int|
                    0 <= k < i ==> #[trigger] all@[k].event < n && one.preds@.contains(
                        all@[k].event as u64,
                    ),
                why is None ==> forall|j: int|
                    old_one.preds@.len() <= j < one.preds@.len() ==> waited_by(
                        was.events@,
                        all@,
                        i as int,
                        #[trigger] one.preds@[j],
                    ),
            decreases all.len() - i,
        {
            let k = all[i].event;
            if k < l.event {
                let ghost at = one.preds@;
                let more = &self.contract.events[k].preds;
                let mut j = 0;
                while j < more.len()
                    invariant
                        i < all@.len(),
                        k == all@[i as int].event,
                        k < was.events@.len(),
                        more@ == was.events@[k as int].preds@,
                        at.is_prefix_of(one.preds@),
                        old_one.preds@.is_prefix_of(one.preds@),
                        but_preds(one, old_one),
                        why is None ==> forall|j: int|
                            old_one.preds@.len() <= j < one.preds@.len() ==> waited_by(
                                was.events@,
                                all@,
                                i + 1,
                                #[trigger] one.preds@[j],
                            ),
                    decreases more.len() - j,
                {
                    wait_for(&mut one.preds, more[j]);
                    j += 1;
                }
                wait_for(&mut one.preds, k as u64);
            } else {
                refuse_in(&mut why, "a launch waits for one that stands behind it");
            }
            i += 1;
        }
        let ghost now = one;
        self.contract.events.set_and_swap(l.event, &mut one);
        proof {
            assert(self.contract.events@ =~= was.events@.update(n, now));
            event_set(was, self.contract, n, now);
            if self.refused is None && why is None {
                let p = now.preds@.map_values(|p: u64| EventId(p as nat));
                waits_said(was, s, l, all@, old_one, now, p);
            }
        }
        self.keep(why);
    }

    /// The only launch asks for the facts.
    pub fn requires<F: IntoFacts>(&mut self, f: F)
        ensures
            final(self).ok() ==> old(self).ok() && f.fine() && old(
                self,
            ).said().contract.events.len() == 1 && final(self).said() == at(
                old(self).said(),
                seq![LaunchRef { event: 0 }],
                more_facts(f.says(), false),
            ),
    {
        proof {
            events_counted(self.contract);
        }
        if self.contract.events.len() != 1 {
            self.refuse("a fact without its launch, in a contract that has not one launch");
        }
        self.requires_at(LaunchRef { event: 0 }, f)
    }

    /// `more` at each of the launches, none of them named twice.
    fn grow(&mut self, l: Vec<LaunchRef>, more: More)
        ensures
            final(self).ok() ==> old(self).ok() && more.fine() && final(self).said() == at(
                old(self).said(),
                l@,
                more.grown(),
            ),
    {
        let ghost s = self.said();
        let ghost f = more.grown();
        self.keep(more.why());
        let mut i = 0;
        proof {
            at_none(s, l@.take(0), f);
        }
        while i < l.len()
            invariant
                i <= l@.len(),
                s == old(self).said(),
                f == more.grown(),
                self.ok() ==> old(self).ok() && more.fine() && self.said() == at(
                    s,
                    l@.take(i as int),
                    f,
                ),
            decreases l.len() - i,
        {
            let event = l[i].event;
            if event >= self.contract.events.len() {
                self.refuse("the contract has no such launch");
            } else if named_before(&l, i) {
                self.refuse("a launch is named twice");
            } else {
                let ghost was = self.contract;
                let mut why: Option<WhyNot> = None;
                let mut one = no_event();
                self.contract.events.set_and_swap(event, &mut one);
                more.onto(&mut why, &mut one);
                let ghost now = one;
                self.contract.events.set_and_swap(event, &mut one);
                proof {
                    reveal(at);
                    assert(self.contract.events@ =~= was.events@.update(event as int, now));
                    event_set(was, self.contract, event as int, now);
                    if self.ok() && why is None {
                        at_one_more(s, l@, i as int, f);
                    }
                }
                self.keep(why);
            }
            i += 1;
        }
        assert(l@.take(i as int) =~= l@);
    }

    /// Every launch so far asks that each live count lies between its least and its captured size.
    pub fn in_ranges(&mut self)
        ensures
            final(self).ok() ==> old(self).ok() && exists|f: Seq<MemAssert>|
                in_ranges(old(self).said().lives, f) && final(self).said() == at(
                    old(self).said(),
                    every_launch(old(self).said()),
                    #[trigger] more_facts(f, false),
                ),
    {
        let f = ranges(&self.lives);
        let mut l: Vec<LaunchRef> = Vec::new();
        let mut event = 0;
        while event < self.contract.events.len()
            invariant
                *self == *old(self),
                event <= self.contract.events@.len(),
                l@.len() == event,
                forall|k: int| 0 <= k < event ==> (#[trigger] l@[k]).event == k,
            decreases self.contract.events.len() - event,
        {
            l.push(LaunchRef { event });
            event += 1;
        }
        proof {
            events_counted(self.contract);
            assert(l@ =~= every_launch(self.said()));
        }
        self.grow(l, More::Facts(f, false));
    }

    /// The contract has `n` items.
    pub fn items<N: IntoNum>(&mut self, n: N)
        ensures
            final(self).ok() ==> old(self).ok() && stands_for(n, final(self).said().contract.items),
            final(self).said() == (Said {
                contract: KernelContract {
                    items: final(self).said().contract.items,
                    ..old(self).said().contract
                },
                ..old(self).said()
            }),
    {
        if self.items {
            self.refuse("the number of items is said twice");
        }
        self.items = true;
        let mut why: Option<WhyNot> = None;
        let n = number(&mut why, num_of(n));
        self.contract.items = n;
        self.keep(why);
        reveal(ContractData::den);
    }

    /// The next input: the view shows the members of each item.
    pub fn port(&mut self, v: ViewOf) -> (r: ValueRef)
        ensures
            r == ValueRef::Port(old(self).said().contract.inputs.len() as u64),
            final(self).ok() ==> old(self).ok() && v.ok() && final(self).said() == with_input(
                old(self).said(),
                v,
                None,
            ),
            final(self).ok() ==> v.fits(ViewPlace::Port),
    {
        self.input(v, None)
    }

    /// [`Builder::port`], which holds the values of input `mirror`, if one is named.
    pub(crate) fn input(&mut self, v: ViewOf, mirror: Option<u64>) -> (r: ValueRef)
        ensures
            r == ValueRef::Port(old(self).said().contract.inputs.len() as u64),
            final(self).ok() ==> old(self).ok() && v.ok() && final(self).said() == with_input(
                old(self).said(),
                v,
                opt_nat(mirror),
            ),
            final(self).ok() ==> v.fits(ViewPlace::Port),
    {
        proof {
            events_counted(self.contract);
        }
        let mut why: Option<WhyNot> = v.why_at(ViewPlace::Port);
        if crate::order::renewed(&self.contract.outputs, v.of.ix.0) {
            why =
            first(
                why,
                Some("a port shows a buffer behind the value that is put into it: say it above"),
            );
        }
        let members = number(&mut why, v.member_count());
        let at = self.contract.inputs.len() as u64;
        let view = v.data(false);
        let (_, pin, key) = v.parts();
        let one = PortData { view, members, zero: Vec::new(), mirror, pin };
        self.contract.inputs.push(one);
        if let Some(k) = key {
            self.keys.push((at, k));
        }
        self.keep(why);
        proof {
            reveal(ContractData::den);
            assert(one.den().zero =~= Seq::empty());
            assert(self.contract.den().inputs =~= old(self).contract.den().inputs.push(one.den()));
        }
        ValueRef::Port(at)
    }

    /// The next node: the operation `name` over the values `of`, with `len` elements an item.
    pub fn op<N: IntoNum>(
        &mut self,
        name: &'static str,
        words: Vec<Option<Num>>,
        of: Vec<ValueRef>,
        len: N,
    ) -> (r: ValueRef)
        ensures
            r == ValueRef::Node(old(self).said().contract.body.len() as u64),
            final(self).ok() ==> old(self).ok() && all_said(old(self).said().carries, of@),
            final(self).ok() ==> exists|at: nat, o: OpSaid, a: Affine|
                is_op(o, OpDoes::Compute, name, words@) && stands_for(len, a) && stands_at(
                    old(self).said().ops,
                    at,
                    o,
                ) && final(self).said() == #[trigger] with_node(old(self).said(), at, o, of@, a),
    {
        proof {
            events_counted(self.contract);
        }
        let ghost s = self.said();
        let mut why: Option<WhyNot> = None;
        let len = num_of(len);
        let said = match len.size() {
            Some(n) => Some(n as u64),
            None => None,
        };
        let len = number(&mut why, len);
        let args = operands(&mut why, &self.carries, &of);
        let one = operation(&mut why, OpDoes::Compute, name, words, said);
        let ghost asked = one;
        let near = twin_node(&self.contract.body, &args, &self.ops, &one);
        let op = place_of_op(&mut self.ops, one, near) as u64;
        let at = self.contract.body.len() as u64;
        let node = BodyNodeData { op, args, len };
        self.contract.body.push(node);
        self.keep(why);
        proof {
            reveal(ContractData::den);
            assert(self.contract.den().body =~= old(self).contract.den().body.push(node.den()));
            if self.ok() {
                let o = self.ops@[op as int];
                lemma_is_op(asked, o, OpDoes::Compute, name, words@);
                assert(self.said() == with_node(s, op as nat, o, of@, len.den()));
            }
        }
        ValueRef::Node(at)
    }

    /// The next node, whose value the next output holds: as many elements an item as the view has.
    pub fn op_into(
        &mut self,
        v: ViewOf,
        name: &'static str,
        words: Vec<Option<Num>>,
        of: Vec<ValueRef>,
    )
        ensures
            final(self).ok() ==> old(self).ok() && v.ok() && all_said(
                old(self).said().carries,
                of@,
            ),
            final(self).ok() ==> exists|at: nat, o: OpSaid, n: usize, a: Affine|
                is_op(o, OpDoes::Compute, name, words@) && v.has_elements(n)
                    && #[trigger] stands_for(n, a) && stands_at(old(self).said().ops, at, o)
                    && final(self).said() == gives_node(
                    #[trigger] with_node(old(self).said(), at, o, of@, a),
                    v,
                ),
    {
        let len = match v.elements() {
            Some(n) => n,
            None => {
                self.refuse("the output of an operation has a constant number of elements an item");
                0
            },
        };
        let value = self.op(name, words, of, len);
        proof {
            events_counted(old(self).contract);
        }
        self.gives(v, value);
    }

    /// The next output holds the value `of`.
    pub fn gives(&mut self, v: ViewOf, of: ValueRef)
        ensures
            final(self).ok() ==> old(self).ok() && v.ok() && is_said(old(self).said().carries, of),
            final(self).ok() ==> final(self).said() == with_output(old(self).said(), v, of, None),
    {
        self.output(v, of);
        self.copies.push(None);
    }

    /// The next output keeps the value `of`, which is that of the operation `name`: the contract
    /// computes no node of it.
    pub fn store(&mut self, v: ViewOf, name: &'static str, words: Vec<Option<Num>>, of: ValueRef)
        ensures
            final(self).ok() ==> old(self).ok() && v.ok() && is_said(old(self).said().carries, of),
            final(self).ok() ==> exists|at: nat, o: OpSaid|
                is_op(o, OpDoes::Store(1), name, words@) && stands_at(old(self).said().ops, at, o)
                    && final(self).said() == #[trigger] with_copy(old(self).said(), v, at, o, of),
    {
        self.copy(OpDoes::Store(1), v, name, words, of)
    }

    /// The next output is a copy of the value `of`, which is that of the operation `name`; `does`
    /// says what kind of copy.
    pub(crate) fn copy(
        &mut self,
        does: OpDoes,
        v: ViewOf,
        name: &'static str,
        words: Vec<Option<Num>>,
        of: ValueRef,
    )
        ensures
            final(self).ok() ==> old(self).ok() && v.ok() && is_said(old(self).said().carries, of),
            final(self).ok() ==> exists|at: nat, o: OpSaid|
                is_op(o, does, name, words@) && stands_at(old(self).said().ops, at, o)
                    && final(self).said() == #[trigger] with_copy(old(self).said(), v, at, o, of),
    {
        let ghost s = self.said();
        let len = match v.elements() {
            Some(n) => Some(n as u64),
            None => None,
        };
        self.output(v, of);
        let mut why: Option<WhyNot> = None;
        let one = operation(&mut why, does, name, words, len);
        let ghost asked = one;
        let near = twin_copy(&self.contract.outputs, &self.copies, &self.ops, &one);
        let at = place_of_op(&mut self.ops, one, near);
        self.keep(why);
        self.copies.push(Some(at as u64));
        proof {
            if self.ok() {
                lemma_is_op(asked, self.ops@[at as int], does, name, words@);
                assert(self.said() == with_copy(s, v, at as nat, self.ops@[at as int], of));
            }
        }
    }

    /// The next output holds the value `of`; whether it is a copy is not said yet.
    pub(crate) fn output(&mut self, v: ViewOf, of: ValueRef)
        ensures
            final(self).ok() ==> old(self).ok() && v.ok() && is_said(old(self).said().carries, of),
            final(self).ok() ==> ({
                let said = with_output(old(self).said(), v, of, None);
                final(self).said() == (Said { copies: old(self).said().copies, ..said })
            }),
            final(self).ok() ==> v.fits(ViewPlace::Output),
    {
        let mut why: Option<WhyNot> = v.why_at(ViewPlace::Output);
        let source = operand(&mut why, &self.carries, of);
        let view = v.data(true);
        let (live, pin, _) = v.parts();
        let one = OutputData { view, source, live, pin };
        self.contract.outputs.push(one);
        self.keep(why);
        proof {
            reveal(ContractData::den);
            assert(self.contract.den().outputs =~= old(self).contract.den().outputs.push(
                one.den(),
            ));
        }
    }

    /// The next operation is `name`, with these words.
    pub(crate) fn operation(
        &mut self,
        does: OpDoes,
        name: &'static str,
        words: Vec<Option<Num>>,
        len: Option<u64>,
    )
        ensures
            final(self).ok() ==> old(self).ok() && is_op(
                final(self).said().ops.last(),
                does,
                name,
                words@,
            ),
            final(self).said() == (Said {
                ops: old(self).said().ops.push(final(self).said().ops.last()),
                ..old(self).said()
            }),
            final(self).said().ops.last().len == len,
    {
        let mut why: Option<WhyNot> = None;
        let one = operation(&mut why, does, name, words, len);
        self.ops.push(one);
        self.keep(why);
    }

    /// The sum of `n`; its refusal is kept.
    pub(crate) fn number(&mut self, n: Num) -> (r: AffineData)
        ensures
            final(self).ok() ==> old(self).ok() && n.ok() && r.den() == n.sum(),
            final(self).said() == old(self).said(),
    {
        let mut why: Option<WhyNot> = None;
        let r = number(&mut why, n);
        self.keep(why);
        r
    }

    /// The words of the table `x` name the items of the contract.
    pub fn keyed(&mut self, x: Buf)
        ensures
            final(self).ok() ==> old(self).ok(),
            final(self).said() == (Said {
                keyed: old(self).said().keyed.push(x.ix),
                ..old(self).said()
            }),
    {
        self.keep(x.absent());
        self.keyed.push(x.ix);
    }

    /// A condition over constants holds; it leaves no fact.
    pub fn checks(&mut self, c: Cond)
        ensures
            final(self).said() == old(self).said(),
            final(self).ok() ==> old(self).ok() && forall|m: Mem, args: Args, pt: Point|
                c.holds(m, args, pt),
    {
        self.keep(c.why());
        if !c.is_true() {
            self.refuse("a condition of constants is false, or is none of constants");
        }
    }

    /// The contract, or why there is none.
    pub fn finish(self) -> (r: Result<BuiltContract, WhyNot>)
        ensures
            r matches Ok(k) ==> self.ok() && k.is(self.said()) && self.builds_told()
                && all_in_grids(self.said().contract, self.sizes_picked()) && mirrors_lie_apart(
                self.said().contract,
                self.said().gpu.of as int,
            ) && mirrors_are_that_alone(self.said().contract) && rows_kept_apart(
                self.said().contract,
                self.stores_said(),
                self.said().gpu.of as int,
            ) && tells_masked(self.said()),
            r matches Ok(k) ==> (k.together matches Some(gpus) ==> held_on_each(
                k.contract,
                k.buffers@,
                gpus,
                k.idle@,
            )),
            r matches Ok(k) ==> (as_declared(self.said().numbers) ==> said_once(
                k.contract,
                self.said().numbers,
                self.said().lives,
            )),
            r matches Ok(k) ==> crate::order::all_read_as(
                k.contract.events@,
                k.buffers@,
                self.said().gpu.of as int,
                k.idle@,
                if self.said().over {
                    None
                } else {
                    Some(self.said().gpu.this)
                },
            ),
            r matches Ok(k) ==> masks_ask_more(self.said().contract.inputs, self.said().masked),
            r matches Ok(k) ==> crate::order::flags_go_both_ways(
                k.contract.events@,
                k.buffers@,
                self.said().gpu.of as int,
                k.idle@,
                if self.said().over {
                    None
                } else {
                    Some(self.said().gpu.this)
                },
            ),
            r matches Ok(k) ==> self.found_right(k),
    {
        if let Some(why) = first(self.refused, self.unanswered()) {
            return Err(why);
        }
        if !self.items {
            return Err("nothing says how many items the contract has: `items![..]`");
        }
        if self.contract.events.len() == 0 {
            return Err("the contract has no launch");
        }
        if self.masks && self.masked.len() == 0 && !self.masked_none {
            return Err(
                "a build that masks is launched, and nothing says which cells it loads and masks: `masked![..]`",
            );
        }
        if let Some(why) = crate::checks::pools_too_far(
            &self.contract.events,
            &self.lives,
            &self.near,
        ) {
            return Err(why);
        }
        if let Some(why) = crate::checks::refuses(
            &self.contract,
            &self.buffers,
            self.gpu.of,
            self.once,
        ) {
            return Err(why);
        }
        if let Some(why) = first(
            refuses_sizes(&self.contract, &self.picked),
            refuses_mirrors(&self.contract, self.gpu.of),
        ) {
            return Err(why);
        }
        if let Some(why) = crate::carry::refuses(&self.contract) {
            return Err(why);
        }
        if let Some(why) = crate::order::refuses(
            &self.contract,
            &self.buffers,
            (
                self.gpu.of,
                if self.ranks.over {
                    None
                } else {
                    Some(self.gpu.this)
                },
            ),
            &self.ranks.idle,
            &self.once_facts,
            &self.asked.params,
        ) {
            return Err(why);
        }
        if self.ranks.over || self.ranks.idle.len() > 0 {
            if let Some(why) = crate::ranks::refuses(
                &self.contract,
                &self.buffers,
                self.gpu.of,
                &self.ranks.idle,
            ) {
                return Err(why);
            }
        }
        if let Some(why) = crate::rows_told::refuses(
            &self.contract,
            &self.stores,
            &self.lives,
            &self.rows_by,
        ) {
            return Err(why);
        }
        if let Some(why) = crate::shape::refuses(&self.contract, &self.ops) {
            return Err(why);
        }
        if let Some(why) = crate::used::refuses(&self.contract, &self.buffers, !self.ranks.over) {
            return Err(why);
        }
        if let Err(why) = crate::order::check_read(&self.contract.events, &self.contract.inputs) {
            return Err(why);
        }
        if let Some(why) = refuses_other_rows(&self.contract, &self.stores, self.gpu.of) {
            return Err(why);
        }
        if let Some(why) = crate::twice::refuses(&self.contract, &self.asked.params, &self.lives) {
            return Err(why);
        }
        if let Err(why) = crate::order::check_uses(
            &self.contract.events,
            &self.buffers,
            self.gpu.of,
            &self.ranks.idle,
            if self.ranks.over {
                None
            } else {
                Some(self.gpu.this)
            },
        ) {
            return Err(why);
        }
        if let Some(why) = crate::masks::refuses(&self.contract, &self.masked) {
            return Err(why);
        }
        if let Err(why) = crate::order::check_flags(
            &self.contract.events,
            &self.buffers,
            self.gpu.of,
            &self.ranks.idle,
            if self.ranks.over {
                None
            } else {
                Some(self.gpu.this)
            },
        ) {
            return Err(why);
        }
        let Builder {
            contract,
            builds,
            ops,
            copies,
            buffers,
            params,
            masked,
            places,
            keyed,
            once,
            keys,
            ranks,
            gpu,
            ..
        } = self;
        let together = if ranks.over {
            Some(gpu.of)
        } else {
            None
        };
        let k = BuiltContract {
            contract,
            builds,
            ops,
            copies,
            buffers,
            params,
            masked,
            places,
            keyed,
            once,
            keys,
            together,
            idle: ranks.idle,
        };
        proof {
            reveal(Builder::found_right);
        }
        Ok(k)
    }
}

impl BuiltContract {
    /// It is what was said.
    // verus-lint: allow(no-new-open-spec): what a word means, which a reader of a contract reads
    // verus-lint: allow(closed-by-default-owed): six equalities of fields, without a quantifier: the solver has nothing to look for in it
    pub open spec fn is(self, s: Said) -> bool {
        &&& self.contract.den() == s.contract
        &&& self.builds@ == s.builds
        &&& self.ops@ == s.ops
        &&& self.copies@ == s.copies
        &&& self.buffers@ == s.buffers
        &&& self.params@ == s.params
        &&& self.once == s.once
        &&& views_den(self.masked@) == s.masked
        &&& self.places@ == s.places
        &&& self.keyed@ == s.keyed
        &&& self.keys@ == s.keys
        &&& self.idle@ == s.idle
        &&& self.together == if s.over {
            Some(s.gpu.of)
        } else {
            None
        }
    }
}

} // verus!
