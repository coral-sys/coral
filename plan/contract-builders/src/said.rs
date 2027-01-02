//! What a text has said so far ([`Said`]), and what each word of [`crate::contract`] adds to it. A
//! reader of a contract believes this file: a word's `ensures` is one equality between what was
//! said before it and after it.
use crate::boxes::*;
use crate::buffer::*;
use crate::contract::*;
use crate::key::PortKey;
use crate::num::*;
#[cfg(verus_keep_ghost)]
use crate::table::{fits_map, MapElem};
use coral_plan_ir::data::OperandData;
use coral_plan_ir::ids::{BufferIx, ParamIx};
use coral_plan_ir::plugin::kernels::OwnReadWhy;
use coral_spec::execution::kernel_contract::*;
use coral_spec::execution::memory::View;
use coral_spec::execution::memory::*;
use coral_spec::model::graph::OpId;
use vstd::prelude::*;
use vstd::view::View as _;

verus! {

/// All that a text has said.
pub ghost struct Said {
    /// The core's contract.
    pub contract: KernelContract,
    /// The build of each launch.
    pub builds: Seq<&'static str>,
    /// The operations; a node of the contract names its own by its place here.
    pub ops: Seq<OpSaid>,
    /// For each output the operation whose value it keeps, if the contract computes no node of it.
    pub copies: Seq<Option<u64>>,
    /// The buffers.
    pub buffers: Seq<BufferSaid>,
    /// The names of the parameters.
    pub params: Seq<&'static str>,
    /// The caller's numbers, in the order of the parameters.
    pub numbers: Seq<ParamIx>,
    /// The names of the captured sizes.
    pub names: Seq<&'static str>,
    /// The caller's sizes, in the order of their names.
    pub sizes: Seq<usize>,
    /// The live counts.
    pub lives: Seq<LiveCount>,
    /// The GPU that it is for.
    pub gpu: OnGpu,
    /// The values that an item goes on from.
    pub carries: Seq<Operand>,
    /// How many launches, the first ones, run once in a step.
    pub once: nat,
    /// The cells that a launch loads and that count for nothing.
    pub masked: Seq<View>,
    /// The text says that there are none.
    pub none_masked: bool,
    /// The reads of its own scratch that the text names: the event, the view and the reason.
    pub own_reads: Seq<(nat, View, OwnReadWhy)>,
    /// The facts that a launch asks for the value alone: no address rests on one.
    pub for_value: Seq<MemAssert>,
    /// A launch is one of a build that masks: a block of it loads positions that it does not use.
    pub masks: bool,
    /// The inputs whose numbers place other rows.
    pub places: Seq<u64>,
    /// The tables that name the items.
    pub keyed: Seq<BufferIx>,
    /// The inputs with a key of their own.
    pub keys: Seq<(u64, PortKey)>,
    /// The buffers that are no value on a GPU, each by its place, with the GPU.
    pub idle: Seq<(u64, u64)>,
    /// All GPUs of `gpu` make the contract together.
    pub over: bool,
}

/// Nothing yet, for what the caller asked.
// verus-lint: allow(no-new-open-spec): what a word means, which a reader of a contract reads
// verus-lint: allow(closed-by-default-owed): every field empty: long by its fields alone, without a quantifier
pub open spec fn nothing_said(asked: AskedSizes, gpu: OnGpu) -> Said {
    Said {
        contract: KernelContract {
            events: Seq::empty(),
            items: constant(0),
            inputs: Seq::empty(),
            body: Seq::empty(),
            outputs: Seq::empty(),
        },
        builds: Seq::empty(),
        ops: Seq::empty(),
        copies: Seq::empty(),
        buffers: Seq::empty(),
        params: Seq::empty(),
        numbers: asked.params@,
        names: Seq::empty(),
        sizes: asked.sizes@,
        lives: Seq::empty(),
        gpu,
        carries: Seq::empty(),
        once: 0,
        masked: Seq::empty(),
        none_masked: false,
        own_reads: Seq::empty(),
        for_value: Seq::empty(),
        masks: false,
        places: Seq::empty(),
        keyed: Seq::empty(),
        keys: Seq::empty(),
        idle: Seq::empty(),
        over: false,
    }
}

/// `n` is the caller's next number.
// verus-lint: allow(no-new-open-spec): what a word means, which a reader of a contract reads
pub open spec fn is_number(n: LiveCount, s: Said) -> bool {
    s.params.len() < s.numbers.len() && n.param == s.numbers[s.params.len() as int]
}

/// `n` is the caller's size of the name `name`.
// verus-lint: allow(no-new-open-spec): what a word means, which a reader of a contract reads
#[verifier::opaque]
pub open spec fn is_size(n: usize, name: &'static str, s: Said) -> bool {
    exists|i: int|
        0 <= i < s.names.len() && i < s.sizes.len() && (#[trigger] s.names[i])@ == name@
            && s.sizes[i] == n
}

/// All launches so far.
// verus-lint: allow(no-new-open-spec): what a word means, which a reader of a contract reads
pub open spec fn every_launch(s: Said) -> Seq<LaunchRef> {
    Seq::new(s.contract.events.len(), |e: int| LaunchRef { event: e as usize })
}

/// The next output holds the value `of`.
// verus-lint: allow(no-new-open-spec): what a word means, which a reader of a contract reads
// verus-lint: allow(closed-by-default-owed): one more output, written out: long by its fields alone, without a quantifier
pub open spec fn with_output(s: Said, v: ViewOf, of: ValueRef, copy: Option<u64>) -> Said {
    let one = Output {
        view: v.view(true),
        source: operand_of(s.carries, of),
        live: v.lives(),
        pin: v.pins(),
    };
    Said {
        contract: KernelContract { outputs: s.contract.outputs.push(one), ..s.contract },
        copies: s.copies.push(copy),
        ..s
    }
}

/// The sum that is `n` everywhere.
// verus-lint: allow(no-new-open-spec): what a word means, which a reader of a contract reads
pub open spec fn constant(n: int) -> Affine {
    Affine {
        linear: Linear { constant: n, terms: Seq::empty(), stride_terms: Seq::empty() },
        words: Seq::empty(),
    }
}

/// The sum `a` is what `n` says.
// verus-lint: allow(no-new-open-spec): what a word means, which a reader of a contract reads
#[verifier::opaque]
pub open spec fn stands_for<N: IntoNum>(n: N, a: Affine) -> bool {
    n.fine() && forall|m: Mem, args: Args, pt: Point| #[trigger]
        eval_affine(m, args, pt, a) == n.val(m, args, pt)
}

/// Three sizes, 1 where the text says none.
// verus-lint: allow(no-new-open-spec): what a word means, which a reader of a contract reads
pub open spec fn three(all: Seq<Num>) -> Seq<Affine> {
    Seq::new(
        3,
        |i: int|
            if i < all.len() {
                all[i].sum()
            } else {
                constant(1)
            },
    )
}

/// The threads of a block, 1 for a call of a library.
// verus-lint: allow(no-new-open-spec): what a word means, which a reader of a contract reads
pub open spec fn block_of(build: LaunchBuild) -> Seq<Affine> {
    let (x, y, z) = match build.block {
        Some(b) => b,
        None => (1, 1, 1),
    };
    seq![constant(x as int), constant(y as int), constant(z as int)]
}

/// The core's views, in order.
// verus-lint: allow(no-new-open-spec): what a word means, which a reader of a contract reads
pub open spec fn cores(v: Seq<ViewOf>, written: bool) -> Seq<View> {
    v.map_values(|v: ViewOf| v.view(written))
}

/// The views that stand on the slots' lines, slot after slot.
// verus-lint: allow(no-new-open-spec): what a word means, which a reader of a contract reads
pub open spec fn views_beside(slots: Seq<NamedSlot>, written: bool) -> Seq<View>
    decreases slots.len(),
{
    if slots.len() == 0 {
        Seq::empty()
    } else {
        views_beside(slots.drop_last(), written) + slots.last().given().views(written)
    }
}

/// What the slot `name` gives to parameters of a build, each by its name: the fields of a struct
/// are parameters of their own.
// verus-lint: allow(no-new-open-spec): what a word means, which a reader of a contract reads
pub open spec fn words_of(name: Seq<char>, a: SlotArg) -> Seq<(Seq<char>, SlotArg)> {
    match a {
        SlotArg::Fields(all) => all@.map_values(|f: (String, SlotArg)| (name + "."@ + f.0@, f.1)),
        _ => seq![(name, a)],
    }
}

/// What the slots give, one after the other.
// verus-lint: allow(no-new-open-spec): what a word means, which a reader of a contract reads
pub open spec fn words_given(slots: Seq<NamedSlot>) -> Seq<(Seq<char>, SlotArg)>
    decreases slots.len(),
{
    if slots.len() == 0 {
        Seq::empty()
    } else {
        words_given(slots.drop_last()) + words_of(slots.last().name(), slots.last().given().arg())
    }
}

/// `x` is scratch without an element: a launch gets 0 for it, and does nothing there.
// verus-lint: allow(no-new-open-spec): what a word means, which a reader of a contract reads
pub open spec fn holds_nothing(x: Buf) -> bool {
    x.usage is Scratch && (x.rows.most_spec() == 0 || x.len == Some(0usize))
}

/// The view `v` of `x`; none where `x` holds nothing.
// verus-lint: allow(no-new-open-spec): what a word means, which a reader of a contract reads
pub open spec fn shown_of(x: Buf, v: ViewOf) -> Seq<ViewOf> {
    if holds_nothing(x) {
        Seq::empty()
    } else {
        seq![v]
    }
}

/// The words `all`, by the text of their names.
// verus-lint: allow(no-new-open-spec): what a word means, which a reader of a contract reads
pub open(crate) spec fn words_den(all: Seq<(String, SlotArg)>) -> Seq<(Seq<char>, SlotArg)> {
    all.map_values(|w: (String, SlotArg)| (w.0@, w.1))
}

/// Word `j` is the one of the name `name`.
// verus-lint: allow(no-new-open-spec): what a word means, which a reader of a contract reads
pub open spec fn is_word(all: Seq<(Seq<char>, SlotArg)>, name: Seq<char>, j: int) -> bool {
    0 <= j < all.len() && all[j].0 == name
}

/// The word of the name `name`; there is no second one.
// verus-lint: allow(no-new-open-spec): what a word means, which a reader of a contract reads
pub open spec fn the_word(all: Seq<(Seq<char>, SlotArg)>, name: Seq<char>) -> int {
    choose|j: int| is_word(all, name, j)
}

/// What the parameter `p` of a build gets: the word of its name, 0 if it takes nothing.
// verus-lint: allow(no-new-open-spec): what a word means, which a reader of a contract reads
pub open spec fn given_to(all: Seq<(Seq<char>, SlotArg)>, p: BuildParam) -> ArgSlot {
    if p.takes is Null {
        ArgSlot::Null
    } else {
        all[the_word(all, p.name@)].1.core(p.takes)
    }
}

/// One word has the name of `p`, and it suits `p`; none has it if `p` takes nothing.
// verus-lint: allow(no-new-open-spec): what a word means, which a reader of a contract reads
#[verifier::opaque]
pub open spec fn is_given(all: Seq<(Seq<char>, SlotArg)>, p: BuildParam) -> bool {
    if p.takes is Null {
        forall|j: int| !is_word(all, p.name@, j)
    } else {
        let k = the_word(all, p.name@);
        suits(all[k].1, p) && forall|j: int| #[trigger] is_word(all, p.name@, j) <==> j == k
    }
}

/// A parameter of `build` has the name `name`.
// verus-lint: allow(no-new-open-spec): what a word means, which a reader of a contract reads
#[verifier::opaque]
pub open spec fn names_a_param(name: Seq<char>, build: LaunchBuild) -> bool {
    exists|i: int| 0 <= i < build.params@.len() && (#[trigger] build.params@[i]).name@ == name
}

/// Each parameter is given what it takes, once, and nothing else is given.
// verus-lint: allow(no-new-open-spec): what a word means, which a reader of a contract reads
#[verifier::opaque]
pub open spec fn all_given(all: Seq<(Seq<char>, SlotArg)>, build: LaunchBuild) -> bool {
    &&& forall|i: int| 0 <= i < build.params@.len() ==> is_given(all, #[trigger] build.params@[i])
    &&& forall|j: int| 0 <= j < all.len() ==> names_a_param(#[trigger] all[j].0, build)
}

/// `n` is a constant that fits `p`: 0 or more, a multiple of what the build takes it for, and no
/// more than the most.
// verus-lint: allow(no-new-open-spec): what a word means, which a reader of a contract reads
#[verifier::opaque]
pub open spec fn fits(n: Num, p: BuildParam) -> bool {
    exists|k: int| #[trigger]
        always(n, k) && 0 <= k && p.multiple_of > 0 && k % (p.multiple_of as int) == 0 && (
        p.takes matches ParamTakes::Number { most, .. } ==> k <= most)
}

/// The numbers `all` are the constants `n`.
// verus-lint: allow(no-new-open-spec): what a word means, which a reader of a contract reads
#[verifier::opaque]
pub open spec fn are_sizes(all: Seq<Num>, n: Seq<usize>) -> bool {
    n.len() == all.len() && forall|i: int|
        0 <= i < all.len() ==> always(#[trigger] all[i], n[i] as int)
}

/// The word `a` is of the kind that `p` takes, and fits it.
// verus-lint: allow(no-new-open-spec): what a word means, which a reader of a contract reads
#[verifier::opaque]
pub open spec fn suits(a: SlotArg, p: BuildParam) -> bool {
    match (a, p.takes) {
        (SlotArg::Pointer(x, n), ParamTakes::Pointer(to)) => fits(n, p) && (to matches Some(codec)
            ==> codec == x.format.codec),
        (SlotArg::As(x, n), ParamTakes::Pointer(to)) => fits(n, p) && to == Some(x.format.codec),
        (SlotArg::Map(x, n, sizes), ParamTakes::Map(own, fixed)) => fits(n, p) && (
        x.format.elem matches Some(elem) && exists|n: Seq<usize>| #[trigger]
            are_sizes(sizes@, n) && fits_map(own, fixed@, elem, n)),
        (SlotArg::Null, ParamTakes::Pointer(_) | ParamTakes::Map(..)) => true,
        (SlotArg::Number(n), ParamTakes::Number { .. }) => fits(n, p),
        (SlotArg::Bits(_, given), ParamTakes::Bits(width)) => given == width,
        _ => false,
    }
}

/// The bytes of a buffer of rows, up to the end of its last one.
// verus-lint: allow(no-new-open-spec): what a word means, which a reader of a contract reads
pub open spec fn bytes_of(x: Buf) -> int {
    let row = match x.len {
        Some(n) => n as int,
        None => 1,
    };
    let all = if x.rows.most_spec() == 0 {
        0
    } else {
        x.stride * (x.rows.most_spec() - 1) + row
    };
    (x.format.bits / 8) * all
}

/// No view was refused.
// verus-lint: allow(no-new-open-spec): what a word means, which a reader of a contract reads
#[verifier::opaque]
pub open spec fn all_fine(v: Seq<ViewOf>) -> bool {
    forall|i: int| 0 <= i < v.len() ==> (#[trigger] v[i]).ok()
}

/// The operands that a list denotes.
// verus-lint: allow(no-new-open-spec): what a word means, which a reader of a contract reads
pub open(crate) spec fn operands_den(all: Seq<OperandData>) -> Seq<Operand> {
    all.map_values(|o: OperandData| o.den())
}

/// The value `v` as an operand; `carries` are the values that an item goes on from.
// verus-lint: allow(no-new-open-spec): what a word means, which a reader of a contract reads
pub open spec fn operand_of(carries: Seq<Operand>, v: ValueRef) -> Operand {
    match v {
        ValueRef::Port(n) => Operand::Input(n as nat),
        ValueRef::Node(n) => Operand::Body(n as nat),
        ValueRef::Carried(n) => carries[n as int],
        ValueRef::Refused => Operand::Input(0),
    }
}

/// `v` was not refused.
// verus-lint: allow(no-new-open-spec): what a word means, which a reader of a contract reads
pub open spec fn is_said(carries: Seq<Operand>, v: ValueRef) -> bool {
    match v {
        ValueRef::Carried(n) => n < carries.len(),
        ValueRef::Refused => false,
        _ => true,
    }
}

/// The values `of` as operands.
// verus-lint: allow(no-new-open-spec): what a word means, which a reader of a contract reads
pub open spec fn operands_of(carries: Seq<Operand>, of: Seq<ValueRef>) -> Seq<Operand> {
    of.map_values(|v: ValueRef| operand_of(carries, v))
}

/// No value was refused.
// verus-lint: allow(no-new-open-spec): what a word means, which a reader of a contract reads
#[verifier::opaque]
pub open spec fn all_said(carries: Seq<Operand>, of: Seq<ValueRef>) -> bool {
    forall|i: int| 0 <= i < of.len() ==> is_said(carries, #[trigger] of[i])
}

/// The input that `v` shows.
// verus-lint: allow(no-new-open-spec): what a word means, which a reader of a contract reads
pub open spec fn port_of(v: ViewOf) -> Port {
    Port {
        view: v.view(false),
        members: v.count(),
        zero: Seq::empty(),
        mirror: None,
        pin: v.pins(),
    }
}

/// One more event, whose launch is one of `build`.
// verus-lint: allow(no-new-open-spec): what a word means, which a reader of a contract reads
pub open spec fn launched(s: Said, e: AtomicEvent, build: LaunchBuild) -> Said {
    Said {
        contract: KernelContract { events: s.contract.events.push(e), ..s.contract },
        builds: s.builds.push(build.entry),
        masks: s.masks || build.masks,
        ..s
    }
}

/// Where a build that masks is launched, the text says which cells it masks, or that there are
/// none.
// verus-lint: allow(no-new-open-spec): what a word means, which a reader of a contract reads
pub open spec fn tells_masked(s: Said) -> bool {
    s.masks ==> s.masked.len() > 0 || s.none_masked
}

/// The next input shows `v`; with `mirror`, it holds the values of that input, on another GPU.
// verus-lint: allow(no-new-open-spec): what a word means, which a reader of a contract reads
pub open spec fn with_input(s: Said, v: ViewOf, mirror: Option<nat>) -> Said {
    let one = Port { mirror, ..port_of(v) };
    let keys = match v.port_key() {
        Some(k) => s.keys.push((s.contract.inputs.len() as u64, k)),
        None => s.keys,
    };
    Said {
        contract: KernelContract { inputs: s.contract.inputs.push(one), ..s.contract },
        keys,
        ..s
    }
}

/// Those of the first `n` inputs whose elements lie in the buffer `x`.
// verus-lint: allow(no-new-open-spec): what a word means, which a reader of a contract reads
// verus-lint: allow(closed-by-default-owed): a walk over the list of inputs, one at a time, without a quantifier
pub open spec fn inputs_in(inputs: Seq<Port>, x: Buf, n: nat) -> Seq<u64>
    decreases n,
{
    if n == 0 {
        Seq::empty()
    } else {
        let before = inputs_in(inputs, x, (n - 1) as nat);
        let cells = inputs[n - 1].view.cells;
        if cells.len() > 0 && cells[0].buffer.0 == x.ix.0 {
            before.push((n - 1) as u64)
        } else {
            before
        }
    }
}

/// `o` is operation `at` of the contract: the one that it has there, or the next.
// verus-lint: allow(no-new-open-spec): what a word means, which a reader of a contract reads
pub open spec fn stands_at(ops: Seq<OpSaid>, at: nat, o: OpSaid) -> bool {
    at == ops.len() || at < ops.len() && ops[at as int] == o
}

/// The operations with `o` at `at`: one that stands there is not said twice.
// verus-lint: allow(no-new-open-spec): what a word means, which a reader of a contract reads
pub open spec fn with_op(ops: Seq<OpSaid>, at: nat, o: OpSaid) -> Seq<OpSaid> {
    if at < ops.len() {
        ops
    } else {
        ops.push(o)
    }
}

/// The next node is the operation `o`, number `at`, over `of`, with `len` elements an item.
// verus-lint: allow(no-new-open-spec): what a word means, which a reader of a contract reads
pub open spec fn with_node(s: Said, at: nat, o: OpSaid, of: Seq<ValueRef>, len: Affine) -> Said {
    let one = BodyNode { op: OpId(at), args: operands_of(s.carries, of), len };
    Said {
        contract: KernelContract { body: s.contract.body.push(one), ..s.contract },
        ops: with_op(s.ops, at, o),
        ..s
    }
}

/// The next output holds the value of the last node.
// verus-lint: allow(no-new-open-spec): what a word means, which a reader of a contract reads
pub open spec fn gives_node(s: Said, v: ViewOf) -> Said {
    with_output(s, v, ValueRef::Node((s.contract.body.len() - 1) as u64), None)
}

/// One more value that an item goes on from: that of the next node in the item before where `cont`
/// is 0 or more, else the input `init`.
// verus-lint: allow(no-new-open-spec): what a word means, which a reader of a contract reads
pub open spec fn with_carried(s: Said, init: u64, cont: Affine) -> Said {
    let body = s.contract.body.len();
    Said { carries: s.carries.push(Operand::Carry { init: init as nat, body, cont }), ..s }
}

/// The next output keeps `of`, the value of the operation `o`, number `at`, of which there is no
/// node.
// verus-lint: allow(no-new-open-spec): what a word means, which a reader of a contract reads
pub open spec fn with_copy(s: Said, v: ViewOf, at: nat, o: OpSaid, of: ValueRef) -> Said {
    Said { ops: with_op(s.ops, at, o), ..with_output(s, v, of, Some(at as u64)) }
}

/// `k` is `a + b`.
// verus-lint: allow(no-new-open-spec): what a word means, which a reader of a contract reads
#[verifier::opaque]
pub open spec fn is_sum<N: IntoNum>(a: Num, b: N, k: Num) -> bool {
    a.ok() && b.fine() && forall|m: Mem, args: Args, pt: Point| #[trigger]
        k.says(m, args, pt) == plus(a.says(m, args, pt), b.val(m, args, pt))
}

/// Each of the first `n` live counts lies between its least and its captured size.
// verus-lint: allow(no-new-open-spec): what a word means, which a reader of a contract reads
#[verifier::opaque]
pub open spec fn in_first_ranges(
    lives: Seq<LiveCount>,
    n: int,
    m: Mem,
    args: Args,
    pt: Point,
) -> bool {
    forall|k: int| 0 <= k < n ==> in_range(#[trigger] lives[k], m, args, pt)
}

/// `b` is the pointer `a`, `n` bytes further on, with the same views.
// verus-lint: allow(no-new-open-spec): what a word means, which a reader of a contract reads
pub open spec fn is_further<N: IntoNum>(a: SlotGiven, n: N, b: SlotGiven) -> bool {
    &&& b.views(false) == a.views(false)
    &&& b.views(true) == a.views(true)
    &&& match (a.arg(), b.arg()) {
        (SlotArg::Pointer(x, m), SlotArg::Pointer(y, k))
        | (SlotArg::As(x, m), SlotArg::As(y, k)) => x == y && is_sum(m, n, k),
        _ => false,
    }
}

/// A tensor map may read `x`, whose format is one that the buffer does not have: a page of a pool
/// has cells of several formats, and a map makes tf32 of f32 as it loads it (`is_as` says that it
/// is f32).
// verus-lint: allow(no-new-open-spec): what a word means, which a reader of a contract reads
pub open spec fn is_mapped_as(x: Buf) -> bool {
    x.usage is Pool || x.format.elem == Some(MapElem::Tf32)
}

/// `b` is the pointer `a` as a tensor map of these sizes, with the same views.
// verus-lint: allow(no-new-open-spec): what a word means, which a reader of a contract reads
pub open spec fn is_map(a: SlotGiven, sizes: Vec<Num>, b: SlotGiven) -> bool {
    &&& b.views(false) == a.views(false)
    &&& b.views(true) == a.views(true)
    &&& match a.arg() {
        SlotArg::Pointer(x, m) => b.arg() == SlotArg::Map(x, m, sizes),
        SlotArg::As(x, m) => is_mapped_as(x) && b.arg() == SlotArg::Map(x, m, sizes),
        SlotArg::Null => b.arg() == SlotArg::Null,
        _ => false,
    }
}

/// `c` holds where the word `x` is 1 or more.
// verus-lint: allow(no-new-open-spec): what a word means, which a reader of a contract reads
#[verifier::opaque]
pub open spec fn is_there<X: IntoNum>(c: Cond, x: X) -> bool {
    forall|m: Mem, args: Args, pt: Point| #[trigger]
        c.holds(m, args, pt) == (x.val(m, args, pt) matches Some(k) && 1 <= k)
}

/// `n` lies between its least and its captured size.
// verus-lint: allow(no-new-open-spec): what a word means, which a reader of a contract reads
pub open spec fn in_range(n: LiveCount, m: Mem, args: Args, pt: Point) -> bool {
    n.val(m, args, pt) matches Some(x) && n.least <= x <= n.size
}

/// The facts `f` say that each live count is in its range.
// verus-lint: allow(no-new-open-spec): what a word means, which a reader of a contract reads
#[verifier::opaque]
pub open spec fn in_ranges(lives: Seq<LiveCount>, f: Seq<MemAssert>) -> bool {
    exists|c: Cond|
        f == #[trigger] c.says() && c.guards().len() == 0 && forall|m: Mem, args: Args, pt: Point|
         #[trigger]
            c.holds(m, args, pt) == in_first_ranges(lives, lives.len() as int, m, args, pt)
}

/// The event waits for the events `p`.
// verus-lint: allow(no-new-open-spec): what a word means, which a reader of a contract reads
pub open spec fn waits(p: Seq<EventId>) -> spec_fn(AtomicEvent) -> AtomicEvent {
    |e: AtomicEvent| AtomicEvent { preds: p, ..e }
}

/// `x` is one of the launches `l`, or one that these wait for.
// verus-lint: allow(no-new-open-spec): what a word means, which a reader of a contract reads
#[verifier::opaque]
pub open spec fn is_behind(s: Said, l: Seq<LaunchRef>, x: EventId) -> bool {
    exists|k: int|
        0 <= k < l.len() && ((#[trigger] l[k]).event == x.0
            || s.contract.events[l[k].event as int].preds.contains(x))
}

/// `p` is what `l` waited for, then the launches `before` and none but these and what they wait
/// for.
// verus-lint: allow(no-new-open-spec): what a word means, which a reader of a contract reads
#[verifier::opaque]
pub open spec fn is_wait(s: Said, l: LaunchRef, before: Seq<LaunchRef>, p: Seq<EventId>) -> bool {
    let old = s.contract.events[l.event as int].preds;
    &&& old.is_prefix_of(p)
    &&& forall|k: int|
        0 <= k < before.len() ==> p.contains(EventId((#[trigger] before[k]).event as nat))
    &&& forall|j: int| old.len() <= j < p.len() ==> is_behind(s, before, #[trigger] p[j])
}

/// The event of one launch of `build`: each parameter gets what its slot gives, and the views on
/// the slots' lines are read and written.
// verus-lint: allow(no-new-open-spec): what a word means, which a reader of a contract reads
// verus-lint: allow(closed-by-default-owed): one event written out: long by its fields alone, without a quantifier
pub open spec fn event_of(
    gpu: OnGpu,
    grid: Seq<Num>,
    build: LaunchBuild,
    slots: Seq<NamedSlot>,
) -> AtomicEvent {
    AtomicEvent {
        launches: seq![
            Launch {
                kernel: KernelId(0),
                rank: RankId(gpu.this as nat),
                device: DeviceId(0),
                digest: Seq::empty(),
                grid: three(grid),
                block: block_of(build),
                peer: None,
                slots: build.params@.map_values(|p: BuildParam| given_to(words_given(slots), p)),
                comm: None,
            },
        ],
        preds: Seq::empty(),
        reads: views_beside(slots, false),
        writes: views_beside(slots, true),
        int_pre: Seq::empty(),
        int_post: Seq::empty(),
    }
}

/// `f` is done to the events of the launches `l`, and to nothing else.
// verus-lint: allow(no-new-open-spec): what a word means, which a reader of a contract reads
#[verifier::opaque]
pub open spec fn at(s: Said, l: Seq<LaunchRef>, f: spec_fn(AtomicEvent) -> AtomicEvent) -> Said {
    let events = Seq::new(
        s.contract.events.len(),
        |e: int|
            if exists|i: int| 0 <= i < l.len() && (#[trigger] l[i]).event == e {
                f(s.contract.events[e])
            } else {
                s.contract.events[e]
            },
    );
    Said { contract: KernelContract { events, ..s.contract }, ..s }
}

/// The event also reads, or writes, the views `v`.
// verus-lint: allow(no-new-open-spec): what a word means, which a reader of a contract reads
pub open spec fn more_views(v: Seq<View>, written: bool) -> spec_fn(AtomicEvent) -> AtomicEvent {
    |e: AtomicEvent|
        if written {
            AtomicEvent { writes: e.writes + v, ..e }
        } else {
            AtomicEvent { reads: e.reads + v, ..e }
        }
}

/// The event also asks for the facts `f`, or leaves them.
// verus-lint: allow(no-new-open-spec): what a word means, which a reader of a contract reads
pub open spec fn more_facts(f: Seq<MemAssert>, left: bool) -> spec_fn(AtomicEvent) -> AtomicEvent {
    |e: AtomicEvent|
        if left {
            AtomicEvent { int_post: e.int_post + f, ..e }
        } else {
            AtomicEvent { int_pre: e.int_pre + f, ..e }
        }
}

/// `o` is the operation `name` with these words, whose value `does` says.
// verus-lint: allow(no-new-open-spec): what a word means, which a reader of a contract reads
#[verifier::opaque]
pub open spec fn is_op(
    o: OpSaid,
    does: OpDoes,
    name: &'static str,
    words: Seq<Option<Num>>,
) -> bool {
    &&& o.does == does
    &&& o.name@ == name@
    &&& o.words@.len() == words.len()
    &&& forall|i: int|
        0 <= i < words.len() ==> match #[trigger] words[i] {
            Some(n) => o.words@[i] matches Some(k) && n.ok() && always(n, k as int),
            None => o.words@[i] is None,
        }
}

} // verus!
