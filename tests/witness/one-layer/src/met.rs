//! **A result that somebody writes down meets its contract** (`lemma_met`): from any memory that
//! has the bytes `g` on the contract's devices. The result is one event. It loads all that the
//! contract reads, stores for each computed element some bytes that mean the value, and for each
//! copied one the bytes that it copies (`wants_right`).
use super::bytes::*;
use super::frame::*;
use super::rows::*;
#[cfg(verus_keep_ghost)]
pub use coral_runtime_session::execution_state::serial::can::{idle, unit_from};
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::memory::frame_proof::lemma_read_agree;
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::kernel_contract::lemma_last_is_reader;
use coral_spec::execution::memory::View;
use coral_spec::execution::memory::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::apply;
use coral_spec::model::eval::*;
use vstd::prelude::*;
use vstd::view::View as _;

verus! {

// ---------------------------------------------------------------- The form of the contract
/// The operand is a port, or a body value before `b`.
pub open spec fn plain_operand(k: KernelContract, o: Operand, b: int) -> bool {
    match o {
        Operand::Input(p) => p < k.inputs.len(),
        Operand::Body(c) => c < b,
        Operand::Carry { .. } | Operand::Extended { .. } => false,
    }
}

/// The operand is a plain one; or it goes on: the members of a port, and after them the values that
/// an operator before `b` made for the items up to this one.
pub open spec fn body_operand(k: KernelContract, o: Operand, b: int) -> bool {
    ||| plain_operand(k, o, b)
    ||| o matches Operand::Extended { init, body, own, .. } && init < k.inputs.len() && body < b
        && own == up_to_reader()
}

/// The operand goes on.
pub open spec fn goes_on(o: Operand) -> bool {
    o is Extended
}

/// No operand of the contract goes on.
#[verifier::opaque]
pub open spec fn plain_args(k: KernelContract) -> bool {
    forall|b: int, a: int|
        0 <= b < k.body.len() && 0 <= a < k.body[b].args.len() ==> !goes_on(
            #[trigger] k.body[b].args[a],
        )
}

/// How many tensors operand `o` of item `i` has, if it goes on.
pub open spec fn others_count(k: KernelContract, args: Args, g: Mem, i: int, o: Operand) -> Option<
    int,
> {
    match o {
        Operand::Extended { init, count, .. } => carry_eval(g, args, k, init, count, i),
        _ => None,
    }
}

/// How many tensors an operand has that goes on is a number for each item, 0 or more. It is so
/// wherever the unit is bound to the graph as a run asks it, `binding_ok`
/// (`others_there::lemma_others_there`).
#[verifier::opaque]
pub open spec fn others_defined(k: KernelContract, args: Args, g: Mem) -> bool {
    forall|i: int, b: int, a: int|
        0 <= i < item_count(g, args, k) && 0 <= b < k.body.len() && 0 <= a < k.body[b].args.len()
            && goes_on(k.body[b].args[a]) ==> (#[trigger] others_count(
            k,
            args,
            g,
            i,
            k.body[b].args[a],
        ) matches Some(n) && n >= 0)
}

/// A contract without such an operand has it so.
pub proof fn lemma_plain_defined(k: KernelContract, args: Args, g: Mem)
    requires
        plain_args(k),
    ensures
        others_defined(k, args, g),
{
    reveal(plain_args);
    reveal(others_defined);
}

/// Where what is written down for each output goes: the output's own places, or all the rows that
/// the event writes (`all_rows`).
pub open spec fn out_views(k: KernelContract) -> Seq<View> {
    match all_rows(k) {
        Some(w) => seq![w],
        None => k.outputs.map_values(|o: Output| o.view),
    }
}

/// Such a place is plain, and has the output's cell.
pub proof fn lemma_out_view(k: KernelContract, o: int)
    requires
        formed(k) && 0 <= o < k.outputs.len(),
    ensures
        out_views(k).len() == k.outputs.len() && plain(out_views(k)[o]) && plain(k.outputs[o].view),
        out_views(k)[o].cells == k.outputs[o].view.cells,
        all_rows(k) is None ==> out_views(k)[o] == k.outputs[o].view,
        all_rows(k) matches Some(w) ==> o == 0 && out_views(k)[o] == w && word_rows(w) && word_rows(
            k.outputs[o].view,
        ),
{
    reveal(formed);
}

/// A port from which bytes are copied into view `v`: one cell of the same format for each element,
/// and no point is zero without a read.
pub open spec fn copied_from(p: Port, v: View) -> bool {
    &&& p.zero.len() == 0 && plain_read(p.view)
    &&& p.view.codec == v.codec && p.view.cells[0].dtype == v.cells[0].dtype
}

/// Each element that is read is one cell, and no part of a byte.
pub open spec fn plain_read(v: View) -> bool {
    &&& v.cells.len() == 1
    &&& v.lane.constant == 0 && v.lane.terms.len() == 0 && v.lane.stride_terms.len() == 0
}

/// **The contract has a form for which results can be written down**: no event before the last
/// leaves an integer fact; each output is stored as `plain` says, and one that hands a port on does
/// so in the port's own format; and no value goes on from the item before.
#[verifier::opaque]
pub open spec fn formed(k: KernelContract) -> bool {
    &&& k.events.len() >= 1 && rows_formed(k)
    &&& forall|j: int| 0 <= j < k.events.len() - 1 ==> (#[trigger] k.events[j]).int_post.len() == 0
    &&& forall|o: int|
        0 <= o < k.outputs.len() ==> {
            let x = #[trigger] k.outputs[o];
            &&& plain(x.view)
            &&& plain_operand(k, x.source, k.body.len() as int)
            &&& x.source matches Operand::Input(p) ==> copied_from(k.inputs[p as int], x.view)
        }
    &&& forall|b: int, a: int|
        0 <= b < k.body.len() && 0 <= a < k.body[b].args.len() ==> body_operand(
            k,
            #[trigger] k.body[b].args[a],
            b,
        )
}

/// **A contract that computes stores its operators' values alone**: no output hands a port on. Then
/// each number that it stores is one, whatever its inputs held; of a port handed on that holds only
/// where the port's numbers are numbers.
pub open spec fn stores_own(k: KernelContract) -> bool {
    k.body.len() > 0 ==> forall|o: int|
        0 <= o < k.outputs.len() ==> !((#[trigger] k.outputs[o]).source is Input)
}

/// All that the contract reads is on the devices `near`, and so is all that says where its bytes
/// are. What it writes may be elsewhere: a copy to the host writes there.
#[verifier::opaque]
pub open spec fn contract_on(args: Args, near: ISet<DeviceId>, k: KernelContract) -> bool {
    &&& forall|p: int| 0 <= p < k.inputs.len() ==> port_on(args, near, #[trigger] k.inputs[p])
    &&& forall|o: int|
        0 <= o < k.outputs.len() ==> view_found_on(args, near, (#[trigger] k.outputs[o]).view)
    &&& forall|r: int|
        0 <= r < k.events.last().reads.len() ==> view_found_on(
            args,
            near,
            #[trigger] k.events.last().reads[r],
        )
    &&& forall|r: int|
        0 <= r < k.events.last().writes.len() ==> view_found_on(
            args,
            near,
            #[trigger] k.events.last().writes[r],
        )
    &&& affine_on(args, near, k.items)
    &&& forall|b: int, a: int|
        0 <= b < k.body.len() && 0 <= a < k.body[b].args.len() ==> (
        #[trigger] k.body[b].args[a] matches Operand::Extended { init, count, .. } ==> term_on(
            args,
            near,
            k.inputs[init as int].pin,
            count,
        ))
    &&& forall|b: int| 0 <= b < k.body.len() ==> affine_on(args, near, (#[trigger] k.body[b]).len)
}

/// Point `pt` of output `x` is an element of the value that the output stores.
pub open spec fn point_fits(k: KernelContract, args: Args, g: Mem, x: Output, pt: Point) -> bool {
    &&& pt.len() >= 3 && 0 <= pt[0] < item_count(g, args, k)
    &&& match x.source {
        Operand::Input(p) => 0 <= pt[1] < member_count(g, args, k.inputs[p as int], pt[0]) && 0
            <= pt[2] < member_len(args, k.inputs[p as int].view, pt[0], pt[1]),
        Operand::Body(b) => pt[1] == 0 && 0 <= pt[2] && (body_len(
            g,
            args,
            k,
            pt[0],
            b as int,
        ) matches Some(n) && pt[2] < n),
        Operand::Carry { .. } | Operand::Extended { .. } => false,
    }
}

/// Every byte of the outputs is one that the contract's last event may write.
pub open spec fn outputs_written(k: KernelContract, args: Args, g: Mem) -> bool {
    all_bytes(g, args, out_views(k)).subset_of(views_write_bytes(g, args, k.events.last().writes))
}

/// The facts of every event hold at the start.
pub open spec fn facts_there(k: KernelContract, args: Args, g: Mem) -> bool {
    forall|j: int| 0 <= j < k.events.len() ==> ints_hold((#[trigger] k.events[j]).int_pre, g, args)
}

/// **Where the unit starts**: its outputs lie apart and where its event may write, and each of
/// their points is an element of what they store.
#[verifier::opaque]
pub open spec fn starts_right(k: KernelContract, args: Args, g: Mem) -> bool {
    &&& apart(g, args, out_views(k)) && outputs_written(k, args, g) && rows_there(k, args)
    &&& forall|o: int, pt: Point|
        0 <= o < k.outputs.len() && #[trigger] point_ok(g, args, k.outputs[o].view, pt)
            ==> point_fits(k, args, g, k.outputs[o], pt)
}

// ---------------------------------------------------------------- The bytes of a value
/// The bytes `b` mean the number `x` in format `c`.
// verus-lint: allow(bytes): what a cell holds, which a result that is written down has to name byte by byte
pub open spec fn means(cx: CodecEnv, c: CodecId, b: Seq<u8>, x: real) -> bool {
    (cx.decode)(c, 0, seq![b]) == Scalar::Finite(x)
}

/// Some `width` bytes mean `x`.
pub open spec fn can_mean(cx: CodecEnv, c: CodecId, width: nat, x: real) -> bool {
    exists|b: Seq<u8>| b.len() == width && #[trigger] means(cx, c, b, x)
}

/// `n` bytes 0.
// verus-lint: allow(bytes): what a cell holds, which a result that is written down has to name byte by byte
pub open spec fn no_bytes(n: nat) -> Seq<u8> {
    Seq::new(n, |i: int| 0u8)
}

/// The bytes that port `p` holds at element (i, j, e), if it holds as many as `width`.
// verus-lint: allow(bytes): what a cell holds, which a result that is written down has to name byte by byte
pub open spec fn read_there(g: Mem, args: Args, p: Port, pt: Point, width: nat) -> Seq<u8> {
    match elem_point(g, args, p.view, pt[0], pt[1], pt[2]) {
        Some(q) => match cell_value(g, args, q, p.view.cells[0]) {
            Some(b) => if b.len() == width {
                b
            } else {
                no_bytes(width)
            },
            None => no_bytes(width),
        },
        None => no_bytes(width),
    }
}

/// The value of an operator's element, 0 where there is none.
pub open spec fn elem_of(vals: IMap<(int, int), Tensor>, i: int, b: int, e: int) -> real {
    if vals.contains_key((i, b)) && 0 <= e < vals[(i, b)].len() {
        vals[(i, b)][e]
    } else {
        0real
    }
}

/// **The bytes `want` are ones for these values**, at each point of each output: as many as an
/// element has; the bytes that a copy reads; and for an element that an operator computes some that
/// mean the value where there are any, and in any case a number where some bytes mean 0.
#[verifier::opaque]
pub open spec fn wants_right(
    cx: CodecEnv,
    k: KernelContract,
    args: Args,
    g: Mem,
    vals: IMap<(int, int), Tensor>,
    want: Wants,
) -> bool {
    forall|o: int, pt: Point|
        0 <= o < k.outputs.len() ==> {
            let (x, w, b) = (
                k.outputs[o],
                k.outputs[o].view.cells[0].dtype.width,
                #[trigger] want(o, pt),
            );
            &&& b.len() == w
            &&& match x.source {
                Operand::Input(p) => b == read_there(g, args, k.inputs[p as int], pt, w),
                Operand::Body(c) => {
                    let e = elem_of(vals, pt[0], c as int, pt[2]);
                    &&& can_mean(cx, x.view.codec, w, e) ==> means(cx, x.view.codec, b, e)
                    &&& can_mean(cx, x.view.codec, w, 0real) ==> (cx.decode)(
                        x.view.codec,
                        0,
                        seq![b],
                    ) is Finite
                },
                Operand::Carry { .. } | Operand::Extended { .. } => true,
            }
        }
}

/// There are such bytes.
proof fn lemma_wants(
    cx: CodecEnv,
    k: KernelContract,
    args: Args,
    g: Mem,
    vals: IMap<(int, int), Tensor>,
) -> (want: Wants)
    requires
        formed(k),
    ensures
        wants_right(cx, k, args, g, vals, want) && fits(out_views(k), want),
{
    let some = |c: CodecId, w: nat, x: real|
        choose|b: Seq<u8>| b.len() == w && #[trigger] means(cx, c, b, x);
    let want = |o: int, pt: Point|
        {
            let (x, w) = (k.outputs[o], k.outputs[o].view.cells[0].dtype.width);
            match x.source {
                Operand::Input(p) => read_there(g, args, k.inputs[p as int], pt, w),
                Operand::Body(b) => {
                    let e = elem_of(vals, pt[0], b as int, pt[2]);
                    if can_mean(cx, x.view.codec, w, e) {
                        some(x.view.codec, w, e)
                    } else if can_mean(cx, x.view.codec, w, 0real) {
                        some(x.view.codec, w, 0real)
                    } else {
                        no_bytes(w)
                    }
                },
                Operand::Carry { .. } | Operand::Extended { .. } => no_bytes(w),
            }
        };
    assert forall|o: int, pt: Point| 0 <= o < out_views(k).len() implies (#[trigger] want(
        o,
        pt,
    )).len() == out_views(k)[o].cells[0].dtype.width by {
        lemma_out_view(k, 0);
        lemma_out_view(k, o);
    }
    reveal(wants_right);
    want
}

/// **The written-down event**, as it goes from `g` to `g1`: the contract's last. The ones before it
/// do nothing.
pub open spec fn event_from(k: KernelContract, args: Args, g: Mem, g1: Mem) -> EventExecution {
    EventExecution {
        m0: g,
        m1: g1,
        loads: views_footprint(g, args, k.events.last().reads),
        stores: all_bytes(g, args, out_views(k)),
    }
}

// ---------------------------------------------------------------- What the contract promises of
// whole numbers
/// Each place holds the wanted bytes in `m1`.
pub open spec fn elements_hold(k: KernelContract, args: Args, m1: Mem, want: Wants) -> bool {
    forall|o: int, pt: Point|
        0 <= o < k.outputs.len() && #[trigger] point_ok(m1, args, out_views(k)[o], pt)
            ==> cell_value(m1, args, pt, out_views(k)[o].cells[0]) == Some(want(o, pt))
}

/// **Whatever bytes are written down for the values, the integer facts that the contract promises
/// at its end follow from them.**
#[verifier::opaque]
pub open spec fn facts_follow(
    cx: CodecEnv,
    k: KernelContract,
    args: Args,
    g: Mem,
    vals: IMap<(int, int), Tensor>,
) -> bool {
    forall|want: Wants, m1: Mem|
        #![trigger wants_right(cx, k, args, g, vals, want), elements_hold(k, args, m1, want)]
        wants_right(cx, k, args, g, vals, want) && elements_hold(k, args, m1, want) ==> ints_hold(
            k.events.last().int_post,
            m1,
            args,
        )
}

/// The values are right ones, and the facts that the contract promises follow from them.
pub open spec fn values_good(
    sem: Sem,
    k: KernelContract,
    args: Args,
    g: Mem,
    vals: IMap<(int, int), Tensor>,
) -> bool {
    values_right(sem, k, args, g, vals) && facts_follow(sem.codecs, k, args, g, vals)
}

// ---------------------------------------------------------------- The values
/// The format of each output can say 0, and each value of its operator that an item with inputs
/// has.
pub open spec fn can_store(
    cx: CodecEnv,
    k: KernelContract,
    args: Args,
    g: Mem,
    vals: IMap<(int, int), Tensor>,
) -> bool {
    forall|o: int|
        0 <= o < k.outputs.len() ==> ((#[trigger] k.outputs[o]).source matches Operand::Body(b)
            ==> output_can(cx, k, args, g, vals, o, b))
}

/// Output `o`, which stores operator `b`'s value, can say 0 and each number of the value.
pub open spec fn output_can(
    cx: CodecEnv,
    k: KernelContract,
    args: Args,
    g: Mem,
    vals: IMap<(int, int), Tensor>,
    o: int,
    b: nat,
) -> bool {
    let (c, w) = (k.outputs[o].view.codec, k.outputs[o].view.cells[0].dtype.width);
    &&& can_mean(cx, c, w, 0real)
    &&& forall|i: int, e: int|
        0 <= i < item_count(g, args, k) && item_inputs(cx, g, args, k, i) is Some ==> can_mean(
            cx,
            c,
            w,
            #[trigger] elem_of(vals, i, b as int, e),
        )
}

/// **The values are right ones**: for each item whose inputs are numbers, each operator accepts its
/// value, which has the length that the contract says.
#[verifier::opaque]
pub open spec fn values_right(
    sem: Sem,
    k: KernelContract,
    args: Args,
    g: Mem,
    vals: IMap<(int, int), Tensor>,
) -> bool {
    &&& can_store(sem.codecs, k, args, g, vals)
    &&& forall|i: int, b: int|
        0 <= i < item_count(g, args, k) && 0 <= b < k.body.len() ==> {
            item_inputs(sem.codecs, g, args, k, i) matches Some(ins) ==> {
                &&& #[trigger] vals.contains_key((i, b))
                &&& body_len(g, args, k, i, b) == Some(vals[(i, b)].len() as int)
                &&& (sem.policy.rel)(
                    k.body[b].op,
                    body_ins(
                        k,
                        unit_from(k.events.len(), event_from(k, args, g, g), args, vals, g),
                        ins,
                        i,
                        b,
                    ),
                    vals[(i, b)],
                )
            }
        }
}

/// **A written-down result, with all that it is for.**
pub ghost struct Written {
    /// What the operators and the formats mean.
    pub sem: Sem,
    /// The contract.
    pub k: KernelContract,
    /// The arguments.
    pub args: Args,
    /// The devices whose bytes the contract touches.
    pub near: ISet<DeviceId>,
    /// The bytes there when the unit starts.
    pub g: Mem,
    /// What the unit leaves of them.
    pub g1: Mem,
    /// The bytes of each element that it stores.
    pub want: Wants,
    /// The operators' values.
    pub vals: IMap<(int, int), Tensor>,
}

impl Written {
    /// The event, from `g`.
    pub open spec fn event(self) -> EventExecution {
        event_from(self.k, self.args, self.g, self.g1)
    }

    /// The unit, from memory `m`.
    pub open spec fn unit(self, m: Mem) -> UnitEvent {
        unit_from(self.k.events.len(), self.event(), self.args, self.vals, m)
    }

    /// What it leaves of memory `m`.
    pub open spec fn after(self, m: Mem) -> Mem {
        apply(m, self.event())
    }

    /// The contract has the form, the unit starts right, and the values and the bytes are right
    /// ones.
    pub open spec fn right(self) -> bool {
        &&& formed(self.k) && contract_on(self.args, self.near, self.k) && starts_right(
            self.k,
            self.args,
            self.g,
        )
        &&& values_good(self.sem, self.k, self.args, self.g, self.vals)
        &&& wants_right(self.sem.codecs, self.k, self.args, self.g, self.vals, self.want)
        &&& holds_wanted(self.g, self.g1, self.args, out_views(self.k), self.want)
    }
}

// ---------------------------------------------------------------- Proofs
/// The unit starts at `m`, and ends as its last event does.
pub proof fn lemma_unit_ends(x: Written, m: Mem)
    requires
        x.k.events.len() >= 1,
    ensures
        entry(x.unit(m)) == m && exit(x.unit(m)) == x.after(m) && x.unit(m).args == x.args,
        x.unit(m).body_values == x.vals,
{
    let evs = x.unit(m).events;
    assert(evs.len() == x.k.events.len() && evs.last().m1 == x.after(m));
    assert(evs[0].m0 == m);
}

/// What the event leaves is alike on `near`, from `m` as from `g`.
proof fn lemma_left_alike(x: Written, m: Mem)
    requires
        x.right() && alike(x.g, m, x.near),
    ensures
        alike(x.g1, x.after(m), x.near) && same_outside(m, x.after(m), x.event().stores),
{
    reveal(holds_wanted);
    let (e, m1) = (x.event(), x.after(m));
    assert forall|a: Addr| #[trigger] bytes_on(x.near).contains(a) implies (x.g1.bytes.contains_key(
        a,
    ) <==> m1.bytes.contains_key(a)) && (x.g1.bytes.contains_key(a) ==> x.g1.bytes[a]
        == m1.bytes[a]) by {
        if !e.stores.contains(a) {
            assert(e.stores.complement().contains(a));
        }
    }
}

/// The lane of a view that is read plainly is 0.
proof fn lemma_read_lane(args: Args, pt: Point, v: View)
    requires
        plain_read(v),
    ensures
        eval_linear(args, pt, v.lane) == Some(0int),
{
    reveal_with_fuel(sum_terms, 1);
    reveal_with_fuel(sum_strides, 1);
}

/// The element of a view of one cell is what the cell's bytes mean.
pub proof fn lemma_one_cell(cx: CodecEnv, m: Mem, args: Args, v: View, pt: Point, b: Seq<u8>)
    requires
        plain_read(v) && cell_value(m, args, pt, v.cells[0]) == Some(b),
    ensures
        view_scalar(cx, m, args, v, pt) == Some((cx.decode)(v.codec, 0, seq![b])),
{
    lemma_read_lane(args, pt, v);
    assert(Seq::new(v.cells.len(), |c: int| cell_value(m, args, pt, v.cells[c]).unwrap()) =~= seq![
        b,
    ]);
}

/// The cell of an output's point holds the wanted bytes, on whatever device it is: the event stored
/// them.
pub proof fn lemma_left_cell(x: Written, m: Mem, o: int, pt: Point)
    requires
        x.right() && alike(x.g, m, x.near) && 0 <= o < x.k.outputs.len(),
        point_ok(x.after(m), x.args, out_views(x.k)[o], pt),
    ensures
        point_ok(x.g, x.args, out_views(x.k)[o], pt),
        cell_value(x.after(m), x.args, pt, out_views(x.k)[o].cells[0]) == Some((x.want)(o, pt)),
{
    let (vs, m1) = (out_views(x.k), x.after(m));
    let (v, c) = (vs[o], vs[o].cells[0]);
    lemma_out_view(x.k, o);
    assert(view_found_on(x.args, x.near, v)) by {
        reveal(contract_on);
        if let Some(w) = all_rows(x.k) {
            assert(x.k.events.last().writes[0] == w);
        }
    }
    lemma_left_alike(x, m);
    lemma_point_alike(x.g1, m1, x.args, x.near, v, pt);
    assert(point_ok(x.g1, x.args, vs[o], pt));
    assert(same_outside(x.g, x.g1, all_bytes(x.g, x.args, vs)) && point_ok(x.g, x.args, v, pt)
        && cell_value(x.g1, x.args, pt, c) == Some((x.want)(o, pt))) by {
        reveal(holds_wanted);
    }
    assert(apart(x.g, x.args, vs)) by {
        reveal(starts_right);
    }
    lemma_places_stay(x.g, x.g1, x.args, vs, o, pt);
    assert(affine_on(x.args, x.near, c.offset)) by {
        reveal(view_found_on);
    }
    lemma_affine_alike(x.g1, m1, x.args, x.near, pt, c.offset);
    assert(cell_addr(x.g1, x.args, pt, c) == cell_addr(m1, x.args, pt, c));
    let a = cell_addr(x.g1, x.args, pt, c)->0;
    assert forall|y: Addr| #[trigger] byte_range(a, c.dtype.width).contains(y) implies (
    x.g1.bytes.contains_key(y) <==> m1.bytes.contains_key(y)) && (x.g1.bytes.contains_key(y)
        ==> x.g1.bytes[y] == m1.bytes[y]) by {
        assert(byte_of(x.g, x.args, vs, (o, pt), y));
        assert(x.event().stores.contains(y));
    }
    lemma_read_agree(x.g1, m1, a, c.dtype.width);
}

/// **An output's point afterwards**: it was one before, and it holds the wanted bytes.
pub proof fn lemma_out_point(x: Written, m: Mem, o: int, pt: Point)
    requires
        x.right() && alike(x.g, m, x.near),
        0 <= o < x.k.outputs.len() && point_ok(x.after(m), x.args, x.k.outputs[o].view, pt),
    ensures
        point_fits(x.k, x.args, x.g, x.k.outputs[o], pt),
        view_scalar(x.sem.codecs, x.after(m), x.args, x.k.outputs[o].view, pt) == Some(
            (x.sem.codecs.decode)(x.k.outputs[o].view.codec, 0, seq![(x.want)(o, pt)]),
        ),
{
    let v = x.k.outputs[o].view;
    lemma_out_view(x.k, o);
    assert(point_ok(x.after(m), x.args, out_views(x.k)[o], pt)) by {
        reveal(starts_right);
    }
    lemma_left_cell(x, m, o, pt);
    assert(point_ok(x.g, x.args, v, pt));
    assert(point_fits(x.k, x.args, x.g, x.k.outputs[o], pt)) by {
        reveal(starts_right);
    }
    assert(plain(v)) by {
        reveal(formed);
    }
    lemma_one_cell(x.sem.codecs, x.after(m), x.args, v, pt, (x.want)(o, pt));
}

/// **A copied element**: where the member it comes from is numbers, the output holds its number.
proof fn lemma_copied(x: Written, m: Mem, o: int, p: nat, pt: Point)
    requires
        x.right() && alike(x.g, m, x.near),
        0 <= o < x.k.outputs.len() && x.k.outputs[o].source == Operand::Input(p),
        point_ok(x.after(m), x.args, x.k.outputs[o].view, pt),
        member_tensor(x.sem.codecs, m, x.args, x.k.inputs[p as int], pt[0], pt[1]) is Some,
    ensures
        ({
            let t = member_tensor(x.sem.codecs, m, x.args, x.k.inputs[p as int], pt[0], pt[1])->0;
            &&& 0 <= pt[2] < t.len()
            &&& view_scalar(x.sem.codecs, x.after(m), x.args, x.k.outputs[o].view, pt) == Some(
                Scalar::Finite(t[pt[2]]),
            )
        }),
{
    let (cx, q, v) = (x.sem.codecs, x.k.inputs[p as int], x.k.outputs[o].view);
    lemma_out_point(x, m, o, pt);
    assert(copied_from(q, v) && p < x.k.inputs.len()) by {
        reveal(formed);
    }
    assert(port_on(x.args, x.near, q)) by {
        reveal(contract_on);
    }
    let (i, j, e) = (pt[0], pt[1], pt[2]);
    lemma_elem_alike(cx, x.g, m, x.args, x.near, q, (i, j, e));
    assert(elem_at(cx, m, x.args, q, i, j, e) matches Some(Scalar::Finite(_)));
    let r = elem_point(x.g, x.args, q.view, i, j, e)->0;
    lemma_read_lane(x.args, r, q.view);
    assert(cell_value(x.g, x.args, r, q.view.cells[0]) is Some);
    let b = cell_value(x.g, x.args, r, q.view.cells[0])->0;
    lemma_one_cell(cx, x.g, x.args, q.view, r, b);
    assert((x.want)(o, pt) == b) by {
        reveal(wants_right);
    }
}

/// The event keeps to the contract's bytes, whatever the integer facts say.
proof fn lemma_event_inside(x: Written, m: Mem)
    requires
        x.right() && alike(x.g, m, x.near),
    ensures
        x.event().loads.subset_of(views_footprint(m, x.args, x.k.events.last().reads)),
        x.event().stores.subset_of(views_write_bytes(m, x.args, x.k.events.last().writes)),
{
    let e = x.k.events.last();
    assert forall|a: Addr| #[trigger] x.event().loads.contains(a) implies views_footprint(
        m,
        x.args,
        e.reads,
    ).contains(a) by {
        let r = choose|r: int|
            0 <= r < e.reads.len() && #[trigger] view_footprint(x.g, x.args, e.reads[r]).contains(
                a,
            );
        assert(view_found_on(x.args, x.near, e.reads[r])) by {
            reveal(contract_on);
        }
        lemma_footprint_alike(x.g, m, x.args, x.near, e.reads[r]);
        assert(view_footprint(m, x.args, e.reads[r]).contains(a));
    }
    assert forall|a: Addr| #[trigger] x.event().stores.contains(a) implies views_write_bytes(
        m,
        x.args,
        e.writes,
    ).contains(a) by {
        assert(views_write_bytes(x.g, x.args, e.writes).contains(a)) by {
            reveal(starts_right);
        }
        let r = choose|r: int|
            0 <= r < e.writes.len() && #[trigger] view_write_bytes(
                x.g,
                x.args,
                e.writes[r],
            ).contains(a);
        assert(view_found_on(x.args, x.near, e.writes[r])) by {
            reveal(contract_on);
        }
        lemma_footprint_alike(x.g, m, x.args, x.near, e.writes[r]);
        assert(view_write_bytes(m, x.args, e.writes[r]).contains(a));
    }
}

/// An operand that goes on stands for the same tensors in two units with the same values that count
/// it alike.
proof fn lemma_goes_on_alike(
    k: KernelContract,
    (ev, ev0): (UnitEvent, UnitEvent),
    ins: Seq<Seq<Tensor>>,
    i: int,
    o: Operand,
)
    requires
        ev.body_values == ev0.body_values,
        o matches Operand::Extended { init, count, own, .. } && own == up_to_reader() && carry_eval(
            entry(ev),
            ev.args,
            k,
            init,
            count,
            i,
        ) == carry_eval(entry(ev0), ev0.args, k, init, count, i),
    ensures
        extended_vals(k, ev, ins, i, o) == extended_vals(k, ev0, ins, i, o),
{
    reveal(extended_vals);
    let at = (o->Extended_init, o->count);
    if carry_eval(entry(ev), ev.args, k, at.0, at.1, i) is Some {
        lemma_last_is_reader(k, ev.args, entry(ev), at, i);
        lemma_last_is_reader(k, ev0.args, entry(ev0), at, i);
    }
    assert(extended_vals(k, ev, ins, i, o) =~= extended_vals(k, ev0, ins, i, o));
}

/// An item whose inputs are numbers is right.
proof fn lemma_item_right(x: Written, m: Mem, i: int)
    requires
        x.right() && alike(x.g, m, x.near) && 0 <= i < item_count(x.g, x.args, x.k),
        item_inputs(x.sem.codecs, m, x.args, x.k, i) is Some,
    ensures
        item_ok(x.sem, x.k, x.unit(m), i),
{
    assert(x.k.events.len() >= 1) by {
        reveal(formed);
    }
    lemma_unit_ends(x, m);
    let (cx, k, args, vals) = (x.sem.codecs, x.k, x.args, x.vals);
    let (ev, ev0) = (
        x.unit(m),
        unit_from(k.events.len(), event_from(k, args, x.g, x.g), args, vals, x.g),
    );
    assert(forall|p: int| 0 <= p < k.inputs.len() ==> port_on(args, x.near, #[trigger] k.inputs[p]))
        by {
        reveal(contract_on);
    }
    lemma_inputs_alike(cx, x.g, m, args, x.near, k, i);
    let ins = item_inputs(cx, m, args, k, i)->0;
    assert forall|b: int| 0 <= b < k.body.len() implies #[trigger] ev.body_values.contains_key(
        (i, b),
    ) && body_len(m, args, k, i, b) == Some(vals[(i, b)].len() as int) && (x.sem.policy.rel)(
        k.body[b].op,
        body_ins(k, ev, ins, i, b),
        vals[(i, b)],
    ) by {
        reveal(values_right);
        assert(vals.contains_key((i, b)));
        assert(affine_on(args, x.near, k.body[b].len)) by {
            reveal(contract_on);
        }
        lemma_affine_alike(x.g, m, args, x.near, seq![i], k.body[b].len);
        assert(body_ins(k, ev, ins, i, b) =~= body_ins(k, ev0, ins, i, b)) by {
            reveal(formed);
            assert forall|a: int| 0 <= a < k.body[b].args.len() implies operand_vals(
                k,
                ev,
                ins,
                i,
                #[trigger] k.body[b].args[a],
            ) == operand_vals(k, ev0, ins, i, k.body[b].args[a]) by {
                assert(body_operand(k, k.body[b].args[a], b));
                if let Operand::Extended { init, count, .. } = k.body[b].args[a] {
                    assert(term_on(args, x.near, k.inputs[init as int].pin, count)) by {
                        reveal(contract_on);
                    }
                    let pin = k.inputs[init as int].pin;
                    lemma_term_alike(x.g, m, args, x.near, pin, seq![i], count);
                    assert(carry_eval(entry(ev), args, k, init, count, i) == carry_eval(
                        entry(ev0),
                        args,
                        k,
                        init,
                        count,
                        i,
                    )) by {
                        reveal(carry_eval);
                    }
                    lemma_goes_on_alike(k, (ev, ev0), ins, i, k.body[b].args[a]);
                }
            }
        }
    }
    assert forall|o: int| 0 <= o < k.outputs.len() implies output_stored(
        cx,
        exit(ev),
        args,
        #[trigger] k.outputs[o],
        i,
        operand_vals(k, ev, ins, i, k.outputs[o].source),
    ) by {
        lemma_output_right(x, m, i, o);
    }
}

/// Output `o` of such an item holds its value.
proof fn lemma_output_right(x: Written, m: Mem, i: int, o: int)
    requires
        x.right() && alike(x.g, m, x.near),
        0 <= i < item_count(x.g, x.args, x.k) && 0 <= o < x.k.outputs.len(),
        item_inputs(x.sem.codecs, m, x.args, x.k, i) is Some,
        item_inputs(x.sem.codecs, m, x.args, x.k, i) == item_inputs(
            x.sem.codecs,
            x.g,
            x.args,
            x.k,
            i,
        ),
    ensures
        output_stored(
            x.sem.codecs,
            exit(x.unit(m)),
            x.args,
            x.k.outputs[o],
            i,
            operand_vals(
                x.k,
                x.unit(m),
                item_inputs(x.sem.codecs, m, x.args, x.k, i)->0,
                i,
                x.k.outputs[o].source,
            ),
        ),
{
    assert(x.k.events.len() >= 1) by {
        reveal(formed);
    }
    lemma_unit_ends(x, m);
    let (cx, k, args, vals, ev) = (x.sem.codecs, x.k, x.args, x.vals, x.unit(m));
    let (ins, out) = (item_inputs(cx, m, args, k, i)->0, k.outputs[o]);
    let ts = operand_vals(k, ev, ins, i, out.source);
    assert(plain_operand(k, out.source, k.body.len() as int)) by {
        reveal(formed);
    }
    assert forall|pt: Point| #[trigger]
        point_ok(exit(ev), args, out.view, pt) && pt.len() >= 3 && pt[0] == i implies {
        &&& 0 <= pt[1] < ts.len()
        &&& 0 <= pt[2] < ts[pt[1]].len()
        &&& view_scalar(cx, exit(ev), args, out.view, pt) == Some(Scalar::Finite(ts[pt[1]][pt[2]]))
    } by {
        lemma_out_point(x, m, o, pt);
        match out.source {
            Operand::Input(p) => {
                let q = k.inputs[p as int];
                assert(port_on(args, x.near, q)) by {
                    reveal(contract_on);
                }
                lemma_port_alike(cx, x.g, m, args, x.near, q, i);
                assert(port_tensors(cx, m, args, q, i) is Some);
                assert(member_tensor(cx, m, args, q, i, pt[1]) is Some);
                lemma_copied(x, m, o, p, pt);
            },
            Operand::Body(b) => {
                assert(vals.contains_key((i, b as int)) && body_len(x.g, args, k, i, b as int)
                    == Some(vals[(i, b as int)].len() as int) && can_mean(
                    cx,
                    out.view.codec,
                    out.view.cells[0].dtype.width,
                    elem_of(vals, i, b as int, pt[2]),
                )) by {
                    reveal(values_right);
                    assert(vals.contains_key((i, b as int)));
                    assert(k.outputs[o].source == Operand::Body(b));
                }
                reveal(wants_right);
                assert((x.want)(o, pt).len() == out.view.cells[0].dtype.width);
            },
            Operand::Carry { .. } | Operand::Extended { .. } => {},
        }
    }
}

/// **No element of an item whose inputs are numbers is stored as a NaN or an infinity**: neither
/// one that an operator computes nor one that a port hands on. Where the contract computes and
/// hands none on, that is so of every item.
proof fn lemma_all_numbers(x: Written, m: Mem, i: int)
    requires
        x.right() && alike(x.g, m, x.near),
        x.k.body.len() > 0 && stores_own(x.k) || 0 <= i < item_count(m, x.args, x.k) && item_inputs(
            x.sem.codecs,
            m,
            x.args,
            x.k,
            i,
        ) is Some,
    ensures
        !output_nonfinite(x.sem.codecs, x.k, x.unit(m), i),
{
    assert(x.k.events.len() >= 1) by {
        reveal(formed);
    }
    lemma_unit_ends(x, m);
    let (cx, k) = (x.sem.codecs, x.k);
    assert forall|o: int, pt: Point|
        0 <= o < k.outputs.len() && #[trigger] point_ok(
            exit(x.unit(m)),
            x.args,
            k.outputs[o].view,
            pt,
        ) && pt[0] == i implies view_scalar(cx, exit(x.unit(m)), x.args, k.outputs[o].view, pt)
        != Some(Scalar::NonFinite) by {
        lemma_out_point(x, m, o, pt);
        let out = k.outputs[o];
        assert(plain_operand(k, out.source, k.body.len() as int)) by {
            reveal(formed);
        }
        match out.source {
            Operand::Input(p) => {
                assert(k.outputs[o].source is Input);
                let q = k.inputs[p as int];
                assert(port_on(x.args, x.near, q)) by {
                    reveal(contract_on);
                }
                lemma_port_alike(cx, x.g, m, x.args, x.near, q, i);
                assert(port_tensors(cx, m, x.args, q, i) is Some);
                assert(member_tensor(cx, m, x.args, q, i, pt[1]) is Some);
                lemma_copied(x, m, o, p, pt);
            },
            Operand::Body(b) => {
                assert(can_mean(cx, out.view.codec, out.view.cells[0].dtype.width, 0real)) by {
                    reveal(values_right);
                    assert(k.outputs[o].source == Operand::Body(b));
                }
                reveal(wants_right);
                assert((x.want)(o, pt).len() == out.view.cells[0].dtype.width);
            },
            Operand::Carry { .. } | Operand::Extended { .. } => {},
        }
    }
}

/// **The written-down result meets the contract from every memory that has `g`'s bytes on `near`,
/// stays inside the contract's bytes, and stores numbers.**
pub proof fn lemma_met(x: Written, m: Mem)
    requires
        x.right() && alike(x.g, m, x.near),
    ensures
        meets(x.k, x.sem, x.unit(m)),
        x.event().loads.subset_of(views_footprint(m, x.args, x.k.events.last().reads)),
        x.event().stores.subset_of(views_write_bytes(m, x.args, x.k.events.last().writes)),
        same_outside(m, x.after(m), x.event().stores),
        numbers_stay(x.sem, x.k, x.unit(m)),
        x.k.body.len() > 0 && stores_own(x.k) ==> forall|i: int|
            !#[trigger] output_nonfinite(x.sem.codecs, x.k, x.unit(m), i),
{
    assert(x.k.events.len() >= 1) by {
        reveal(formed);
    }
    lemma_unit_ends(x, m);
    let (cx, k, args, ev) = (x.sem.codecs, x.k, x.args, x.unit(m));
    lemma_event_inside(x, m);
    lemma_left_alike(x, m);
    assert(k.events.len() >= 1 && forall|j: int|
        0 <= j < k.events.len() - 1 ==> (#[trigger] k.events[j]).int_post.len() == 0) by {
        reveal(formed);
    }
    assert(ints_hold(k.events.last().int_post, x.after(m), args)) by {
        assert forall|o: int, pt: Point|
            0 <= o < k.outputs.len() && #[trigger] point_ok(
                x.after(m),
                args,
                out_views(k)[o],
                pt,
            ) implies cell_value(x.after(m), args, pt, out_views(k)[o].cells[0]) == Some(
            (x.want)(o, pt),
        ) by {
            lemma_left_cell(x, m, o, pt);
        }
        assert(elements_hold(k, args, x.after(m), x.want));
        reveal(facts_follow);
    }
    assert forall|j: int| 0 <= j < k.events.len() implies event_ok(
        #[trigger] k.events[j],
        args,
        ev.events[j],
    ) by {
        if j < k.events.len() - 1 {
            assert(k.events[j].int_post.len() == 0);
        }
    }
    assert(affine_on(args, x.near, k.items)) by {
        reveal(contract_on);
    }
    lemma_affine_alike(x.g, m, args, x.near, Seq::empty(), k.items);
    assert forall|i: int| 0 <= i < item_count(m, args, k) implies copies_exact(cx, k, ev, i) by {
        assert forall|o: int, pt: Point|
            #![trigger point_ok(exit(ev), args, k.outputs[o].view, pt)]
            0 <= o < k.outputs.len() && 0 <= copy_source(k, o) < k.inputs.len() && point_ok(
                exit(ev),
                args,
                k.outputs[o].view,
                pt,
            ) && pt.len() >= 3 && pt[0] == i && 0 <= pt[1] < member_count(
                m,
                args,
                k.inputs[copy_source(k, o)],
                i,
            ) && member_tensor(cx, m, args, k.inputs[copy_source(k, o)], i, pt[1]) is Some implies {
            let t = member_tensor(cx, m, args, k.inputs[copy_source(k, o)], i, pt[1]).unwrap();
            &&& 0 <= pt[2] < t.len()
            &&& view_scalar(cx, exit(ev), args, k.outputs[o].view, pt) == Some(
                Scalar::Finite(t[pt[2]]),
            )
        } by {
            if let Operand::Input(p) = k.outputs[o].source {
                lemma_copied(x, m, o, p, pt);
            }
        }
    }
    assert forall|i: int|
        0 <= i < item_count(m, args, k) && !item_faulted(cx, k, ev, i) implies #[trigger] item_ok(
        x.sem,
        k,
        ev,
        i,
    ) by {
        lemma_item_right(x, m, i);
    }
    if k.body.len() > 0 && stores_own(k) {
        assert forall|i: int| !#[trigger] output_nonfinite(cx, k, ev, i) by {
            lemma_all_numbers(x, m, i);
        }
    }
    assert(numbers_stay(x.sem, k, ev)) by {
        reveal(numbers_stay);
        assert forall|i: int|
            0 <= i < item_count(m, args, k) && item_inputs(cx, m, args, k, i) is Some implies !(
        #[trigger] output_nonfinite(cx, k, ev, i)) by {
            lemma_all_numbers(x, m, i);
        }
    }
}

/// **There is such a result** for values that are right, where the unit starts right.
pub proof fn lemma_written_down(
    sem: Sem,
    k: KernelContract,
    args: Args,
    near: ISet<DeviceId>,
    g: Mem,
    vals: IMap<(int, int), Tensor>,
) -> (x: Written)
    requires
        formed(k) && contract_on(args, near, k) && starts_right(k, args, g) && values_good(
            sem,
            k,
            args,
            g,
            vals,
        ),
    ensures
        x.right() && x.sem == sem && x.k == k && x.args == args && x.near == near && x.g == g
            && x.vals == vals,
{
    let want = lemma_wants(sem.codecs, k, args, g, vals);
    assert(apart(g, args, out_views(k))) by {
        reveal(starts_right);
    }
    let g1 = lemma_bytes_written(g, args, out_views(k), want);
    Written { sem, k, args, near, g, g1, want, vals }
}

} // verus!
