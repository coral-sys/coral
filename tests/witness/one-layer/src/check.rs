//! **Whether a contract can be met from wherever its unit starts, asked of the plan's data**
//! (`check_contract`). A yes is a proof (`can_be_met`): at every argument in the plan's frame and
//! from every memory in which the facts of the contract hold there are right values, and so a
//! result that somebody can write down (`met::lemma_written_down`).
//!
//! A no says only that this crate does not know the contract's form.
#![allow(
    clippy::ptr_arg,
    reason = "the plan data holds a Vec, and its view is what the statements read"
)]
#[cfg(verus_keep_ghost)]
use super::bytes::plain;
use super::facts::*;
use super::formats::*;
use super::last::*;
use super::lengths::*;
use super::met::*;
pub use super::names::NotKnown;
use super::operators::*;
use super::ports::*;
use super::rows::*;
use super::starts::*;
use super::steps::*;
use super::tables::*;
use super::values::*;
use coral_graph_ir::data::RegisteredSpec;
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::list::ids_distinct;
use coral_graph_ir::plugin::op::*;
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::law::operator_semantics_of;
#[cfg(verus_keep_ghost)]
use coral_plan_ir::plugin::library::codecs_of;
use coral_plan_analysis::overlap::*;
use coral_plan_analysis::ranges::*;
use coral_plan_ir::data::*;
use coral_plan_ir::facts::*;
use coral_plan_ir::terms::*;
use coral_plan_units::unit::UnitLens;
use coral_plan_units::unit_sound::*;
use coral_plan_units::unit_starts::*;
use coral_spec::execution::kernel_contract::*;
use coral_spec::execution::memory::*;
use coral_spec::model::eval::*;
use vstd::prelude::*;
use vstd::view::View as _;

verus! {

/// Unit `h` of contract `k` starts right, at arguments in the ranges `ps`, where the facts that it
/// asks hold and its outputs lie where its event may write. A server's start shows the last of
/// every contract that a plan uses (`outputs_in_writes`).
pub open spec fn starts_here(k: KernelContract, ps: Seq<Ivl>, h: Here, l: UnitLens) -> bool {
    &&& starts_with(h, l) && h.k == k && params_in(h.args, ps) && rows_placed(k, h.args)
    &&& others_defined(k, h.args, h.m)
    &&& ints_hold(k.events[0].int_pre, h.m, h.args) && (k.events.len() == 1 && all_rows(k) is None
        ==> outputs_written(k, h.args, h.m))
}

/// **From wherever its unit starts, the contract has right values, from which the integer facts
/// follow that it promises.** And of several events the last may write all outputs: then the ones
/// before it can do nothing.
#[verifier::opaque]
pub open spec fn can_be_met(sem: Sem, k: KernelContract, ps: Seq<Ivl>) -> bool {
    &&& formed(k) && (k.events.len() > 1 ==> last_writes(k, ps)) && rows_reach(k, ps)
    &&& forall|h: Here, l: UnitLens| #[trigger]
        starts_here(k, ps, h, l) ==> exists|vals: IMap<(int, int), Tensor>| #[trigger]
            values_good(sem, k, h.args, h.m, vals)
}

// ---------------------------------------------------------------- The form
/// Each element is read from one cell, whole.
pub fn check_plain_read(v: &ViewData) -> (r: bool)
    ensures
        r ==> plain_read(v.den()) && v.cells@.len() == 1,
{
    proof {
        reveal(ViewData::den);
    }
    v.cells.len() == 1 && check_is_constant_linear(&v.lane, 0)
}

/// `plain`.
fn check_plain(v: &ViewData) -> (r: bool)
    ensures
        r ==> plain(v.den()) && v.cells@.len() == 1,
{
    proof {
        reveal(ViewData::den);
    }
    check_plain_read(v) && cells_eq(&v.write_units, &v.cells)
}

/// `plain_operand`, of a port or a body value before `b`.
fn check_operand(k: &ContractData, o: &OperandData, b: usize) -> (r: bool)
    ensures
        r ==> plain_operand(k.den(), o.den(), b as int),
{
    proof {
        reveal(ContractData::den);
    }
    match o {
        OperandData::Input(p) => *p < k.inputs.len() as u64,
        OperandData::Body(c) => *c < b as u64,
        OperandData::Carry { .. } | OperandData::Extended { .. } => false,
    }
}

/// `body_operand`.
fn check_body_operand(k: &ContractData, o: &OperandData, b: usize) -> (r: bool)
    ensures
        r ==> body_operand(k.den(), o.den(), b as int),
{
    proof {
        reveal(ContractData::den);
    }
    match o {
        OperandData::Extended { init, body, count: _, own } => *init < k.inputs.len() as u64
            && *body < b as u64 && own.check_up_to_reader(),
        _ => check_operand(k, o, b),
    }
}

/// `copied_from`.
pub fn check_copied(q: &PortData, v: &ViewData) -> (r: bool)
    requires
        v.cells@.len() == 1,
    ensures
        r ==> copied_from(q.den(), v.den()),
{
    proof {
        reveal(ViewData::den);
    }
    q.zero.is_empty() && check_plain_read(&q.view) && q.view.codec == v.codec
        && q.view.cells[0].width == v.cells[0].width
}

/// One output has the form.
spec fn output_formed(k: KernelContract, x: Output) -> bool {
    &&& plain(x.view) && plain_operand(k, x.source, k.body.len() as int)
    &&& x.source matches Operand::Input(p) ==> copied_from(k.inputs[p as int], x.view)
}

/// `output_formed`.
fn check_output(k: &ContractData, x: &OutputData) -> (r: bool)
    ensures
        r ==> output_formed(k.den(), x.den()),
{
    if !check_plain(&x.view) || !check_operand(k, &x.source, k.body.len()) {
        return false;
    }
    proof {
        reveal(ContractData::den);
    }
    match &x.source {
        OperandData::Input(p) => {
            let n = k.inputs.len();
            if *p >= n as u64 {
                return false;
            }
            let i = *p as usize;
            assert(k.den().inputs[i as int] == k.inputs@[i as int].den());
            check_copied(&k.inputs[i], &x.view)
        },
        _ => true,
    }
}

/// The form, from its parts.
proof fn lemma_formed(k: KernelContract)
    requires
        k.events.len() >= 1 && rows_formed(k),
        forall|j: int| 0 <= j < k.events.len() - 1 ==> (#[trigger] k.events[j]).int_post.len() == 0,
        forall|o: int| 0 <= o < k.outputs.len() ==> output_formed(k, #[trigger] k.outputs[o]),
        forall|b: int, a: int|
            0 <= b < k.body.len() && 0 <= a < k.body[b].args.len() ==> body_operand(
                k,
                #[trigger] k.body[b].args[a],
                b,
            ),
    ensures
        formed(k),
{
    reveal(formed);
    assert forall|o: int| 0 <= o < k.outputs.len() implies {
        let x = #[trigger] k.outputs[o];
        &&& plain(x.view)
        &&& plain_operand(k, x.source, k.body.len() as int)
        &&& x.source matches Operand::Input(p) ==> copied_from(k.inputs[p as int], x.view)
    } by {
        assert(output_formed(k, k.outputs[o]));
    }
}

/// `formed`.
fn check_formed(k: &ContractData, params: &Vec<Ivl>) -> (r: bool)
    ensures
        r ==> formed(k.den()) && rows_reach(k.den(), params@) && k.events@.len() >= 1,
{
    if k.events.is_empty() || !check_all_rows(k, params) {
        return false;
    }
    let mut j: usize = 0;
    while j < k.events.len() - 1
        invariant
            j < k.events@.len(),
            forall|x: int| 0 <= x < j ==> (#[trigger] k.events@[x]).int_post@.len() == 0,
        decreases k.events@.len() - j,
    {
        if !k.events[j].int_post.is_empty() {
            return false;
        }
        j += 1;
    }
    proof {
        reveal(ContractData::den);
    }
    let ghost kd = k.den();
    let mut o: usize = 0;
    while o < k.outputs.len()
        invariant
            o <= k.outputs@.len() && kd == k.den(),
            kd.body.len() == k.body@.len() && kd.inputs.len() == k.inputs@.len(),
            kd.outputs.len() == k.outputs@.len(),
            forall|x: int| 0 <= x < o ==> output_formed(kd, #[trigger] kd.outputs[x]),
        decreases k.outputs@.len() - o,
    {
        if !check_output(k, &k.outputs[o]) {
            return false;
        }
        proof {
            reveal(ContractData::den);
            assert(kd.outputs[o as int] == k.outputs@[o as int].den());
        }
        o += 1;
    }
    let mut b: usize = 0;
    while b < k.body.len()
        invariant
            b <= k.body@.len() && kd == k.den(),
            forall|y: int, x: int|
                0 <= y < b && 0 <= x < k.body@[y].args@.len() ==> body_operand(
                    kd,
                    (#[trigger] k.body@[y].args@[x]).den(),
                    y,
                ),
        decreases k.body@.len() - b,
    {
        let args = &k.body[b].args;
        let mut a: usize = 0;
        while a < args.len()
            invariant
                a <= args@.len() && kd == k.den(),
                forall|x: int|
                    0 <= x < a ==> body_operand(kd, (#[trigger] args@[x]).den(), b as int),
            decreases args@.len() - a,
        {
            if !check_body_operand(k, &args[a], b) {
                return false;
            }
            a += 1;
        }
        b += 1;
    }
    proof {
        reveal(ContractData::den);
        reveal(EventData::den);
        assert forall|x: int| 0 <= x < kd.events.len() - 1 implies (
        #[trigger] kd.events[x]).int_post.len() == 0 by {
            assert(kd.events[x] == k.events@[x].den());
        }
        assert forall|b: int, a: int|
            0 <= b < kd.body.len() && 0 <= a < kd.body[b].args.len() implies body_operand(
            kd,
            #[trigger] kd.body[b].args[a],
            b,
        ) by {
            assert(kd.body[b] == k.body@[b].den());
            assert(kd.body[b].args[a] == k.body@[b].args@[a].den());
        }
        lemma_formed(kd);
    }
    true
}

/// What the walk over a contract's ports, operators and outputs has shown.
#[verifier::opaque]
pub open spec fn walked(
    sem: Sem,
    k: KernelContract,
    ps: Seq<Ivl>,
    seen: Seq<PortSeen>,
    xs: Seq<OpSeen>,
    fs: Seq<CellFormat>,
) -> bool {
    &&& (k.events.len() > 1 ==> last_writes(k, ps)) && rows_reach(k, ps)
    &&& formed(k) && seen_right(sem, k, ps, seen) && seen.len() == k.inputs.len() && xs.len()
        == k.body.len()
    &&& others_fit(k, seen, xs) && others_full(k, ps)
    &&& forall|b: int|
        0 <= b < xs.len() ==> #[trigger] step_gives(sem, k, seen, xs, b, xs[b]) && k.body[b].len
            == const_affine(xs[b].len as int)
    &&& forall|o: int|
        0 <= o < k.outputs.len() ==> ((#[trigger] k.outputs[o]).source matches Operand::Body(b)
            ==> says(sem.codecs, k, xs[b as int], k.outputs[o].view, fs[o]))
    &&& forall|j: int|
        0 <= j < k.events.last().int_post.len() ==> fact_known(
            sem.codecs,
            k,
            ps,
            xs,
            #[trigger] k.events.last().int_post[j],
        )
}

/// Then the contract can be met.
proof fn lemma_walked(
    sem: Sem,
    k: KernelContract,
    ps: Seq<Ivl>,
    seen: Seq<PortSeen>,
    xs: Seq<OpSeen>,
    fs: Seq<CellFormat>,
)
    requires
        walked(sem, k, ps, seen, xs, fs),
    ensures
        can_be_met(sem, k, ps),
{
    reveal(walked);
    assert forall|h: Here, l: UnitLens| #[trigger] starts_here(k, ps, h, l) implies exists|
        vals: IMap<(int, int), Tensor>,
    | #[trigger]
        values_good(sem, k, h.args, h.m, vals) by {
        assert forall|i: int, b: int|
            0 <= i < item_count(h.m, h.args, k) && 0 <= b < xs.len() implies #[trigger] body_len(
            h.m,
            h.args,
            k,
            i,
            b,
        ) == Some(xs[b].len as int) by {
            assert(step_gives(sem, k, seen, xs, b, xs[b]));
            reveal_with_fuel(sum_words, 1);
            lemma_const_at(h.args, seq![i], xs[b].len as int);
        }
        assert forall|i: int| 0 <= i < item_count(h.m, h.args, k) implies (#[trigger] item_inputs(
            sem.codecs,
            h.m,
            h.args,
            k,
            i,
        ) matches Some(ins) ==> as_seen(ins, seen)) by {
            reveal(seen_right);
            assert(starts_here(k, ps, h, l) && 0 <= i < h.n());
        }
        lemma_others_counted(k, ps, h, l);
        assert(has_values(sem, k, h.args, h.m, seen, xs, fs)) by {
            reveal(has_values);
        }
        let vals = lemma_values(sem, k, h.args, h.m, seen, xs, fs);
        assert(k.events.len() >= 1) by {
            reveal(formed);
        }
        lemma_facts(sem.codecs, k, ps, xs, h.args, h.m, vals);
        assert(values_good(sem, k, h.args, h.m, vals));
    }
    reveal(can_be_met);
}

/// The formats that the walk has found for the outputs.
pub struct Walked {
    /// What is known of each port.
    pub seen: Vec<PortSeen>,
    /// What is known of each operator's value.
    pub xs: Vec<OpSeen>,
    /// The format of each output.
    pub fs: Ghost<Seq<CellFormat>>,
}

/// **The walk over a contract that computes**, whose form is known: its ports, its operators, its
/// outputs and the facts that it promises.
pub fn walk_contract<O, C, J, I>(
    k: &ContractData,
    params: &Vec<Ivl>,
    rows: (&Vec<RegisteredSpec>, &Vec<RegisteredSpec>),
) -> (r: Result<Walked, NotKnown>) where C: HoldsFloats<J>, O: HoldsFamilies<I>
    requires
        ids_distinct::<O>() && ids_distinct::<C>() && C::len() <= usize::MAX,
    ensures
        r matches Ok(w) ==> walked(
            meaning::<O, C>(rows.0@, rows.1@),
            k.den(),
            params@,
            w.seen@,
            w.xs@,
            w.fs@,
        ),
{
    if !check_formed(k, params) {
        return Err(NotKnown::Shape);
    }
    if k.events.len() > 1 && !check_last_writes(k, params) {
        return Err(NotKnown::Events);
    }
    let ghost sem = meaning::<O, C>(rows.0@, rows.1@);
    let last = &k.events[k.events.len() - 1];
    let seen = see_ports::<C, J>(k, params, rows.1)?;
    proof {
        assert(k.den().inputs.len() == k.inputs@.len()) by {
            reveal(ContractData::den);
        }
        lemma_ports_seen(sem, k.den(), params@, seen@);
    }
    let ghost kd = k.den();
    proof {
        reveal(ContractData::den);
        assert(kd.body.len() == k.body@.len());
    }
    let mut xs: Vec<OpSeen> = Vec::new();
    while xs.len() < k.body.len()
        invariant
            xs@.len() <= k.body@.len() && kd == k.den() && ids_distinct::<O>(),
            formed(kd) && kd.body.len() == k.body@.len(),
            sem.policy == operator_semantics_of::<O>(rows.0@),
            forall|b: int|
                0 <= b < xs@.len() ==> #[trigger] step_gives(sem, kd, seen@, xs@, b, xs@[b])
                    && kd.body[b].len == const_affine(xs@[b].len as int),
        decreases k.body@.len() - xs@.len(),
    {
        let Some(x) = O::check_step(k, rows.0, Ghost(sem), &seen, &xs) else {
            return Err(NotKnown::Operator(xs.len()));
        };
        proof {
            let old = xs@;
            assert forall|b: int| 0 <= b < old.len() + 1 implies #[trigger] step_gives(
                sem,
                kd,
                seen@,
                old.push(x),
                b,
                old.push(x)[b],
            ) && kd.body[b].len == const_affine(old.push(x)[b].len as int) by {
                if b < old.len() {
                    assert(step_gives(sem, kd, seen@, old, b, old[b]));
                }
                lemma_step_stays(sem, kd, seen@, old, x, b, old.push(x)[b]);
            }
        }
        xs.push(x);
    }
    proof {
        assert forall|p: int|
            0 <= p < seen@.len() && (#[trigger] seen@[p]).like
                < seen@.len() implies kd.inputs[seen@[p].like as int].pin == kd.inputs[p].pin by {
            assert(port_right(sem.codecs, kd, params@, p, seen@[p]));
        }
    }
    if let Some(b) = find_not_going_on(k, params, &seen, &xs) {
        return Err(NotKnown::Operator(b));
    }
    proof {
        lemma_others_fit(kd, seen@, xs@);
    }
    let ghost mut fs: Seq<CellFormat> = Seq::empty();
    let mut o: usize = 0;
    while o < k.outputs.len()
        invariant
            o <= k.outputs@.len() && fs.len() == o && kd == k.den(),
            ids_distinct::<C>() && C::len() <= usize::MAX && sem.codecs == codecs_of::<C>(rows.1@),
            forall|x: int|
                0 <= x < o ==> ((#[trigger] kd.outputs[x]).source matches Operand::Body(b) ==> says(
                    sem.codecs,
                    kd,
                    xs@[b as int],
                    kd.outputs[x].view,
                    fs[x],
                )),
        decreases k.outputs@.len() - o,
    {
        // What an output hands on from a port has the port's format (`check_formed`).
        let ghost mut f = CellFormat::Float;
        if !matches!(k.outputs[o].source, OperandData::Input(_)) {
            let Some(_f) = check_says::<C, J>(k, rows.1, &xs, o) else {
                return Err(NotKnown::Output(o));
            };
            proof {
                f = _f@;
            }
        }
        proof {
            assert(kd.outputs[o as int].source == k.outputs@[o as int].source.den()) by {
                reveal(ContractData::den);
            }
            fs = fs.push(f);
        }
        o += 1;
    }
    assert forall|o: int| 0 <= o < k.outputs@.len() implies ((
    #[trigger] kd.outputs[o]).source matches Operand::Body(b) ==> b < xs@.len() && (
    xs@[b as int].numbers is Words ==> reads_as(
        sem.codecs,
        kd.outputs[o].view.codec,
        CellFormat::Word(WordKind::I64),
    ))) by {
        if let Operand::Body(b) = kd.outputs[o].source {
            assert(says(sem.codecs, kd, xs@[b as int], kd.outputs[o].view, fs[o]));
        }
        assert(plain_operand(kd, kd.outputs[o].source, kd.body.len() as int)) by {
            reveal(formed);
            reveal(ContractData::den);
        }
        assert(kd.body.len() == k.body@.len()) by {
            reveal(ContractData::den);
        }
    }
    let mut j: usize = 0;
    while j < last.int_post.len()
        invariant
            j <= last.int_post@.len() && kd == k.den() && k.events@.len() > 0,
            forall|o: int|
                0 <= o < k.outputs@.len() ==> ((
                #[trigger] kd.outputs[o]).source matches Operand::Body(b) ==> b < xs@.len() && (
                xs@[b as int].numbers is Words ==> reads_as(
                    sem.codecs,
                    kd.outputs[o].view.codec,
                    CellFormat::Word(WordKind::I64),
                ))),
            forall|x: int|
                0 <= x < j ==> fact_known(
                    sem.codecs,
                    kd,
                    params@,
                    xs@,
                    (#[trigger] last.int_post@[x]).den(),
                ),
        decreases last.int_post@.len() - j,
    {
        if !check_fact(k, &xs, params, &last.int_post[j], Ghost(sem.codecs)) {
            return Err(NotKnown::Fact(j));
        }
        j += 1;
    }
    proof {
        assert(kd.outputs.len() == k.outputs@.len() && kd.body.len() == k.body@.len()
            && kd.events.len() == k.events@.len()) by {
            reveal(ContractData::den);
        }
        assert(kd.events.last() == last.den() && last.den().int_post =~= asserts_den(
            last.int_post@,
        )) by {
            reveal(ContractData::den);
            reveal(EventData::den);
        }
        assert forall|x: int| 0 <= x < kd.events.last().int_post.len() implies fact_known(
            sem.codecs,
            kd,
            params@,
            xs@,
            #[trigger] kd.events.last().int_post[x],
        ) by {
            assert(kd.events.last().int_post[x] == last.int_post@[x].den());
        }
        reveal(walked);
    }
    Ok(Walked { seen, xs, fs: Ghost(fs) })
}

/// **Whether the contract can be met from wherever its unit starts.** `O` and `C` are the
/// deployment's linked operators and formats, `ops` and `codecs` its rows, and `params` the ranges
/// of the plan's numbers.
pub fn check_contract<O, C, J, I>(
    k: &ContractData,
    params: &Vec<Ivl>,
    rows: (&Vec<RegisteredSpec>, &Vec<RegisteredSpec>),
) -> (r: Result<(), NotKnown>) where C: HoldsFloats<J>, O: HoldsFamilies<I>
    requires
        ids_distinct::<O>() && ids_distinct::<C>() && C::len() <= usize::MAX,
    ensures
        r is Ok ==> can_be_met(meaning::<O, C>(rows.0@, rows.1@), k.den(), params@),
{
    let ghost sem = meaning::<O, C>(rows.0@, rows.1@);
    if k.body.is_empty() {
        if !check_formed(k, params) {
            return Err(NotKnown::Shape);
        }
        if k.events.len() > 1 && !check_last_writes(k, params) {
            return Err(NotKnown::Events);
        }
        let last = &k.events[k.events.len() - 1];
        if !last.int_post.is_empty() {
            return Err(NotKnown::Fact(0));
        }
        proof {
            assert(k.den().events.last().int_post.len() == 0) by {
                reveal(ContractData::den);
                reveal(EventData::den);
            }
            assert(k.den().body.len() == 0 && k.den().events.len() == k.events@.len()) by {
                reveal(ContractData::den);
            }
            assert forall|h: Here, l: UnitLens| #[trigger]
                starts_here(k.den(), params@, h, l) implies exists|vals: IMap<(int, int), Tensor>|
             #[trigger]
                values_good(sem, k.den(), h.args, h.m, vals) by {
                lemma_no_values(sem, k.den(), h.args, h.m);
                assert(facts_follow(sem.codecs, k.den(), h.args, h.m, IMap::empty())) by {
                    reveal(facts_follow);
                }
                assert(values_good(sem, k.den(), h.args, h.m, IMap::empty()));
            }
            reveal(can_be_met);
        }
        return Ok(());
    }
    let _w = walk_contract::<O, C, J, I>(k, params, rows)?;
    proof {
        lemma_walked(sem, k.den(), params@, _w.seen@, _w.xs@, _w.fs@);
    }
    Ok(())
}

} // verus!
