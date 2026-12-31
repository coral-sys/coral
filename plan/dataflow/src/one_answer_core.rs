//! What `one_answer::answer_is_one` says of the plan data is the core's `one_right_answer`
//! (`lemma_one_right_answer`), clause by clause.
#![cfg_attr(
    not(verus_keep_ghost),
    allow(
        unused_imports,
        dead_code,
        reason = "proofs: plain cargo erases what reads them"
    )
)]
#[cfg(verus_keep_ghost)]
use crate::kv_terms::lemma_params_only;
#[cfg(verus_keep_ghost)]
use crate::lists_compared::{cell_device, outputs_listed, place_of, places_in};
use crate::one_answer::*;
#[cfg(verus_keep_ghost)]
use crate::values_kv::params_only;
use coral_plan_ir::data::*;
use coral_plan_ir::ids::BufferIx;
#[cfg(verus_keep_ghost)]
use coral_plan_ir::place::buffer_wf;
use coral_plan_ir::terms::*;
use coral_spec::execution::plan_verifier::*;
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::decisions::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::*;
use coral_spec::model::graph::OpId;
use coral_spec::execution::memory::View;
use coral_spec::execution::memory::*;
use vstd::prelude::*;
use vstd::view::View as _; // the trait behind `@`, which `execution::memory::View` hides

verus! {

/// The core's name of buffer `b`.
spec fn named(b: BufferIx) -> BufferId {
    BufferId(b.0 as nat)
}

/// The buffer of output `c`'s first cell.
spec fn first_buffer(k: ContractData, c: int) -> BufferIx {
    k.outputs@[c].view.cells@[0].buffer
}

/// A term of listed parameters reads parameters alone, and has a value where each of them has one.
pub(crate) proof fn lemma_by_params(f: FrameData, l: LinearData, args: Args, p: Point)
    requires
        by_params(f, l),
    ensures
        params_only(l.den()),
        params_in_range(f.den(), args) ==> eval_linear(args, p, l.den()) is Some,
{
    reveal(by_params);
    let t = l.den();
    assert forall|i: int| 0 <= i < t.terms.len() implies (#[trigger] t.terms[i]).1 is Param by {
        assert(t.terms[i] == (l.terms@[i].0 as int, l.terms@[i].1.den()));
    }
    assert(sum_strides(args, p, t.stride_terms, 0) == Some(0int));
    if params_in_range(f.den(), args) {
        lemma_terms_have(f, l, args, p, t.terms.len());
    }
}

proof fn lemma_terms_have(f: FrameData, l: LinearData, args: Args, p: Point, n: nat)
    requires
        by_params(f, l),
        params_in_range(f.den(), args),
        n <= l.den().terms.len(),
    ensures
        sum_terms(args, p, l.den().terms, n) is Some,
    decreases n,
{
    reveal(by_params);
    if n > 0 {
        lemma_terms_have(f, l, args, p, (n - 1) as nat);
        let i = n - 1;
        assert(l.den().terms[i] == (l.terms@[i].0 as int, l.terms@[i].1.den()));
        let x = l.terms@[i].1->Param_0;
        lemma_param(f, args, x.0);
    }
}

/// A listed parameter has a value in its range.
proof fn lemma_param(f: FrameData, args: Args, x: u64)
    requires
        params_in_range(f.den(), args),
        x < f.params@.len(),
    ensures
        args.ints.contains_key(ParamId(x as nat)),
        args.ints[ParamId(x as nat)] <= f.params@[x as int].1,
{
    reveal(params_in_range);
    reveal(FrameData::den);
    assert(f.den().params.contains_key(ParamId(x as nat)));
}

/// The core's device of a listed buffer is the data's.
pub(crate) proof fn lemma_device(f: FrameData, b: BufferIx)
    requires
        buffer_wf(f, b.0 as int),
    ensures
        buffer_device(f.den(), BufferId(b.0 as nat)) == DeviceId(device_of(f, b) as nat),
{
    reveal(FrameData::den);
}

/// The first cell of an output lies in a listed buffer.
proof fn lemma_first_buffer_listed(f: FrameData, k: ContractData, c: int)
    requires
        outputs_listed(f, k),
        0 <= c < k.outputs@.len(),
        k.outputs@[c].view.cells@.len() > 0,
    ensures
        buffer_device(f.den(), named(first_buffer(k, c))) == DeviceId(
            device_of(f, first_buffer(k, c)) as nat,
        ),
{
    reveal(outputs_listed);
    let v = k.outputs@[c].view;
    let i = v.write_units@.len() as int;
    assert(place_of(v, i) == v.cells@[0]);
    assert(0 <= i < places_in(v));
    lemma_device(f, first_buffer(k, c));
}

/// A plain view lies in the buffer of its cell alone.
proof fn lemma_lies(v: ViewData)
    requires
        plain_view(v),
    ensures
        lies_in(v.den(), named(v.cells@[0].buffer)),
{
    reveal(lies_in);
    reveal(ViewData::den);
}

/// No word moves a still view.
proof fn lemma_still(v: ViewData)
    requires
        place_loads_no_word(v),
    ensures
        view_loads_no_word(v.den()),
{
    reveal(view_loads_no_word);
    reveal(place_loads_no_word);
    reveal(ViewData::den);
    let w = v.den();
    assert forall|x: BufferId| !#[trigger] view_loads(w, x) by {
        assert forall|i: int| 0 <= i < w.cells.len() implies !affine_uses_buffer(
            (#[trigger] w.cells[i]).offset,
            x,
        ) by {
            assert(w.cells[i] == v.cells@[i].den());
            assert(v.cells@[i].offset.words@.len() == 0);
        }
        assert forall|i: int| 0 <= i < w.write_units.len() implies !affine_uses_buffer(
            (#[trigger] w.write_units[i]).offset,
            x,
        ) by {
            assert(w.write_units[i] == v.write_units@[i].den());
            assert(v.write_units@[i].offset.words@.len() == 0);
        }
    }
}

/// A plain view is still.
proof fn lemma_plain_still(v: ViewData)
    requires
        plain_view(v),
    ensures
        place_loads_no_word(v),
{
    reveal(place_loads_no_word);
}

/// A copy of a whole operand is one for the core.
proof fn lemma_copies(k: ContractData, b: int, a: int, c: int)
    requires
        copies_whole(k, b, a, c),
        0 <= b < k.body@.len(),
        0 <= a < k.body@[b].args@.len(),
    ensures
        copies_operand(k.den(), b, a, c, named(first_buffer(k, c))),
{
    reveal(ContractData::den);
    reveal(copies_whole);
    let p = k.body@[b].args@[a]->Input_0;
    let (from, to) = (k.inputs@[p as int], k.outputs@[c]);
    assert(k.den().body[b].args[a] == k.body@[b].args@[a].den());
    assert(k.den().inputs[p as int] == from.den() && k.den().outputs[c] == to.den());
    lemma_lies(to.view);
    lemma_plain_still(to.view);
    lemma_still(to.view);
    lemma_still(from.view);
    assert(from.view.guards@.len() == 0) by {
        reveal(place_loads_no_word);
    }
    assert(to.view.den().guards =~= from.view.den().guards && to.view.den().rank
        == from.view.den().rank && to.view.den().bounds == from.view.den().bounds) by {
        reveal(ViewData::den);
    }
}

/// What the core counts as a copy of the operand is one in the data, and it lies in its first
/// cell's buffer.
proof fn lemma_copy_back(k: ContractData, b: int, a: int, c: int, z: BufferId)
    requires
        copies_operand(k.den(), b, a, c, z),
        0 <= b < k.body@.len(),
    ensures
        0 <= a < k.body@[b].args@.len(),
        0 <= c < k.outputs@.len(),
        copies_some(k, b, a, c),
        z == named(first_buffer(k, c)),
{
    reveal(ContractData::den);
    reveal(lies_in);
    let kd = k.den();
    assert(kd.body[b] == k.body@[b].den());
    assert(kd.body[b].args[a] == k.body@[b].args@[a].den());
    assert(kd.outputs[c] == k.outputs@[c].den());
    let v = k.outputs@[c].view;
    assert(v.den().cells == cells_den(v.cells@)) by {
        reveal(ViewData::den);
    }
    assert(v.den().cells[0].buffer == z);
    assert(v.den().cells[0] == v.cells@[0].den());
}

/// An event that writes in a buffer for the core does so in the data.
proof fn lemma_writes_in(k: ContractData, j: int, x: BufferIx)
    requires
        event_writes(k.den(), j, named(x)),
    ensures
        writes_in(k, j, x),
{
    reveal(event_writes);
    reveal(writes_in);
    reveal(ContractData::den);
    reveal(EventData::den);
    let e = k.den().events[j];
    assert(e == k.events@[j].den());
    let w = choose|w: int|
        0 <= w < e.writes.len() && cells_in((#[trigger] e.writes[w]).write_units, named(x));
    let v = k.events@[j].writes@[w];
    assert(e.writes[w] == v.den());
    assert(v.den().write_units == cells_den(v.write_units@)) by {
        reveal(ViewData::den);
    }
    let u = choose|u: int|
        0 <= u < e.writes[w].write_units.len() && (#[trigger] e.writes[w].write_units[u]).buffer
            == named(x);
    assert(e.writes[w].write_units[u] == v.write_units@[u].den());
    assert(k.events@[j].writes@[w].write_units@[u].buffer.0 == x.0);
}

/// A view that reads within a copy reads for the core places of it, or of rows that are no items.
proof fn lemma_reads(f: FrameData, k: ContractData, b: int, r: ViewData, ac: (int, int))
    requires
        0 <= b < k.body@.len(),
        0 <= ac.0 < k.body@[b].args@.len(),
        copies_whole(k, b, ac.0, ac.1),
        reads_within(k, r, ac.1),
        rows_known(f, k),
    ensures
        reads_a_copy(f.den(), k.den(), b, r.den()),
{
    let (a, c) = ac;
    let (v, kd) = (k.outputs@[c].view, k.den());
    lemma_copies(k, b, a, c);
    assert(0 <= c < k.outputs@.len() && plain_view(v)) by {
        reveal(copies_whole);
    }
    assert(place_loads_no_word(r) && r.bounds@.len() == v.bounds@.len() && r.bounds@.len() > 0
        && r.rank == v.rank && cells_den(r.cells@) == cells_den(v.cells@)) by {
        reveal(reads_within);
    }
    lemma_still(r);
    let (rd, vd) = (r.den(), v.den());
    assert(kd.outputs[c].view == vd && kd.items == k.items.den()) by {
        reveal(ContractData::den);
        assert(kd.outputs[c] == k.outputs@[c].den());
    }
    assert(rd.cells == vd.cells && rd.rank == vd.rank && rd.bounds == linears_den(r.bounds@)
        && vd.bounds == linears_den(v.bounds@) && rd.guards.len() == 0 && vd.guards.len() == 0) by {
        reveal(ViewData::den);
        reveal(place_loads_no_word);
    }
    assert(rd.guards =~= vd.guards);
    assert forall|i: int| 1 <= i < vd.bounds.len() implies #[trigger] rd.bounds[i]
        == vd.bounds[i] by {
        reveal(reads_within);
        assert(r.bounds@[i].den() == v.bounds@[i].den());
    }
    assert(same_box_but_items(rd, vd)) by {
        reveal(same_box_but_items);
    }
    assert(kd.items.linear == vd.bounds[0] && kd.items.words.len() == 0) by {
        reveal(reads_within);
    }
    assert(places_within_or_idle(f.den(), kd, rd, vd)) by {
        reveal(places_within_or_idle);
        assert forall|m: Mem, args: Args, p: Point|
            params_in_range(f.den(), args) && #[trigger] point_ok(m, args, rd, p) implies point_ok(
            m,
            args,
            vd,
            p,
        ) || p.len() > 0 && kd.items.words.len() == 0 && (eval_affine(
            m,
            args,
            Seq::empty(),
            kd.items,
        ) matches Some(n) && p[0] >= n) by {
            lemma_by_params(f, k.items.linear, args, p);
            lemma_params_only(args, Seq::empty(), p, kd.items.linear);
            assert(sum_words(m, args, Seq::empty(), kd.items.words, 0) == Some(0int));
            assert(eval_linear(args, p, rd.bounds[0]) is Some);
            if p[0] < eval_linear(args, p, vd.bounds[0])->Some_0 {
                assert forall|i: int|
                    #![trigger eval_linear(args, p, vd.bounds[i])]
                    0 <= i < vd.rank implies match eval_linear(args, p, vd.bounds[i]) {
                    Some(n) => 0 <= p[i] < n,
                    None => false,
                } by {
                    if i > 0 {
                        assert(rd.bounds[i] == vd.bounds[i]);
                    }
                    assert(eval_linear(args, p, rd.bounds[i]) is Some);
                }
            }
        }
    }
    reveal(reads_a_copy);
    assert(copies_operand(kd, b, a, c, named(first_buffer(k, c))));
}

/// Event `j` makes the value from what every device has, for the core.
proof fn lemma_from_copies(f: FrameData, k: ContractData, b: int, j: int, x: BufferIx)
    requires
        0 <= b < k.body@.len(),
        0 <= j < k.events@.len(),
        outputs_listed(f, k),
        rows_known(f, k),
        made_of_copies(f, k, b, j, device_of(f, x)),
        buffer_device(f.den(), named(x)) == DeviceId(device_of(f, x) as nat),
    ensures
        reads_copies_alone(f.den(), k.den(), b, j, named(x)),
{
    reveal(made_of_copies);
    let (kd, fd, on) = (k.den(), f.den(), device_of(f, x));
    let e = kd.events[j];
    assert(e == k.events@[j].den() && kd.body[b] == k.body@[b].den()) by {
        reveal(ContractData::den);
    }
    assert(e.reads == views_den(k.events@[j].reads@) && e.writes == views_den(k.events@[j].writes@)
        && e.preds == k.events@[j].preds@.map_values(|p: u64| EventId(p as nat))) by {
        reveal(EventData::den);
    }
    assert forall|a: int| 0 <= a < kd.body[b].args.len() implies #[trigger] copied_beside(
        fd,
        kd,
        b,
        a,
        named(x),
    ) by {
        assert(has_copy(f, k, b, a, on));
        reveal(has_copy);
        let c = choose|c: int| #[trigger]
            copies_whole(k, b, a, c) && device_of(f, k.outputs@[c].view.cells@[0].buffer) == on;
        lemma_copies(k, b, a, c);
        assert(0 <= c < k.outputs@.len() && plain_view(k.outputs@[c].view)) by {
            reveal(copies_whole);
        }
        lemma_first_buffer_listed(f, k, c);
        reveal(copied_beside);
        assert(copies_operand(kd, b, a, c, named(first_buffer(k, c))));
    }
    assert forall|v: int| 0 <= v < e.reads.len() implies reads_a_copy(
        fd,
        kd,
        b,
        #[trigger] e.reads[v],
    ) by {
        let r = k.events@[j].reads@[v];
        assert(e.reads[v] == r.den());
        assert(reads_copy(k, b, r));
        reveal(reads_copy);
        let (a, c) = choose|a: int, c: int|
            0 <= a < k.body@[b].args@.len() && #[trigger] copies_whole(k, b, a, c)
                && #[trigger] reads_within(k, r, c);
        lemma_reads(f, k, b, r, (a, c));
    }
    assert forall|v: int| 0 <= v < e.writes.len() implies view_loads_no_word(
        #[trigger] e.writes[v],
    ) by {
        assert(e.writes[v] == k.events@[j].writes@[v].den());
        lemma_still(k.events@[j].writes@[v]);
    }
    assert forall|a: int, c: int, z: BufferId, w: int| #[trigger]
        copies_operand(kd, b, a, c, z) && buffer_device(fd, z) == buffer_device(fd, named(x))
            && #[trigger] event_writes(kd, w, z) implies e.preds.contains(EventId(w as nat)) by {
        lemma_copy_back(k, b, a, c, z);
        lemma_first_buffer_listed(f, k, c);
        lemma_writes_in(k, w, first_buffer(k, c));
        assert(0 <= w < k.events@.len()) by {
            reveal(writes_in);
        }
        assert(k.events@[j].preds@.contains(w as u64));
        let n = choose|n: int|
            0 <= n < k.events@[j].preds@.len() && k.events@[j].preds@[n] == w as u64;
        assert(k.events@.len() == k.events.len());
        assert(e.preds[n] == EventId(w as nat));
    }
    reveal(reads_copies_alone);
}

/// A write view with every place of the output has them for the core.
proof fn lemma_whole(f: FrameData, k: ContractData, o: int, jw: (int, int))
    requires
        0 <= o < k.outputs@.len(),
        0 <= jw.0 < k.events@.len(),
        0 <= jw.1 < k.events@[jw.0].writes@.len(),
        k.outputs@[o].view.guards@.len() == 0,
        writes_all(f, k.outputs@[o].view, k.events@[jw.0].writes@[jw.1]),
    ensures
        writes_whole(f.den(), k.den(), jw.0, o),
{
    reveal(writes_all);
    let (v, w, kd) = (k.outputs@[o].view, k.events@[jw.0].writes@[jw.1], k.den());
    let (vd, wd) = (v.den(), w.den());
    assert(kd.outputs[o].view == vd && kd.events.len() == k.events@.len() && kd.events[jw.0]
        == k.events@[jw.0].den()) by {
        reveal(ContractData::den);
        assert(kd.outputs[o] == k.outputs@[o].den());
    }
    assert(kd.events[jw.0].writes == views_den(k.events@[jw.0].writes@)) by {
        reveal(EventData::den);
    }
    assert(kd.events[jw.0].writes[jw.1] == wd);
    assert(wd.write_units == vd.write_units && wd.rank == vd.rank && wd.bounds == linears_den(
        w.bounds@,
    ) && vd.bounds == linears_den(v.bounds@) && wd.guards.len() == 0) by {
        reveal(ViewData::den);
    }
    assert(places_within(f.den(), vd, wd)) by {
        reveal(places_within);
        assert forall|m: Mem, args: Args, p: Point|
            params_in_range(f.den(), args) && #[trigger] point_ok(m, args, vd, p) implies point_ok(
            m,
            args,
            wd,
            p,
        ) by {
            assert forall|i: int|
                #![trigger eval_linear(args, p, wd.bounds[i])]
                0 <= i < wd.rank implies match eval_linear(args, p, wd.bounds[i]) {
                Some(n) => 0 <= p[i] < n,
                None => false,
            } by {
                assert(eval_linear(args, p, vd.bounds[i]) is Some);
                assert(wd.bounds[i] == w.bounds@[i].den() && vd.bounds[i] == v.bounds@[i].den());
                if i == 0 {
                    lemma_at_least(f, w.bounds@[0], v.bounds@[0], args, p);
                } else {
                    assert(w.bounds@[i].den() == v.bounds@[i].den());
                }
            }
        }
    }
    reveal(writes_whole);
}

/// A bound that is at least another has at least its value.
proof fn lemma_at_least(f: FrameData, l: LinearData, least: LinearData, args: Args, p: Point)
    requires
        at_least(f, l, least),
        params_in_range(f.den(), args),
        eval_linear(args, p, least.den()) is Some,
    ensures
        eval_linear(args, p, l.den()) matches Some(n) && n >= eval_linear(
            args,
            p,
            least.den(),
        )->Some_0,
{
    if l.den() != least.den() {
        let x = least.terms@[0].1->Param_0;
        lemma_param(f, args, x.0);
        assert(least.den().terms[0] == (1int, Var::Param(ParamId(x.0 as nat))));
        reveal_with_fuel(sum_terms, 2);
        reveal_with_fuel(sum_strides, 1);
    }
}

/// **An answer that the plan's data shows to be one is one for the core**, where the operator
/// leaves nothing open.
pub proof fn lemma_one_right_answer(
    sem: Sem,
    f: FrameData,
    k: ContractData,
    b: int,
    sure: Seq<bool>,
)
    requires
        answer_is_one(f, k, b, sure),
        outputs_listed(f, k),
        leaves_nothing_open(sem, OpId(k.body@[b].op as nat)),
    ensures
        one_right_answer(sem, f.den(), k.den(), b),
{
    reveal(answer_is_one);
    let (kd, fd) = (k.den(), f.den());
    assert(kd.body[b].op == OpId(k.body@[b].op as nat) && kd.outputs.len() == k.outputs@.len()) by {
        reveal(ContractData::den);
        assert(kd.body[b] == k.body@[b].den());
    }
    assert forall|o: int|
        0 <= o < kd.outputs.len() && (#[trigger] kd.outputs[o]).source == Operand::Body(
            b as nat,
        ) implies made_from_copies(fd, kd, b, o) by {
        assert(kd.outputs[o] == k.outputs@[o].den()) by {
            reveal(ContractData::den);
        }
        assert(k.outputs@[o].source matches OperandData::Body(x) && x == b);
        assert(output_from_copies(f, k, b, o));
        reveal(output_from_copies);
        let v = k.outputs@[o].view;
        let x = first_buffer(k, o);
        lemma_lies(v);
        lemma_first_buffer_listed(f, k, o);
        let (j, w) = choose|j: int, w: int|
            0 <= j < k.events@.len() && 0 <= w < k.events@[j].writes@.len() && writes_all(
                f,
                v,
                #[trigger] k.events@[j].writes@[w],
            );
        lemma_whole(f, k, o, (j, w));
        assert forall|i: int| #[trigger] event_writes(kd, i, named(x)) implies reads_copies_alone(
            fd,
            kd,
            b,
            i,
            named(x),
        ) by {
            lemma_writes_in(k, i, x);
            assert(0 <= i < k.events@.len()) by {
                reveal(writes_in);
            }
            lemma_from_copies(f, k, b, i, x);
        }
        reveal(made_from_copies);
        assert(lies_in(kd.outputs[o].view, named(x)));
    }
    reveal(one_right_answer);
}

} // verus!
