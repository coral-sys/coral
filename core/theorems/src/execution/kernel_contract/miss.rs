//! **A miss is contained**: what one wrong item takes from the claim, and what it does not. The
//! values of the item, and every value computed from them, are not `clean`; the values of the other
//! items of the same call keep the claim.
#[cfg(verus_keep_ghost)]
use crate::execution::kernel_contract::unit_step_proof::facts::*;
#[cfg(verus_keep_ghost)]
use crate::execution::kernel_contract::unit_step_proof::unit_step::*;
#[cfg(verus_keep_ghost)]
use crate::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::View; // over the prelude's trait
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- One call, two requests
/// Two items of one call, and a body value of each.
pub ghost struct TwoItems {
    /// The item that missed.
    pub i: int,
    /// The other item.
    pub i2: int,
    /// The first item of the run that item `i2` ends: no item of the run takes a value from one
    /// before it (`run_sound`). `i2` itself where a call takes one step of a request.
    pub from: int,
    /// The body value.
    pub bi: int,
}

/// **One item missed, another did not.** Item `x.i` is one request's item and `x.i2` another's, in
/// one call; no item of the run that `x.i2` ends, the items that it takes values from among them,
/// faulted or missed. Every value of `x.i` is `Fault` in the valuation, and every value of `x.i2`
/// is the one the kernel computed, whatever `x.i` holds.
pub proof fn lemma_miss_contained(
    w: EvaluationContext,
    u: Unit,
    k: KernelContract,
    ev: UnitEvent,
    names: Names,
    env0: Env,
    x: TwoItems,
)
    requires
        binding_ok(w, k, u.binding, ev.args, names, entry(ev)),
        0 <= x.i < item_count(entry(ev), ev.args, k),
        0 <= x.i2 < item_count(entry(ev), ev.args, k),
        0 <= x.bi < k.body.len(),
        item_missed(sem_of(w), k, ev, x.i),
        run_sound(UnitRun { sem: sem_of(w), k, b: u.binding, ev, names, env: env0 }, x.from, x.i2),
    ensures
        x.i < x.from || x.i2 < x.i,
        body_value_id(entry(ev), ev.args, names, u.binding, x.i, x.bi) is Some,
        body_value_id(entry(ev), ev.args, names, u.binding, x.i2, x.bi) is Some,
        extend(w, u, k, ev, names, env0)[body_value_id(
            entry(ev),
            ev.args,
            names,
            u.binding,
            x.i,
            x.bi,
        ).unwrap()] == Outcome::Fault,
        unit_misses(sem_of(w), k, u.binding, ev, names).contains(
            body_value_id(entry(ev), ev.args, names, u.binding, x.i, x.bi).unwrap(),
        ),
        extend(w, u, k, ev, names, env0)[body_value_id(
            entry(ev),
            ev.args,
            names,
            u.binding,
            x.i2,
            x.bi,
        ).unwrap()] == Outcome::Ok(ev.body_values[(x.i2, x.bi)]),
{
    reveal(item_tainted);
    reveal(unit_misses);
    let sem = sem_of(w);
    let r = UnitRun { sem: sem_of(w), k, b: u.binding, ev, names, env: env0 };
    assert(binding_ok_opaque(w, k, u.binding, ev.args, names, entry(ev))) by {
        reveal(binding_ok_opaque);
    }
    lemma_run_item(r, x.from, x.i2, x.i);
    lemma_neighbor_isolation(w, u, r, x.from, x.i2, x.bi);
    lemma_bok_inst(w, k, u.binding, ev.args, names, entry(ev), x.i, x.bi);
    lemma_extend_at(false, w, u, k, ev, names, env0, x.i, x.bi);
    lemma_body_faulted_at(r, x.i, x.bi);
    let ib = (x.i, x.bi);
    assert(body_value_id(entry(ev), ev.args, names, u.binding, ib.0, ib.1) is Some);
}

// ---------------------------------------------------------------- The cone
/// Each value of `p` is an input of the one before it.
#[verifier::opaque]
pub open spec fn read_down(w: EvaluationContext, p: Seq<ValueId>) -> bool {
    forall|m: int| 0 <= m < p.len() - 1 ==> #[trigger] input_of(w, p[m], p[m + 1])
}

/// `x` is an input value of `v`.
#[verifier::opaque]
pub open spec fn input_of(w: EvaluationContext, v: ValueId, x: ValueId) -> bool {
    exists|a: int, j: int|
        0 <= a < input_ids(w.operator_graph, w.step_graph, v).len() && 0 <= j < input_ids(
            w.operator_graph,
            w.step_graph,
            v,
        )[a].len() && #[trigger] input_ids(w.operator_graph, w.step_graph, v)[a][j] == x
}

/// A set closed under inputs that holds the first value of a path holds the last.
proof fn lemma_path_in(w: EvaluationContext, s: ISet<ValueId>, p: Seq<ValueId>, m: int)
    requires
        ancestor_closed(w, s),
        read_down(w, p),
        0 <= m < p.len(),
        s.contains(p[0]),
    ensures
        s.contains(p[m]),
    decreases m,
{
    reveal(read_down);
    reveal(input_of);
    if m > 0 {
        lemma_path_in(w, s, p, m - 1);
        assert(input_of(w, p[m - 1], p[(m - 1) + 1]));
    }
}

/// **A bad cone is caught**: a value that a tainted value reaches, through any number of reads, is
/// not clean. So the claim says nothing of it.
pub proof fn lemma_cone_caught(w: EvaluationContext, taint: ISet<ValueId>, p: Seq<ValueId>)
    requires
        p.len() >= 1,
        read_down(w, p),
        taint.contains(p.last()),
    ensures
        !clean(w, taint, p[0]),
{
    if clean(w, taint, p[0]) {
        let s = choose|s: ISet<ValueId>|
            s.contains(p[0]) && ancestor_closed(w, s) && forall|x: ValueId| #[trigger]
                s.contains(x) ==> !taint.contains(x);
        lemma_path_in(w, s, p, p.len() - 1);
        assert(false);
    }
}

/// Clean of two sets, each by its own closed set, is clean of both: the meet of two closed sets is
/// closed.
pub proof fn lemma_clean_both(w: EvaluationContext, a: ISet<ValueId>, b: ISet<ValueId>, id: ValueId)
    ensures
        clean(w, a.union(b), id) <==> clean(w, a, id) && clean(w, b, id),
{
    if clean(w, a, id) && clean(w, b, id) {
        let s = choose|s: ISet<ValueId>|
            s.contains(id) && ancestor_closed(w, s) && forall|x: ValueId| #[trigger]
                s.contains(x) ==> !a.contains(x);
        let t = choose|t: ISet<ValueId>|
            t.contains(id) && ancestor_closed(w, t) && forall|x: ValueId| #[trigger]
                t.contains(x) ==> !b.contains(x);
        let m = s.intersect(t);
        assert(ancestor_closed(w, m)) by {
            assert forall|x: ValueId, i: int, j: int|
                #![trigger m.contains(x), input_ids(w.operator_graph, w.step_graph, x)[i][j]]
                m.contains(x) && 0 <= i < input_ids(w.operator_graph, w.step_graph, x).len() && 0
                    <= j < input_ids(w.operator_graph, w.step_graph, x)[i].len() implies m.contains(
                input_ids(w.operator_graph, w.step_graph, x)[i][j],
            ) by {
                assert(s.contains(x) && t.contains(x));
            }
        }
        assert(m.contains(id));
        assert(forall|x: ValueId| #[trigger] m.contains(x) ==> !a.union(b).contains(x));
    }
    if clean(w, a.union(b), id) {
        let s = choose|s: ISet<ValueId>|
            s.contains(id) && ancestor_closed(w, s) && forall|x: ValueId| #[trigger]
                s.contains(x) ==> !a.union(b).contains(x);
        assert(forall|x: ValueId| #[trigger] s.contains(x) ==> !a.contains(x) && !b.contains(x));
    }
}

// ---------------------------------------------------------------- A call that shows it: two items,
// one wrong
/// `c`, over no variable.
pub open spec fn constant_affine(c: int) -> Affine {
    Affine {
        linear: Linear { constant: c, terms: Seq::empty(), stride_terms: Seq::empty() },
        words: Seq::empty(),
    }
}

/// Item `i`'s one byte: byte `i` of buffer 0.
pub open spec fn item_byte_view() -> View {
    let cell = Cell {
        buffer: BufferId(0),
        offset: Affine {
            linear: Linear {
                constant: 0,
                terms: seq![(1, Var::Dim(DimId(0)))],
                stride_terms: Seq::empty(),
            },
            words: Seq::empty(),
        },
        dtype: DType { width: 1 },
    };
    let one = constant_affine(1).linear;
    View {
        rank: 3,
        bounds: seq![constant_affine(2).linear, one, one],
        guards: Seq::empty(),
        cells: seq![cell],
        write_units: seq![cell],
        codec: CodecId(0),
        lane: constant_affine(0).linear,
    }
}

/// Two items; each computes one number from nothing and stores it.
pub open spec fn two_item_contract() -> KernelContract {
    let e = AtomicEvent {
        launches: Seq::empty(),
        preds: Seq::empty(),
        reads: Seq::empty(),
        writes: seq![item_byte_view()],
        int_pre: Seq::empty(),
        int_post: Seq::empty(),
    };
    KernelContract {
        events: seq![e],
        items: constant_affine(2),
        inputs: Seq::empty(),
        body: seq![BodyNode { op: OpId(0), args: Seq::empty(), len: constant_affine(1) }],
        outputs: seq![
            Output {
                view: item_byte_view(),
                source: Operand::Body(0),
                live: Seq::empty(),
                pin: no_pin(),
            },
        ],
    }
}

/// The operator's one right answer is 1. A byte's value is its number.
pub open spec fn two_item_semantics() -> Sem {
    let one = |op: OpId, ins: Seq<Seq<Tensor>>| Some(seq![1real]);
    Sem {
        policy: OperatorSemantics {
            rel: |op: OpId, ins: Seq<Seq<Tensor>>, t: Tensor| t == seq![1real],
            exact: one,
        },
        codecs: byte_codecs(),
    }
}

/// A byte is its number.
pub open spec fn byte_codecs() -> CodecEnv {
    CodecEnv {
        decode: |c: CodecId, lane: int, bs: Seq<Seq<u8>>| Scalar::Finite(bs[0][0] as int as real),
        float: ISet::empty(),
    }
}

/// Item `i`'s byte.
pub open spec fn item_byte_addr(i: int) -> Addr {
    Addr { device: DeviceId(0), offset: i }
}

/// Item 0 left `a` and item 1 left `b`. Another buffer begins at item 1's byte; no contract here
/// names it.
pub open spec fn two_items_ran(a: u8, b: u8) -> UnitEvent {
    let args = Args {
        ints: IMap::empty(),
        base: IMap::empty().insert(BufferId(0), item_byte_addr(0)).insert(
            BufferId(1),
            item_byte_addr(1),
        ),
    };
    let m1 = Mem {
        bytes: IMap::new(
            |x: Addr| x == item_byte_addr(0) || x == item_byte_addr(1),
            |x: Addr|
                if x.offset == 0 {
                    a
                } else {
                    b
                },
        ),
    };
    let both = ISet::new(|x: Addr| x == item_byte_addr(0) || x == item_byte_addr(1));
    let e = EventExecution {
        m0: Mem { bytes: IMap::empty() },
        m1,
        loads: ISet::empty(),
        stores: both,
    };
    UnitEvent {
        args,
        events: seq![e],
        body_values: IMap::new(
            |p: (int, int)| true,
            |p: (int, int)|
                seq![
                    if p.0 == 0 {
                        a as int as real
                    } else {
                        b as int as real
                    },
                ],
        ),
    }
}

/// The value of each term the items use.
pub(crate) proof fn lemma_two_item_terms(m: Mem, args: Args, pt: Point)
    ensures
        forall|c: int| #[trigger] eval_affine(m, args, pt, constant_affine(c)) == Some(c),
        forall|c: int| #[trigger] eval_linear(args, pt, constant_affine(c).linear) == Some(c),
        pt.len() >= 1 ==> eval_affine(m, args, pt, item_byte_view().cells[0].offset) == Some(pt[0]),
{
    reveal_with_fuel(sum_terms, 2);
    reveal_with_fuel(sum_strides, 1);
    reveal_with_fuel(sum_words, 1);
    assert forall|c: int| #[trigger]
        eval_linear(args, pt, constant_affine(c).linear) == Some(c) by {
        let l = constant_affine(c).linear;
        assert(l.terms.len() == 0 && l.stride_terms.len() == 0);
        assert(sum_terms(args, pt, l.terms, 0) == Some(0int));
        assert(sum_strides(args, pt, l.stride_terms, 0) == Some(0int));
    }
    assert forall|c: int| #[trigger] eval_affine(m, args, pt, constant_affine(c)) == Some(c) by {
        assert(eval_linear(args, pt, constant_affine(c).linear) == Some(c));
        assert(constant_affine(c).words.len() == 0);
        assert(sum_words(m, args, pt, constant_affine(c).words, 0) == Some(0int));
    }
    if pt.len() >= 1 {
        let l = item_byte_view().cells[0].offset.linear;
        assert(l.terms.len() == 1 && l.terms[0] == (1int, Var::Dim(DimId(0)))
            && l.stride_terms.len() == 0 && l.constant == 0);
        assert(var_val(args, pt, l.terms[0].1) == Some(pt[0]));
        assert(sum_terms(args, pt, l.terms, 0) == Some(0int));
        assert(sum_terms(args, pt, l.terms, 1) == Some(0 + 1 * pt[0]));
        assert(sum_strides(args, pt, l.stride_terms, 0) == Some(0int));
        assert(eval_linear(args, pt, l) == Some(pt[0]));
        assert(item_byte_view().cells[0].offset.words.len() == 0);
        assert(sum_words(m, args, pt, item_byte_view().cells[0].offset.words, 0) == Some(0int));
    }
}

/// The byte that an item's point shows is the one that the item left.
proof fn lemma_item_shows(a: u8, b: u8, pt: Point)
    requires
        pt.len() == 3 && (pt[0] == 0 || pt[0] == 1),
    ensures
        view_scalar(
            byte_codecs(),
            exit(two_items_ran(a, b)),
            two_items_ran(a, b).args,
            item_byte_view(),
            pt,
        ) == Some(
            Scalar::Finite(
                if pt[0] == 0 {
                    a as int as real
                } else {
                    b as int as real
                },
            ),
        ),
{
    let ev = two_items_ran(a, b);
    let args = ev.args;
    let v = item_byte_view();
    lemma_two_item_terms(exit(ev), args, pt);
    let at = item_byte_addr(pt[0]);
    assert(addr_plus(item_byte_addr(0), pt[0]) == at);
    assert(cell_addr(exit(ev), args, pt, v.cells[0]) == Some(at));
    assert(addr_plus(at, 0) == at);
    let got = read_bytes(exit(ev), at, 1);
    assert(got is Some);
    assert(got.unwrap()[0] == (if pt[0] == 0 {
        a
    } else {
        b
    }));
    assert(cell_value(exit(ev), args, pt, v.cells[0]) == got);
}

/// A point of the items' view is `[i, 0, 0]`, and its element is item `i`'s byte.
pub(crate) proof fn lemma_item_point(a: u8, b: u8, m: Mem, pt: Point)
    requires
        point_ok(m, two_items_ran(a, b).args, item_byte_view(), pt),
    ensures
        pt.len() == 3 && (pt[0] == 0 || pt[0] == 1) && pt[1] == 0 && pt[2] == 0,
        cell_addr(m, two_items_ran(a, b).args, pt, item_byte_view().cells[0]) == Some(
            item_byte_addr(pt[0]),
        ),
        view_scalar(
            byte_codecs(),
            exit(two_items_ran(a, b)),
            two_items_ran(a, b).args,
            item_byte_view(),
            pt,
        ) == Some(
            Scalar::Finite(
                if pt[0] == 0 {
                    a as int as real
                } else {
                    b as int as real
                },
            ),
        ),
{
    let ev = two_items_ran(a, b);
    let args = ev.args;
    let v = item_byte_view();
    assert(pt.len() == 3);
    lemma_two_item_terms(m, args, pt);
    assert(v.bounds[0] == constant_affine(2).linear && v.bounds[1] == constant_affine(1).linear
        && v.bounds[2] == constant_affine(1).linear);
    assert(eval_linear(args, pt, v.bounds[0]) == Some(2int) && eval_linear(args, pt, v.bounds[1])
        == Some(1int) && eval_linear(args, pt, v.bounds[2]) == Some(1int));
    assert(addr_plus(item_byte_addr(0), pt[0]) == item_byte_addr(pt[0]));
    lemma_item_shows(a, b, pt);
}

/// Item `i` is right exactly when it left 1.
proof fn lemma_item_ok(a: u8, b: u8, i: int)
    requires
        i == 0 || i == 1,
    ensures
        item_ok(two_item_semantics(), two_item_contract(), two_items_ran(a, b), i) <==> (if i == 0 {
            a
        } else {
            b
        }) == 1,
        !item_faulted(two_item_semantics().codecs, two_item_contract(), two_items_ran(a, b), i),
        mirrors_agree(two_item_semantics().codecs, two_item_contract(), two_items_ran(a, b), i),
{
    let (k, ev, sem) = (two_item_contract(), two_items_ran(a, b), two_item_semantics());
    let left = if i == 0 {
        a
    } else {
        b
    };
    lemma_two_item_terms(entry(ev), ev.args, seq![i]);
    let ins = item_inputs(sem.codecs, entry(ev), ev.args, k, i);
    assert(ins is Some);
    let t = seq![left as int as real];
    assert(ev.body_values[(i, 0int)] == t);
    assert(t == seq![1real] <==> left == 1) by {
        if left != 1 {
            assert(t[0] != 1real);
        }
    }
    assert forall|o: int, pt: Point|
        0 <= o < k.outputs.len() && #[trigger] point_ok(exit(ev), ev.args, k.outputs[o].view, pt)
            && pt.len() >= 3 && pt[0] == i implies pt[1] == 0 && pt[2] == 0 && view_scalar(
        sem.codecs,
        exit(ev),
        ev.args,
        k.outputs[o].view,
        pt,
    ) == Some(Scalar::Finite(t[0])) by {
        lemma_item_point(a, b, exit(ev), pt);
    }
    assert(operand_vals(k, ev, ins.unwrap(), i, k.outputs[0].source) == seq![t]);
    assert(body_len(entry(ev), ev.args, k, i, 0) == Some(1int));
    if left == 1 {
        assert forall|bi: int|
            0 <= bi < k.body.len() implies #[trigger] ev.body_values.contains_key((i, bi))
            && body_len(entry(ev), ev.args, k, i, bi) == Some(ev.body_values[(i, bi)].len() as int)
            && (sem.policy.rel)(
            k.body[bi].op,
            body_ins(k, ev, ins.unwrap(), i, bi),
            ev.body_values[(i, bi)],
        ) by {
            assert(bi == 0);
        }
        assert(item_ok(sem, k, ev, i));
    } else {
        assert(ev.body_values.contains_key((i, 0int)));
        assert(!item_ok(sem, k, ev, i));
    }
}

/// The bytes of the two items are what the view writes.
proof fn lemma_two_item_event(a: u8, b: u8)
    ensures
        event_ok(
            two_item_contract().events[0],
            two_items_ran(a, b).args,
            two_items_ran(a, b).events[0],
        ),
{
    let (k, ev) = (two_item_contract(), two_items_ran(a, b));
    let (e, se) = (k.events[0], ev.events[0]);
    assert forall|x: Addr| #[trigger] se.stores.contains(x) implies views_write_bytes(
        se.m0,
        ev.args,
        e.writes,
    ).contains(x) by {
        lemma_item_byte(
            a,
            b,
            if x == item_byte_addr(0) {
                0int
            } else {
                1
            },
        );
        assert(view_write_bytes(se.m0, ev.args, e.writes[0]).contains(x));
    }
}

/// Item `i`'s byte is one the view writes.
proof fn lemma_item_byte(a: u8, b: u8, i: int)
    requires
        i == 0 || i == 1,
    ensures
        view_write_bytes(
            two_items_ran(a, b).events[0].m0,
            two_items_ran(a, b).args,
            item_byte_view(),
        ).contains(item_byte_addr(i)),
{
    let (m, args, v, pt) = (
        two_items_ran(a, b).events[0].m0,
        two_items_ran(a, b).args,
        item_byte_view(),
        seq![i, 0int, 0int],
    );
    lemma_two_item_terms(m, args, pt);
    assert(v.bounds[0] == constant_affine(2).linear && v.bounds[1] == constant_affine(1).linear
        && v.bounds[2] == constant_affine(1).linear);
    assert(point_ok(m, args, v, pt));
    lemma_item_point(a, b, m, pt);
    assert(cell_bytes(m, args, pt, v.write_units[0]).contains(item_byte_addr(i)));
    assert(cells_bytes(m, args, pt, v.write_units).contains(item_byte_addr(i)));
}

/// Item 1 is right beside a wrong item 0, so it is not tainted: a miss taints its own item alone.
/// What an item is and what the call left are hidden here: the claim follows from what
/// `lemma_item_ok` says of item 1.
proof fn lemma_other_item_untainted()
    ensures
        !item_tainted(two_item_semantics(), two_item_contract(), two_items_ran(2, 1), 1),
{
    hide(item_ok);
    hide(item_faulted);
    hide(mirrors_agree);
    hide(item_count);
    hide(two_item_contract);
    hide(two_item_semantics);
    hide(two_items_ran);
    lemma_item_ok(2, 1, 1);
    reveal(item_tainted);
}

/// **A call that shows it.** Item 0 leaves 2 where 1 is right, and item 1 leaves 1. The call does
/// not meet its contract, so a premise that asks `meets` of every unit is false and says nothing of
/// item 1. The frame half holds; item 0 is a miss; item 1 keeps its claim.
pub proof fn lemma_one_item_wrong()
    ensures
        !meets(two_item_contract(), two_item_semantics(), two_items_ran(2, 1)),
        meets_frame(two_item_contract(), two_item_semantics().codecs, two_items_ran(2, 1)),
        item_missed(two_item_semantics(), two_item_contract(), two_items_ran(2, 1), 0),
        !item_tainted(two_item_semantics(), two_item_contract(), two_items_ran(2, 1), 1),
{
    reveal(meets_frame);
    let (k, ev, sem) = (two_item_contract(), two_items_ran(2, 1), two_item_semantics());
    lemma_item_ok(2, 1, 0);
    lemma_other_item_untainted();
    lemma_two_item_event(2, 1);
    lemma_two_item_terms(entry(ev), ev.args, Seq::empty());
    assert(item_count(entry(ev), ev.args, k) == 2);
    assert(all_int_pre(k, ev));
    assert forall|i: int| 0 <= i < 2 implies #[trigger] copies_exact(sem.codecs, k, ev, i) by {}
    if meets(k, sem, ev) {
        assert(!item_ok(sem, k, ev, 0));
        assert(false);
    }
}

} // verus!
