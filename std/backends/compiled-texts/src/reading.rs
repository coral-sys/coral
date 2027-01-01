//! **What the emitter reads of a contract is what the start judges**: the plan is checked as
//! `coral_plan_ir`'s data, which `coral_plan_verifier::from_wire` makes of the plain data that the
//! emitter reads. Of two that are the same by its words, the emitter's reading and the checked
//! data's meaning are one, for every type of a contract (`lemma_contract`).
//!
//! It says nothing of which contract a text was written for: the emitter reads a plan when the
//! texts are made, and the start judges its own.
#[cfg(verus_keep_ghost)]
use coral_lowering_stablehlo::meaning::wire::*;
#[cfg(verus_keep_ghost)]
use coral_plan_ir::data::*;
#[cfg(verus_keep_ghost)]
use coral_plan_schema::data::*;
#[cfg(verus_keep_ghost)]
use coral_plan_verifier::{from_wire::*, model_wire::*};
#[cfg(verus_keep_ghost)]
use coral_spec::model::value::WordKindData;
use vstd::prelude::*;

verus! {

/// A variable.
pub proof fn lemma_var(w: VarWire, m: VarData)
    requires
        same_var(w, m),
    ensures
        read_var(w) == m.den(),
{
    reveal(same_var);
    reveal(same_param_ix);
}

/// A sum of variables.
pub proof fn lemma_linear(w: LinearWire, m: LinearData)
    requires
        same_linear(w, m),
    ensures
        read_linear(w) == m.den(),
{
    reveal(same_linear);
    let (read, den) = (read_linear(w), m.den());
    assert(read.terms =~= den.terms) by {
        reveal(same_list);
        reveal(same_term);
        assert forall|i: int| 0 <= i < w.terms@.len() implies #[trigger] read.terms[i]
            == den.terms[i] by {
            assert(same_term(w.terms@[i], m.terms@[i]));
            lemma_var(w.terms@[i].1, m.terms@[i].1);
        }
    }
    assert(read.stride_terms =~= den.stride_terms);
}

/// A list of sums.
proof fn lemma_linears(w: Seq<LinearWire>, m: Seq<LinearData>)
    requires
        same_list(w, m, |a: LinearWire, b: LinearData| same_linear(a, b)),
    ensures
        read_linears(w) == linears_den(m),
{
    assert(read_linears(w) =~= linears_den(m)) by {
        reveal(same_list);
        assert forall|i: int| 0 <= i < w.len() implies #[trigger] read_linears(w)[i] == linears_den(
            m,
        )[i] by {
            assert(same_linear(w[i], m[i]));
            lemma_linear(w[i], m[i]);
        }
    }
}

/// How a word is read.
pub proof fn lemma_word_kind(w: WordKindWire, m: WordKindData)
    requires
        same_word_kind(w, m),
    ensures
        read_word_kind(w) == m.den(),
{
    reveal(same_word_kind);
}

/// A word of a table.
pub proof fn lemma_word(w: WordWire, m: WordData)
    requires
        same_word(w, m),
    ensures
        read_word(w) == m.den(),
{
    reveal(same_word);
    reveal(same_buffer_ix);
    lemma_linear(w.index, m.index);
    lemma_word_kind(w.kind, m.kind);
}

/// A sum that reads words too.
pub proof fn lemma_affine(w: AffineWire, m: AffineData)
    requires
        same_affine(w, m),
    ensures
        read_affine(w) == m.den(),
{
    reveal(same_affine);
    lemma_linear(w.linear, m.linear);
    let (read, den) = (read_affine(w), m.den());
    assert(read.words =~= den.words) by {
        reveal(same_list);
        reveal(same_word_term);
        assert forall|i: int| 0 <= i < w.words@.len() implies #[trigger] read.words[i]
            == den.words[i] by {
            assert(same_word_term(w.words@[i], m.words@[i]));
            lemma_word(w.words@[i].1, m.words@[i].1);
        }
    }
}

/// A list of such sums.
proof fn lemma_affines(w: Seq<AffineWire>, m: Seq<AffineData>)
    requires
        same_list(w, m, |a: AffineWire, b: AffineData| same_affine(a, b)),
    ensures
        read_affines(w) == affines_den(m),
{
    assert(read_affines(w) =~= affines_den(m)) by {
        reveal(same_list);
        assert forall|i: int| 0 <= i < w.len() implies #[trigger] read_affines(w)[i] == affines_den(
            m,
        )[i] by {
            assert(same_affine(w[i], m[i]));
            lemma_affine(w[i], m[i]);
        }
    }
}

/// A cell.
pub proof fn lemma_cell(w: CellWire, m: CellData)
    requires
        same_cell(w, m),
    ensures
        read_cell(w) == m.den(),
{
    reveal(same_cell);
    reveal(same_buffer_ix);
    lemma_affine(w.offset, m.offset);
}

/// A list of cells.
proof fn lemma_cells(w: Seq<CellWire>, m: Seq<CellData>)
    requires
        same_list(w, m, |a: CellWire, b: CellData| same_cell(a, b)),
    ensures
        read_cells(w) == cells_den(m),
{
    assert(read_cells(w) =~= cells_den(m)) by {
        reveal(same_list);
        assert forall|i: int| 0 <= i < w.len() implies #[trigger] read_cells(w)[i] == cells_den(
            m,
        )[i] by {
            assert(same_cell(w[i], m[i]));
            lemma_cell(w[i], m[i]);
        }
    }
}

/// **A view.**
pub proof fn lemma_view(w: ViewWire, m: ViewData)
    requires
        same_view(w, m),
    ensures
        read_view(w) == m.den(),
{
    reveal(same_view);
    reveal(read_view);
    reveal(ViewData::den);
    lemma_linears(w.bounds@, m.bounds@);
    lemma_affines(w.guards@, m.guards@);
    lemma_cells(w.cells@, m.cells@);
    lemma_cells(w.write_units@, m.write_units@);
    lemma_linear(w.lane, m.lane);
}

/// A list of views.
proof fn lemma_views(w: Seq<ViewWire>, m: Seq<ViewData>)
    requires
        same_list(w, m, |a: ViewWire, b: ViewData| same_view(a, b)),
    ensures
        read_views(w) == views_den(m),
{
    assert(read_views(w) =~= views_den(m)) by {
        reveal(same_list);
        assert forall|i: int| 0 <= i < w.len() implies #[trigger] read_views(w)[i] == views_den(
            m,
        )[i] by {
            assert(same_view(w[i], m[i]));
            lemma_view(w[i], m[i]);
        }
    }
}

/// A pinned coordinate, where there is one.
pub proof fn lemma_pin(w: Option<PinWire>, m: Option<PinData>)
    requires
        same_option(w, m, |a: PinWire, b: PinData| same_pin(a, b)),
    ensures
        read_pin(w) == opt_pin(m),
{
    reveal(same_option);
    if let (Some(a), Some(b)) = (w, m) {
        reveal(same_pin);
        lemma_affines(a.guards@, b.guards@);
        lemma_linear(a.count, b.count);
    }
}

/// A name of the graph.
pub proof fn lemma_target(w: TargetWire, m: TargetData)
    requires
        same_target(w, m),
    ensures
        read_target(w) == m.den(),
{
    reveal(same_target);
    reveal(same_node_id);
    reveal(same_node_ix);
    lemma_affine(w.group, m.group);
    lemma_affine(w.index, m.index);
    lemma_affine(w.element, m.element);
    lemma_pin(w.pin, m.pin);
}

/// One side of a fact that two families are apart.
pub proof fn lemma_family(w: FamilyWire, m: FamilyData)
    requires
        same_family(w, m),
    ensures
        read_family(w) == m.den(),
{
    reveal(same_family);
    lemma_linears(w.bounds@, m.bounds@);
    lemma_affines(w.guards@, m.guards@);
    lemma_affine(w.value, m.value);
}

/// A fact about memory.
pub proof fn lemma_assert(w: AssertWire, m: AssertData)
    requires
        same_assert(w, m),
    ensures
        read_assert(w) == m.den(),
{
    reveal(same_assert);
    reveal(read_assert);
    reveal(AssertData::den);
    match (w, m) {
        (AssertWire::Stores { view, target }, AssertData::Stores { view: v, target: t }) => {
            lemma_view(view, v);
            lemma_target(target, t);
        },
        (
            AssertWire::AllHold { rank: _, bounds, guards, conclusion },
            AssertData::AllHold { rank: _, bounds: b, guards: g, conclusion: c },
        ) => {
            lemma_linears(bounds@, b@);
            lemma_affines(guards@, g@);
            lemma_affine(conclusion, c);
        },
        (
            AssertWire::Distinct { rank: _, bounds, guards, value },
            AssertData::Distinct { rank: _, bounds: b, guards: g, value: x },
        ) => {
            lemma_linears(bounds@, b@);
            lemma_affines(guards@, g@);
            lemma_affine(value, x);
        },
        (AssertWire::Apart { left, right }, AssertData::Apart { left: l, right: r }) => {
            lemma_family(left, l);
            lemma_family(right, r);
        },
        _ => {},
    }
}

/// A list of facts.
proof fn lemma_asserts(w: Seq<AssertWire>, m: Seq<AssertData>)
    requires
        same_list(w, m, |a: AssertWire, b: AssertData| same_assert(a, b)),
    ensures
        read_asserts(w) == asserts_den(m),
{
    assert(read_asserts(w) =~= asserts_den(m)) by {
        reveal(same_list);
        assert forall|i: int| 0 <= i < w.len() implies #[trigger] read_asserts(w)[i] == asserts_den(
            m,
        )[i] by {
            assert(same_assert(w[i], m[i]));
            lemma_assert(w[i], m[i]);
        }
    }
}

/// An argument of a launch.
pub proof fn lemma_arg(w: ArgWire, m: ArgData)
    requires
        same_arg(w, m),
    ensures
        read_arg(w) == m.den(),
{
    reveal(same_arg);
    reveal(read_arg);
    reveal(same_buffer_ix);
    match (w, m) {
        (ArgWire::Ptr { buffer: _, offset }, ArgData::Ptr { buffer: _, offset: o }) => {
            lemma_affine(offset, o);
        },
        (ArgWire::Scalar { value, width: _ }, ArgData::Scalar { value: x, width: _ }) => {
            lemma_affine(value, x);
        },
        _ => {},
    }
}

/// A launch.
pub proof fn lemma_launch(w: LaunchWire, m: LaunchData)
    requires
        same_launch(w, m),
    ensures
        read_launch(w) == m.den(),
{
    reveal(same_launch);
    reveal(read_launch);
    reveal(LaunchData::den);
    lemma_affines(w.grid@, m.grid@);
    lemma_affines(w.block@, m.block@);
    let (read, den) = (read_launch(w), m.den());
    assert(read.slots =~= den.slots) by {
        reveal(same_list);
        assert forall|i: int| 0 <= i < w.args@.len() implies #[trigger] read.slots[i]
            == den.slots[i] by {
            assert(same_arg(w.args@[i], m.args@[i]));
            lemma_arg(w.args@[i], m.args@[i]);
        }
    }
}

/// An event.
pub proof fn lemma_event(w: EventWire, m: EventData)
    requires
        same_event(w, m),
    ensures
        read_event(w) == m.den(),
{
    reveal(same_event);
    reveal(read_event);
    reveal(EventData::den);
    lemma_views(w.reads@, m.reads@);
    lemma_views(w.writes@, m.writes@);
    lemma_asserts(w.int_pre@, m.int_pre@);
    lemma_asserts(w.int_post@, m.int_post@);
    let (read, den) = (read_event(w), m.den());
    assert(read.preds =~= den.preds);
    assert(read.launches =~= den.launches) by {
        reveal(same_list);
        assert forall|i: int| 0 <= i < w.launches@.len() implies #[trigger] read.launches[i]
            == den.launches[i] by {
            assert(same_launch(w.launches@[i], m.launches@[i]));
            lemma_launch(w.launches@[i], m.launches@[i]);
        }
    }
}

/// An operand of the body.
pub proof fn lemma_operand(w: OperandWire, m: OperandData)
    requires
        same_operand(w, m),
    ensures
        read_operand(w) == m.den(),
{
    reveal(read_operand);
    reveal(same_operand);
    match (w, m) {
        (OperandWire::Carry { cont, .. }, OperandData::Carry { cont: c, .. }) => {
            lemma_affine(cont, c);
        },
        (
            OperandWire::Extended { init: _, body: _, count, own },
            OperandData::Extended { init: _, body: _, count: c, own: o },
        ) => {
            reveal(same_own_items);
            lemma_affine(count, c);
            lemma_affine(own.last, o.last);
        },
        _ => {},
    }
}

/// A port.
pub proof fn lemma_port(w: PortWire, m: PortData)
    requires
        same_port(w, m),
    ensures
        read_port(w) == m.den(),
{
    reveal(same_port);
    reveal(read_port);
    lemma_view(w.view, m.view);
    lemma_affine(w.members, m.members);
    lemma_affines(w.zero@, m.zero@);
    lemma_pin(w.pin, m.pin);
}

/// A node of the body.
pub proof fn lemma_body_node(w: BodyNodeWire, m: BodyNodeData)
    requires
        same_body_node(w, m),
    ensures
        read_body_node(w) == m.den(),
{
    reveal(same_body_node);
    lemma_affine(w.len, m.len);
    let (read, den) = (read_body_node(w), m.den());
    assert(read.args =~= den.args) by {
        reveal(same_list);
        assert forall|i: int| 0 <= i < w.args@.len() implies #[trigger] read.args[i]
            == den.args[i] by {
            assert(same_operand(w.args@[i], m.args@[i]));
            lemma_operand(w.args@[i], m.args@[i]);
        }
    }
}

/// An output.
pub proof fn lemma_output(w: OutputWire, m: OutputData)
    requires
        same_output(w, m),
    ensures
        read_output(w) == m.den(),
{
    reveal(same_output);
    lemma_view(w.view, m.view);
    lemma_operand(w.source, m.source);
    lemma_affines(w.live@, m.live@);
    lemma_pin(w.pin, m.pin);
}

/// **The contract that the emitter reads is the one that the start judges**, where the checked data
/// is the plain data's.
pub proof fn lemma_contract(w: ContractWire, m: ContractData)
    requires
        same_contract(w, m),
    ensures
        read_contract(w) == m.den(),
{
    reveal(same_contract);
    reveal(read_contract);
    reveal(ContractData::den);
    lemma_affine(w.items, m.items);
    let (read, den) = (read_contract(w), m.den());
    assert(read.events =~= den.events) by {
        reveal(same_list);
        assert forall|i: int| 0 <= i < w.events@.len() implies #[trigger] read.events[i]
            == den.events[i] by {
            assert(same_event(w.events@[i], m.events@[i]));
            lemma_event(w.events@[i], m.events@[i]);
        }
    }
    assert(read.inputs =~= den.inputs) by {
        reveal(same_list);
        assert forall|i: int| 0 <= i < w.inputs@.len() implies #[trigger] read.inputs[i]
            == den.inputs[i] by {
            assert(same_port(w.inputs@[i], m.inputs@[i]));
            lemma_port(w.inputs@[i], m.inputs@[i]);
        }
    }
    assert(read.body =~= den.body) by {
        reveal(same_list);
        assert forall|i: int| 0 <= i < w.body@.len() implies #[trigger] read.body[i]
            == den.body[i] by {
            assert(same_body_node(w.body@[i], m.body@[i]));
            lemma_body_node(w.body@[i], m.body@[i]);
        }
    }
    assert(read.outputs =~= den.outputs) by {
        reveal(same_list);
        assert forall|i: int| 0 <= i < w.outputs@.len() implies #[trigger] read.outputs[i]
            == den.outputs[i] by {
            assert(same_output(w.outputs@[i], m.outputs@[i]));
            lemma_output(w.outputs@[i], m.outputs@[i]);
        }
    }
}

} // verus!
