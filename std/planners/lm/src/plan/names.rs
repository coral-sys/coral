//! Which values of the graph a contract's buffers hold, and how its names speak of them.
use super::visit;
use crate::walk::Item;
use coral_plan_schema::data::{
    AffineWire, BindingWire, ContractWire, NodeIdWire, OperandWire, TargetWire, VarWire, ViewWire,
};
use coral_plan_schema::graph::{ModelGraph, Reach};
use coral_plan_schema::ids::BufferIxWire;

/// Whether a covered node reads `n` over many steps or from the step before, from what is kept on
/// the device. A read over the feed edge does not count, since it finds the last picks, and neither
/// does that of an auxiliary input.
pub(super) fn reads_back(graph: &ModelGraph, covered: &[Item], n: u64) -> bool {
    covered.iter().any(|it| {
        matches!(it, Item::Compute(_))
            && graph.nodes[it.node().0 as usize]
                .inputs
                .iter()
                .any(|(s, r)| {
                    s.0 == n && !matches!(r, Reach::Now | Reach::Fed | Reach::AuxiliaryInput(_))
                })
    })
}

/// The expression is coordinate 0 alone.
pub(super) fn is_row(a: &AffineWire) -> bool {
    a.words.is_empty()
        && a.linear.constant == 0
        && a.linear.stride_terms.is_empty()
        && matches!(a.linear.terms[..], [(1, VarWire::Dim(0))])
}

/// The name is of the step before the item's own: its group is the constant -3.
pub(super) fn one_step_back(t: &TargetWire) -> bool {
    let g = &t.group;
    g.words.is_empty()
        && g.linear.constant == -3
        && g.linear.terms.is_empty()
        && g.linear.stride_terms.is_empty()
}

/// The names of what buffer `b` holds, each of an input port (`false`) or an output (`true`). A
/// port that never has a member reads nothing there and is left out.
pub(super) fn held_targets<'t>(
    c: &'t ContractWire,
    binding: &'t BindingWire,
    b: BufferIxWire,
) -> impl Iterator<Item = (&'t TargetWire, bool)> {
    let none = |a: &AffineWire| {
        a.words.is_empty()
            && a.linear.constant == 0
            && a.linear.terms.is_empty()
            && a.linear.stride_terms.is_empty()
    };
    let ports = c
        .inputs
        .iter()
        .zip(&binding.inputs)
        .filter(move |(p, _)| !none(&p.members));
    let ports = ports.map(|(p, t)| (&p.view, t, false));
    let outputs = c
        .outputs
        .iter()
        .zip(&binding.outputs)
        .map(|(o, t)| (&o.view, t, true));
    ports
        .chain(outputs)
        .filter(move |(v, _, _)| visit::view_cells(v).contains(&b))
        .map(|(_, t, out)| (t, out))
}

/// The graph values bound to buffer `b`, each through an input port (`false`) or an output
/// (`true`).
pub(super) fn held_nodes(
    c: &ContractWire,
    binding: &BindingWire,
    b: BufferIxWire,
) -> Vec<(NodeIdWire, bool)> {
    let mut out: Vec<(NodeIdWire, bool)> = vec![];
    for (t, stored) in held_targets(c, binding, b) {
        if !out.iter().any(|(n, x)| *n == t.node && *x == stored) {
            out.push((t.node.clone(), stored));
        }
    }
    out
}

/// Whether every value in buffer `b` is an output that shows the very value of one of the unit's
/// own ports: a second copy of what the unit reads, or a store that keeps rows as they are. `false`
/// if a port reads `b` or no output is there.
pub(super) fn shows_inputs(c: &ContractWire, binding: &BindingWire, b: BufferIxWire) -> bool {
    let read = c
        .inputs
        .iter()
        .any(|p| visit::view_cells(&p.view).contains(&b));
    let mut there = c
        .outputs
        .iter()
        .zip(&binding.outputs)
        .filter(|(o, _)| visit::view_cells(&o.view).contains(&b))
        .peekable();
    let of_port = |p: u64| usize::try_from(p).ok().and_then(|p| binding.inputs.get(p));
    let shown = |source: &OperandWire, t: &TargetWire| match source {
        OperandWire::Input(p) => of_port(*p).is_some_and(|i| i.node == t.node),
        OperandWire::Body(_) | OperandWire::Carry { .. } | OperandWire::Extended { .. } => false,
    };
    !read && there.peek().is_some() && there.all(|(o, t)| shown(&o.source, t))
}

/// The byte where a view of value `t` has the value's first number, in the record's first row if
/// the value has rows. The view may show later numbers or rows only, so the byte may lie before its
/// buffer. `None` if a word of memory gives the place.
pub(super) fn first_number(v: &ViewWire, t: &TargetWire) -> Option<i64> {
    let cell = v
        .cells
        .first()
        .filter(|x| x.offset.words.is_empty() && t.element.words.is_empty())?;
    let before = t
        .element
        .linear
        .constant
        .checked_mul(i64::try_from(cell.width).ok()?)?;
    let first = cell.offset.linear.constant.checked_sub(before)?;
    // A name `row b + i`: row 0 lies `b` rows before the view's first.
    let of_rows = t.group.words.is_empty()
        && t.group.linear.terms.is_empty()
        && t.group.linear.constant == -2;
    match &t.index.linear.terms[..] {
        [(1, row @ VarWire::Dim(_))]
            if of_rows && t.index.words.is_empty() && t.index.linear.constant != 0 =>
        {
            let bytes: i64 = cell
                .offset
                .linear
                .terms
                .iter()
                .filter(|(_, v)| v == row)
                .map(|(k, _)| *k)
                .sum();
            first.checked_sub(bytes.checked_mul(t.index.linear.constant)?)
        }
        _ => Some(first),
    }
}

/// The byte of buffer `b` where the contract has the first number of value `node` (its base node
/// and `sub`), by the first port or output that holds it there. `None` if there is none, or if a
/// word of memory gives the place.
pub(super) fn begins_at(
    c: &ContractWire,
    binding: &BindingWire,
    b: BufferIxWire,
    node: (u64, u64),
) -> Option<i64> {
    let ports = c.inputs.iter().map(|p| &p.view).zip(&binding.inputs);
    let outputs = c.outputs.iter().map(|o| &o.view).zip(&binding.outputs);
    let mut held = ports
        .chain(outputs)
        .filter(|(_, t)| (t.node.base.0, t.node.sub) == node);
    held.find(|(v, _)| v.cells.first().is_some_and(|x| x.buffer == b))
        .and_then(|(v, t)| first_number(v, t))
}

#[cfg(test)]
mod tests {
    use super::*;
    use coral_plan_schema::data::{CellWire, LinearWire, OperandWire, OutputWire, PortWire};
    use coral_plan_schema::ids::NodeIxWire;

    fn num(constant: i64) -> AffineWire {
        AffineWire {
            linear: LinearWire {
                constant,
                terms: vec![],
                stride_terms: vec![],
            },
            words: vec![],
        }
    }

    fn view(b: u64, from: i64) -> ViewWire {
        let cells = vec![CellWire {
            buffer: BufferIxWire(b),
            offset: num(from),
            width: 2,
        }];
        let lane = num(0).linear;
        ViewWire {
            rank: 0,
            bounds: vec![],
            guards: vec![],
            cells,
            write_units: vec![],
            codec: 0,
            lane,
        }
    }

    fn target(base: u64) -> TargetWire {
        let node = NodeIdWire {
            base: NodeIxWire(base),
            sub: 0,
        };
        TargetWire {
            node,
            group: num(-2),
            index: num(0),
            element: num(0),
            pin: None,
        }
    }

    /// A kernel that rotates the end of a row in place: the row, value 7, starts at byte 0 of
    /// buffer 1, and the rotated end, value 8, at byte 1,024. A second port reads value 8 at the
    /// start of buffer 2.
    #[test]
    fn a_value_begins_where_the_contract_has_it_in_that_buffer() {
        let port = |v| PortWire {
            view: v,
            members: num(1),
            zero: vec![],
            mirror: None,
            pin: None,
        };
        let end = OutputWire {
            view: view(1, 1024),
            source: OperandWire::Body(0),
            live: vec![],
            pin: None,
        };
        let c = ContractWire {
            events: vec![],
            items: num(1),
            inputs: vec![port(view(1, 0)), port(view(2, 0))],
            body: vec![],
            outputs: vec![end],
        };
        let binding = BindingWire {
            body_nodes: vec![],
            item_group: num(-2),
            item_index: num(0),
            inputs: vec![target(7), target(8)],
            outputs: vec![target(8)],
        };
        let at = |b, node| begins_at(&c, &binding, BufferIxWire(b), (node, 0));
        assert_eq!(
            [at(1, 7), at(1, 8), at(2, 8), at(2, 7)],
            [Some(0), Some(1024), Some(0), None]
        );
    }

    /// A view that shows a value from its fourth number on, with two bytes a number: the value
    /// begins six bytes before the view, wherever that is.
    #[test]
    fn a_view_of_later_numbers_says_where_the_first_one_would_be() {
        let later = TargetWire {
            element: num(3),
            ..target(8)
        };
        assert_eq!(
            [1024, 0].map(|from| first_number(&view(1, from), &later)),
            [Some(1018), Some(-6)]
        );
        assert_eq!(first_number(&view(1, 1024), &target(8)), Some(1024));
    }
}
