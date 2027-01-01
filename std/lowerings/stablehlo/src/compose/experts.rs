//! The experts of each row, over ranks: each chip has a part of every expert's inner width, and the
//! parts are added up over the chips ([`routed_sum`]). The values between are as wide as the taken
//! experts together, and no text has them.
use super::dense::Stands;
use super::ranks::Does;
use super::unit::{Reads, Unit};
use crate::checked::routed::{RoutedRole, SharedRole};
use crate::ir::Element;
use coral_plan_schema::data::OperandWire;
use coral_plan_schema::ids::BufferIxWire;

/// The sum over a row's experts whose parts the chips have, as the nodes of the first chip's part
/// say it.
#[derive(Clone, Debug)]
pub(super) struct RoutedSum {
    /// The rows.
    pub x: OperandWire,
    /// The numbers of each row's experts.
    pub ids: OperandWire,
    /// Their weights in the sum, behind the sum over the chips.
    pub weights: OperandWire,
    /// `[X, 2, F, D]`: of each expert the chip's part of its gate matrix, then of its up matrix.
    /// Experts behind the routed ones are not read.
    pub gate_up: BufferIxWire,
    /// `[X, D, F]`.
    pub down: BufferIxWire,
    /// The experts, how many a row takes, a row's numbers, a chip's part of the inner width and the
    /// word of the number format.
    pub sizes: RoutedSizes,
    /// Which node of the sum each of the nodes between is.
    pub roles: Vec<(usize, RoutedRole)>,
}

/// One chip's part of the experts' results, `[taken, D]` for a row, and the nodes and ports that
/// are inside it.
struct Part {
    x: OperandWire,
    ids: OperandWire,
    gate_up: BufferIxWire,
    down: BufferIxWire,
    inside: Vec<usize>,
    ports: Vec<usize>,
}

/// The nodes of one chip's part, in the order in which [`part_of_experts`] finds them.
const IN_A_PART: [RoutedRole; 6] = [
    RoutedRole::Part,
    RoutedRole::Inside,
    RoutedRole::Through(false),
    RoutedRole::Matrices(false),
    RoutedRole::Through(true),
    RoutedRole::Matrices(true),
];

/// The sizes of a routed sum: the experts, how many a row takes, a row's numbers, a chip's part of
/// the inner width, the number format.
pub(super) type RoutedSizes = [u64; 5];

/// Node `at` as the weighed sum over a row's experts, where the experts' results are the sum of a
/// part from each chip (`over_chips` says it of a node), with the nodes inside it and the ports
/// that read the matrices; `None` where it is none.
pub(super) fn routed_sum(
    unit: &Unit,
    reads: &[Reads],
    at: usize,
    over_chips: &dyn Fn(usize) -> bool,
) -> Option<(RoutedSum, Vec<usize>, Vec<usize>)> {
    let ("coral/expert-sum", &[taken, width, format], [weights, OperandWire::Body(sum)]) =
        node_of(unit, at)?
    else {
        return None;
    };
    let sum = usize::try_from(*sum).ok()?;
    let ("coral/add", words, parts) = node_of(unit, sum)? else {
        return None;
    };
    if !over_chips(sum) || words != [taken.checked_mul(width)?, parts.len() as u64, format] {
        return None;
    }
    let (mut first, mut inside, mut ports) = (None, vec![sum], vec![]);
    let mut sizes = None;
    let mut roles = vec![(sum, RoutedRole::Results)];
    for p in parts {
        let OperandWire::Body(p) = p else {
            return None;
        };
        let (of, part) = part_of_experts(unit, reads, usize::try_from(*p).ok()?)?;
        // All parts are of the same experts and as wide as each other.
        if of[1..3] != [taken, width] || of[4] != format || *sizes.get_or_insert(of) != of {
            return None;
        }
        inside.extend(&part.inside);
        roles.extend(part.inside.iter().copied().zip(IN_A_PART));
        ports.extend(&part.ports);
        first.get_or_insert(part);
    }
    let Part {
        x,
        ids,
        gate_up,
        down,
        ..
    } = first?;
    let weights = weights.clone();
    let sum = RoutedSum {
        x,
        ids,
        weights,
        gate_up,
        down,
        sizes: sizes?,
        roles,
    };
    Some((sum, inside, ports))
}

/// The sum over a row's experts and the shared one, whose parts the chips have, where one gate of
/// the shared one is every chip's.
#[derive(Clone, Debug)]
pub(super) struct GatedSum {
    /// The routed experts. The shared one stands behind them in the same two arrays.
    pub routed: RoutedSum,
    /// The weight of the shared expert's gate.
    pub share: OperandWire,
    /// The node that is the gate's score for all chips: chip 0's, the first of what all chips made.
    pub score: usize,
    /// Which node each of those beside the routed sum's own is.
    pub roles: Vec<(usize, SharedRole)>,
}

/// Node `at` as the sum of the routed experts (`routed` says it of a node) and the shared one
/// behind one gate for all chips; with the nodes inside it, of which other chips' stand in no text,
/// and the ports that read the matrices. `None` where it is none.
///
/// The gate is of the first score where the chips' scores stand side by side. So chip 0's alone is
/// read, and the text gives its gate to all in place of the row of scores.
pub(super) fn gated_sum<'r>(
    unit: &Unit,
    reads: &[Reads],
    at: usize,
    routed: &dyn Fn(usize) -> Option<&'r RoutedSum>,
    does: &dyn Fn(usize) -> Does,
) -> Option<(GatedSum, Vec<usize>, Vec<usize>)> {
    let body = |o: &OperandWire| match o {
        OperandWire::Body(j) => usize::try_from(*j).ok(),
        _ => None,
    };
    let ("coral/add", &[width, 2, format], [of_routed, of_shared]) = node_of(unit, at)? else {
        return None;
    };
    let (of_routed, of_shared) = (body(of_routed)?, body(of_shared)?);
    let sum = routed(of_routed)?;
    let ("coral/gated-sigmoid", gated, [score, parts]) = node_of(unit, of_shared)? else {
        return None;
    };
    let (score, joined) = (body(score)?, body(parts)?);
    let ("coral/slice", of_first, [scores]) = node_of(unit, score)? else {
        return None;
    };
    let scores = body(scores)?;
    let ("coral/concat", side_by_side, each) = node_of(unit, scores)? else {
        return None;
    };
    let first = body(each.first()?)?;
    let ("coral/matmul", scored, [x, share]) = node_of(unit, first)? else {
        return None;
    };
    let ("coral/add", added, parts) = node_of(unit, joined)? else {
        return None;
    };
    // Chip 0's part, which with its own arrays is every chip's.
    let part = body(parts.first()?)?;
    let ("coral/matmul", &[1, out, inner, rounded], [inside, down]) = node_of(unit, part)? else {
        return None;
    };
    let gate_and_up = body(inside)?;
    let ("coral/gated-silu", silu, [gate, up]) = node_of(unit, gate_and_up)? else {
        return None;
    };
    let (gate, up) = (body(gate)?, body(up)?);
    let half = inner.checked_mul(width)?;
    let one = |node: usize| match node_of(unit, node)? {
        ("coral/matmul", words, [of, matrix]) => {
            (words == [1, inner, width, format] && *of == sum.x).then_some(matrix)
        }
        _ => None,
    };
    let fits = does(score) == Does::Operator
        && does(scores) == Does::Gather
        && of_first == [1, each.len() as u64, 0, 1]
        && side_by_side.iter().all(|w| *w == 1)
        && does(joined) == Does::Sum
        && *x == sum.x
        && gated == [1, width, format]
        && scored == [1, 1, width, 1]
        && added == [width, parts.len() as u64, format]
        && (out, rounded) == (width, format)
        && silu == [inner, format];
    // The matrices of the last expert in the arrays of the routed ones.
    let array = |b| unit.array(b).ok();
    let last = array(sum.gate_up)?.shape.first()?.checked_sub(1)?;
    let laid = array(sum.gate_up)?.shape == [last + 1, 2, inner, width]
        && array(sum.down)?.shape == [last + 1, width, inner];
    let before = last.checked_mul(half)?;
    let mut ports = vec![];
    let mut stands = |o: &OperandWire, buffer: BufferIxWire, from: u64| {
        let OperandWire::Input(port) = o else {
            return None;
        };
        let port = usize::try_from(*port).ok()?;
        ports.push(port);
        let there = Reads::Numbers {
            buffer,
            format: Element::Bf16,
            at: Stands::Shared {
                first: from,
                count: half,
            },
        };
        (*reads.get(port)? == there).then_some(())
    };
    let both = before.checked_mul(2)?;
    stands(one(gate)?, sum.gate_up, both)?;
    stands(one(up)?, sum.gate_up, both.checked_add(half)?)?;
    stands(down, sum.down, before)?;
    if !fits || !laid {
        return None;
    }
    let roles = vec![
        (of_routed, SharedRole::Chosen),
        (of_shared, SharedRole::Opened),
        (score, SharedRole::Score),
        (scores, SharedRole::Scores),
        (first, SharedRole::OwnScore),
        (joined, SharedRole::Whole),
        (part, SharedRole::Part),
        (gate_and_up, SharedRole::Inside),
        (gate, SharedRole::Into(false)),
        (up, SharedRole::Into(true)),
    ];
    let inside = roles.iter().map(|(node, _)| *node).collect();
    let sum = GatedSum {
        routed: sum.clone(),
        share: share.clone(),
        score,
        roles,
    };
    Some((sum, inside, ports))
}

/// Operator, words and operands of node `at`.
fn node_of<'a>(unit: &'a Unit, at: usize) -> Option<(&'a str, &'a [u64], &'a [OperandWire])> {
    let node = unit.contract.body.get(at)?;
    let op = unit.policy.ops.get(node.op as usize)?;
    Some((&op.id, &op.attributes, &node.args))
}

/// Node `at` as what a chip's part of the inner width gives to the results of a row's experts: two
/// matrices cut out of one array, two products, the gate and the product back.
fn part_of_experts(unit: &Unit, reads: &[Reads], at: usize) -> Option<(RoutedSizes, Part)> {
    let body = |o: &OperandWire| match o {
        OperandWire::Body(j) => usize::try_from(*j).ok(),
        _ => None,
    };
    let ("coral/expert-product", back, [inner, ids, down]) = node_of(unit, at)? else {
        return None;
    };
    let &[experts, taken, part, width, 1, 0, all, 1, format] = back else {
        return None;
    };
    let gated = body(inner)?;
    let ("coral/gated-silu", words, [gate, up]) = node_of(unit, gated)? else {
        return None;
    };
    if all != experts || words != [taken.checked_mul(part)?, format] {
        return None;
    }
    let half = part.checked_mul(width)?;
    let both = half.checked_mul(2)?;
    let matrices = experts.checked_mul(both)?;
    let forward = [experts, taken, width, part, 0, 0, experts, 1, format];
    let mut inside = vec![at, gated];
    let mut one = |o: &OperandWire, first: u64| {
        let product = body(o)?;
        let ("coral/expert-product", words, [x, of, matrix]) = node_of(unit, product)? else {
            return None;
        };
        let slice = body(matrix)?;
        let ("coral/slice", cut, [whole]) = node_of(unit, slice)? else {
            return None;
        };
        inside.extend([product, slice]);
        let fits = words == forward && of == ids && cut == [experts, both, first, half];
        fits.then_some((x, whole))
    };
    let ((x, gate_up), (also, same)) = (one(gate, 0)?, one(up, half)?);
    if x != also || gate_up != same {
        return None;
    }
    let mut ports = vec![];
    let mut whole_matrices = |o: &OperandWire, n: u64, dims: &[u64]| {
        let OperandWire::Input(port) = o else {
            return None;
        };
        let port = usize::try_from(*port).ok()?;
        ports.push(port);
        let Reads::Numbers {
            buffer,
            format: Element::Bf16,
            at: Stands::Shared { first: 0, count },
        } = reads.get(port)?
        else {
            return None;
        };
        let array = unit.array(*buffer).ok()?;
        let [there, rest @ ..] = &array.shape[..] else {
            return None;
        };
        let laid = *there >= experts && rest == dims && array.element == Element::Bf16;
        (*count == n && laid).then_some(*buffer)
    };
    let gate_up = whole_matrices(gate_up, matrices, &[2, part, width])?;
    let down = whole_matrices(down, experts.checked_mul(half)?, &[width, part])?;
    let (x, ids) = (x.clone(), ids.clone());
    let part_of = Part {
        x,
        ids,
        gate_up,
        down,
        inside,
        ports,
    };
    Some(([experts, taken, width, part, format], part_of))
}
