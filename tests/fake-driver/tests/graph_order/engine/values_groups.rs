//! **A product by groups as the products that it is.** `coral/grouped-matmul` multiplies each group
//! of a row's numbers with rows of the weight that are that group's alone. The oracle knows no such
//! operator, and needs none: each group is a `coral/matmul` with a part of the row, a part of the
//! weight and a part of the result of its own. So its made rows, its listed mistakes and its judge
//! are the plain product's, and a kernel that takes another group's rows or weight is wrong in that
//! group's numbers.
use super::super::coded;
use super::super::ranges::Span;
use super::places::Place;
use super::{Out, Port, Shape, R};
use coral_oracle::fused::UnitStep;
use coral_oracle::judge::stored::Elem;
use coral_oracle::oracle::OpArg;

/// The operator's name.
const GROUPED: &str = "coral/grouped-matmul";

/// The places of the `count` numbers from number `from` on, of those of format `elem` at `of`; none
/// where none are.
fn part(of: &[Span], elem: Elem, from: usize, count: usize) -> R<Vec<Span>> {
    if of.is_empty() {
        return Ok(vec![]);
    }
    if elem == Elem::Scaled {
        return coded::some(of, from, count);
    }
    let bytes = |n: usize| (n * elem.bytes()) as u64;
    let (mut skip, mut left, mut out) = (bytes(from), bytes(count), vec![]);
    for s in of {
        let first = skip.min(s.bytes);
        let some = (s.bytes - first).min(left);
        if some > 0 {
            out.push(Span {
                at: s.at + first,
                bytes: some,
                ..*s
            });
        }
        (skip, left) = (skip - first, left - some);
    }
    if left > 0 {
        return Err(format!(
            "{count} numbers from number {from} on are not all there"
        ));
    }
    Ok(out)
}

/// `port` with the numbers of group `g` alone, `each` of them.
fn of_group(port: &Port, g: usize, each: usize) -> R<Port> {
    let places = port.places.iter();
    let places = places.map(|x| Ok(Place::from(part(x, port.elem, g * each, each)?)));
    Ok(Port {
        places: places.collect::<R<_>>()?,
        ..port.clone()
    })
}

/// **`shape` with a plain product in the place of each group** of a product by groups whose
/// operands are ports that nobody else reads and whose result is stored alone. The first group
/// stands where the step stood, its parts where its ports and its output stood, and the others
/// behind all: so whoever counts ports finds the others where they were. Any other step stays, and
/// the oracle says that it has no meaning for it.
///
/// # Errors
/// Words or places that are not the operator's.
pub fn ungrouped(mut shape: Shape) -> R<Shape> {
    for j in 0..shape.steps.len() {
        let step = shape.steps[j].clone();
        let (GROUPED, [OpArg::Input(a), OpArg::Input(w)]) = (step.id.as_str(), &step.args[..])
        else {
            continue;
        };
        let (a, w) = (*a, *w);
        let readers = |arg: OpArg| {
            let all = shape.steps.iter().flat_map(|s| &s.args);
            all.chain(shape.outputs.iter().map(|o| &o.of))
                .filter(|x| **x == arg)
                .count()
        };
        let stored = shape
            .outputs
            .iter()
            .filter(|o| o.of == OpArg::Body(j))
            .count();
        if a == w
            || readers(OpArg::Input(a)) != 1
            || readers(OpArg::Input(w)) != 1
            || readers(OpArg::Body(j)) != stored
        {
            continue;
        }
        let words: Vec<usize> = (step.words.iter())
            .map(|x| usize::try_from(*x).map_err(|e| e.to_string()))
            .collect::<R<_>>()?;
        let [groups, out, inner, _] = words[..] else {
            return Err(format!("{GROUPED} with the words {:?}", step.words));
        };
        let ports = [(a, inner), (w, out * inner)].map(|(p, each)| {
            let port = shape.ports.get(p).ok_or("an operand of no port")?.clone();
            (0..groups)
                .map(|g| of_group(&port, g, each))
                .collect::<R<Vec<Port>>>()
        });
        let [rows, weights] = ports;
        let (rows, weights) = (rows?, weights?);
        let results: Vec<(usize, Out)> = (shape.outputs.iter().cloned().enumerate())
            .filter(|x| x.1.of == OpArg::Body(j))
            .collect();
        shape.absent.resize(shape.ports.len(), false);
        for (g, (row, weight)) in rows.into_iter().zip(weights).enumerate() {
            let at = if g == 0 {
                (shape.ports[a], shape.ports[w]) = (row, weight);
                (j, a, w)
            } else {
                shape.ports.extend([row, weight]);
                shape.absent.extend([shape.absent[a], shape.absent[w]]);
                shape.steps.push(step.clone());
                let n = shape.ports.len();
                (shape.steps.len() - 1, n - 2, n - 1)
            };
            shape.steps[at.0] = UnitStep {
                id: "coral/matmul".into(),
                words: [1]
                    .into_iter()
                    .chain(step.words[1..].iter().copied())
                    .collect(),
                args: vec![OpArg::Input(at.1), OpArg::Input(at.2)],
            };
            for (o, whole) in &results {
                let places = whole
                    .places
                    .iter()
                    .map(|x| part(x, whole.elem, g * out, out));
                let one = Out {
                    of: OpArg::Body(at.0),
                    elem: whole.elem,
                    places: places.collect::<R<_>>()?,
                };
                if g == 0 {
                    shape.outputs[*o] = one;
                } else {
                    shape.outputs.push(one);
                }
            }
        }
    }
    Ok(shape)
}
