//! A walk of the graph, node by node and word by word, in 64-bit floats. It reads the operator, its
//! words, its inputs and their reach from the graph, so a wrong one of them gives other numbers.
//! Each weight is taken by its leaf's place in `tensors`, so the walk reads whatever tensor the
//! builder bound there.
use coral_model_deepseek4::graph::DeepSeek4Model;
use coral_operator_values::math::{nearest, WideNumbers};
use coral_operator_values::{value, Rows};
use coral_oracle::oracle::{family, node, Members, Op, Term, Value};
use coral_plan_schema::graph::{RegisteredOp, Reach};
use coral_plan_schema::token_step::{ops, slot};
use coral_test_plans::deepseek4::SharedNumbers;
use std::collections::BTreeMap;
use std::rc::Rc;
use std::sync::{Mutex, PoisonError};

/// The members of an input: the source's value at each step that the reach names, oldest first.
pub type Input = Vec<SharedNumbers>;

/// **The exact result by which a card's kernel is judged** (`coral-oracle`), of an operator that
/// stands in one of its families; `None` for another.
fn by_the_judge(row: &RegisteredOp, ins: &[Rows]) -> Option<Value> {
    family::operator(&row.id)?;
    let (op, _) = Op::from_attributes(&row.id, &row.attributes)
        .unwrap_or_else(|why| panic!("{}: {why}", row.id));
    fn members<'a>(rows: &Rows<'a>) -> Members<'a> {
        Members(
            rows.iter()
                .map(|values| Term {
                    values,
                    bounds: &[],
                })
                .collect(),
        )
    }
    let args: Vec<Members> = ins.iter().map(members).collect();
    Some(node(&op, &args).unwrap_or_else(|why| panic!("{}: {why}", row.id)))
}

/// **The operators for which the judge and the plain formula may give two numbers**: where a number
/// inside an expert lies between two codes, so near their middle that a kernel may take either, the
/// judge gives the middle of the two results, and says how far each lies from it. The plain formula
/// takes one of the two.
const EITHER_CODE: [&str; 2] = ["coral/rounded-experts", "coral/rounded-experts-and-product"];

/// The largest share of the judge's allowance that the plain formula's number has been away from
/// the judge's in this test process, for the log.
static FARTHEST: Mutex<f64> = Mutex::new(0.0);

/// An operator's result. Where the judge of a card's kernels has a formula for it, the walk goes on
/// with the judge's number, so the authors' numbers hold that formula too; the plain formula gives
/// the same. For [`EITHER_CODE`] it goes on with the plain formula's number, which lies no further
/// from the judge's than the judge allows a right one.
pub fn result(op: &RegisteredOp, ins: &[Input]) -> WideNumbers {
    let ins: Vec<Rows> = ins
        .iter()
        .map(|rows| rows.iter().map(|r| &r[..]).collect())
        .collect();
    let own = value(&op.id, &op.attributes, &ins)
        .unwrap_or_else(|| panic!("an op the walk does not know: {}", op.id));
    let Some(judged) = by_the_judge(op, &ins) else {
        return own;
    };
    assert_eq!(own.len(), judged.values.len(), "{}", op.id);
    // A number that is none would pass each comparison below and the authors' too.
    let whole = |x: &[f64]| x.iter().all(|x| x.is_finite());
    assert!(
        whole(&own) && whole(&judged.values),
        "{}: a result that is no number",
        op.id
    );
    let largest = judged.values.iter().fold(0.0f64, |m, x| m.max(x.abs()));
    let either = EITHER_CODE.contains(&&*op.id);
    let room = |e: usize| {
        if either {
            judged.also[e] + judged.bounds[e]
        } else {
            1e-12 * largest
        }
    };
    let max_abs_difference = |e: usize| (own[e] - judged.values[e]).abs();
    if either {
        let share = (0..own.len())
            .map(|e| max_abs_difference(e) / room(e))
            .fold(0.0, f64::max);
        let mut most = FARTHEST.lock().unwrap_or_else(PoisonError::into_inner);
        if share > *most {
            *most = share;
            let moved = (0..own.len()).map(max_abs_difference).fold(0.0, f64::max) / largest;
            println!("FARTHEST: the text at {share:.3e} of what the judge allows, {moved:.3e} of the largest");
        }
    }
    let off = (0..own.len()).find(|e| max_abs_difference(*e) > room(*e));
    assert_eq!(
        off, None,
        "{}: the plain text and the judge's give two numbers",
        op.id
    );
    if either {
        own
    } else {
        judged.values
    }
}

/// A chat on its way through the graph.
#[derive(Clone)]
pub struct Walk<'a> {
    pub m: &'a DeepSeek4Model,
    /// The leaves' numbers, by node.
    leaves: BTreeMap<u64, SharedNumbers>,
    /// Of each node that a later step reads, its value at every step so far.
    kept: BTreeMap<u64, Vec<SharedNumbers>>,
    pub at: usize,
    /// Every number is stored in 32 bits, as the CPU's kernels store theirs.
    narrow: bool,
}

/// Each number rounded to the nearest bfloat16.
pub fn in_16_bits(row: &[f64]) -> WideNumbers {
    row.iter().map(|x| nearest(*x, 7, -133, f64::MAX)).collect()
}

fn in_32_bits(row: &[f64]) -> SharedNumbers {
    Rc::new(row.iter().map(|x| f64::from(*x as f32)).collect())
}

/// Another result for a node than the operator's, or `None`.
pub type Fault<'a> = &'a dyn Fn(usize, &RegisteredOp, &[Input]) -> Option<WideNumbers>;

impl<'a> Walk<'a> {
    pub fn new(m: &'a DeepSeek4Model, w: &[SharedNumbers]) -> Walk<'a> {
        let leaves = m
            .weights
            .iter()
            .map(|n| n.0)
            .zip(w.iter().cloned())
            .collect();
        let kept = m
            .graph
            .nodes_read_over_steps()
            .into_iter()
            .map(|n| (n.0, vec![]))
            .collect();
        Walk {
            m,
            leaves,
            kept,
            at: 0,
            narrow: false,
        }
    }

    /// The same with every weight and every node's value in 32 bits.
    pub fn in_32_bits(m: &'a DeepSeek4Model, w: &[SharedNumbers]) -> Walk<'a> {
        Walk {
            narrow: true,
            ..Walk::new(m, &w.iter().map(|row| in_32_bits(row)).collect::<Vec<_>>())
        }
    }

    /// The next word: the value of every node.
    pub fn step(&mut self, token: u64, fault: Fault) -> Vec<SharedNumbers> {
        let g = &self.m.graph;
        let mut now: Vec<SharedNumbers> = vec![];
        for (n, node) in g.nodes.iter().enumerate() {
            let op = &g.ops[node.op];
            let value = match op.id.as_str() {
                ops::WEIGHT => self.leaves[&(n as u64)].clone(),
                ops::INPUT => Rc::new(match op.attributes[0] {
                    slot::TOKEN => vec![token as f64],
                    slot::POSITION => vec![self.at as f64],
                    _ => vec![0.0; node.len as usize],
                }),
                _ => {
                    let member =
                        |(source, reach): &(coral_plan_schema::ids::NodeIxWire, Reach)| match reach
                        {
                            Reach::Now => vec![now[source.0 as usize].clone()],
                            &Reach::Prefix => self.kept[&source.0].clone(),
                            Reach::Last(k) => {
                                let all = &self.kept[&source.0];
                                all[all.len().saturating_sub(*k as usize)..].to_vec()
                            }
                            Reach::Ends(k) => {
                                let k = *k as usize;
                                self.kept[&source.0]
                                    .iter()
                                    .skip(k - 1)
                                    .step_by(k)
                                    .cloned()
                                    .collect()
                            }
                            other => panic!("a reach that this graph does not have: {other:?}"),
                        };
                    let ins: Vec<Input> = node.inputs.iter().map(member).collect();
                    // No number is stored in 16 bits, whatever the graph says, and the logits are
                    // not either: they are held against the authors'.
                    Rc::new(fault(n, op, &ins).unwrap_or_else(|| result(op, &ins)))
                }
            };
            let leaf = [ops::WEIGHT, ops::INPUT].contains(&op.id.as_str());
            let value = if self.narrow && !leaf {
                in_32_bits(&value)
            } else {
                value
            };
            assert_eq!(value.len() as u64, node.len, "node {n}, {}", op.id);
            if let Some(kept) = self.kept.get_mut(&(n as u64)) {
                kept.push(value.clone());
            }
            now.push(value);
        }
        self.at += 1;
        now
    }

    /// The value that the node `n` had at step `at`, for the steps after this one.
    pub fn kept_at(&mut self, n: u64, at: usize) -> &mut SharedNumbers {
        &mut self.kept.get_mut(&n).expect("a kept node")[at]
    }
}
