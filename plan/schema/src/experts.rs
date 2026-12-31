//! **The experts of a layer in a model's graph**: the products of a row with the matrices of the
//! experts it takes, in one form for every model that has them. A layer has two weights. One has
//! the gate and the up matrix of each expert, expert after expert, the gate first. The other has
//! the down matrix of each. So a kernel gets each weight as one address, however many tensors a
//! checkpoint keeps it in.
//!
//! The graph cuts the first weight into the gates and the ups, which is exact, and multiplies by
//! each. A kernel may multiply by both at once, but the products are two values, so each is held to
//! the largest number of its own row.
use crate::graph::{Kind, ModelGraph, Reach};
use crate::ids::NodeIxWire;
pub use crate::token_step::ops::GATED_SILU;

/// Columns of each row: words `[rows, columns, first, count]`.
pub const SLICE: &str = "coral/slice";
/// The experts a row takes: words `[experts, chosen, score, groups, kept]`.
pub const EXPERT_CHOICE: &str = "coral/expert-choice";
/// Their weights: words `[experts, chosen, score, normalized, factor, over, format]`.
pub const EXPERT_WEIGHTS: &str = "coral/expert-weights";
/// The product with the matrix of each expert taken: words `[experts, chosen, in, out, own, from,
/// count, parts, format]`.
pub const EXPERT_PRODUCT: &str = "coral/expert-product";
/// The experts' results times their weights, added: words `[chosen, width, format]`.
pub const EXPERT_SUM: &str = "coral/expert-sum";

/// The sizes of a layer's experts, each `down(silu(gate(x)) * up(x))`, all of them on one card.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct RoutedExperts {
    /// How many there are.
    pub count: u64,
    /// How many a row takes.
    pub experts_per_token: u64,
    /// The width of a row.
    pub hidden: u64,
    /// The numbers inside an expert.
    pub expert_width: u64,
    /// The number format of the results, as the operators' words name it.
    pub format_word: u64,
}

/// The nodes of the first half of the experts that a row takes. The value of each node after the
/// weights has one row for each expert taken.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct GatedNodes {
    /// The gate matrices of all experts, then the up matrices of all, cut out of their one weight.
    pub weights: [NodeIxWire; 2],
    /// The products with the gates.
    pub gate: NodeIxWire,
    /// The products with the ups.
    pub up: NodeIxWire,
    /// `silu(gate) * up`.
    pub act: NodeIxWire,
}

impl RoutedExperts {
    /// `silu(gate(x)) * up(x)` for each expert of `ids`, by the weight `gate_up` of
    /// `[count, 2 inner, hidden]` numbers.
    pub fn gated(
        &self,
        g: &mut ModelGraph,
        x: NodeIxWire,
        ids: NodeIxWire,
        gate_up: NodeIxWire,
    ) -> Result<GatedNodes, String> {
        let one = self.expert_width * self.hidden;
        self.holds(g, gate_up, 2 * one)?;
        let mut half = |first| {
            now(
                g,
                SLICE,
                &[self.count, 2 * one, first, one],
                &[gate_up],
                self.count * one,
            )
        };
        let weights = [half(0)?, half(one)?];
        let gate = self.product(
            g,
            [x, ids, weights[0]],
            [self.expert_width, self.hidden],
            false,
        )?;
        let up = self.product(
            g,
            [x, ids, weights[1]],
            [self.expert_width, self.hidden],
            false,
        )?;
        let len = self.experts_per_token * self.expert_width;
        let act = now(g, GATED_SILU, &[len, self.format_word], &[gate, up], len)?;
        Ok(GatedNodes {
            weights,
            gate,
            up,
            act,
        })
    }

    /// The product of each expert's own row of `act` with its down matrix, by the weight `down` of
    /// `[count, hidden, inner]` numbers.
    pub fn down(
        &self,
        g: &mut ModelGraph,
        act: NodeIxWire,
        ids: NodeIxWire,
        down: NodeIxWire,
    ) -> Result<NodeIxWire, String> {
        self.holds(g, down, self.hidden * self.expert_width)?;
        self.product(g, [act, ids, down], [self.hidden, self.expert_width], true)
    }

    /// Refuses a `weight` that has not `each` numbers for every expert.
    fn holds(&self, g: &ModelGraph, weight: NodeIxWire, each: u64) -> Result<(), String> {
        match g.nodes.get(weight.0 as usize).map(|n| n.len) {
            Some(len) if len == self.count * each => Ok(()),
            len => Err(format!(
                "{} experts of {each} numbers: their weight has {len:?}",
                self.count
            )),
        }
    }

    /// The products with the matrices of the experts taken, each of `out` rows of `inn` numbers.
    /// What they are multiplied with is one row for all of them, or with `own` a row for each
    /// expert. The inputs are the row or rows, the experts' numbers and the weight.
    fn product(
        &self,
        g: &mut ModelGraph,
        inputs: [NodeIxWire; 3],
        [out, inn]: [u64; 2],
        own: bool,
    ) -> Result<NodeIxWire, String> {
        let (from, parts) = (0, 1);
        let words = [
            self.count,
            self.experts_per_token,
            inn,
            out,
            u64::from(own),
            from,
            self.count,
            parts,
            self.format_word,
        ];
        now(
            g,
            EXPERT_PRODUCT,
            &words,
            &inputs,
            self.experts_per_token * out,
        )
    }
}

/// A node over values of its own step.
fn now(
    g: &mut ModelGraph,
    id: &str,
    words: &[u64],
    inputs: &[NodeIxWire],
    len: u64,
) -> Result<NodeIxWire, String> {
    let row = g.op_index(id, words, Kind::Continuous)?;
    g.node(
        row,
        &inputs.iter().map(|n| (*n, Reach::Now)).collect::<Vec<_>>(),
        len,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    const SIZES: RoutedExperts = RoutedExperts {
        count: 5,
        experts_per_token: 2,
        hidden: 7,
        expert_width: 3,
        format_word: 1,
    };

    /// A graph with a row, its experts and two weights of `lens` numbers.
    fn leaves(lens: [u64; 2]) -> (ModelGraph, [NodeIxWire; 4]) {
        let mut g = ModelGraph::default();
        let input = g.op_index("t/in", &[], Kind::ClientInput).expect("row");
        let weight = g.op_index("t/weight", &[], Kind::Weight).expect("row");
        let of = [(input, 7), (input, 2), (weight, lens[0]), (weight, lens[1])];
        let nodes = of.map(|(row, len)| g.node(row, &[], len).expect("a leaf"));
        (g, nodes)
    }

    /// The operations in their order, each with its words, what it reads and its length.
    #[test]
    fn a_layer_s_experts_are_six_nodes() {
        let (mut g, [x, ids, gate_up, down]) = leaves([5 * 6 * 7, 5 * 7 * 3]);
        let n = SIZES
            .gated(&mut g, x, ids, gate_up)
            .expect("the first half");
        let last = SIZES.down(&mut g, n.act, ids, down).expect("the second");
        let read = |n: NodeIxWire| {
            let node = &g.nodes[n.0 as usize];
            let op = &g.ops[node.op];
            (
                &op.id[..],
                op.attributes.clone(),
                node.inputs.iter().map(|(s, _)| *s).collect::<Vec<_>>(),
                node.len,
            )
        };
        let [gates, ups] = n.weights;
        assert_eq!(
            read(gates),
            (SLICE, vec![5, 42, 0, 21], vec![gate_up], 5 * 21)
        );
        assert_eq!(
            read(ups),
            (SLICE, vec![5, 42, 21, 21], vec![gate_up], 5 * 21)
        );
        assert_eq!(
            read(n.gate),
            (
                EXPERT_PRODUCT,
                vec![5, 2, 7, 3, 0, 0, 5, 1, 1],
                vec![x, ids, gates],
                6
            )
        );
        assert_eq!(
            read(n.up),
            (
                EXPERT_PRODUCT,
                vec![5, 2, 7, 3, 0, 0, 5, 1, 1],
                vec![x, ids, ups],
                6
            )
        );
        assert_eq!(read(n.act), (GATED_SILU, vec![6, 1], vec![n.gate, n.up], 6));
        assert_eq!(
            read(last),
            (
                EXPERT_PRODUCT,
                vec![5, 2, 3, 7, 1, 0, 5, 1, 1],
                vec![n.act, ids, down],
                14
            )
        );
        assert_eq!(
            [gates, ups, n.gate, n.up, n.act, last].map(|n| n.0),
            [4, 5, 6, 7, 8, 9]
        );
    }

    /// Planted: a weight that lacks the last expert, and the two weights exchanged.
    #[test]
    fn a_weight_of_another_length_is_refused() {
        let (mut g, [x, ids, short, down]) = leaves([4 * 6 * 7, 5 * 7 * 3]);
        for w in [short, down] {
            assert!(SIZES
                .gated(&mut g, x, ids, w)
                .is_err_and(|why| why.contains("their weight has")));
        }
        assert!(SIZES
            .down(&mut g, x, ids, short)
            .is_err_and(|why| why.contains("their weight has")));
        assert_eq!(g.nodes.len(), 4, "nothing was added");
    }
}
