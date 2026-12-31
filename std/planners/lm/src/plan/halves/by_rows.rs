//! **A value that several GPUs compute together, each a run of its rows** ([`ByRows`]). The nodes
//! are named one by one, since the same operator may be cut in one place and computed whole in
//! another. A cut value that a node reads whole is joined on every GPU, as in any split.
use super::Rows;
use coral_plan_schema::data::AxisWire;
use coral_plan_schema::graph::{ModelGraph, Reach};
use coral_plan_schema::halves::{DeviceOpRowSplit, PARTITION};
use coral_plan_schema::ids::NodeIxWire;

/// How the GPUs compute the value of a request's auxiliary input, when not every GPU computes all
/// of it.
#[derive(Clone, Copy, Debug)]
pub struct ByRows<'a> {
    /// How each operator that is cut is cut: one entry for each.
    pub lines: &'a [DeviceOpRowSplit],
    /// The nodes that the first GPU alone computes, whole. What other nodes read of their values is
    /// copied to every GPU.
    pub first: &'a [NodeIxWire],
    /// The nodes of which each GPU computes its own rows. Every other node of the value's steps is
    /// computed whole on each GPU.
    pub cut: &'a [NodeIxWire],
}

impl ByRows<'_> {
    /// The nodes of `first` that a node outside `first` reads in the same step.
    pub(super) fn handed(&self, g: &ModelGraph) -> Vec<NodeIxWire> {
        let read = |n: &NodeIxWire| {
            let reads = |c: usize| {
                g.nodes[c]
                    .inputs
                    .iter()
                    .any(|(s, reach)| s == n && *reach == Reach::Now)
            };
            (0..g.nodes.len()).any(|c| reads(c) && !self.first.contains(&NodeIxWire(c as u64)))
        };
        self.first.iter().copied().filter(read).collect()
    }
}

impl Rows<'_> {
    /// Cuts node `n` by its rows, as the entry of its operator in `lines` says, and returns the
    /// index of its partition row. Refused: an operator without an entry, an entry that names a
    /// word or an input that the node does not have, and a number that does not divide into equal
    /// parts for the GPUs.
    pub(super) fn by_rows(
        &mut self,
        n: NodeIxWire,
        lines: &[DeviceOpRowSplit],
    ) -> Result<usize, String> {
        let node = self.g.nodes[n.0 as usize].clone();
        let op = self.g.ops[node.op].clone();
        let line = lines
            .iter()
            .find(|l| l.op == op.id)
            .ok_or("the model does not say how it is cut by rows")?;
        let word = |i: usize| {
            op.attributes
                .get(i)
                .copied()
                .ok_or_else(|| format!("it has no word {i}"))
        };
        if let Some(i) = line.sliced_inputs.iter().find(|i| **i >= node.inputs.len()) {
            return Err(format!("it has no input {i}"));
        }
        let share = self.share(word(line.count_word)?, "rows")?;
        let (id, words) = match line.part_op {
            None => {
                let mut words = op.attributes.clone();
                words[line.count_word] = share;
                (op.id.as_str(), words)
            }
            Some((id, kept)) => {
                let behind = kept
                    .iter()
                    .map(|i| word(*i))
                    .collect::<Result<Vec<_>, _>>()?;
                (id, [vec![share], behind].concat())
            }
        };
        let part = self.op_index(id, &words)?;
        let mut ins = vec![];
        for (i, (s, _)) in node.inputs.iter().enumerate() {
            let len = self.g.nodes[s.0 as usize].len;
            ins.push(if line.sliced_inputs.contains(&i) {
                Some(self.slices(1, len)?)
            } else {
                None
            });
        }
        let out = self.slices(1, node.len)?;
        let combine = self.concat(1, node.len)?;
        let cut = self.split_use(
            (node.op as u64, AxisWire::Output),
            part,
            combine,
            ins,
            Some(out),
        );
        self.push(cut, &[word(line.count_word)?, node.len], 1, PARTITION)
    }
}

#[cfg(test)]
#[path = "by_rows_tests.rs"]
mod tests;
