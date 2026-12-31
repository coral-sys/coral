//! What an engine needs of a plan to submit one record of it: the pieces of memory the plans share
//! and each buffer's address in them. Read from the plan data alone.
use crate::tiny::plan::Tiny;
use coral_plan_ir::data::{DeploymentData, LinearData, VarData};
use coral_plan_ir::ids::BufferIx;
use std::collections::BTreeMap;

/// The piece of each allocation of one plan's frame.
struct Pieces(Vec<usize>);

/// What a host's buffer holds before a record.
pub struct HostBytes {
    /// The buffer.
    pub buffer: BufferIx,
    /// Its bytes.
    pub bytes: Vec<u8>,
}

/// The memory of all plans. Plans that name the same piece share it, at its largest size.
pub struct PlanMemory {
    /// Each piece's device and bytes.
    pub pieces: Vec<(u64, u64)>,
    /// Per plan and allocation of its frame: its piece.
    of: Vec<Pieces>,
}

impl PlanMemory {
    /// The pieces of `d`'s plans at the parameters `params`. `name` says which piece an allocation
    /// of a plan is.
    pub fn new(
        d: &DeploymentData,
        params: &[i64],
        name: impl Fn(usize, usize) -> String,
    ) -> PlanMemory {
        let mut found: BTreeMap<(u64, String), usize> = BTreeMap::new();
        let (mut pieces, mut of) = (vec![], vec![]);
        for (p, plan) in d.plans.iter().enumerate() {
            let mut mine = vec![];
            for (a, alloc) in plan.frame.allocs.iter().enumerate() {
                let i = *found
                    .entry((alloc.device, name(p, a)))
                    .or_insert(pieces.len());
                if i == pieces.len() {
                    pieces.push((alloc.device, 0));
                }
                let bytes: u64 = alloc.tiles.iter().map(|t| value(t, params) as u64).sum();
                pieces[i].1 = bytes.max(pieces[i].1);
                mine.push(i);
            }
            of.push(Pieces(mine));
        }
        PlanMemory { pieces, of }
    }

    /// Each buffer of `plan`: its number, its device and its address, when the pieces start at
    /// `starts`.
    pub fn bases(
        &self,
        d: &DeploymentData,
        plan: usize,
        params: &[i64],
        starts: &[u64],
    ) -> Vec<(u64, u64, u64)> {
        let frame = &d.plans[plan].frame;
        let base = |(i, b): (usize, &coral_plan_ir::data::BufferData)| {
            let alloc = &frame.allocs[b.alloc as usize];
            let before: u64 = alloc.tiles[..b.first as usize]
                .iter()
                .map(|t| value(t, params) as u64)
                .sum();
            (
                i as u64,
                alloc.device,
                starts[self.of[plan].0[b.alloc as usize]] + before,
            )
        };
        frame.buffers.iter().enumerate().map(base).collect()
    }
}

impl Tiny {
    /// What an allocation of a plan holds, the same words in both plans: a node's value on the
    /// device, a weight or a client's input on the host. It names the pieces of [`PlanMemory`].
    pub fn piece(&self, plan: usize, alloc: usize) -> String {
        if plan == 0 {
            let Some(i) = alloc.checked_sub(self.data.reference_graph.nodes.len()) else {
                return format!("node {alloc}");
            };
            if i == 2 * self.inputs.len() {
                return "outbox".to_string();
            }
            return format!("{} of input {}", ["slot", "inbox"][i % 2], i / 2);
        }
        match alloc.checked_sub(self.data.reference_graph.nodes.len()) {
            Some(i) => {
                let n = self.weights.len();
                format!(
                    "{}, node {}",
                    ["on the host", "slot"][i / n],
                    self.weights[i % n]
                )
            }
            None if self.weights.contains(&(alloc as u64)) => format!("node {alloc}"),
            None => format!("not used, node {alloc}"),
        }
    }

    /// The bytes of the host's buffers before a record that takes `token` in at place `place` of
    /// its request. Settings of zeros ask for greedy decoding.
    pub fn inbox(&self, place: i64, token: i32) -> Vec<HostBytes> {
        let held = [
            token.to_le_bytes().to_vec(),
            place.to_le_bytes().to_vec(),
            vec![0; 28],
        ];
        self.inputs
            .iter()
            .zip(held)
            .map(|((_, buffer), bytes)| HostBytes {
                buffer: *buffer,
                bytes,
            })
            .collect()
    }

    /// The host's buffer for checkpoint tensor `node` in the load plan, which the host copies to
    /// the weight's slot.
    pub fn weight_on_host(&self, node: u64) -> Option<BufferIx> {
        self.weights
            .iter()
            .position(|n| *n == node)
            .map(|i| BufferIx((self.data.reference_graph.nodes.len() + i) as u64))
    }
}

/// The value of `l`, whose only variables are frame parameters.
pub fn value(l: &LinearData, params: &[i64]) -> i64 {
    let term = |(k, v): &(i64, VarData)| match v {
        VarData::Param(p) => k * params[p.0 as usize],
        _ => 0,
    };
    l.constant + l.terms.iter().map(term).sum::<i64>()
}
