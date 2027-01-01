//! **What the walk of every plan reads** ([`Walk`]), and what it asks of the catalog at each step.
use super::*;

mod one_plan;

/// What the walk of every plan reads.
#[derive(Clone)]
pub(super) struct Walk<'a> {
    pub(super) graph: &'a ModelGraph,
    /// Whether some node of the graph reads the step before.
    pub(super) feeds: bool,
    /// The graph's outputs (the sampled token), each of which a readback unit copies to the host.
    pub(super) outputs: Vec<u64>,
    pub(super) policy: &'a PolicyWire,
    pub(super) leaves: &'a [LeafCodecWire],
    pub(super) catalog: &'a KernelCatalogWire,
    /// What its texts said to any of the walks of these plans.
    pub(super) texts: &'a Texts,
    pub(super) t: &'a Target,
    pub(super) steps: &'a [WalkStep],
    pub(super) layer_of: &'a (dyn Fn(NodeIxWire) -> Option<u64> + Sync),
    /// The most outputs of a request in a plan invocation, for each class.
    pub(super) each: Vec<u64>,
    /// The node whose row the model hands to a draft plan, and each device's copy of it. Its buffer
    /// is lasting.
    pub(super) hands: Option<(NodeIxWire, Vec<u64>)>,
    /// The passes of the draft model, if the walk is of these and not of the model's step.
    pub(super) passes: Option<&'a Passes>,
    /// Whether the walk is of the steps that compute the value of an auxiliary input.
    pub(super) makes: bool,
    /// The nodes that are values of auxiliary inputs: what a step reads of one, and what the plan
    /// that computes one leaves.
    pub(super) aux_inputs: &'a BTreeSet<u64>,
    /// The nodes that each rank computes for its own rows alone.
    pub(super) own_rows: &'a OwnRows,
    /// Whether each buffer has an allocation of its own and no plan is captured, as in
    /// [`PlanLayout::whole_arrays`].
    pub(super) whole_arrays: bool,
    /// The items of `steps` in the order in which they were made ([`PlanLayout::order`]); empty
    /// where the first rank walks all of them.
    pub(super) order: &'a [Item],
    /// The facts about the values in pages, from the plans that read them, for a plan that keeps
    /// one and reads none of it.
    pub(super) passed: Vec<kv::PassedOn>,
    /// How many parameters some plan of the deployment has behind those that every plan has, for
    /// something else than a rank's own count of rows: the numbers of those counts are no other
    /// plan's.
    pub(super) others: u64,
}

impl<'a> Walk<'a> {
    /// The first build of a class, and the most outputs of a request there, which is the class's
    /// entry in `each`. Which recurrent states the kernels of a class keep is known only once they
    /// are chosen, so the class is first built for one output for each request, and again if the
    /// states allow more. A model without such a state is built once: the class and the rule say
    /// how many outputs a request has.
    pub(super) fn probed(
        &self,
        class: usize,
        bucket: BatchBucketWire,
    ) -> Result<(OnePlan, u64), BuildError> {
        let width = self.t.width.get();
        let mut before = 0;
        let draft_tokens = if self.graph.carried().is_empty() {
            draft_tokens::without_states(bucket, width)
        } else {
            let probe = self.plan(class, bucket, None, &[], &[])?;
            let draft_tokens = draft_tokens::max_draft_tokens(&probe.plan, bucket, width);
            if draft_tokens == 0 {
                return Ok((probe, self.each[class]));
            }
            before = probe.work;
            draft_tokens
        };
        let mut walk = self.clone();
        if draft_tokens > 0 {
            walk.each[class] = draft_tokens + 1;
        }
        let mut probe = walk.plan(class, bucket, None, &[], &[])?;
        probe.work += before;
        Ok((probe, walk.each[class]))
    }

    /// Whether the ranks share the rows of a step of `bucket` for some nodes.
    pub(super) fn by_rows(&self, bucket: BatchBucketWire) -> bool {
        !self.makes
            && self.passes.is_none()
            && self.own_rows.serve(bucket, self.t.ranks.len() as u64)
    }

    /// The first rank's own count of rows. The other ranks' stand behind it.
    pub(super) fn own_counts(&self) -> u64 {
        self.further_param() + self.others
    }

    /// The parameter behind those that every plan has.
    pub(super) fn further_param(&self) -> u64 {
        let (graph, t) = (self.graph, self.t);
        (PARAMS.len()
            + usize::from(feed::prev_range(graph, t, &self.each).is_some())
            + t.pages().1.len()) as u64
    }

    /// The steps that the need at `at` lists, and the part that it asks for: a whole run over all
    /// GPUs, or else what one GPU's kernel may compute. If that begins with a copy, the kernel may
    /// be one for a part that makes the copy for itself, such as a rotation of half the heads that
    /// first looks up its angles. The need then asks for the part that follows on that GPU, if some
    /// entry covers more steps that way.
    pub(super) fn next<'s>(
        &self,
        walked: &'s Walked,
        at: usize,
        class: usize,
    ) -> (&'s [WalkStep], PartNeedWire) {
        if let Some(len) = walked.runs.get(&at) {
            let part = PartNeedWire::AllRanks {
                count: self.t.ranks.len() as u64,
            };
            // With the step behind the run where an entry wants that one to follow.
            let more = walked.steps.get(at..=at + len).filter(|more| {
                let need = self.need(more, part, class, &ReadSub::new());
                let mut entries = self.catalog.entries.iter().map(|e| &e.covers);
                entries.any(|c| c.followed_by.is_some() && c.matches(&need))
            });
            return (more.unwrap_or(&walked.steps[at..at + len]), part);
        }
        let steps = &walked.steps[..walked.end(at)];
        let first = &steps[at];
        let of = |part: PartNeedWire| (self.window(steps, at, part), part);
        let covered = |(window, part): &(&[WalkStep], PartNeedWire)| {
            let need = self.need(window, *part, class, &ReadSub::new());
            let fits = self
                .catalog
                .entries
                .iter()
                .filter(|e| e.covers.matches(&need));
            fits.map(|e| e.covers.ops.len()).max().unwrap_or(0)
        };
        let alone = of(first.part);
        split_after_copy(self.graph, steps, at)
            .map(of)
            .filter(|half| covered(half) > covered(&alone))
            .unwrap_or(alone)
    }

    /// The steps that one need for `part` may list from `at`: on one rank, of parts that one kernel
    /// may compute together ([`one_kernel`]), and after the first no more than an entry of the
    /// catalog covers ([`max_body_nodes`]).
    pub(super) fn window<'s>(
        &self,
        steps: &'s [WalkStep],
        at: usize,
        part: PartNeedWire,
    ) -> &'s [WalkStep] {
        let most = max_body_nodes(self.catalog);
        let first = &steps[at];
        let with_it = |s: &&WalkStep| {
            self.pass(s.item.node()) == self.pass(first.item.node())
                && s.by_rows == first.by_rows
                && (one_kernel(&part, &s.part) || s.part == first.part)
        };
        let more = stretch(steps, at)
            .take(most)
            .skip(1)
            .take_while(with_it)
            .count();
        &steps[at..=at + more]
    }

    /// The need of `part` for the steps `window` in the plan of class `class`. Sources have their
    /// rank's names.
    pub(super) fn need(
        &self,
        window: &[WalkStep],
        part: PartNeedWire,
        class: usize,
        read_sub: &ReadSub,
    ) -> NeedWire<'a> {
        let (t, bucket) = (self.t, self.t.classes[class]);
        let first = &window[0];
        // The rows of the walk's part that the window belongs to. `part` is what a unit computes of
        // the nodes.
        let mut own = self.rows_at(first.item.node(), bucket);
        let mut params = own.params(feed::params(self.feeds, feed::pages_param(self.graph, 0)));
        if first.by_rows {
            let ranks = t.ranks.len() as u64;
            if first.joint {
                params.extend(
                    (0..ranks).map(|q| (format!("c{q}"), ParamIxWire(self.own_counts() + q))),
                );
            } else {
                own.bucket = own_rows::share(bucket, ranks);
                let mine = ParamIxWire(self.own_counts() + first.rank);
                params
                    .iter_mut()
                    .filter(|(role, _)| role == "rows")
                    .for_each(|(_, p)| *p = mine);
            }
        }
        let mut ops: Vec<NeedOpWire> = window
            .iter()
            .map(|s| need_op(self.graph, s, read_sub, !own.picks))
            .collect();
        // A need for a split part, or for all ranks, does not say that a step is a copy. So a copy
        // among the steps is named as the first copy of its rank, both where it is made and where
        // the steps after it read it.
        let copy = |s: &WalkStep| s.part != part && matches!(s.part, PartNeedWire::Copy { .. });
        for (at, _) in window.iter().enumerate().filter(|(_, s)| copy(s)) {
            let (made, after) = ops.split_at_mut(at + 1);
            let node = &mut made[at].node;
            node.sub = 1;
            for read in after
                .iter_mut()
                .flat_map(|o| &mut o.inputs)
                .filter(|n| n.base == node.base)
            {
                read.sub = 1;
            }
        }
        let need = NeedWire {
            policy: self.policy,
            leaves: self.leaves,
            target: t.device_kind.clone(),
            ops,
            bucket: own.bucket,
            // If all rows of that part of the walk emit, as those of a block do, every one is a
            // pick.
            max_picked_tokens: if own.picks {
                own.bucket
                    .requests
                    .saturating_mul(self.each[class])
                    .min(own.bucket.tokens)
            } else {
                own.bucket.tokens
            },
            item: ItemFormWire::Row,
            part,
            state_layout: None,
            second_state_layout: None,
            params,
            rank: first.rank,
            device: t.device(first.rank),
            ranks: t.ranks.clone(),
        };
        self.with_stores(need, window)
    }
}
