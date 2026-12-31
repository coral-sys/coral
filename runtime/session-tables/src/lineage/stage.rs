//! The stage of a new step, kept as a number in its live-step entry, for the notes that delivery
//! reads.
use super::{count_of, InSlot, Lineage, StepsToLink, LiveStep, StepHandle, LinkInputs};
use vstd::prelude::*;
#[cfg(verus_keep_ghost)]
use super::*;

verus! {

impl LiveStep {
    /// **What is known of a live step**: its stage always; its number and its parents' while its
    /// number fits.
    pub(super) open spec fn counted(&self) -> bool {
        self.step matches Some(s) ==> self.nums.stage is Some && (s.0 <= usize::MAX
            ==> self.nums.number is Some && self.nums.parents is Some)
    }
}

impl Lineage {
    /// What new step `pos` is, which gives its stage. `done`: its chain took in all of the input.
    /// With `input_first` false, every step whose input-edge parent is the last input step is at
    /// the first output step's stage, also a later one that keeps that parent.
    pub(super) fn kind_at(&self, l: &StepsToLink, pos: usize, done: bool) -> (r: InSlot)
        requires
            self.inv(),
            self.live_ok(*l),
            shape_ok(self.schema(), *l),
            pos < new_steps(self.schema(), *l),
            done == self.fact_after(*l, pos as int).input_done,
        ensures
            !(r is Free) && !(r is Root),
            self.slots.form().stage_of(r) matches Some(x) && self.stage_after(*l, pos as int)
                == StageId(x as nat),
    {
        let g = &self.schema.rule;
        match &l.take {
            LinkInputs::Input { .. } => if g.input_first && done {
                InSlot::First
            } else {
                InSlot::Input
            },
            LinkInputs::Fed { .. } | LinkInputs::Delivered { .. } => InSlot::Later,
            LinkInputs::Parent => {
                if g.input_first {
                    return InSlot::Later;
                }
                let ip = self.schema.input;
                proof {
                    assert(self.fact(l.parent(ip as int)) is Some);
                    assert(self.slots@[l.parent(ip as int).slot as int].step is Some);
                }
                let Some(line) = self.find(l.parents[ip].1[0]) else {
                    return vstd::pervasive::unreached()
                };
                proof {
                    assert(self.live_step_ok(self.slots@[l.parent(ip as int).slot as int].step->0));
                }
                if line.is_root() || !line.done {
                    return InSlot::Later;
                }
                match self.slots.read_layout().read_stage_of_kind(line.kind) {
                    Some(x) => if x == g.input_stage {
                        InSlot::First
                    } else {
                        InSlot::Later
                    },
                    None => vstd::pervasive::unreached(),
                }
            },
        }
    }

    /// A link that takes in nothing goes on, on each edge, from the request's root or from a step
    /// whose chain took in all of the request's input.
    pub proof fn lemma_after_input(&self, l: StepsToLink, k: int)
        requires
            self.inputs_continue_request(l),
            l.take is Parent,
            0 <= k < l.parents@.len(),
            self.fact_of(l.parent(k)).step is Some,
        ensures
            self.fact_of(l.parent(k)).input_done,
    {
    }

    /// A link names live steps.
    pub proof fn lemma_live_parent(&self, l: StepsToLink, k: int)
        requires
            self.live_ok(l),
            0 <= k < l.parents@.len(),
        ensures
            self.fact(l.parent(k)) is Some,
    {
    }

    /// Of a link that takes in nothing: on a kept input edge its parent is the one that its
    /// predecessor on the chain edge has there, so the predecessor comes after that parent.
    pub proof fn lemma_kept_parent_of(&self, l: StepsToLink)
        requires
            self.inv(),
            shape_ok(self.schema(), l),
            self.parents_ok(l),
            l.take is Parent,
            self.schema().chain != self.schema().input,
            self.schema().edges@[self.schema().input as int].kept,
            self.fact_of(l.parent(self.schema().chain as int)).step is Some,
            self.fact_of(l.parent(self.schema().input as int)).step is Some,
        ensures
            (self.fact_of(l.parent(self.schema().input as int)).step->0).0 < (self.fact_of(
                l.parent(self.schema().chain as int),
            ).step->0).0,
    {
        Lineage::lemma_shape(self.schema(), l);
        assert(kept_edge(self.schema(), self.schema().input as int));
    }

    /// How long the chain of live step `t` is, when the step knows which of the input's tokens its
    /// chain took in: one array access.
    pub fn input_steps(&self, t: &StepHandle) -> (r: Option<usize>)
        requires
            self.inv(),
        ensures
            r matches Some(n) ==> (self.fact(*t) matches Some(f) && f.token_ids is Some
                && f.chain.len() == n),
    {
        let r = self.find(t)?;
        proof {
            assert(self.live_step_ok(self.slots@[t.slot as int].step->0));
            lemma_inputs_at(
                self.slots@,
                self.inputs@,
                self.next_req,
                self.schema.input_form.width,
                t.slot as int,
            );
        }
        let _ = count_of(r.input_rows)?;
        count_of(r.len)
    }

    /// Whether the live step that `t` names is its request's last input step, as its entry tells: a
    /// step whose chain took in tokens that a client sent, all of the request's input. One array
    /// access.
    pub fn is_last_input(&self, t: &StepHandle) -> (r: bool)
        requires
            self.inv(),
        ensures
            r == (self.fact(*t) matches Some(f) && f.step is Some && f.token_ids is Some
                && f.fed is None && f.input_done),
            r ==> self.requests().reqs.contains_key(self.fact(*t)->0.req)
                && self.requests().reqs[self.fact(*t)->0.req].last == self.fact(*t)->0.step,
    {
        let Some(line) = self.find(t) else {
            return false;
        };
        let r = !line.is_root() && line.known && !line.was_fed && line.done;
        proof {
            assert(self.live_step_ok(self.slots@[t.slot as int].step->0));
            if r {
                self.lemma_input_last(*t);
            }
        }
        r
    }

    /// The number the next step gets, while it fits.
    pub fn next_number(&self) -> (n: Option<usize>)
        requires
            self.inv(),
        ensures
            n matches Some(x) ==> x == self.step_graph().steps.len(),
    {
        self.number_at(0)
    }

    /// The stage of a live step: one array access. `None`: no live step, or a request's root, which
    /// has no stage.
    pub fn step_stage(&self, t: &StepHandle) -> (r: Option<u64>)
        requires
            self.inv(),
        ensures
            r matches Some(x) ==> (self.fact(*t) matches Some(f) && f.step matches Some(s) && s.0
                < self.step_graph().steps.len() && self.step_graph().steps[s.0 as int].stage
                == StageId(x as nat)),
            r is None ==> (self.fact(*t) matches Some(f) ==> f.step is None),
    {
        let r = self.find(t)?;
        proof {
            assert(self.live_step_ok(self.slots@[t.slot as int].step->0));
        }
        self.slots.read_layout().read_stage_of_kind(r.kind)
    }
}

} // verus!
