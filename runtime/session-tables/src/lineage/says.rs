//! **What the run's record says that a step took in, whether the step is still live or not**
//! ([`Lineage::says`]). The prefix cache holds steps of many requests. Stated here, from the record
//! alone: one step has one text.
#![cfg_attr(not(verus_keep_ghost), allow(unused_imports, reason = "only proofs"))]
use super::record::*;
#[cfg(verus_keep_ghost)]
use super::requests::step_graph::lemma_took_len;
use super::requests::*;
use super::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::DepWindow;
#[cfg(verus_keep_ghost)]
use coral_spec::optimization::rewrite::Pick;
#[cfg(verus_keep_ghost)]
use coral_spec::serving::request::edge_chain;
use vstd::prelude::*;

verus! {

/// Line `b` is line `a`, or what `a` did not say of the tokens is filled in.
// verus-lint: allow(no-new-open-spec): the last part of [`Lineage::is_later_lineage_of`], by name
pub open spec fn line_filled_in(a: StepLine, b: StepLine) -> bool {
    if a.took is Some {
        b == a
    } else {
        b == (StepLine { token: b.token, took: b.took, ..a })
    }
}

impl Lineage {
    /// The record says that the chain of step `n` took in exactly `token_ids`, a whole number of
    /// input tokens.
    pub closed spec fn says(&self, n: nat, token_ids: Seq<u8>) -> bool {
        &&& self.width() > 0 && token_ids.len() % self.width() == 0 && n
            < self.known_requests().steps.len()
        &&& line(self.known_requests().steps, StepId(n)).took == Some(
            input_tokens_of(self.schema(), token_ids),
        )
    }

    /// The record says it of every live step whose tokens the host knows. The chain has as many
    /// steps as input tokens.
    pub proof fn lemma_says(&self, t: StepHandle)
        requires
            self.inv(),
            self.fact(t) matches Some(f) && f.step is Some && f.token_ids is Some,
        ensures
            self.says((self.fact(t)->0.step->0).0, self.fact(t)->0.token_ids->0),
            self.fact(t)->0.token_ids->0.len() == self.fact(t)->0.chain.len() * self.width(),
    {
        let f = self.fact(t)->0;
        self.lemma_chain_line(t);
        assert(f.chain =~= f.chain.subrange(0, f.chain.len() as int));
        self.lemma_token_ids_prefix(t, t);
        Lineage::lemma_schema_parts(self.schema());
        vstd::arithmetic::div_mod::lemma_mod_multiples_basic(
            f.chain.len() as int,
            self.width() as int,
        );
    }

    /// **One step, one text.**
    pub proof fn lemma_says_one(&self, n: nat, v: Seq<u8>, w: Seq<u8>)
        requires
            self.says(n, v),
            self.says(n, w),
        ensures
            v == w,
    {
        let g = self.schema();
        let (a, b) = (input_tokens_of(g, v), input_tokens_of(g, w));
        assert(a == b);
        assert forall|i: int| 0 <= i < a.len() implies input_token_at(g, v, i)
            == #[trigger] input_token_at(g, w, i) by {
            assert(a[i] == b[i]);
        }
        lemma_front_input_tokens(g, v, w);
        assert(w =~= w.subrange(0, w.len() as int));
    }

    /// **A step in the middle of a chain took in the first part of what the chain took in.** `a`:
    /// the chain of step `m`, which is the first part of `c`, the chain of step `n`.
    pub proof fn lemma_says_front(
        &self,
        m: nat,
        v: Seq<u8>,
        n: nat,
        w: Seq<u8>,
        a: Seq<StepId>,
        c: Seq<StepId>,
    )
        requires
            self.inv() && self.says(m, v) && self.says(n, w) && input_edge(self.schema()) is Some,
            is_chain_to(self.step_graph(), StepId(m), input_edge(self.schema())->0, a)
                && is_chain_to(self.step_graph(), StepId(n), input_edge(self.schema())->0, c),
            a.len() <= c.len() && a == c.take(a.len() as int),
        ensures
            v.len() == a.len() * self.width() && v.len() <= w.len() && v == w.subrange(
                0,
                v.len() as int,
            ),
    {
        let (g, d, t) = (self.schema(), self.step_graph(), self.known_requests());
        let e = input_edge(g)->0;
        lemma_record_len(self.slots@, t, d, g);
        lemma_record_reqs_ok(self.slots@, t, d, g);
        let all = DepWindow { edge: e, lo: 0, hi: None, pick: Pick::Each };
        lemma_window_chain(d, StepId(m), all, a);
        lemma_window_chain(d, StepId(n), all, c);
        assert(chain_window(a, all) =~= a && chain_window(c, all) =~= c);
        reveal(edge_chain);
        assert(edge_chain(d, e, StepId(m)) == a && edge_chain(d, e, StepId(n)) == c);
        lemma_took_len(t, d, e, StepId(m));
        lemma_took_len(t, d, e, StepId(n));
        Lineage::lemma_schema_parts(g);
        assert forall|i: int| 0 <= i < input_tokens_of(g, v).len() implies input_token_at(g, v, i)
            == #[trigger] input_token_at(g, w, i) by {
            assert(a[i] == c[i]);
            lemma_took_input_token_at(t, d, e, StepId(m), i);
            lemma_took_input_token_at(t, d, e, StepId(n), i);
            assert(input_tokens_of(g, v)[i] == input_token_at(g, v, i) && input_tokens_of(g, w)[i]
                == input_token_at(g, w, i));
        }
        lemma_front_input_tokens(g, v, w);
    }

    /// What the record says of a step stays said when steps are linked: a link only writes new
    /// lines.
    pub proof fn lemma_says_linked(
        old: Lineage,
        new: Lineage,
        l: StepsToLink,
        o: Seq<StepHandle>,
        n: nat,
        token_ids: Seq<u8>,
    )
        requires
            new.linked(old, l, o),
            old.says(n, token_ids),
        ensures
            new.says(n, token_ids),
    {
        lemma_push_all_lines(
            old.known_requests(),
            old.step_graph_after(l),
            input_edge(old.schema())->Some_0,
            old.news(l),
        );
        assert(new.known_requests().steps[n as int] == old.known_requests().steps[n as int]);
    }

    /// **The run went on from `old`**: it is the same run over the same graph, with every step that
    /// it had, and each line that said what its step's chain took in is as it was. A line that did
    /// not say it may be filled in: its step took a token on the GPU, and the host has read it
    /// since ([`Lineage::outputs_read`], [`Lineage::learn`]). All else of that line is as it was,
    /// so it is still the line of that request.
    #[verifier::opaque]
    pub open spec fn is_later_lineage_of(self, old: Lineage) -> bool {
        &&& self.name() == old.name() && self.schema() == old.schema()
        &&& old.step_graph().steps.is_prefix_of(self.step_graph().steps)
            && old.known_requests().steps.len() <= self.known_requests().steps.len()
        &&& forall|n: int|
            0 <= n < old.known_requests().steps.len() ==> line_filled_in(
                #[trigger] old.known_requests().steps[n],
                self.known_requests().steps[n],
            )
    }

    /// A run that went on twice, one after the other, went on.
    pub proof fn lemma_went_on_twice(first: Lineage, old: Lineage, new: Lineage)
        requires
            old.is_later_lineage_of(first) && new.is_later_lineage_of(old),
        ensures
            new.is_later_lineage_of(first),
    {
        reveal(Lineage::is_later_lineage_of);
        lemma_prefix_trans(
            first.step_graph().steps,
            old.step_graph().steps,
            new.step_graph().steps,
        );
        let (a, b, c) = (
            first.known_requests().steps,
            old.known_requests().steps,
            new.known_requests().steps,
        );
        assert forall|n: int| 0 <= n < a.len() implies line_filled_in(#[trigger] a[n], c[n]) by {
            assert(line_filled_in(b[n], c[n]));
        }
    }

    /// A run went on from itself.
    pub proof fn lemma_went_on_itself(self)
        ensures
            self.is_later_lineage_of(self),
    {
        reveal(Lineage::is_later_lineage_of);
    }

    /// A run still went on from `first` after a move that writes no line and links no step.
    pub proof fn lemma_went_on_same(first: Lineage, old: Lineage, new: Lineage)
        requires
            old.is_later_lineage_of(first) && new.name() == old.name() && new.schema()
                == old.schema() && new.step_graph() == old.step_graph()
                && new.known_requests().steps == old.known_requests().steps,
        ensures
            new.is_later_lineage_of(first),
    {
        reveal(Lineage::is_later_lineage_of);
    }

    /// A run still went on from `first` after a link, which writes new lines after the others.
    pub proof fn lemma_went_on_linked(
        first: Lineage,
        old: Lineage,
        new: Lineage,
        l: StepsToLink,
        o: Seq<StepHandle>,
    )
        requires
            old.is_later_lineage_of(first) && new.linked(old, l, o),
        ensures
            new.is_later_lineage_of(first),
    {
        lemma_push_all_lines(
            old.known_requests(),
            old.step_graph_after(l),
            input_edge(old.schema())->Some_0,
            old.news(l),
        );
        Lineage::lemma_linked_grows(old, new, l, o);
        Lineage::lemma_went_on_grown(first, old, new);
    }

    /// What the record said of a step, it still says after the run went on.
    pub proof fn lemma_says_later(old: Lineage, new: Lineage, n: nat, token_ids: Seq<u8>)
        requires
            new.is_later_lineage_of(old) && old.says(n, token_ids),
        ensures
            new.says(n, token_ids),
    {
        reveal(Lineage::is_later_lineage_of);
        assert(line_filled_in(
            old.known_requests().steps[n as int],
            new.known_requests().steps[n as int],
        ));
    }

    /// What the record said of a step, it still says after every move that writes no line: a step
    /// is dropped, claimed or given back, or a request is registered.
    pub proof fn lemma_says_kept(old: Lineage, new: Lineage, n: nat, token_ids: Seq<u8>)
        requires
            new.schema() == old.schema() && new.known_requests().steps
                == old.known_requests().steps,
            old.says(n, token_ids),
        ensures
            new.says(n, token_ids),
    {
    }
}

} // verus!
