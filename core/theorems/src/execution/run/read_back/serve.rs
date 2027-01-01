//! **The serving claim over the seen run** (`theorem_serve_seen`): `theorem_serve` for a run in
//! which steps took words on the GPU that the host has read since. The induction is over the
//! invocations (`lemma_seen_step`); here are its start, the leaves of the seen run, and its end,
//! the words that were read.
#[cfg(verus_keep_ghost)]
use crate::execution::miss::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
#[cfg(verus_keep_ghost)]
use crate::execution::run::read_back::step::*;
#[cfg(verus_keep_ghost)]
use crate::execution::run::read_back::unit::words_sized;
#[cfg(verus_keep_ghost)]
use crate::execution::run::read_back::*;
#[cfg(verus_keep_ghost)]
use crate::execution::run::emissions_explained::env_facts::*;
#[cfg(verus_keep_ghost)]
use crate::execution::run::emissions_explained::pre::*;
#[cfg(verus_keep_ghost)]
use crate::execution::run::emissions_explained::serve_proof::lemma_backed_value;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::emissions_explained::serve_holds::serve_holds;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::*;
use vstd::prelude::*;

verus! {

/// A word that a step took is as long as the step's leaf.
proof fn lemma_word_fits(d: Deployment, r: Run, a: TokenSources, rd: Seq<Emission>, s: StepId)
    requires
        join_placed(d, a),
        words_sized(d, r, a, rd),
        word_read(r, a, rd, s) is Some,
    ensures
        word_read(r, a, rd, s)->0.len() == (optimized_graph(d).lens)(
            ValueId { step: s, node: a.leaf },
        ),
{
    let i = lemma_word_feed(r, a, rd, s);
    let id = fed_by(r.step_graph, a, s, i)->0;
    assert(word_out(rd, a, id)->0.len() == (optimized_graph(d).lens)(id)) by {
        reveal(words_sized);
    }
    assert((optimized_graph(d).lens)(ValueId { step: s, node: a.leaf }) == (optimized_graph(
        d,
    ).lens)(id)) by {
        reveal(join_placed);
        let f = a.feeds[i];
        assert(id == ValueId { step: id.step, node: f.output });
    }
}

/// The leaves of the seen run explain the graph: each is what a client or the checkpoint gave, or a
/// word that was read.
proof fn lemma_seen_leaves(
    pe: SemanticsEnv,
    sem: Sem,
    d: Deployment,
    r: Run,
    a: TokenSources,
    rd: Seq<Emission>,
)
    requires
        serve_premises(pe, sem, d, r),
        join_placed(d, a),
        words_sized(d, r, a, rd),
    ensures
        explains(
            evaluation_context_of(sem, d, seen_run(r, a, rd)),
            run_taint(sem, d, r),
            leaf_env(d, seen_run(r, a, rd)),
        ),
{
    let (z, taint) = (seen_run(r, a, rd), run_taint(sem, d, r));
    let (l, lz) = (leaf_env(d, r), leaf_env(d, z));
    lemma_pre_leaves(pe, sem, d, r);
    lemma_leaf_keys(d, r, a, rd);
    lemma_seen_rest(r, a, rd);
    assert forall|id: ValueId| #[trigger] lz.contains_key(id) implies node_ok(
        evaluation_context_of(sem, d, z),
        taint,
        lz,
        id,
    ) by {
        assert(l.contains_key(id));
        assert(node_ok(evaluation_context_of(sem, d, r), taint, l, id));
        assert(z.step_graph.steps[id.step.0 as int].stage
            == r.step_graph.steps[id.step.0 as int].stage);
        lemma_seen_leaf(r, a, rd, id);
        if id.node == a.leaf && word_read(r, a, rd, id.step) is Some {
            lemma_word_fits(d, r, a, rd, id.step);
            assert(id == ValueId { step: id.step, node: a.leaf });
        }
    }
}

/// **The invariant of the seen run holds after the first `k` invocations.**
proof fn lemma_seen_invariant_after_invocations(
    pe: SemanticsEnv,
    sem: Sem,
    d: Deployment,
    r: Run,
    a: TokenSources,
    rd: Seq<Emission>,
    k: nat,
)
    requires
        seen_asks(pe, sem, d, r, a, rd),
        k <= r.invocations.len(),
    ensures
        seen_inv(sem, d, r, a, rd, k),
    decreases k,
{
    if k == 0 {
        lemma_pre_intro(pe, sem, d, r);
        lemma_words_sized(pe, sem, d, r, a, rd);
        lemma_seen_leaves(pe, sem, d, r, a, rd);
        lemma_leaf_keys(d, r, a, rd);
        reveal(seen_inv);
        assert(seen_env(sem, d, r, a, rd, 0) == leaf_env(d, seen_run(r, a, rd)));
    } else {
        lemma_seen_invariant_after_invocations(pe, sem, d, r, a, rd, (k - 1) as nat);
        lemma_seen_step(pe, sem, d, r, a, rd, (k - 1) as nat);
    }
}

/// **Read `e` is a value of the seen run's valuation**, and what was read when its cone is clean.
/// It is an output, so it is no leaf that holds a word: memory and the valuation say one thing of
/// it.
proof fn lemma_read_value(
    pe: SemanticsEnv,
    sem: Sem,
    d: Deployment,
    r: Run,
    a: TokenSources,
    rd: Seq<Emission>,
    e: int,
)
    requires
        serve_premises(pe, sem, d, r),
        join_placed(d, a),
        reads_backed(sem, d, r, rd),
        seen_inv(sem, d, r, a, rd, r.invocations.len()),
        0 <= e < rd.len(),
    ensures
        seen_env(sem, d, r, a, rd, r.invocations.len()).contains_key(rd[e].value),
        clean(evaluation_context_of(sem, d, seen_run(r, a, rd)), run_taint(sem, d, r), rd[e].value)
            ==> seen_env(sem, d, r, a, rd, r.invocations.len())[rd[e].value] == Outcome::Ok(
            rd[e].out,
        ),
{
    let env = seen_env(sem, d, r, a, rd, r.invocations.len());
    let held = as_held(d, r, a, env);
    let o = rd[e];
    let k = o.invocation as int;
    assert(emission_backed(sem.codecs, d, r, o)) by {
        reveal(reads_backed);
    }
    assert(o.value.node != a.leaf) by {
        reveal(join_placed);
        let g = r.step_graph.steps[o.value.step.0 as int].stage;
        let i = choose|i: int|
            0 <= i < optimized_graph(d).outputs[g].len() && #[trigger] optimized_graph(
                d,
            ).outputs[g][i] == o.value.node;
        assert(optimized_graph(d).outputs[g][i] != a.leaf);
    }
    assert(holds(
        sem.codecs,
        invocation_exit(r.invocations[k]),
        r.invocations[k].args,
        r.invocations[k].names,
        exit_of(d, r, k)[o.via as int],
        held,
    )) by {
        reveal(seen_inv);
    }
    assert(explains(evaluation_context_of(sem, d, seen_run(r, a, rd)), run_taint(sem, d, r), env))
        by {
        reveal(seen_inv);
    }
    lemma_pre_rank(pe, sem, d, r);
    lemma_world_fields(sem, d, seen_run(r, a, rd));
    let mk = Marks { faults: run_taint(sem, d, r), misses: ISet::empty() };
    lemma_explains_unnamed(
        evaluation_context_of(sem, d, seen_run(r, a, rd)),
        run_taint(sem, d, r),
        env,
    );
    lemma_backed_value(
        sem,
        d,
        r,
        (evaluation_context_of(sem, d, seen_run(r, a, rd)), mk),
        env,
        held,
        o,
    );
}

/// The faults and misses are the invocations': the seen run has those of the run as it was.
pub(crate) proof fn lemma_read_taint(
    sem: Sem,
    d: Deployment,
    r: Run,
    a: TokenSources,
    rd: Seq<Emission>,
)
    ensures
        run_taint(sem, d, Run { emitted: rd, ..seen_run(r, a, rd) }) == run_taint(sem, d, r),
{
    let y = Run { emitted: rd, ..seen_run(r, a, rd) };
    lemma_seen_rest(r, a, rd);
    reveal(run_taint);
    reveal(run_misses);
    assert(run_faults(sem.codecs, d, y) =~= run_faults(sem.codecs, d, r));
    assert(run_misses(sem, d, y) =~= run_misses(sem, d, r));
}

/// The claim of the seen run, for any list of reads that the host made. It says nothing of a word
/// that the list leaves out, so nothing that a client is told rests on it alone:
/// `theorem_serve_seen` says which list it is.
proof fn lemma_serve_seen(
    pe: SemanticsEnv,
    sem: Sem,
    d: Deployment,
    r: Run,
    a: TokenSources,
    rd: Seq<Emission>,
)
    requires
        seen_asks(pe, sem, d, r, a, rd),
    ensures
        serve_holds_seen(sem, d, r, a, rd),
{
    let (n, y) = (r.invocations.len(), Run { emitted: rd, ..seen_run(r, a, rd) });
    let (w, taint, env) = (
        evaluation_context_of(sem, d, y),
        run_taint(sem, d, y),
        seen_env(sem, d, r, a, rd, n),
    );
    lemma_pre_intro(pe, sem, d, r);
    lemma_seen_invariant_after_invocations(pe, sem, d, r, a, rd, n);
    lemma_read_taint(sem, d, r, a, rd);
    assert(w == evaluation_context_of(sem, d, seen_run(r, a, rd)));
    assert(explains(w, taint, env)) by {
        reveal(seen_inv);
    }
    assert forall|k: int|
        #![trigger y.emitted[k]]
        0 <= k < y.emitted.len() implies env.contains_key(y.emitted[k].value) && (clean(
        w,
        taint,
        y.emitted[k].value,
    ) ==> env[y.emitted[k].value] == Outcome::Ok(y.emitted[k].out)) by {
        lemma_read_value(pe, sem, d, r, a, rd, k);
    }
    reveal(serve_holds);
}

/// **The reads that the claim speaks of**: all that the run wrote down as read, in that order.
/// Every word that a client gets is one of them.
// verus-lint: allow(no-new-open-spec-theorems): one list of the run
pub open spec fn emitted_reads(r: Run) -> Seq<Emission> {
    r.emitted
}

/// `rd` has exactly one read for each word that the run wrote down, in that order: its step, its
/// item and what the host read.
#[verifier::opaque]
pub open spec fn each_word_read(r: Run, rd: Seq<Emission>) -> bool {
    &&& rd.len() == r.emitted.len()
    &&& forall|k: int| 0 <= k < r.emitted.len() ==> #[trigger] rd[k] == r.emitted[k]
}

/// **`theorem_serve` over the run as it is seen.** The reads are those of the run's own words, each
/// once and none left out. One valuation explains the seen run against the taint of the run as it
/// was, and has each word that was read; a word is its value there when no fault and no miss lies
/// in its cone. That cone ends at each word that the host read and put into a leaf, so a miss that
/// such a word was computed from is not in it.
///
/// **Not said here:** that a step was fed with a word of its own request, and that no word comes
/// after a request's end. `seen_asks` knows no requests. That is the request's part of the claim
/// (`host_fed_ok` and the decode rule), and it has to be asked of `seen_run`, not of the bare run,
/// where the claim is put together.
pub proof fn theorem_serve_seen(pe: SemanticsEnv, sem: Sem, d: Deployment, r: Run, a: TokenSources)
    requires
        seen_asks(pe, sem, d, r, a, emitted_reads(r)),
    ensures
        each_word_read(r, emitted_reads(r)),
        serve_holds_seen(sem, d, r, a, emitted_reads(r)),
{
    reveal(each_word_read);
    lemma_serve_seen(pe, sem, d, r, a, emitted_reads(r));
}

/// An empty list is not the reads of a run in which a word was read.
proof fn an_emitted_word_is_not_left_out(r: Run)
    requires
        r.emitted.len() > 0,
    ensures
        !each_word_read(r, Seq::empty()),
{
    reveal(each_word_read);
}

} // verus!
