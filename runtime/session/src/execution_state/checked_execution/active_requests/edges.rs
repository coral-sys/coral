//! **Whom a step follows on each edge of a graph of steps** ([`follows`]), by the links of the
//! rule, and which rules request slots can serve ([`form_of`]).
use super::*;
use coral_runtime_session_tables::request_slots::rows::StepForm;
#[cfg(verus_keep_ghost)]
use coral_plan_ir::plugin::links::on_feed;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::EdgeId;

verus! {

/// Whether `e` is one of `l`.
fn is_edge_among(l: &[u64], e: u64) -> (b: bool)
    ensures
        b == l@.contains(e),
{
    let mut i: usize = 0;
    while i < l.len()
        invariant
            i <= l@.len() && forall|j: int| 0 <= j < i ==> #[trigger] l@[j] != e,
        decreases l@.len() - i,
    {
        if l[i] == e {
            return true;
        }
        i += 1;
    }
    false
}

/// Whom a step follows on the edge `e`, by the links `l` of the rule. On the edge over which it
/// reads its token on the GPU: the step before, only if the GPU gives it the token. On the edge
/// between the steps of a request: the step before. Where the rule's rounds have an edge to the
/// prompt's last step beside the one to the round before: each by its name. On every other edge:
/// the root.
#[verifier::opaque]
pub open spec fn followed(l: LinksV, e: EdgeId) -> EdgeStep {
    if on_feed(l, e) {
        EdgeStep::Fed
    } else if e == l.input_edge && e == l.across {
        EdgeStep::Before
    } else if e == l.across {
        EdgeStep::Output
    } else if e == l.input_edge && l.kept.contains(e) {
        EdgeStep::Prompt
    } else {
        EdgeStep::Root
    }
}

/// The list of the kept edges and its view name the same ones.
proof fn lemma_kept_edge(l: &Links, e: u64)
    ensures
        l@.kept.contains(EdgeId(e as nat)) == l.kept@.contains(e),
{
    let (k, r) = (l@.kept, l.kept@);
    if r.contains(e) {
        let j = choose|j: int| 0 <= j < r.len() && r[j] == e;
        assert(k[j] == EdgeId(e as nat));
    }
    if k.contains(EdgeId(e as nat)) {
        let j = choose|j: int| 0 <= j < k.len() && k[j] == EdgeId(e as nat);
        assert(r[j] == e);
    }
}

/// Whom a step follows on each of the edges `edges` of a graph of steps (`followed`). `links`:
/// those of the step rule ([`CheckedExecution::links`]).
pub fn follows(edges: &[u64], links: &Links) -> (r: Vec<(u64, EdgeStep)>)
    ensures
        r@.len() == edges@.len(),
        forall|k: int|
            0 <= k < edges@.len() ==> #[trigger] r@[k] == (
                edges@[k],
                followed(links@, EdgeId(edges@[k] as nat)),
            ),
{
    let mut r: Vec<(u64, EdgeStep)> = Vec::with_capacity(edges.len());
    let mut i: usize = 0;
    while i < edges.len()
        invariant
            i <= edges@.len() && r@.len() == i,
            forall|k: int|
                0 <= k < i ==> #[trigger] r@[k] == (
                    edges@[k],
                    followed(links@, EdgeId(edges@[k] as nat)),
                ),
        decreases edges@.len() - i,
    {
        let e = edges[i];
        let fed = match &links.feed {
            Some(f) => f.edge == e,
            None => false,
        };
        proof {
            lemma_kept_edge(links, e);
            reveal(followed);
        }
        let by = if fed {
            EdgeStep::Fed
        } else if e == links.input_edge && e == links.across {
            EdgeStep::Before
        } else if e == links.across {
            EdgeStep::Output
        } else if e == links.input_edge && is_edge_among(links.kept.as_slice(), e) {
            EdgeStep::Prompt
        } else {
            EdgeStep::Root
        };
        r.push((e, by));
        i += 1;
    }
    r
}

/// **How the steps of a rule with these links follow each other, if request slots can serve it.**
/// There are two forms. Either an output is one token, which the next step takes in, on one edge.
/// Or it is a block over a few rounds, which take no token in, with an edge to the round before and
/// another one to the last step of the prompt, which every round keeps. `None`: any other.
pub fn form_of(l: &Links) -> (f: Option<StepForm>)
    ensures
        f matches Some(f) ==> f == (StepForm {
            first: l.input_first,
            words: l.fed,
            apart: l.input_edge != l.across,
        }) && f.first == f.words && f.apart == !f.words,
        f matches Some(f) ==> (f.apart ==> l.kept@.contains(l.input_edge)),
{
    let form = StepForm { first: l.input_first, words: l.fed, apart: l.input_edge != l.across };
    if form.first == form.words && form.apart != form.words && (!form.apart || is_edge_among(
        l.kept.as_slice(),
        l.input_edge,
    )) {
        Some(form)
    } else {
        None
    }
}

/// Whether a step follows the last step of its prompt on one of the edges `edges`.
pub(super) fn has_prompt(edges: &[(u64, EdgeStep)]) -> (b: bool)
    ensures
        b ==> names_prompt(edges@),
{
    let mut i: usize = 0;
    while i < edges.len()
        invariant
            i <= edges@.len(),
        decreases edges@.len() - i,
    {
        if matches!(edges[i].1, EdgeStep::Prompt) {
            assert(edges@[i as int].1 is Prompt);
            proof {
                reveal(names_prompt);
            }
            return true;
        }
        i += 1;
    }
    false
}

/// How often `e` is an edge of `edges`.
pub(super) fn times(edges: &[(u64, EdgeStep)], e: u64) -> (n: usize) {
    let mut n: usize = 0;
    let mut i: usize = 0;
    while i < edges.len()
        invariant
            n <= i <= edges@.len(),
        decreases edges@.len() - i,
    {
        if edges[i].0 == e {
            n += 1;
        }
        i += 1;
    }
    n
}

} // verus!
#[cfg(test)]
mod edges_tests {
    use super::super::held_by_copies_tests::token_links;
    use super::*;

    /// **The slots take a list of edges that has each edge which the rule's steps follow, once.**
    /// Else `None`: a round, or a token's step, would name no step on that edge or two. No session
    /// of ours hands in such a list, since it makes its own from the links.
    #[test]
    fn a_list_of_edges_has_each_edge_that_the_steps_follow_once() {
        let rounds = round_links();
        let given = |edges: &[u64], links: &Links| {
            ServedActiveRequests::<()>::new(1, 2, 2, follows(edges, links), links, 16, (1_000, 64))
                .is_some()
        };
        for (edges, taken, what) in [
            (&[2, 0][..], true, "the right list"),
            (&[2, 0, 7], true, "an edge of another kind beside them"),
            (&[2], false, "no edge between rounds"),
            (&[0], false, "no edge to the prompt"),
            (&[], false, "no edge"),
            (&[2, 0, 0], false, "the edge between rounds twice"),
            (&[2, 0, 2], false, "the edge to the prompt twice"),
        ] {
            assert_eq!(given(edges, &rounds), taken, "rounds, {what}: {edges:?}");
        }
        for (edges, taken) in [
            (&[0][..], true),
            (&[0, 7], true),
            (&[7], false),
            (&[], false),
            (&[0, 0], false),
        ] {
            assert_eq!(given(edges, &token_links()), taken, "tokens: {edges:?}");
        }
        let by: Vec<_> = follows(&[2, 0, 7], &rounds)
            .into_iter()
            .map(|(_, by)| by)
            .collect();
        assert!(
            by == [EdgeStep::Prompt, EdgeStep::Output, EdgeStep::Root],
            "each edge has its own step"
        );
    }

    /// Links of neither form get no slots: a rule that keeps no edge to its prompt, or one that is
    /// fed and has two edges.
    #[test]
    fn links_of_another_form_get_no_slots() {
        let rounds = round_links();
        assert!(
            form_of(&rounds).is_some_and(|f| f.apart)
                && form_of(&token_links()).is_some_and(|f| f.words)
        );
        for (links, what) in [
            (
                Links {
                    kept: vec![],
                    ..round_links()
                },
                "no kept edge",
            ),
            (
                Links {
                    fed: true,
                    input_first: true,
                    ..round_links()
                },
                "fed, on two edges",
            ),
            (
                Links {
                    fed: false,
                    ..token_links()
                },
                "a first output and no words",
            ),
            (
                Links {
                    fed: false,
                    input_first: false,
                    ..token_links()
                },
                "rounds on one edge",
            ),
        ] {
            assert!(form_of(&links).is_none(), "{what}");
        }
    }

    /// The links of a rule of rounds: these follow each other on edge 0, and the prompt's last step
    /// on edge 2, on which the steps of the prompt follow each other.
    fn round_links() -> Links {
        Links {
            input_edge: 2,
            kept: vec![2],
            input_first: false,
            fed: false,
            ..token_links()
        }
    }
}
