//! **The parameter that counts a record's batched requests, read from the plan once at open**
//! (`open_requests_param`). A fact names the batched request by one coordinate `r` and bounds that
//! coordinate by a parameter. It names it in one of two ways:
//!
//! - Its key's group is `1 * dim(r)`, as in the facts about pages.
//! - It is about the step before a request's piece: its group is -3 and its index the word at `r`
//!   of the table of starts, as in the entry facts about recurrent states.
//!
//! If that parameter were smaller than the number of batched requests in the record, the fact would
//! say nothing of the requests after it. So every such entry and exit fact of the plan must bound
//! its coordinate by one parameter, the same one that bounds the requests in the cache facts. A
//! record's block is accepted only if the record's argument for this parameter is the number of its
//! batched requests (`written::block::batch_counts_match`).
//!
//! The second way only finds the parameter, and `batched_requests_named` does not state it. Who
//! reads a state compares its store's own parameter with the one found (`live_named`).
use coral_plan_ir::data::{AffineData, AssertData, DeploymentData, LinearData, TargetData, VarData};
use vstd::prelude::*;
#[cfg(verus_keep_ghost)]
use {
    coral_plan_ir::bounds::input_bounds_ok,
    coral_plan_ir::data::{asserts_den, PlanData, ViewData},
    coral_spec::execution::plan_verifier::Deployment,
    coral_spec::execution::memory::{Affine, DimId, Linear, MemAssert, ParamId, Var},
};

verus! {

/// `1 * dim(r)`: a key that names the batched request by coordinate `r`.
// verus-lint: allow(no-new-open-spec): a term compared whole
pub open spec fn coordinate_key(r: nat) -> Affine {
    Affine {
        linear: Linear {
            constant: 0,
            terms: seq![(1int, Var::Dim(DimId(r)))],
            stride_terms: Seq::empty(),
        },
        words: Seq::empty(),
    }
}

/// `1 * param(p)`.
// verus-lint: allow(no-new-open-spec): a term compared whole
pub open spec fn param_term(p: nat) -> Linear {
    Linear { constant: 0, terms: seq![(1int, Var::Param(ParamId(p)))], stride_terms: Seq::empty() }
}

/// If the key of fact `a` names the batched request by a coordinate, the fact bounds that
/// coordinate by the parameter `rp`.
#[verifier::opaque]
pub open spec fn batched_request_bounded(a: MemAssert, rp: Option<u64>) -> bool {
    match a {
        MemAssert::Stores { view, target } => forall|r: nat| #[trigger]
            coordinate_key(r) == target.group ==> (rp matches Some(p) && r < view.bounds.len()
                && view.bounds[r as int] == param_term(p as nat)),
        _ => true,
    }
}

/// **Every entry and exit fact of plan `q` that is keyed by the batched request bounds it by the
/// parameter `rp`.** With `None`, no fact of the plan is keyed so.
#[verifier::opaque]
pub open spec fn batched_requests_named(d: Deployment, q: int, rp: Option<u64>) -> bool {
    &&& forall|x: int|
        0 <= x < d.plans[q].entry.len() ==> #[trigger] batched_request_bounded(
            d.plans[q].entry[x],
            rp,
        )
    &&& forall|x: int|
        0 <= x < d.plans[q].exit.len() ==> #[trigger] batched_request_bounded(
            d.plans[q].exit[x],
            rp,
        )
}

/// A fact that is not keyed by the batched request meets `batched_request_bounded` with any
/// parameter.
proof fn lemma_unkeyed(a: MemAssert, rp: Option<u64>)
    requires
        batched_request_bounded(a, None),
    ensures
        batched_request_bounded(a, rp),
{
    reveal(batched_request_bounded);
}

/// The coordinate by which key `g` names the batched request, if `g` is `1 * dim(r)`.
fn find_coordinate_key(g: &AffineData) -> (r: Option<u64>)
    ensures
        r matches Some(x) ==> coordinate_key(x as nat) == g.den(),
        r is None ==> forall|x: nat| #[trigger] coordinate_key(x) != g.den(),
{
    let ghost d = g.den();
    assert(d.words.len() == g.words@.len() && d.linear.terms.len() == g.linear.terms@.len()
        && d.linear.stride_terms.len() == g.linear.stride_terms@.len());
    if !g.words.is_empty() || g.linear.constant != 0 || g.linear.terms.len() != 1
        || !g.linear.stride_terms.is_empty() || g.linear.terms[0].0 != 1 {
        proof {
            assert forall|x: nat| #[trigger] coordinate_key(x) != d by {
                let k = coordinate_key(x);
                assert(k.words.len() == 0 && k.linear.constant == 0 && k.linear.terms.len() == 1
                    && k.linear.stride_terms.len() == 0);
                assert(k.linear.terms[0].0 == 1);
                if k == d {
                    assert(d.linear.terms[0] == (
                        g.linear.terms[0].0 as int,
                        g.linear.terms[0].1.den(),
                    ));
                }
            }
        }
        return None;
    }
    let x = match g.linear.terms[0].1 {
        VarData::Dim(x) => x,
        _ => {
            proof {
                assert(d.linear.terms[0] == (1int, g.linear.terms[0].1.den()));
                assert forall|x: nat| #[trigger] coordinate_key(x) != d by {
                    assert(coordinate_key(x).linear.terms[0] == (1int, Var::Dim(DimId(x))));
                }
            }
            return None;
        },
    };
    proof {
        assert(d.linear.terms[0] == (1int, Var::Dim(DimId(x as nat))));
        assert(d.linear.terms =~= seq![(1int, Var::Dim(DimId(x as nat)))]);
        assert(d.linear.stride_terms =~= Seq::empty() && d.words =~= Seq::empty());
    }
    Some(x)
}

/// The coordinate by which `t` names the batched request whose piece starts at its index: `r`, if
/// the group is -3 and the index is entry `1 * dim(r)` of a table, wherever in its buffer the table
/// lies. An index that is a word under another group is no start: the table of outputs is read by
/// the output's number.
fn find_start_key(t: &TargetData) -> (r: Option<u64>) {
    let (g, i) = (&t.group, &t.index);
    if !g.words.is_empty() || !g.linear.terms.is_empty() || !g.linear.stride_terms.is_empty()
        || g.linear.constant != -3 {
        return None;
    }
    if i.words.len() != 1 || i.words[0].0 != 1 || i.linear.constant != 0
        || !i.linear.terms.is_empty() || !i.linear.stride_terms.is_empty() {
        return None;
    }
    let at = &i.words[0].1.index;
    if at.terms.len() != 1 || !at.stride_terms.is_empty() || at.terms[0].0 != 1 {
        return None;
    }
    match at.terms[0].1 {
        VarData::Dim(r) => Some(r),
        _ => None,
    }
}

/// The parameter of bound `b`, if `b` is `1 * param(p)`.
pub fn param_of(b: &LinearData) -> (r: Option<u64>)
    ensures
        r matches Some(p) ==> b.den() == param_term(p as nat),
{
    if b.constant != 0 || b.terms.len() != 1 || !b.stride_terms.is_empty() || b.terms[0].0 != 1 {
        return None;
    }
    let p = match b.terms[0].1 {
        VarData::Param(p) => p.0,
        _ => return None,
    };
    proof {
        assert(b.den().terms[0] == (1int, Var::Param(ParamId(p as nat))));
        assert(b.den().terms =~= seq![(1int, Var::Param(ParamId(p as nat)))]);
        assert(b.den().stride_terms =~= Seq::empty());
    }
    Some(p)
}

/// The one parameter that bounds the batched request: `cur` if given, else the one that fact `a`
/// names, if it names the batched request. `None`: the fact bounds it in another way.
fn requests_param_of(a: &AssertData, cur: Option<u64>) -> (r: Option<Option<u64>>)
    ensures
        r matches Some(c) ==> (cur is Some ==> c == cur) && batched_request_bounded(a.den(), c),
{
    if let AssertData::Stores { view, target } = a {
        let keyed = find_coordinate_key(&target.group);
        let named = match keyed {
            Some(r) => Some(r),
            None => find_start_key(target),
        };
        if let Some(r) = named {
            if r >= view.bounds.len() as u64 {
                return None;
            }
            let p = param_of(&view.bounds[r as usize])?;
            if let Some(p0) = cur {
                if p0 != p {
                    return None;
                }
            }
            proof {
                reveal(AssertData::den);
                reveal(ViewData::den);
                reveal(batched_request_bounded);
                assert(view.den().bounds[r as int] == view.bounds@[r as int].den());
                assert forall|r2: nat| #[trigger] coordinate_key(r2) == target.den().group implies (
                r2 < view.den().bounds.len() && view.den().bounds[r2 as int] == param_term(
                    p as nat,
                )) by {
                    assert(keyed == Some(r));
                    assert(coordinate_key(r2).linear.terms[0] == coordinate_key(
                        r as nat,
                    ).linear.terms[0]);
                }
            }
            return Some(Some(p));
        }
    }
    proof {
        reveal(AssertData::den);
        reveal(batched_request_bounded);
    }
    Some(cur)
}

/// The one parameter by which all facts `fs` that name the batched request bound it: `rp`
/// if given, else the first found. `None`: they do not all use one parameter.
fn requests_param_in(fs: &[AssertData], rp: Option<u64>) -> (r: Option<Option<u64>>)
    ensures
        r matches Some(p) ==> (rp is Some ==> p == rp) && forall|x: int|
            0 <= x < fs@.len() ==> #[trigger] batched_request_bounded(fs@[x].den(), p),
{
    let mut cur = rp;
    let mut x: usize = 0;
    while x < fs.len()
        invariant
            x <= fs@.len(),
            rp is Some ==> cur == rp,
            forall|y: int| 0 <= y < x ==> #[trigger] batched_request_bounded(fs@[y].den(), cur),
        decreases fs@.len() - x,
    {
        let next = requests_param_of(&fs[x], cur)?;
        if cur.is_none() {
            proof {
                assert forall|y: int| 0 <= y < x implies #[trigger] batched_request_bounded(
                    fs@[y].den(),
                    next,
                ) by {
                    lemma_unkeyed(fs@[y].den(), next);
                }
            }
        }
        cur = next;
        x += 1;
    }
    Some(cur)
}

/// **Finds the parameter that bounds the batched request in plan `q`.** `from` is the parameter
/// that bounds the requests in the cache facts, if there are any. Every entry and exit fact that
/// names the batched request must bound it by that one parameter. Otherwise the result is `None`,
/// which the caller refuses by name.
pub fn open_requests_param(d: &DeploymentData, q: usize, from: Option<u64>) -> (r: Option<
    Option<u64>,
>)
    requires
        input_bounds_ok(*d),
        q < d.plans@.len(),
    ensures
        r matches Some(p) ==> batched_requests_named(d.den(), q as int, p) && (from is Some ==> p
            == from),
{
    let p = &d.plans[q];
    let a = requests_param_in(p.entry.as_slice(), from)?;
    let b = requests_param_in(p.exit.as_slice(), a)?;
    proof {
        reveal(PlanData::den);
        assert(d.den().plans[q as int] == p.den());
        assert(d.den().plans[q as int].entry == asserts_den(p.entry@));
        assert(d.den().plans[q as int].exit == asserts_den(p.exit@));
        assert forall|x: int| 0 <= x < p.entry@.len() implies #[trigger] batched_request_bounded(
            p.entry@[x].den(),
            b,
        ) by {
            if a is None {
                lemma_unkeyed(p.entry@[x].den(), b);
            }
        }
        reveal(batched_requests_named);
        assert forall|x: int|
            0 <= x < d.den().plans[q as int].entry.len() implies #[trigger] batched_request_bounded(
            d.den().plans[q as int].entry[x],
            b,
        ) by {
            assert(d.den().plans[q as int].entry[x] == p.entry@[x].den());
        }
        assert forall|x: int|
            0 <= x < d.den().plans[q as int].exit.len() implies #[trigger] batched_request_bounded(
            d.den().plans[q as int].exit[x],
            b,
        ) by {
            assert(d.den().plans[q as int].exit[x] == p.exit@[x].den());
        }
    }
    Some(b)
}

} // verus!
#[cfg(test)]
mod tests {
    use super::requests_param_in;
    use coral_graph_ir::data::NodeIdData;
    use coral_graph_ir::ids::NodeIx;
    use coral_plan_ir::data::{
        AffineData, AssertData, LinearData, TargetData, VarData, ViewData, WordData,
    };
    use coral_plan_ir::ids::{BufferIx, ParamIx};
    use coral_spec::model::value::WordKindData::I32;

    const TOKENS: u64 = 1;
    const REQUESTS: u64 = 2;
    const OUTPUTS: u64 = 3;

    fn linear(constant: i64, terms: Vec<(i64, VarData)>) -> LinearData {
        LinearData {
            constant,
            terms,
            stride_terms: vec![],
        }
    }

    fn plain(linear: LinearData) -> AffineData {
        AffineData {
            linear,
            words: vec![],
        }
    }

    /// `constant` and entry `1 * dim(0)` of a table that begins at word 128 of the uploaded block.
    fn word(constant: i64) -> AffineData {
        AffineData {
            linear: linear(constant, vec![]),
            words: vec![(
                1,
                WordData {
                    buffer: BufferIx(1),
                    index: linear(128, vec![(1, VarData::Dim(0))]),
                    kind: I32,
                },
            )],
        }
    }

    /// A stored value for each of `1 * param(bound)` rows, under the key of `group` and `index`.
    fn fact(bound: u64, group: AffineData, index: AffineData) -> AssertData {
        AssertData::Stores {
            view: ViewData {
                rank: 1,
                bounds: vec![linear(0, vec![(1, VarData::Param(ParamIx(bound)))])],
                guards: vec![],
                cells: vec![],
                write_units: vec![],
                codec: 0,
                lane: linear(0, vec![]),
            },
            target: TargetData {
                node: NodeIdData {
                    base: NodeIx(0),
                    sub: 0,
                },
                group,
                index,
                element: plain(linear(0, vec![])),
                pin: None,
            },
        }
    }

    fn number(n: i64) -> AffineData {
        plain(linear(n, vec![]))
    }

    /// The state before each request's piece.
    fn state(bound: u64) -> AssertData {
        fact(bound, number(-3), word(0))
    }

    /// A page's fact, whose group is the request's coordinate.
    fn page(bound: u64) -> AssertData {
        fact(
            bound,
            plain(linear(0, vec![(1, VarData::Dim(0))])),
            number(0),
        )
    }

    #[test]
    fn a_state_before_a_piece_names_the_requests_as_a_page_does() {
        assert_eq!(
            requests_param_in(&[state(REQUESTS)], None),
            Some(Some(REQUESTS))
        );
        assert_eq!(
            requests_param_in(&[page(REQUESTS)], None),
            Some(Some(REQUESTS))
        );
        for facts in [
            [page(REQUESTS), state(REQUESTS)],
            [state(REQUESTS), page(REQUESTS)],
        ] {
            assert_eq!(requests_param_in(&facts, None), Some(Some(REQUESTS)));
        }
    }

    /// A state that is bounded by another count than the pages, or than the cache facts say, is
    /// refused, whichever comes first.
    #[test]
    fn two_parameters_for_the_requests_are_refused() {
        for other in [TOKENS, OUTPUTS] {
            assert_eq!(
                requests_param_in(&[page(REQUESTS), state(other)], None),
                None
            );
            assert_eq!(
                requests_param_in(&[state(other), page(REQUESTS)], None),
                None
            );
            assert_eq!(requests_param_in(&[state(other)], Some(REQUESTS)), None);
        }
    }

    /// These facts read a word at their row too, or are about the step before, and count something
    /// else: an output by the table of outputs, the end of a piece, and a token where each request
    /// has one.
    #[test]
    fn a_fact_that_counts_something_else_names_no_request() {
        for a in [
            fact(OUTPUTS, number(-2), word(0)),
            fact(OUTPUTS, number(-3), word(-1)),
            fact(
                TOKENS,
                number(-3),
                plain(linear(0, vec![(1, VarData::Dim(0))])),
            ),
        ] {
            assert_eq!(requests_param_in(&[a], None), Some(None));
        }
    }
}
