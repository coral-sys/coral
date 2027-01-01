//! Shows what a catalog lacks for a graph: its answer at every step of a class, continuing past
//! each refusal.
use super::*;

/// The catalog's answer at each place in the walk: the place, then the entry and how many steps it
/// covers, or the refusal.
pub type Survey = Vec<(usize, Result<(String, usize), SelectError>)>;

/// The catalog's answer at every step of class `class` of `t` (see [`build`]). A step that no entry
/// covers is listed and skipped, so one run shows every gap. Empty if `t` has no such class.
pub fn survey(
    layout: &PlanLayout<'_>,
    catalog: &KernelCatalogWire,
    t: &Target,
    class: usize,
) -> Survey {
    let aux_inputs = layout.graph.aux_inputs().iter().map(|n| n.0).collect();
    let texts = Texts::default();
    let walk = Walk {
        graph: layout.graph,
        feeds: layout.graph.feeds(),
        outputs: vec![],
        policy: &layout.policy,
        leaves: &layout.leaves,
        catalog,
        texts: &texts,
        t,
        steps: &layout.steps,
        layer_of: layout.layer_of,
        each: vec![1; t.classes.len()],
        hands: None,
        passes: None,
        makes: false,
        aux_inputs: &aux_inputs,
        own_rows: &layout.own_rows,
        whole_arrays: layout.whole_arrays,
        order: &layout.order,
        passed: vec![],
        others: 0,
    };
    if class < t.classes.len() {
        walk.survey(class)
    } else {
        vec![]
    }
}

/// [`survey`] of the draft plans that `g` asks for behind the classes of `t`, by the catalog of its
/// passes: each class that has some, with the answers for as many passes as run there. `how`: as in
/// [`build_proposing`]. `Err`: a draft model that does not fit the model.
pub fn survey_proposing(
    layout: &PlanLayout<'_>,
    t: &Target,
    g: DrafterSpec<'_>,
    how: &[DeviceOpSplit],
) -> Result<Vec<(BatchBucketWire, Survey)>, BuildError> {
    let first_block = feed::pages_param(layout.graph, t.pages.len().max(1) as u64);
    let mut out = vec![];
    let texts = Texts::default();
    let networks = proposes::Forms::of(g.network, g.keeps_first)?;
    for ((class, rows), passes) in t
        .classes
        .iter()
        .enumerate()
        .zip(g.passes_after)
        .filter(|(_, n)| **n > 0)
    {
        let across = proposes::Across {
            how,
            cards: t.ranks.len() as u64,
            steps: &layout.steps,
        };
        let u = Unrolled::new(
            layout.graph,
            &layout.policy,
            &layout.leaves,
            networks.behind(class),
            *passes,
            first_block,
            across,
        )?;
        let region = |n: NodeIxWire| u.region(n, layout.layer_of);
        let walk = Walk {
            graph: &u.graph,
            feeds: u.graph.feeds(),
            outputs: vec![],
            policy: &u.policy,
            leaves: &u.leaves,
            catalog: g.kernels,
            texts: &texts,
            t,
            steps: &u.steps,
            layer_of: &region,
            each: vec![1; t.classes.len()],
            hands: Some((g.network.start_node, vec![0; t.ranks.len()])),
            passes: Some(&u.passes),
            makes: false,
            aux_inputs: &BTreeSet::new(),
            own_rows: &OwnRows::default(),
            whole_arrays: layout.whole_arrays,
            order: &[],
            passed: vec![],
            others: 0,
        };
        out.push((*rows, walk.survey(class)));
    }
    Ok(out)
}

impl Walk<'_> {
    /// The catalog's answer at every step of one class: the entry and how many steps it covers, or
    /// the refusal, after which the survey moves on by one step.
    fn survey(&self, class: usize) -> Survey {
        let mut walked = self.walked(class);
        let mut out = vec![];
        let mut at = 0;
        while at < walked.steps.len() {
            if let Err(e) = self.keep_at_once(&mut walked, at, class) {
                out.push((at, Err(e)));
                at += 1;
                continue;
            }
            let (window, part) = self.next(&walked, at, class);
            let need = self.need(window, part, class, &BTreeMap::new());
            let ask = |build: &KernelBuild| self.texts.built(build, &need);
            match self.catalog.select_by(&need, ask) {
                Ok(p) => {
                    out.push((at, Ok((p.entry.id.clone(), p.covered))));
                    at += p.covered;
                }
                Err(e) => {
                    out.push((at, Err(e)));
                    at += 1;
                }
            }
        }
        out
    }
}
