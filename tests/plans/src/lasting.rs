//! How many entry facts of a deployment speak of a value that lasts from the load on
//! (`coral_plan_dataflow::kept_whole`), and how its plans state them.
use coral_plan_ir::data::{AffineData, AssertData, DeploymentData, LinearData, VarData};
use coral_plan_dataflow::kept_whole::{lasting_x, off_host_at, HowStated, StatedBy};

/// The counts, over all plans.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub struct Count {
    /// Entry facts that store a value.
    pub stored: usize,
    /// Those that last from the load on.
    pub lasting: usize,
    /// Those that name the load step, by the key `(-1, 0)`, and do not last: the checks would not
    /// judge them.
    pub unjudged: usize,
    /// Of the lasting ones, those with a parameter in a bound: a parameter that has one value in
    /// every plan.
    pub by_param: usize,
    /// Of the lasting ones, those on a host row: the weights' files, which only the load plan's
    /// entry has.
    pub files: usize,
    /// Those of a plan other than the load plan.
    pub stray_files: usize,
    /// Of the lasting ones off the host rows, those the load plan does not state whole.
    pub unloaded: usize,
    /// Pairs of a lasting fact and a plan that states it whole.
    pub whole: usize,
    /// Pairs of a lasting fact and a plan that states its cells with another box, guards or name.
    pub partly: usize,
}

impl Count {
    /// Every fact that names the load step is judged, each lasting one off the host rows is one
    /// that the load plan states, and no plan states one in part. It also asks that some lasting
    /// fact is off the host rows, so that it is not true for want of facts.
    pub fn all_judged(&self) -> bool {
        (self.unjudged, self.stray_files, self.unloaded, self.partly) == (0, 0, 0, 0)
            && self.lasting > self.files
    }
}

/// Counts them; `load` is the plan that loads. When `d` has no plan `load`, every lasting fact off
/// the host rows is `unloaded`.
///
/// # Panics
/// The exit facts cannot be listed, which refuses nothing.
pub fn count(d: &DeploymentData, load: usize) -> Count {
    let mut n = Count::default();
    let param = |l: &LinearData| l.terms.iter().any(|(_, v)| matches!(v, VarData::Param(_)));
    let constant = |a: &AffineData, c: i64| {
        a.words.is_empty()
            && a.linear.terms.is_empty()
            && a.linear.stride_terms.is_empty()
            && a.linear.constant == c
    };
    let stated = StatedBy::plans(d, &mut 0).unwrap_or_else(|why| panic!("{why:?}"));
    for (own, p) in d.plans.iter().enumerate() {
        for a in &p.entry {
            let AssertData::Stores { view, target } = a else {
                continue;
            };
            n.stored += 1;
            if !lasting_x(d, a, &mut 0) {
                n.unjudged +=
                    usize::from(constant(&target.group, -1) && constant(&target.index, 0));
                continue;
            }
            n.lasting += 1;
            n.by_param += usize::from(view.bounds.iter().any(param));
            let off = off_host_at(d, own, a, &mut 0) == Some(true);
            n.files += usize::from(!off);
            n.stray_files += usize::from(!off && own != load);
            n.unloaded += usize::from(off && stated.at(load, a, &mut 0) != Some(HowStated::Whole));
            for q in 0..d.plans.len() {
                match stated.at(q, a, &mut 0) {
                    Some(HowStated::Whole) => n.whole += 1,
                    Some(HowStated::Partly) => n.partly += 1,
                    Some(HowStated::Not) | None => {}
                }
            }
        }
    }
    n
}
