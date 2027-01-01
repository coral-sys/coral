//! **A port that is named from the first position that a token reads says by its count which read
//! it is**, in every plan of the published Gemma, step by operator and merged whole: the last
//! members up to the token, with a number in the count, or those from before the step, with the
//! word of the window as the fourth. The key rule takes a third count, three words and no number,
//! read alone as a read through a window (`key_forms::lemma_goes_on_through_window` says so); here
//! no plan has it. So the form `before_record` and the form with the word of the window ask the
//! same of every port.
use crate::gemma_on_mesh::{model, plans};
use crate::gemma_whole::merged;
use crate::plans::ClonePlans;
use coral_plan_schema::data::*;

const ITEM: VarWire = VarWire::Dim(0);
const MEMBER: VarWire = VarWire::Dim(1);

/// `word[t] + j`: `key_forms::from_token_word`.
fn from_token_word(a: &AffineWire) -> bool {
    a.linear.constant == 0
        && a.linear.terms == [(1, MEMBER)]
        && matches!(&a.words[..], [(1, w)] if w.index.terms == [(1, ITEM)])
}

/// `before_record::before_record`.
fn before_record(members: &AffineWire) -> bool {
    members.linear.constant == 0
        && members.linear.terms.is_empty()
        && matches!(members.words.len(), 3 | 4)
}

/// The two forms ask the port for another count.
fn forms_part(members: &AffineWire) -> bool {
    before_record(members) && members.words.len() != 4
}

/// How many ports have such a name, how many of them are from before the step, and for how many the
/// two forms part, after `change` of each count.
fn asked(d: &DeploymentWire, change: fn(&mut AffineWire)) -> [usize; 3] {
    let mut seen = [0; 3];
    for unit in d.plans.iter().flat_map(|p| &p.units) {
        let c = &d.contracts[unit.contract.0 as usize];
        for (p, t) in c.inputs.iter().zip(&unit.binding.inputs) {
            if p.pin.is_some() && from_token_word(&t.index) {
                let mut members = p.members.clone();
                change(&mut members);
                seen[0] += 1;
                seen[1] += usize::from(before_record(&members));
                seen[2] += usize::from(forms_part(&members));
            }
        }
    }
    seen
}

#[test]
fn no_port_of_gemma_has_the_count_on_which_the_two_forms_part() {
    let one_by_one = plans(&model());
    let whole = merged(one_by_one.clone_plans());
    let [named, before, parted] = asked(&one_by_one.deployment, |_| ());
    println!("GEMMA by operator: {named} ports named from a token's first position");
    assert!(named > 0);
    assert_eq!([before, parted], [0, 0], "no step stores its own rows yet");
    let [named, before, parted] = asked(&whole.plans.deployment, |_| ());
    println!("GEMMA whole: {named} such ports, {before} from before the step");
    assert!(before > 0 && before == named);
    assert_eq!(parted, 0);
    // The word of the window left out is what the test looks for.
    let without = asked(&whole.plans.deployment, |a| {
        a.words.pop();
    });
    assert_eq!(without, [named, named, named]);
}
