//! **Every step size that a target's catalog offers a kernel at is one at which the kernel's
//! contract can be made.** A plan takes what the catalog offers and is refused later, at a start; a
//! size that no plan has a use for is seen by nobody. So each entry of each target is asked for its
//! contract at each of its sizes, once.
use crate::served_plans::as_started::TARGETS;

#[test]
fn no_catalog_offers_a_size_of_which_nothing_can_be_made() {
    let asked = std::thread::scope(|s| {
        let ask = |target: &'static coral_server_startup::Application| {
            let of = (target.catalog)();
            let sizes: usize = of.entries.iter().map(|e| e.covers.buckets.len()).sum();
            let name = format!("{} on {} GPUs", target.name, target.config.world.devices);
            (name, of.entries.len(), sizes, of.unmade())
        };
        let all: Vec<_> = TARGETS
            .iter()
            .map(|(t, _)| s.spawn(move || ask(t)))
            .collect();
        all.into_iter().map(|t| t.join()).collect::<Vec<_>>()
    });
    let mut faults = vec![];
    for of in asked {
        let Ok((target, entries, sizes, unmade)) = of else {
            faults.push("a catalog could not be laid out".to_string());
            continue;
        };
        println!(
            "OFFERED {target}: {entries} entries, {sizes} sizes, {} of which nothing can be made",
            unmade.len()
        );
        assert!(sizes > 0, "{target}: nothing was asked");
        faults.extend(
            unmade
                .iter()
                .map(|(id, at, why)| format!("{target}, {id} at {at:?}: {why}")),
        );
    }
    assert!(
        faults.is_empty(),
        "{} faults\n{}",
        faults.len(),
        faults.join("\n")
    );
}
