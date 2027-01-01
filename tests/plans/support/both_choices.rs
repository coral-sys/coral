//! **The texts of a target that has two plans of each size**, one that draws and one that takes the
//! largest logit alone: a build has them in one folder ([`in_one_folder`]).
use coral_kernel_tpu::catalog::HeadChoice;
use coral_plan_schema::kernel::BatchBucketWire;
use std::collections::BTreeSet;
use std::path::Path;

/// How the plans choose the token: the kind of head that they are planned without, what stands in
/// the count's name for it, and what its lists of launches are called in the folder of both.
pub const CHOICES: [(HeadChoice, &str, &str); 2] = [
    (HeadChoice::Greedy, "Sampled", ""),
    (HeadChoice::Sampled, "Greedy", "-greedy"),
];

/// The programs of both choices in one folder beside theirs, for one build: `names`,
/// `programs`, `rows`, `parts` and `texts` of both, a program that both have once. The launches of
/// a step and the wiring of its programs differ, so those with the greedy head are
/// `order-<rows>-greedy`, `chains-greedy` and `contracts-greedy`.
pub fn in_one_folder(title: &str, classes: &[BatchBucketWire]) {
    let Some(all) = std::env::var_os("CORAL_MESH_TEXTS") else {
        return;
    };
    let from = |name: &str| Path::new(&all).join(format!("{title}{name}MergedByRank"));
    let to = from("");
    std::fs::create_dir_all(to.join("texts")).expect("the folder");
    for list in ["names", "programs", "rows", "parts"] {
        let of = |name| std::fs::read_to_string(from(name).join(list)).expect("a list");
        let both = CHOICES.map(|(_, name, _)| of(name));
        let lines: BTreeSet<&str> = both.iter().flat_map(|l| l.lines()).collect();
        let called: BTreeSet<_> = lines.iter().map(|l| l.split(' ').next()).collect();
        assert_eq!(called.len(), lines.len(), "{list}: a program is said twice");
        if list == "names" {
            // A step with prompts is a program without a choice and a head.
            let prompts = classes.iter().filter(|s| s.requests != s.tokens).count();
            assert_eq!(lines.len(), 2 * classes.len() + prompts);
            println!("BOTH {} programs", lines.len());
        }
        let text: String = lines.iter().map(|l| format!("{l}\n")).collect();
        std::fs::write(to.join(list), text).expect("a list of both");
    }
    let files = |at: &Path| -> Vec<_> {
        let of = std::fs::read_dir(at).expect("a folder");
        of.map(|e| e.expect("a file").path()).collect()
    };
    let named = |at: &Path| at.file_name().and_then(|n| n.to_str()).map(String::from);
    for (_, name, own) in CHOICES {
        for text in files(&from(name).join("texts")) {
            let file = named(&text).expect("a name");
            std::fs::copy(&text, to.join("texts").join(file)).expect("a text");
        }
        for list in files(&from(name)) {
            let file = named(&list).expect("a name");
            if file.starts_with("order-") || file.starts_with("contracts") || file == "chains" {
                std::fs::copy(&list, to.join(format!("{file}{own}"))).expect("a list");
            }
        }
    }
}
