//! Prints what the walks find: each setting with every rule in its place, and then each rule taken
//! away. `host-model [the most states of a walk [a word]]`: with a word only the settings with it
//! in their name, and no rule is taken away.
#![allow(clippy::print_stdout, reason = "it prints what it found")]
use coral_host_model::moves::ModelMet;
use coral_host_model::settings;
use coral_host_model::walk::{walk, ModelFound};
use coral_host_model::{ModelPlant, Setting};
use std::time::Instant;

fn tell(s: &Setting, f: &ModelFound, secs: f64) -> String {
    let met: Vec<ModelMet> = ModelMet::ALL
        .into_iter()
        .filter(|m| f.met >> *m as u32 & 1 == 1)
        .collect();
    let size = format!(
        "{} states, {} steps, {secs:.0} s{}",
        f.states,
        f.steps,
        if f.cut { ", CUT" } else { "" }
    );
    match &f.wrong {
        None => format!("{:<28} right: {size}; met {met:?}", s.name),
        Some((why, way)) => format!("{:<28} WRONG: {why}; {size}\n    {way:?}", s.name),
    }
}

fn all_of(of: Vec<Setting>, limit: usize) {
    std::thread::scope(|t| {
        let runs: Vec<_> = of
            .iter()
            .map(|s| {
                t.spawn(move || {
                    let since = Instant::now();
                    let f = walk(s, limit);
                    tell(s, &f, since.elapsed().as_secs_f64())
                })
            })
            .collect();
        for r in runs {
            println!("{}", r.join().unwrap_or_else(|_| "a walk panicked".into()));
        }
    });
}

fn main() {
    let limit = std::env::args()
        .nth(1)
        .and_then(|n| n.parse().ok())
        .unwrap_or(4_000_000);
    println!("== every rule in its place");
    if let Some(word) = std::env::args().nth(2) {
        all_of(
            settings::all()
                .into_iter()
                .filter(|s| s.name.contains(&word))
                .collect(),
            limit,
        );
        return;
    }
    all_of(settings::all(), limit);
    for by_value_alone in [false, true] {
        println!(
            "== one rule taken away, {}",
            if by_value_alone {
                "heard by value alone"
            } else {
                "owners looked at too"
            }
        );
        for plants in ModelPlant::ALL.chunks(6) {
            let of = plants.iter().map(|p| {
                let name: &'static str = Box::leak(format!("{p:?}").into_boxed_str());
                Setting {
                    name,
                    by_value_alone,
                    ..settings::for_plant(*p)
                }
            });
            all_of(of.collect(), limit);
        }
    }
}
