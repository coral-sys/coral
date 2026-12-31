//! **Faults that the chats have to hear**, each planted by itself: in a kernel, in the record that
//! the scheduler asks for, and in the plans. The published tokens are the measure
//! ([`crate::chats`]).
use crate::chats::{chat, chats, Chat};
use crate::cpu_swapped::{kernel, table_with};
use crate::seen::{AskedRow, Event};
use crate::served::{opened, run, serve, ServeOutcome, Small};
use coral_simulated_driver::device::{
    ArgKind, CpuKernel, DeviceMem, KernelArg, KernelTable, OutOfRange,
};
use coral_planner_lm::plan::PlanRole;
use coral_test_plans::picture_cpu::{plans, PLACES, VOCAB};
use coral_runtime_requests::EndWire;
use std::sync::OnceLock;

type Done = Result<(), OutOfRange>;

/// The kernel whose file is `name`, looked up once.
fn plain(at: &'static OnceLock<CpuKernel>, name: &str) -> CpuKernel {
    *at.get_or_init(|| kernel(name).1)
}

/// The slot `i` of a launch.
fn slot(args: &[KernelArg], i: usize, kind: ArgKind) -> Result<u64, OutOfRange> {
    args.get(i)
        .filter(|a| a.kind == kind)
        .map(|a| a.word)
        .ok_or(OutOfRange)
}

/// The text's first operator over the rows' words as `change` leaves them: it gets the picture's
/// place in the store and the row of it, of a token that stands for one, and says another token.
fn embed(
    grid: [u32; 3],
    block: [u32; 3],
    args: &[KernelArg],
    mem: &mut DeviceMem,
    change: fn(u32, u32) -> Option<(u32, u32)>,
) -> Done {
    static EMBED: OnceLock<CpuKernel> = OnceLock::new();
    let at = slot(args, 0, ArgKind::Ptr)?;
    let right = mem.read(at, 4 * grid[0] as usize)?;
    let of = |w: &[u8]| {
        let word = u32::from_le_bytes([w[0], w[1], w[2], w[3]]);
        let kept = word.checked_sub(VOCAB).map(|k| (k / PLACES, k % PLACES));
        let word = kept.map_or(word, |(unit, row)| {
            change(unit, row).map_or(0, |(u, r)| VOCAB + u * PLACES + r)
        });
        word.to_le_bytes()
    };
    let wrong: Vec<u8> = right.chunks_exact(4).flat_map(of).collect();
    mem.write(at, &wrong)?;
    plain(&EMBED, "aux_inputs/embed")(grid, block, args, mem)?;
    mem.write(at, &right)
}

macro_rules! embeds {
    ($($name:ident: $change:expr;)*) => { $(
        fn $name() -> KernelTable {
            fn wrong(grid: [u32; 3], block: [u32; 3], args: &[KernelArg], mem: &mut DeviceMem) -> Done {
                embed(grid, block, args, mem, $change)
            }
            table_with(&[("aux_inputs/embed", wrong)], &[])
        }
    )* };
}

embeds! {
    left_out: |_, _| None;
    pictures_exchanged: |unit, row| Some((unit ^ 1, row));
    places_exchanged: |unit, row| Some((unit, if row > 1 { row ^ 1 } else { row }));
    a_strangers: |_, row| Some((0, row));
}

/// The last step of the picture part writes its rows into the place before its own too, whoever
/// reads that one.
fn written_over() -> KernelTable {
    fn wrong(grid: [u32; 3], block: [u32; 3], args: &[KernelArg], mem: &mut DeviceMem) -> Done {
        static PRODUCT: OnceLock<CpuKernel> = OnceLock::new();
        let run = plain(&PRODUCT, "aux_inputs/product");
        run(grid, block, args, mem)?;
        if slot(args, 5, ArgKind::Scalar)? == 1 {
            let (out, width) = (
                slot(args, 2, ArgKind::Ptr)?,
                slot(args, 4, ArgKind::Scalar)?,
            );
            let bytes = 4 * width * u64::from(PLACES);
            let rows = mem.read(out, bytes as usize)?;
            // The first place has none before it.
            let _none = mem.write(out - bytes, &rows);
        }
        Ok(())
    }
    table_with(&[("aux_inputs/product", wrong)], &[])
}

/// Each row of a picture sees the places up to its own alone, as a token does.
fn each_place_alone() -> KernelTable {
    fn wrong(grid: [u32; 3], block: [u32; 3], args: &[KernelArg], mem: &mut DeviceMem) -> Done {
        static ATTENTION: OnceLock<CpuKernel> = OnceLock::new();
        let none: Vec<KernelArg> = args
            .iter()
            .enumerate()
            .map(|(i, a)| KernelArg {
                word: if i == 16 { 0 } else { a.word },
                ..*a
            })
            .collect();
        plain(&ATTENTION, "aux_inputs/attention")(grid, block, &none, mem)
    }
    table_with(&[("aux_inputs/attention", wrong)], &[])
}

/// So many of the chats with pictures hear other tokens, asked one after the other of a server with
/// these kernels; and the text without one hears its own.
fn heard(name: &str, table: fn() -> KernelTable, at_least: usize) {
    let all = chats();
    let ran = serve(
        &Small {
            table,
            ..Small::PLAIN
        },
        &all,
        |_| None,
    );
    let wrong: Vec<&str> = ran.wrong(&all).iter().map(|w| w.0).collect();
    println!(
        "PLANTED {name}: {} of {} chats hear other words: {wrong:?}",
        wrong.len(),
        all.len()
    );
    assert!(wrong.len() >= at_least, "{name}: {} hear it", wrong.len());
    assert!(
        !wrong.contains(&"no picture"),
        "{name}: a text without a picture hears it"
    );
}

#[test]
fn a_picture_left_out_is_heard() {
    heard("a picture left out", left_out, 14);
}

#[test]
fn two_pictures_exchanged_are_heard() {
    heard("two pictures exchanged", pictures_exchanged, 14);
}

#[test]
fn two_places_of_a_picture_exchanged_are_heard() {
    heard("two places exchanged", places_exchanged, 7);
}

#[test]
fn a_strangers_picture_is_heard() {
    heard("everybody reads the first picture", a_strangers, 7);
}

#[test]
fn a_place_written_over_is_heard() {
    heard("the place before it written over", written_over, 2);
}

#[test]
fn a_picture_whose_places_do_not_see_one_another_is_heard() {
    heard(
        "no place of a picture sees a later one",
        each_place_alone,
        7,
    );
}

/// What a server makes of `asked` when each record is first altered.
fn altered(
    asked: &[Chat],
    alters: impl FnMut(u32, &mut [u32], &[(u64, AskedRow)]) -> u32 + 'static,
) -> ServeOutcome {
    let mut s = opened(&Small::PLAIN);
    s.session.alters = Some(Box::new(alters));
    run(&mut s, asked, |_| None)
}

/// The reasons for which the session refused a record.
fn refused(ran: &ServeOutcome) -> Vec<String> {
    let why = |e: &Event| {
        if let Event::Refused { why, .. } = e {
            Some(format!("{why:?}"))
        } else {
            None
        }
    };
    ran.events.iter().filter_map(why).collect()
}

/// **A record that ends inside a picture is refused**, and who asked is ended without a token.
#[test]
fn a_record_that_cuts_a_picture_is_refused() {
    let asked = [chat("in the middle")];
    let prompt = asked[0].prompt.clone();
    let ran = altered(&asked, move |plan, takes, rows| {
        for (take, (_, row)) in takes.iter_mut().filter(|t| **t > 0).zip(rows) {
            let inside = |i: u32| {
                prompt
                    .get(i as usize)
                    .is_some_and(|w| (VOCAB + 1..VOCAB + PLACES).contains(w))
            };
            if let Some((lo, hi)) = row.input {
                // Up to the picture's second place.
                *take = (lo..hi).find(|i| inside(*i)).map_or(*take, |i| i + 1 - lo);
            }
        }
        plan
    });
    let why = refused(&ran);
    println!(
        "PLANTED a record that cuts a picture: refused by {why:?}, heard {:?}",
        ran.heard
    );
    assert!(!why.is_empty(), "it went");
    assert_eq!(ran.heard, [(vec![], Some(EndWire::Unserved))]);
}

/// The plans of the text and those that are told of pictures, by their numbers.
fn plans_by_use() -> (Vec<u32>, Vec<u32>) {
    let all = plans().expect("plans");
    let of = |is: fn(&PlanRole) -> bool| {
        (0..)
            .zip(&all.plans)
            .filter(|(_, p)| is(&p.role))
            .map(|(q, _)| q)
            .collect()
    };
    (
        of(|r| matches!(r, PlanRole::Serving(_))),
        of(|r| matches!(r, PlanRole::Using(_))),
    )
}

/// **A record with a picture's row does not go by a plan of the text alone**: it is refused, and
/// who asked is ended without a token.
#[test]
fn a_picture_by_the_texts_plan_is_refused() {
    let (text, using) = plans_by_use();
    let asked = [chat("in the middle")];
    let ran = altered(
        &asked,
        move |plan, _, _| if using.contains(&plan) { text[0] } else { plan },
    );
    let why = refused(&ran);
    println!(
        "PLANTED the text's plan for a picture: refused by {why:?}, heard {:?}",
        ran.heard
    );
    assert!(!why.is_empty(), "it went");
    assert_eq!(ran.heard, [(vec![], Some(EndWire::Unserved))]);
}

/// **A text by the plan that is told of pictures** hears all its right tokens: the turn sends one
/// there where that plan is the smaller.
#[test]
fn a_text_by_a_pictures_plan_hears_no_other_token() {
    let (_, using) = plans_by_use();
    let asked = [chat("no picture")];
    let ran = altered(&asked, move |_, _, _| using[0]);
    println!(
        "PLANTED a picture's plan for a text: refused by {:?}, heard {:?}",
        refused(&ran),
        ran.heard
    );
    assert_eq!(
        (refused(&ran), &ran.heard),
        (
            vec![],
            &vec![(asked[0].tokens.clone(), Some(EndWire::Done))]
        )
    );
}
