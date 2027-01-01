//! **The picture's encoder cut by its patches, against the texts of one rank**
//! ([`super::picture`]): each rank's own 512 patches by the text for so many; and what is made for
//! all ranks taken apart, the parts of each rank by the same texts and the joining node, its order
//! and its receivers here by hand.
use super::picture::{self as one, patches_differ};
use super::{differs, made, whose, RANKS};
use coral_kernel_tpu::contracts::ranks::picture::{
    all_picture_biased_positions, all_picture_biased_sums, all_picture_biases, all_picture_gelus,
    all_picture_layer_norms, all_picture_products,
};
use coral_kernel_tpu::contracts::ranks::picture_cut::{
    all_picture_attends_rows, all_picture_biases_joined, all_picture_layer_norms_joined,
    all_picture_patches_cut,
};
use coral_plan_schema::data::*;
use coral_plan_schema::declared::DeclaredWire;

/// The numbers of a rank's own rows of 1,152, and of its own patches of 588.
const OWN: u64 = 512 * 1152;
const OWN_PATCHES: u64 = 512 * 588;

/// Every contract whose ranks stay side by side, each with that of one rank for 512 patches.
fn pairs() -> Vec<(&'static str, DeclaredWire, DeclaredWire)> {
    let n = [1];
    let mut all = vec![
        (
            "positions",
            made(all_picture_biased_positions::said(1, &n)),
            made(one::positions::said(1, &n)),
        ),
        (
            "residual",
            made(all_picture_biased_sums::said(1, &n)),
            made(one::residual::said(1, &n)),
        ),
        (
            "layer norm",
            made(all_picture_layer_norms::said(1, &n)),
            made(one::layer_norm::said(1, &n)),
        ),
        (
            "attention over all patches",
            made(all_picture_attends_rows::said(0, &n)),
            made(one::attention_rows::said(0, &n)),
        ),
        (
            "gelu",
            made(all_picture_gelus::said(1, &n)),
            made(one::gelu::said(1, &n)),
        ),
    ];
    for (row, name) in [(2, "bias of q"), (3, "bias of the wide rows")] {
        let (over, one) = (all_picture_biases::said(row, &n), one::bias::said(row, &n));
        all.push((name, made(over), made(one)));
    }
    for (row, name) in (4..).zip(["patches' product", "q, k, v, o", "wide", "narrow"]) {
        let (over, one) = (
            all_picture_products::said(row, &n),
            one::product::said(row, &n),
        );
        all.push((name, made(over), made(one)));
    }
    all
}

/// The contracts whose ranks' parts are joined for all, each with the text of a rank's part.
fn joined() -> [(&'static str, DeclaredWire, DeclaredWire); 2] {
    [
        (
            "keys or values",
            made(all_picture_biases_joined::said(0, &[1])),
            made(one::bias::said(2, &[1])),
        ),
        (
            "last norm",
            made(all_picture_layer_norms_joined::said(0, &[1])),
            made(one::layer_norm::said(1, &[1])),
        ),
    ]
}

/// A view of `bytes` numbers of 16 bits for a picture, from the buffer's first byte on, one number
/// a cell: what a whole array of so many is stored by. Why `v` is not that, if it is not.
fn is_whole(v: &ViewWire, numbers: u64) -> bool {
    let term = |k: u64, d| (k as i64, VarWire::Dim(d));
    let [cell] = &v.cells[..] else { return false };
    let at = &cell.offset;
    let elements = v.bounds.last().map(|b| (b.constant, b.terms.is_empty()));
    v.guards.is_empty()
        && v.write_units == v.cells
        && cell.width == 2
        && at.words.is_empty()
        && at.linear.constant == 0
        && at.linear.terms == [term(2 * numbers, 0), term(2, 2)]
        && elements == Some((numbers as i64, true))
}

/// `all` without what is given to all ranks, the arrays `all0` to `all7` and the nodes `gone`,
/// which stand behind all others; and what stood there: each rank's array with the node that it
/// gets.
fn apart(all: &DeclaredWire, gone: usize) -> (DeclaredWire, Vec<(u64, OutputWire)>) {
    let to_all = |b: coral_plan_schema::ids::BufferIxWire| {
        let (name, rank) = whose(all.buffers[b.0 as usize].name);
        (name == "all").then(|| rank.expect("a rank"))
    };
    let of = |v: &ViewWire| to_all(v.cells[0].buffer);
    let mut rest = all.clone();
    let c = &mut rest.contract;
    let (given, own): (Vec<_>, Vec<_>) = c.outputs.drain(..).partition(|o| of(&o.view).is_some());
    c.outputs = own;
    c.body.truncate(all.contract.body.len() - gone);
    let e = &mut c.events[0];
    e.writes.retain(|v| of(v).is_none());
    e.launches[0].args.retain(|a| match a {
        ArgWire::Ptr { buffer, .. } => to_all(*buffer).is_none(),
        _ => true,
    });
    let given = given.into_iter();
    let given = given.map(|o| (of(&o.view).expect("a rank"), o)).collect();
    (rest, given)
}

/// Why `all` is not each rank's `one` with their results side by side for every rank.
fn joined_differs(all: &DeclaredWire, one: &DeclaredWire) -> Option<String> {
    let (mut rest, given) = apart(all, 1);
    // The buffers that are left are those that a rank's text knows; the numbers of all stay.
    let named = |b: &coral_plan_schema::declared::DeclaredBuffer| whose(b.name).0 == "all";
    let whole: Vec<_> = rest.buffers.iter().filter(|b| named(b)).cloned().collect();
    if whole.len() != RANKS as usize || whole.iter().any(|b| b.bytes != Some(2 * RANKS * OWN)) {
        return Some("another array for all".into());
    }
    let last = rest.buffers.len() - whole.len();
    if rest.buffers[last..].iter().any(|b| !named(b)) {
        return Some("the arrays for all do not stand last".into());
    }
    rest.buffers.truncate(last);
    if let Some(why) = differs(&rest, std::slice::from_ref(one)) {
        return Some(why);
    }
    let body = &all.contract.body;
    let (join, before) = body.split_last()?;
    let mut words = vec![Some(1)];
    words.extend([Some(OWN); RANKS as usize]);
    if all.ops[join.op as usize] != ("coral/concat", words) {
        return Some("another join".into());
    }
    let each = before.len() as u64 / RANKS;
    let parts = (0..RANKS).map(|r| OperandWire::Body(r * each + each - 1));
    if join.args != parts.collect::<Vec<_>>() {
        return Some("parts in another order".into());
    }
    let of_all = OperandWire::Body(before.len() as u64);
    let ranks: Vec<u64> = given.iter().map(|g| g.0).collect();
    if ranks != (0..RANKS).collect::<Vec<_>>() {
        return Some("a rank without all rows".into());
    }
    let right = |o: &OutputWire| o.source == of_all && is_whole(&o.view, RANKS * OWN);
    (!given.iter().all(|(_, o)| right(o))).then(|| "another value for all".into())
}

/// Why `all` is not the patches of `one`, made once and given to every rank, and rank `r`'s own 512
/// of them, from patch `r * 512` on.
fn cut_differs(all: &DeclaredWire, one: &DeclaredWire) -> Option<String> {
    let c = &all.contract;
    let (once, own) = c.body.split_at_checked(3)?;
    if own.len() != RANKS as usize {
        return Some("not a run of patches for each rank".into());
    }
    let whole = RANKS * OWN_PATCHES;
    for (r, n) in (0..RANKS).zip(own) {
        let words = [1, whole, r * OWN_PATCHES, OWN_PATCHES].map(Some).to_vec();
        if all.ops[n.op as usize] != ("coral/slice", words) || n.args != [OperandWire::Body(2)] {
            return Some(format!("rank {r}: other patches"));
        }
    }
    let of = |o: &OutputWire| whose(all.buffers[o.view.cells[0].buffer.0 as usize].name);
    let (given, parts): (Vec<_>, Vec<_>) = c.outputs.iter().partition(|o| of(o).0 == "all");
    let mut patches = all.clone();
    for b in &mut patches.buffers {
        // The arrays of all patches under the name that a rank's text has for them.
        b.name = match b.name {
            "all0" => "y0",
            "all1" => "y1",
            "all2" => "y2",
            "all3" => "y3",
            "all4" => "y4",
            "all5" => "y5",
            "all6" => "y6",
            "all7" => "y7",
            "picture" => "picture",
            _ => "own",
        };
    }
    patches.contract.outputs = given.into_iter().cloned().collect();
    patches.contract.body = once.to_vec();
    patches.ops.truncate(3);
    if let Some(why) = patches_differ(&patches, one) {
        return Some(why);
    }
    if parts.len() != RANKS as usize {
        return Some("a rank without its patches".into());
    }
    for (r, o) in (0..RANKS).zip(parts) {
        let right = of(o) == ("y", Some(r))
            && o.source == OperandWire::Body(3 + r)
            && is_whole(&o.view, OWN_PATCHES);
        if !right {
            return Some(format!("rank {r}: another result"));
        }
    }
    None
}

#[test]
fn each_rank_does_its_own_patches_as_the_text_of_one_rank_says() {
    let all = pairs();
    assert_eq!(all.len(), 11);
    for (name, over, one) in &all {
        assert_eq!(differs(over, std::slice::from_ref(one)), None, "{name}");
    }
    // Planted: each held against its neighbour in the list.
    for w in all.windows(2) {
        let why = differs(&w[0].1, std::slice::from_ref(&w[1].2));
        assert!(why.is_some(), "{} as {}", w[0].0, w[1].0);
    }
}

#[test]
fn what_all_ranks_read_is_their_parts_side_by_side() {
    type Fault = (&'static str, fn(&mut DeclaredWire));
    let faults: [Fault; 6] = [
        ("parts in another order", |d| {
            let join = d.contract.body.last_mut().expect("a join");
            join.args.swap(3, 5);
        }),
        ("parts in another order", |d| {
            let join = d.contract.body.last_mut().expect("a join");
            join.args[6] = join.args[1].clone();
        }),
        ("another join", |d| {
            let join = d.contract.body.last().expect("a join").op as usize;
            d.ops[join].1[4] = Some(OWN / 2);
        }),
        ("a rank without all rows", |d| {
            drop(d.contract.outputs.pop());
        }),
        // Rank 7 gets its own part where the rows of all belong.
        ("another value for all", |d| {
            let own = d.contract.body.last().expect("a join").args[7].clone();
            d.contract.outputs.last_mut().expect("a result").source = own;
        }),
        ("rank 2: ", |d| {
            // What rank 2 keeps as its own part is rank 4's.
            let own = d.contract.body.last().expect("a join").args[4].clone();
            d.contract.outputs[2].source = own;
        }),
    ];
    let mut seen = 0;
    for (name, all, one) in &joined() {
        assert_eq!(joined_differs(all, one), None, "{name}");
        for (why, plant) in faults {
            let mut bad = all.clone();
            plant(&mut bad);
            let said = joined_differs(&bad, one).unwrap_or_else(|| panic!("{name}: {why}"));
            assert!(said.starts_with(why), "{name}: {said} for {why}");
            seen += 1;
        }
    }
    println!("{seen} of {seen} wrong joins of a picture's rows seen");
}

#[test]
fn one_rank_makes_the_patches_and_each_takes_its_own() {
    let (all, one) = (
        made(all_picture_patches_cut::said(0, &[1])),
        made(one::patches::said(0, &[1])),
    );
    assert_eq!(cut_differs(&all, &one), None);
    type Fault = (&'static str, fn(&mut DeclaredWire));
    let faults: [Fault; 5] = [
        // Chip 3 takes chip 5's patches.
        ("rank 3: other patches", |d| {
            d.contract.body[6].op = d.contract.body[8].op;
        }),
        // It takes them before the last exchange of axes.
        ("rank 3: other patches", |d| {
            d.contract.body[6].args = vec![OperandWire::Body(1)];
        }),
        ("rank 2: another rank's result", |d| {
            d.contract.outputs.swap(2, 5);
        }),
        ("rank 1: another result", |d| {
            d.contract.outputs[9].source = OperandWire::Body(5);
        }),
        ("another picture, or other nodes", |d| d.ops.swap(1, 2)),
    ];
    for (why, plant) in faults {
        let mut bad = all.clone();
        plant(&mut bad);
        assert_eq!(cut_differs(&bad, &one).as_deref(), Some(why));
    }
    println!(
        "{} of {} wrong cuts of the patches seen",
        faults.len(),
        faults.len()
    );
}
