//! A fact that is asked for the value alone: what the contract carries, and the text that is
//! refused.
use crate::boxes::{and, bounds, eq, le, lt, IntoFacts};
use crate::buffer::{dim, live_rows, word, Buf, OnGpu};
use crate::contract::{
    both, seen, slot, written, AskedSizes, BuildParam, Builder, BuiltContract, LaunchBuild,
    ParamTakes,
};
use crate::formats::{f32, i32};
use crate::ids::LaunchRef;
use crate::num::{add, mul, num, sub, LiveCount, WhyNot};
use crate::sorted::fact_eq;
use crate::table::BuildTable;
use coral_plan_ir::data::AssertData;
use coral_plan_ir::ids::{BufferIx, ParamIx};

/// A build whose arguments are the pointers `names`; at `far` it keeps a byte's distance in 32
/// bits.
fn build_of(names: &[&'static str], far: &str) -> LaunchBuild {
    let param = |name: &&'static str| BuildParam {
        name,
        takes: ParamTakes::Pointer(None),
        range32: *name == far,
        multiple_of: 1,
        field: None,
    };
    LaunchBuild {
        entry: "twice",
        block: Some((1, 1, 1)),
        params: names.iter().map(param).collect(),
        unread: vec![],
        masks: false,
        together: false,
        waits: false,
        table: BuildTable {
            consts: &[],
            tune: &[],
            texts: &[],
            picks: &[],
        },
        chosen: false,
    }
}

fn build() -> LaunchBuild {
    build_of(&["x", "y", "at"], "")
}

/// How a launch asks that each word of `at` is 0 or more and below a number, which are two facts;
/// or, marked, the second of them alone.
#[derive(Clone, Copy)]
enum Asks {
    Below(usize),
    ForValue(usize),
    UnderForValue(usize),
}

/// A contract of as many launches as `asks` has, each of which asks as it says.
fn built(asks: &[Asks]) -> Result<BuiltContract, WhyNot> {
    let each: Vec<&[Asks]> = asks.iter().map(std::slice::from_ref).collect();
    launched(&each)
}

/// A contract of as many launches as `each` has, each of which asks all that its list says, in that
/// order.
fn launched(each: &[&[Asks]]) -> Result<BuiltContract, WhyNot> {
    let asked = AskedSizes {
        sizes: vec![8],
        params: vec![ParamIx(0)],
    };
    let mut b = Builder::new(asked, OnGpu { this: 0, of: 1 });
    let n = b.live("n", "ROWS", 1);
    let x = Buf::input(&mut b, "x", f32, vec![dim(n), dim(4usize)]);
    let y = Buf::output(&mut b, "y", f32, vec![dim(n), dim(4usize)]);
    let at = Buf::input(&mut b, "at", i32, vec![dim(8usize)]);
    for asks in each {
        let slots = vec![
            slot("x", seen(x)),
            slot("y", written(y)),
            slot("at", seen(at)),
        ];
        let l = b.launch(vec![num(1usize)], &build(), slots);
        for ask in *asks {
            let mut all = bounds();
            let i = all.below(8usize);
            let below = |most| and(le(0i32, at.at(i)), lt(at.at(i), most));
            match *ask {
                Asks::Below(most) => b.requires_at(l, all.forall(below(most))),
                Asks::ForValue(most) => b.requires_for_value_at(l, all.forall(below(most))),
                Asks::UnderForValue(most) => {
                    b.requires_for_value_at(l, all.forall(lt(at.at(i), most)));
                }
            }
        }
    }
    b.in_ranges();
    b.items(n);
    let v = b.port(live_rows(x));
    let w = b.op("test/times", vec![word(2usize)], vec![v], 4usize);
    b.gives(live_rows(y), w);
    b.finish()
}

#[test]
fn a_marked_fact_is_asked_as_any_other_and_is_named_beside_the_contract() {
    let plain = built(&[Asks::Below(8)]).expect("a plain ask");
    let marked = built(&[Asks::ForValue(8)]).expect("a marked ask");
    assert!(plain.for_value.is_empty());
    let same = |a: &Vec<AssertData>, b: &Vec<AssertData>| {
        a.len() == b.len() && a.iter().zip(b).all(|(a, b)| fact_eq(a, b))
    };
    let asked = |k: &BuiltContract| k.contract.events[0].int_pre.clone();
    assert!(same(&asked(&marked), &asked(&plain)));
    // The launch asks each marked fact, and besides them what `in_ranges` says, which is unmarked.
    let is_marked = |f: &AssertData| marked.for_value.iter().any(|m| fact_eq(m, f));
    let (marks, others): (Vec<_>, Vec<_>) = asked(&marked).into_iter().partition(is_marked);
    assert!(same(&marks, &marked.for_value));
    assert!(!marks.is_empty() && !others.is_empty());
}

#[test]
fn each_launch_that_asks_a_marked_fact_marks_it() {
    let one_marks = Some(
        "a launch asks a fact that another ask, of this launch or another, asks for the value alone: `requires_for_value![..]`",
    );
    let why = |asks: &[Asks]| built(asks).err();
    assert_eq!(why(&[Asks::ForValue(8), Asks::Below(8)]), one_marks);
    assert_eq!(why(&[Asks::Below(8), Asks::ForValue(8)]), one_marks);
    // Both mark it.
    assert_eq!(why(&[Asks::ForValue(8), Asks::ForValue(8)]), None);
}

/// A plan without values leaves out each ask that says what a marked one says. So a launch that
/// asks a fact both ways would lose the plain ask, and nobody would have said so.
#[test]
fn a_launch_does_not_ask_one_fact_both_ways() {
    let one_marks = Some(
        "a launch asks a fact that another ask, of this launch or another, asks for the value alone: `requires_for_value![..]`",
    );
    let why = |asks: &[Asks]| launched(&[asks]).err();
    assert_eq!(why(&[Asks::ForValue(8), Asks::Below(8)]), one_marks);
    assert_eq!(why(&[Asks::Below(8), Asks::ForValue(8)]), one_marks);
    // Of two facts asked at once one is enough: both of these ask that a word is 0 or more.
    assert_eq!(why(&[Asks::Below(8), Asks::ForValue(4)]), one_marks);
    assert_eq!(why(&[Asks::ForValue(4), Asks::Below(8)]), one_marks);
    // Marked twice it is marked all the same, and another fact may stand beside it.
    assert_eq!(why(&[Asks::ForValue(8), Asks::ForValue(8)]), None);
    assert_eq!(why(&[Asks::Below(8), Asks::UnderForValue(4)]), None);
    assert_eq!(why(&[Asks::UnderForValue(4), Asks::Below(8)]), None);
}

/// How a launch asks a fact.
#[derive(Clone, Copy, Debug)]
enum Way {
    Plain,
    ForValue,
    Not,
}

/// Launch `l` asks `f` that way.
fn ask(b: &mut Builder, l: LaunchRef, way: Way, f: impl IntoFacts) {
    match way {
        Way::Plain => b.requires_at(l, f),
        Way::ForValue => b.requires_for_value_at(l, f),
        Way::Not => {}
    }
}

/// A contract over 8 rows of 4 numbers that doubles `x` into `y`, with what `more` says in front of
/// it. `more` is given the live count of the rows.
fn doubles(more: impl FnOnce(&mut Builder, LiveCount)) -> Result<BuiltContract, WhyNot> {
    let asked = AskedSizes {
        sizes: vec![8],
        params: vec![ParamIx(0), ParamIx(1)],
    };
    let mut b = Builder::new(asked, OnGpu { this: 0, of: 1 });
    let n = b.live("n", "ROWS", 1);
    more(&mut b, n);
    let x = Buf::input(&mut b, "x", f32, vec![dim(n), dim(4usize)]);
    let y = Buf::output(&mut b, "y", f32, vec![dim(n), dim(4usize)]);
    let slots = vec![slot("x", seen(x)), slot("y", written(y))];
    b.launch(vec![num(1usize)], &build_of(&["x", "y"], ""), slots);
    b.in_ranges();
    b.items(n);
    let v = b.port(live_rows(x));
    let w = b.op("test/times", vec![word(2usize)], vec![v], 4usize);
    b.gives(live_rows(y), w);
    b.finish()
}

const NEEDED: &str =
    "what a launch asks for the value alone is needed for what the launches are given, reach or hand on: `requires![..]`";

/// `say` makes a contract that is right with the fact that a launch asks, wrong without it for the
/// reason `why`, and refused by `marked` where the fact is asked for the value alone.
fn rests_on_its_ask(say: impl Fn(Way) -> Result<BuiltContract, WhyNot>, why: &str, marked: &str) {
    assert_eq!(say(Way::Plain).err(), None, "asked");
    assert_eq!(say(Way::Not).err(), Some(why), "not asked");
    assert_eq!(say(Way::ForValue).err(), Some(marked), "for the value");
}

#[test]
fn how_far_a_pool_goes_is_no_ask_for_the_value() {
    let say = |way| {
        doubles(|b, _| {
            let pages = b.param("pages");
            let kv = b.pool("kv", f32, pages);
            let mut q = bounds();
            let p = q.below(pages);
            let shown = q.view(kv.byte(mul(4096usize, p)));
            let l = b.launch(
                vec![num(1usize)],
                &build_of(&["kv"], "kv"),
                vec![slot("kv", written(shown))],
            );
            ask(b, l, way, le(pages, 100usize));
        })
    };
    rests_on_its_ask(
        say,
        "no fact bounds the pages of a pool whose pointer has 32-bit distances",
        NEEDED,
    );
}

#[test]
fn a_fact_is_handed_on_by_no_ask_for_the_value() {
    let say = |way| {
        doubles(|b, _| {
            let s = Buf::scratch(b, "s", i32, vec![dim(8usize)]);
            let low = |s: Buf| {
                let mut all = bounds();
                let i = all.below(8usize);
                all.forall(le(0i32, s.at(i)))
            };
            let first = b.launch(
                vec![num(1usize)],
                &build_of(&["s"], ""),
                vec![slot("s", written(s))],
            );
            b.ensures_at(first, low(s));
            let then = b.launch(
                vec![num(1usize)],
                &build_of(&["s"], ""),
                vec![slot("s", both(s))],
            );
            b.after(then, first);
            ask(b, then, way, low(s));
        })
    };
    rests_on_its_ask(
        say,
        "a launch writes a buffer of a fact that an earlier one leaves",
        LEFT,
    );
}

#[test]
fn a_table_is_not_tied_to_its_list_by_an_ask_for_the_value() {
    let say = |way| {
        doubles(|b, _| {
            let table = Buf::facts(b, "table", i32, vec![dim(8usize)]);
            let list = Buf::input(b, "list", i32, vec![dim(8usize)]);
            let l = b.launch(
                vec![num(1usize)],
                &build_of(&["list"], ""),
                vec![slot("list", seen(list))],
            );
            let mut q = bounds();
            let i = q.below(8usize);
            b.reads_at(l, q.view(table.element(i, 0usize)));
            let mut all = bounds();
            let i = all.below(8usize);
            ask(b, l, way, all.forall(eq(list.at(i), table.at(i))));
        })
    };
    rests_on_its_ask(
        say,
        "a launch reads a view of a buffer that it is not given",
        NEEDED,
    );
}

#[test]
fn that_a_word_past_the_live_requests_is_0_is_no_ask_for_the_value() {
    let say = |way| {
        let asked = AskedSizes {
            sizes: vec![8],
            params: vec![ParamIx(0)],
        };
        let mut b = Builder::new(asked, OnGpu { this: 0, of: 1 });
        let n = b.live("n", "ROWS", 1);
        // A store that is read alone: to write one is to say more of its rows.
        let state = Buf::input(&mut b, "state", f32, vec![dim(9usize), dim(4usize)]);
        b.stores.push(BufferIx(state.ix.0));
        let from = Buf::input(&mut b, "from", i32, vec![dim(8usize)]);
        let y = Buf::output(&mut b, "y", f32, vec![dim(n), dim(4usize)]);
        let rows = |members: bool| {
            let mut q = bounds();
            let r = q.below(n);
            if members {
                let _member = q.below(1usize);
            }
            let e = q.below(4usize);
            q.view(state.element(from.at(r), e))
        };
        let slots = vec![
            slot("state", seen(rows(false))),
            slot("from", seen(from)),
            slot("y", written(y)),
        ];
        let l = b.launch(
            vec![num(1usize)],
            &build_of(&["state", "from", "y"], ""),
            slots,
        );
        let mut all = bounds();
        let r = all.below(8usize);
        b.requires_at(
            l,
            all.forall(and(le(0i32, from.at(r)), lt(from.at(r), 9usize))),
        );
        let mut all = bounds();
        let r = all.below(sub(8usize, n));
        let past = from.at(add(r, n));
        ask(
            &mut b,
            l,
            way,
            all.forall(and(le(0i32, past.clone()), le(past, 0i32))),
        );
        b.in_ranges();
        b.items(n);
        let v = b.port(rows(true).members(1usize));
        let w = b.op("test/times", vec![word(2usize)], vec![v], 4usize);
        b.gives(live_rows(y), w);
        b.finish()
    };
    rests_on_its_ask(
        say,
        "no fact at this launch, or before it, says that the words past the live requests that name rows of a store are 0",
        NEEDED,
    );
}

/// What a plan without values has no use for may rest on such an ask: how far the words go by which
/// an input is found.
#[test]
fn where_an_input_lies_may_be_asked_for_the_value() {
    let say = |way| {
        let asked = AskedSizes {
            sizes: vec![8],
            params: vec![ParamIx(0)],
        };
        let mut b = Builder::new(asked, OnGpu { this: 0, of: 1 });
        let n = b.live("n", "ROWS", 1);
        let x = Buf::input(&mut b, "x", f32, vec![dim(8usize), dim(4usize)]);
        let at = Buf::input(&mut b, "at", i32, vec![dim(8usize)]);
        let y = Buf::output(&mut b, "y", f32, vec![dim(n), dim(4usize)]);
        let slots = vec![
            slot("x", seen(x)),
            slot("y", written(y)),
            slot("at", seen(at)),
        ];
        let l = b.launch(vec![num(1usize)], &build(), slots);
        let mut all = bounds();
        let i = all.below(8usize);
        ask(
            &mut b,
            l,
            way,
            all.forall(and(le(0i32, at.at(i)), lt(at.at(i), 8usize))),
        );
        b.in_ranges();
        b.items(n);
        let mut q = bounds();
        let t = q.below(n);
        let _member = q.below(1usize);
        let e = q.below(4usize);
        let v = b.port(q.view(x.element(at.at(t), e)).members(1usize));
        let w = b.op("test/times", vec![word(2usize)], vec![v], 4usize);
        b.gives(live_rows(y), w);
        b.finish()
    };
    assert_eq!(say(Way::Plain).err(), None);
    assert_eq!(say(Way::ForValue).err(), None);
    assert_eq!(
        say(Way::Not).err(),
        Some("an input is found by words of a buffer, and no fact says how far they go when the first launch starts")
    );
}

/// The launch in front runs once a step: it states no value, so it asks nothing for one; and what
/// it leaves is asked for plainly.
#[test]
fn a_launch_that_runs_once_a_step_has_no_ask_for_the_value() {
    let say = |marks_first: bool, same: bool| {
        doubles(|b, _| {
            let given = Buf::input(b, "given", i32, vec![dim(8usize)]);
            let s = Buf::scratch(b, "s", i32, vec![dim(8usize)]);
            let words = |s: Buf, least: i32| {
                let mut all = bounds();
                let i = all.below(8usize);
                all.forall(le(least, s.at(i)))
            };
            let names = build_of(&["given", "s"], "");
            let first = b.launch(
                vec![num(1usize)],
                &names,
                vec![slot("given", seen(given)), slot("s", written(s))],
            );
            b.once(first, words(s, 0));
            let then = b.launch(
                vec![num(1usize)],
                &names,
                vec![slot("given", seen(given)), slot("s", seen(s))],
            );
            b.after(then, first);
            b.requires_at(then, words(given, 1));
            b.requires_for_value_at(if marks_first { first } else { then }, words(given, 0));
            if same {
                b.requires_for_value_at(then, words(s, 0));
            } else {
                b.requires_at(then, words(s, 0));
            }
        })
    };
    let once = Some("a launch that runs once a step asks a fact for the value alone");
    assert_eq!(say(false, false).err(), None);
    assert_eq!(say(true, false).err(), once);
    assert_eq!(say(false, true).err(), Some(LEFT));
}

const LEFT: &str = "a launch leaves a fact that is asked for the value alone";

/// A launch reads a word and writes it, and leaves of it what it asked: in a plan without values
/// nobody asks that, so it may not be promised.
#[test]
fn a_launch_leaves_no_fact_that_it_asks_for_the_value() {
    let say = |way| {
        doubles(|b, _| {
            let word = Buf::flag(b, "word", i32);
            let l = b.launch(
                vec![num(1usize)],
                &build_of(&["word"], ""),
                vec![slot("word", both(word))],
            );
            ask(b, l, way, le(0i32, word.at(0usize)));
            b.ensures_at(l, le(0i32, word.at(0usize)));
        })
    };
    assert_eq!(say(Way::Plain).err(), None);
    assert_eq!(say(Way::ForValue).err(), Some(LEFT));
}
