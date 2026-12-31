//! What GPUs that are alike may not differ in, each refused by its own words, beside the honest
//! text of two.
use super::*;
use crate::boxes::{and, bounds, le, lt, ViewOf};
use crate::buffer::{dim, live_rows, word, Buf, OnGpu};
use crate::contract::{
    seen, slot, written, AskedSizes, BuildParam, Builder, LaunchBuild, LaunchRef, ParamTakes,
};
use crate::formats::{f32, i32};
use crate::num::num;
use crate::table::BuildTable;
use coral_plan_ir::ids::ParamIx;

/// What a text of one GPU says: how many launches, how many elements a value has, and by how many
/// words its port is counted.
#[derive(Clone, Copy)]
struct Text {
    launches: usize,
    times: usize,
    words: usize,
    count: &'static str,
}

const HONEST: Text = Text {
    launches: 1,
    times: 2,
    words: 1,
    count: "n",
};

fn build() -> LaunchBuild {
    let param = |name| BuildParam {
        name,
        takes: ParamTakes::Pointer(None),
        range32: false,
        multiple_of: 1,
        field: None,
    };
    LaunchBuild {
        entry: "twice",
        block: Some((1, 1, 1)),
        params: vec![param("x"), param("y"), param("at")],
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

/// The text on GPU `this` of `of`.
fn on(this: u64, of: u64, text: Text) -> BuiltContract {
    let asked = AskedSizes {
        sizes: vec![8],
        params: vec![ParamIx(0)],
    };
    let mut b = Builder::new(asked, OnGpu { this, of });
    let n = b.live(text.count, "ROWS", 1);
    let x = Buf::input(&mut b, "x", f32, vec![dim(n), dim(4usize)]);
    let y = Buf::output(&mut b, "y", f32, vec![dim(n), dim(4usize)]);
    let at = Buf::input(&mut b, "at", i32, vec![dim(8usize)]);
    for _ in 0..text.launches {
        let slots = vec![
            slot("x", seen(x)),
            slot("y", written(y)),
            slot("at", seen(at)),
        ];
        let l = b.launch(vec![num(1usize)], &build(), slots);
        let mut all = bounds();
        let i = all.below(8usize);
        b.requires_at(l, all.forall(and(le(0i32, at.at(i)), lt(at.at(i), 8usize))));
    }
    // The live rows are at most those that the launch writes.
    b.in_ranges();
    for i in 0..text.words {
        b.requires_at(LaunchRef { event: 0 }, le(at.at(i), 8i32));
    }
    b.items(n);
    let shown = (0..text.words).fold(live_rows(x), |v, i| v.only(le(0i32, at.at(i))));
    let count = (0..text.words).fold(num(0usize), |c, i| crate::num::add(c, at.at(i)));
    let shown = ViewOf {
        members: Some(count),
        ..shown
    };
    let v = b.port(shown);
    let w = b.op("test/times", vec![word(text.times)], vec![v], 4usize);
    b.gives(live_rows(y), w);
    b.finish().unwrap_or_else(|why| panic!("{why}"))
}

fn joined_by(second: Text) -> Result<BuiltContract, WhyNot> {
    alike_built(vec![on(0, 2, HONEST), on(1, 2, second)])
}

#[test]
fn two_that_say_the_same_are_one_contract() {
    let k = joined_by(HONEST).unwrap_or_else(|why| panic!("{why}"));
    let ranks: Vec<u64> = k
        .contract
        .events
        .iter()
        .map(|e| e.launches[0].rank)
        .collect();
    assert_eq!(ranks, [0, 1]);
    let mirrors: Vec<Option<u64>> = k.contract.inputs.iter().map(|p| p.mirror).collect();
    assert_eq!(mirrors, [None, Some(0)]);
    // Its own words are held to GPU 0's, by two conditions a word.
    assert_eq!(k.contract.inputs[1].view.guards.len(), 1 + 2);
    assert_eq!((k.contract.body.len(), k.contract.outputs.len()), (1, 2));
    let numbers: Vec<u64> = k.buffers.iter().map(|b| b.buffer.ix.0).collect();
    assert_eq!(numbers, [0, 1, 2, 3, 4, 5]);
}

#[test]
fn what_differs_is_refused_by_its_name() {
    let faults = [
        (
            Text { times: 3, ..HONEST },
            "ranks that are alike do not compute the same",
        ),
        (
            Text {
                launches: 2,
                ..HONEST
            },
            "ranks that are alike have not the same launches and buffers",
        ),
        (
            Text {
                count: "m",
                ..HONEST
            },
            "ranks that are alike do not compute the same",
        ),
        (
            Text { words: 2, ..HONEST },
            "two ports of ranks that are alike read not the same words",
        ),
    ];
    for (second, why) in faults {
        assert_eq!(joined_by(second).map(|_| ()), Err(why));
    }
    assert_eq!(
        alike_built(vec![]).map(|_| ()),
        Err("a contract of ranks that are alike has no rank")
    );
}
