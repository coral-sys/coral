//! A pool with pages of 64 bytes, each with two rows 8 bytes apart, and a cell of 4 bytes at `64 p
//! + 8 i + 4 b`. The cases change one thing at a time in a view that names its page through the
//! guards. The engine has the list of cases for verified startup's own check
//! (`session::homes::reserved_pages::tests`).
use super::page_named;
use coral_plan_schema::data::{
    AffineWire, CellWire, LinearWire, VarWire, ViewWire, WordKindWire, WordWire,
};
use coral_plan_schema::ids::{BufferIxWire, ParamIxWire};

fn linear(constant: i64, dims: &[(i64, u64)]) -> LinearWire {
    LinearWire {
        constant,
        terms: dims.iter().map(|(c, k)| (*c, VarWire::Dim(*k))).collect(),
        stride_terms: vec![],
    }
}

/// `linear` plus `times` times the word at `index` of the list in buffer 1.
fn with_word(times: i64, linear: LinearWire, index: &[(i64, u64)]) -> AffineWire {
    let index = self::linear(0, index);
    AffineWire {
        linear,
        words: vec![(
            times,
            WordWire {
                buffer: BufferIxWire(1),
                index,
                kind: WordKindWire::I32,
            },
        )],
    }
}

/// `list[t] == 2 p + i`, as two inequalities: `p` is coordinate 1, `i` 2, `b` 0 and `t` 3.
fn named() -> ViewWire {
    let pages = LinearWire {
        constant: 0,
        terms: vec![(1, VarWire::Param(ParamIxWire(0)))],
        stride_terms: vec![],
    };
    ViewWire {
        rank: 4,
        bounds: vec![linear(2, &[]), pages, linear(2, &[]), linear(5, &[])],
        guards: vec![
            with_word(-1, linear(0, &[(2, 1), (1, 2)]), &[(1, 3)]),
            with_word(1, linear(0, &[(-2, 1), (-1, 2)]), &[(1, 3)]),
        ],
        cells: vec![CellWire {
            buffer: BufferIxWire(0),
            offset: AffineWire {
                linear: linear(0, &[(4, 0), (64, 1), (8, 2)]),
                words: vec![],
            },
            width: 4,
        }],
        write_units: vec![],
        codec: 0,
        lane: linear(0, &[]),
    }
}

fn says(change: impl FnOnce(&mut ViewWire)) -> bool {
    let mut v = named();
    change(&mut v);
    page_named(&[(1, 9), (1, 1)], &v, &v.cells[0], 64)
}

#[test]
fn a_page_that_a_word_names_from_both_sides_is_named() {
    assert!(says(|_| ()));
    assert!(says(|v| v.guards.reverse()), "in the other order");
    assert!(
        says(|v| v.bounds[1] = linear(3, &[])),
        "a fixed number of pages"
    );
    assert!(
        says(|v| v.cells[0].offset.linear.constant = 48),
        "to the page's last byte"
    );
}

#[test]
fn one_thing_less_and_none_is_named() {
    let offset = |v: &mut ViewWire, l| v.cells[0].offset.linear = l;
    type Change<'a> = &'a dyn Fn(&mut ViewWire);
    let cases: [(&str, Change<'_>); 23] = [
        ("no guard", &|v| v.guards.clear()),
        ("one side", &|v| v.guards.truncate(1)),
        ("the other side", &|v| drop(v.guards.remove(0))),
        ("a band about the word", &|v| {
            v.guards.iter_mut().for_each(|g| g.linear.constant = 1)
        }),
        ("two sides of two things", &|v| {
            v.guards[1].linear.terms[0].0 = -1
        }),
        ("a word counted 0 times", &|v| {
            v.guards.iter_mut().for_each(|g| g.words[0].0 = 0)
        }),
        ("two words that cancel", &|v| {
            for g in &mut v.guards {
                let (c, w) = g.words[0].clone();
                g.words.push((-c, w));
            }
        }),
        ("the row in the page alone", &|v| {
            for g in &mut v.guards {
                g.linear.terms.remove(0);
            }
        }),
        ("a word that the page's coordinate finds", &|v| {
            v.guards
                .iter_mut()
                .for_each(|g| g.words[0].1.index = linear(0, &[(1, 1)]));
        }),
        ("a word that a digit finds", &|v| {
            v.guards
                .iter_mut()
                .for_each(|g| g.words[0].1.index.terms = vec![(1, VarWire::ItemDiv(1))]);
        }),
        ("a free partner of the page", &|v| {
            v.guards[0].linear.terms.push((-1, VarWire::Dim(3)));
            v.guards[1].linear.terms.push((1, VarWire::Dim(3)));
        }),
        ("the page's coordinate twice", &|v| {
            v.guards[0].linear.terms.push((-2, VarWire::Dim(1)));
            v.guards[1].linear.terms.push((2, VarWire::Dim(1)));
        }),
        ("a stride", &|v| {
            v.cells[0].offset.linear.stride_terms.push((1, 0))
        }),
        ("a step of two pages", &|v| {
            offset(v, linear(0, &[(4, 0), (128, 1), (8, 2)]))
        }),
        ("one page of the coordinate", &|v| {
            v.bounds[1] = linear(1, &[])
        }),
        ("one page, by a parameter counted 0 times", &|v| {
            v.bounds[1] = LinearWire {
                terms: vec![(0, VarWire::Param(ParamIxWire(0)))],
                ..linear(1, &[])
            };
        }),
        ("one page, by a parameter that is never more", &|v| {
            v.bounds[1].terms[0].1 = VarWire::Param(ParamIxWire(1));
        }),
        ("a parameter that the plan does not have", &|v| {
            v.bounds[1] = LinearWire {
                terms: vec![(1, VarWire::Param(ParamIxWire(99)))],
                ..linear(2, &[])
            };
        }),
        ("one page, by another coordinate", &|v| {
            v.bounds[1] = linear(1, &[(0, 0)])
        }),
        ("rows over the page's end", &|v| {
            offset(v, linear(0, &[(4, 0), (64, 1), (64, 2)]))
        }),
        (
            "a coordinate that the guards do not count, over the page's end",
            &|v| {
                v.bounds[3] = linear(9, &[]);
                offset(v, linear(0, &[(4, 0), (64, 1), (8, 2), (8, 3)]));
            },
        ),
        ("a constant past the page's end", &|v| {
            v.cells[0].offset.linear.constant = 56
        }),
        ("a coordinate that counts down", &|v| {
            offset(v, linear(8, &[(4, 0), (64, 1), (-8, 2)]))
        }),
    ];
    for (what, change) in cases {
        assert!(!says(|v| change(v)), "{what}");
    }
}
