//! Every served KV write contract passes the plan verifier's check of an output, for its keys and
//! its values: both Llama 3.1 8B plans, every row class, with the page count a frame parameter as
//! the contract states it.
use crate::served::{served, Served, KV_WRITE, KV_WRITE_WITH_DRAFT_HEAD, PAGES};
use coral_plan_analysis::overlap::answered::Answers;
use coral_graph_ir::data::*;
use coral_plan_ir::data::*;
use coral_graph_ir::ids::NodeIx;
use coral_plan_units::unit::StartAnswers;
use coral_plan_units::one_output::{check_out_exact, PIN_NOT_THE_VIEWS};
use coral_plan_units::port_points::UnitAsked;
use coral_plan_units::unit_pairs::check_keeps_views_apart;

/// Each buffer an allocation of its served size, and at least `fewest` pages.
fn frame(of: &Served, fewest: i64) -> FrameData {
    let tile = |constant| LinearData {
        constant,
        terms: vec![],
        stride_terms: vec![],
    };
    let allocs: Vec<AllocData> = of
        .bytes
        .iter()
        .map(|b| AllocData {
            device: 0,
            tiles: vec![tile(*b)],
        })
        .collect();
    let buffers = (0..allocs.len() as u64)
        .map(|alloc| BufferData {
            alloc,
            first: 0,
            count: 1,
        })
        .collect();
    let mut params = of.params();
    params[0] = (fewest, PAGES);
    FrameData {
        params,
        allocs,
        buffers,
    }
}

/// Every output of the contract, with a page count from `fewest` on and the names `b`.
fn check(of: &Served, fewest: i64, b: &BindingData) -> Vec<Result<(), &'static str>> {
    let (k, f) = (&of.contract, frame(of, fewest));
    // One member an item: a computed value.
    let one = AffineData {
        linear: LinearData {
            constant: 1,
            terms: vec![],
            stride_terms: vec![],
        },
        words: vec![],
    };
    (0..k.outputs.len())
        .map(|o| {
            let mut before = StartAnswers::new();
            let h = before.points.given(&f.params, &k.events[0].int_pre);
            check_out_exact(
                &f,
                k,
                b,
                (o, &one, of.width),
                &mut UnitAsked::new(h),
                &mut before,
                &mut 0,
            )
        })
        .collect()
}

/// Those of the model, and of the target with a draft head.
fn stores() -> impl Iterator<Item = Served> {
    [&KV_WRITE, &KV_WRITE_WITH_DRAFT_HEAD]
        .into_iter()
        .flat_map(served)
}

#[test]
fn every_served_write_passes() {
    for of in stores() {
        assert_eq!(
            check(&of, PAGES, &binding()),
            vec![Ok(()), Ok(())],
            "{}",
            of.name
        );
        let k = &of.contract;
        assert!(
            check_keeps_views_apart(
                &frame(&of, PAGES).params,
                &vec![],
                &k.outputs[0].view,
                &k.outputs[1].view,
                &mut Answers::new(),
                &mut 0
            ),
            "{}",
            of.name
        );
    }
}

/// A frame that may have no page: a row that is stored has a slot in the pool, by the facts, so
/// where there is no page nothing is stored.
#[test]
fn a_pool_that_may_be_empty_stores_nothing() {
    for of in stores() {
        assert_eq!(
            check(&of, 0, &binding()),
            vec![Ok(()), Ok(())],
            "{}",
            of.name
        );
    }
}

/// The keys and the values as two outputs, each named by its row alone.
fn binding() -> BindingData {
    let term = |constant, row| LinearData {
        constant,
        terms: vec![(row, VarData::Dim(0))],
        stride_terms: vec![],
    };
    let word_free = |linear| AffineData {
        linear,
        words: vec![],
    };
    let name = |sub| TargetData {
        node: NodeIdData {
            base: NodeIx(0),
            sub,
        },
        group: word_free(term(-2, 0)),
        index: word_free(term(0, 1)),
        element: word_free(LinearData {
            constant: 0,
            terms: vec![(1, VarData::Dim(2))],
            stride_terms: vec![],
        }),
        pin: None,
    };
    BindingData {
        body_nodes: vec![],
        item_group: word_free(term(-2, 0)),
        item_index: word_free(term(0, 1)),
        inputs: vec![],
        outputs: vec![name(0), name(1)],
    }
}

/// The check refuses a contract whose values are named by a pin that their view has not.
#[test]
fn a_write_with_a_pin_in_its_name_alone_is_refused() {
    let mut pinned = binding();
    pinned.outputs[1].pin = Some(PinData {
        guards: vec![],
        count: LinearData {
            constant: 1,
            terms: vec![],
            stride_terms: vec![],
        },
    });
    for of in stores() {
        assert_eq!(
            check(&of, PAGES, &pinned),
            vec![Ok(()), Err(PIN_NOT_THE_VIEWS)],
            "{}",
            of.name
        );
    }
}
