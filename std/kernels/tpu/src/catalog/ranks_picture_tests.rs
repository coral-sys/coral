use super::*;

/// One picture a launch, as the application asks for them.
const ONE_PICTURE: BatchBucketWire = BatchBucketWire {
    requests: 1,
    tokens: 1,
};

/// Every row gives an entry, each for the program of its own sizes: up to the last norm a row has
/// 512 patches, behind it all of them.
#[test]
fn each_row_of_the_cut_encoder_runs_the_program_of_its_size() {
    assert_eq!(
        faults_ranks_picture_cut(&[ONE_PICTURE]),
        Vec::<String>::new()
    );
    let stems = [
        "patches_cut_g64_p14_s512",
        "product_s512_k588_n1152",
        "biased_positions_s512_w1152",
        "layer_norm_s512_w1152",
        "product_s512_k1152_n1152",
        "bias_s512_w1152",
        "bias_joined_s512_w1152",
        "attend_rows_o512_s4096_h16_d72",
        "product_s512_k1152_n4304",
        "bias_s512_w4304",
        "gelu_s512_w4304",
        "product_s512_k4304_n1152",
        "layer_norm_joined_s512_w1152",
        "mean_s16_b4_w1152",
        "norm_plus_one_s256_w1152",
        "projection_s256_k1152_n5376",
    ];
    assert_eq!(ROWS.len(), stems.len());
    for (row, stem) in ROWS.iter().zip(stems) {
        let said = (row.read)(RowNumbers::Unasked(ONE_PICTURE)).expect("a row");
        assert_eq!(said.builds, [format!("all8_picture_{stem}_r1_bf16")]);
    }
    assert_eq!(
        catalog_ranks_picture_cut(&[ONE_PICTURE]).entries.len(),
        stems.len()
    );
}

/// The contract that leaves the rows in the store of the kept pictures has the parameter of the
/// place in what it writes, and points at the store's first byte: no launch is given a number.
#[test]
fn the_place_of_a_kept_picture_is_in_the_views_alone() {
    use crate::contracts::ranks::pictures::all_picture_projections_kept;
    use coral_plan_schema::data::{ArgWire, CellWire, VarWire};
    let asked = crate::declared::declared("all_picture_projections_kept", 0, &[1]);
    assert!(asked.is_some());
    let said = all_picture_projections_kept::said(0, &[1]).expect("a row");
    let events = &said.contract.events;
    let launches = events.iter().flat_map(|e| &e.launches);
    for arg in launches.flat_map(|l| &l.args) {
        if let ArgWire::Ptr { offset, .. } = arg {
            assert!(offset.linear.terms.is_empty());
        }
    }
    let units = events
        .iter()
        .flat_map(|e| &e.writes)
        .flat_map(|w| &w.write_units);
    let by_place = |c: &&CellWire| {
        let of = |v: &VarWire| matches!(v, VarWire::Param(_));
        c.offset
            .linear
            .terms
            .iter()
            .any(|t| t.0 == 2 * 256 * 5_376 && of(&t.1))
    };
    assert_eq!(units.filter(by_place).count(), 8);
}
