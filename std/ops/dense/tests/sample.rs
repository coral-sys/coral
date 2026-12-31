//! The `Sample` op as the plan verifier reads it: its words and the input widths at which it has a
//! value.
use coral_op_dense::sample::Sample;
use coral_graph_ir::plugin::list::Named;
use coral_graph_ir::plugin::op::OpSpec;

#[test]
fn sample_has_a_value_only_at_its_input_widths() {
    assert_eq!(<Sample as Named>::id_exec(), "coral/sample");
    assert_eq!(
        <Sample as OpSpec>::out_len(&[10], &[10, 7, 1]),
        Some(1),
        "logits, settings, position"
    );
    assert_eq!(
        <Sample as OpSpec>::out_len(&[10], &[10, 6, 1]),
        None,
        "six settings words"
    );
    assert_eq!(
        <Sample as OpSpec>::out_len(&[10], &[9, 7, 1]),
        None,
        "logits narrower than the vocabulary"
    );
    assert_eq!(
        <Sample as OpSpec>::out_len(&[10], &[10, 7]),
        None,
        "no position"
    );
    assert_eq!(
        <Sample as OpSpec>::out_len(&[0], &[0, 7, 1]),
        None,
        "an empty vocabulary has no value"
    );
}

#[test]
fn sample_words_are_one_vocabulary_up_to_two_to_the_22() {
    assert!(<Sample as OpSpec>::check(&[32000]).is_some());
    assert!(<Sample as OpSpec>::check(&[1 << 22]).is_some());
    assert!(
        <Sample as OpSpec>::check(&[(1 << 22) + 1]).is_none(),
        "past the vocabulary the band was derived for"
    );
    assert!(
        <Sample as OpSpec>::check(&[0]).is_none(),
        "an empty vocabulary"
    );
    assert!(<Sample as OpSpec>::check(&[10, 1]).is_none(), "two words");
}
