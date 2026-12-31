//! The words and lengths of the sigmoid gate. Qwen3.6 has it twice: a gate for each of the 4,096
//! numbers of the attention's output, and one gate for all 2,048 numbers of the shared expert's
//! output.
use coral_op_dense::gate::GatedSigmoid;
use coral_graph_ir::plugin::op::OpSpec;

const EACH_ITS_OWN: [u64; 3] = [4096, 1, 0];
const ONE_FOR_ALL: [u64; 3] = [1, 2048, 0];

#[test]
fn refused_words() {
    for good in [EACH_ITS_OWN, ONE_FOR_ALL] {
        assert!(GatedSigmoid::check(&good).is_some());
        assert!(
            GatedSigmoid::check(&good[1..]).is_none()
                && GatedSigmoid::check(&[good[0], good[1], 0, 0]).is_none()
        );
        for (i, value) in [(0, 0), (1, 0), (2, 2)] {
            let mut w = good;
            w[i] = value;
            assert!(GatedSigmoid::check(&w).is_none(), "word {i} as {value}");
        }
    }
}

#[test]
fn result_lengths() {
    assert_eq!(
        GatedSigmoid::out_len(&EACH_ITS_OWN, &[4096, 4096]),
        Some(4096)
    );
    assert_eq!(GatedSigmoid::out_len(&ONE_FOR_ALL, &[1, 2048]), Some(2048));
    for lens in [&[2048, 1][..], &[1], &[1, 2048, 1], &[1, 2047], &[2, 2048]] {
        assert_eq!(GatedSigmoid::out_len(&ONE_FOR_ALL, lens), None, "{lens:?}");
    }
    assert_eq!(
        GatedSigmoid::out_len(&[u64::MAX, 2, 0], &[u64::MAX, 1]),
        None,
        "a length that fits no word"
    );
}
