//! Written by `make_eight.py` from `v4_stores.toml`: change that.
//! **DeepSeek-V4-Flash's kept rows, a rank's own in each rank's pools** ([`crate::pools::v4`]). A
//! row lies in two arrays at one place: its codes with their scales, and its turned numbers.
use crate::pools::v4::{ScaledRows, CompressorRows};
use coral_kernel_contract_forms::part;
use coral_kernel_contract_parts::kept::slid_slots;

/// The row that every head of an attention reads as key and as value, made of the rank's own `row`
/// and stored at `slots[t]` of its own pools; one below 0 is stored nowhere. Its last numbers are
/// turned by the row's position, by the table's row, the cosines and then the sines; its first are
/// rounded to `BITS` bits with a power of two, `2^-LEAST` or more, for `S.SCALE` of them. The kept
/// row is three values, the codes, their scales and the turned numbers.
///
/// **A row in which any number is none is stored with every scale byte 255** and with codes of 0.
/// `coral/ue8m0` has no number at 255, so a port that reads the row has none, and its operator owes
/// nothing. This contract owes nothing of such a row either. A row of numbers never has a scale of
/// 255: the largest, for numbers below 2^128, is 2^120, byte 247.
///
/// The bytes behind the scales, up to the next row's codes, are written as zeros and nobody reads
/// them, so a text stores a whole row and fetches none of it first.
///
/// No text is given `lens`, `starts`, `first` or the table of pages: they say which row a position
/// has, and that no row in use is written.
#[part]
pub fn window_rows<
    F: Format,
    const S: ScaledRows,
    const TABLE_ROWS: usize,
    const BITS: usize,
    const LEAST: usize,
    const RANKS: usize,
    n: Live<ROWS>,
    s: Live<REQS>,
    pages: Live<PAGES, 1>,
    held: Param,
>(
    l: Launch,
    row0: In![F; n, S.STAYS + S.TURNED],
    row1: In![F; n, S.STAYS + S.TURNED],
    row2: In![F; n, S.STAYS + S.TURNED],
    row3: In![F; n, S.STAYS + S.TURNED],
    row4: In![F; n, S.STAYS + S.TURNED],
    row5: In![F; n, S.STAYS + S.TURNED],
    row6: In![F; n, S.STAYS + S.TURNED],
    row7: In![F; n, S.STAYS + S.TURNED],
    pos: In![i64; n],
    turns0: In![f32; TABLE_ROWS, S.TURNED],
    turns1: In![f32; TABLE_ROWS, S.TURNED],
    turns2: In![f32; TABLE_ROWS, S.TURNED],
    turns3: In![f32; TABLE_ROWS, S.TURNED],
    turns4: In![f32; TABLE_ROWS, S.TURNED],
    turns5: In![f32; TABLE_ROWS, S.TURNED],
    turns6: In![f32; TABLE_ROWS, S.TURNED],
    turns7: In![f32; TABLE_ROWS, S.TURNED],
    coded0: Pool![u8; pages],
    coded1: Pool![u8; pages],
    coded2: Pool![u8; pages],
    coded3: Pool![u8; pages],
    coded4: Pool![u8; pages],
    coded5: Pool![u8; pages],
    coded6: Pool![u8; pages],
    coded7: Pool![u8; pages],
    turned0: Pool![F; pages],
    turned1: Pool![F; pages],
    turned2: Pool![F; pages],
    turned3: Pool![F; pages],
    turned4: Pool![F; pages],
    turned5: Pool![F; pages],
    turned6: Pool![F; pages],
    turned7: Pool![F; pages],
    slots: In![i64; n],
    table: Table![i32; REQS of held <= S.MAX_SLOTS, S.TABLE_ROW],
    lens: Facts![i32; REQS],
    starts: Facts![i32; REQS + 1],
    first: Facts![i32; REQS],
) {
    checks![
        RANKS == 8,
        S.STAYS % S.SCALE == 0,
        S.STAYS + S.STAYS / S.SCALE + 1 <= S.ROW,
        S.TURNED_AT + size(F) * S.TURNED <= S.TURNED_ROW
    ];
    items![n];
    requires![at l:
        forall |t < n| 0 <= pos[t] && pos[t] < TABLE_ROWS,
        slid_slots::<{ S.PAGE }, { S.TABLE_ROW }, { S.MAX_LEN }, { S.MAX_SLOTS }, n, s, pages, held>(
            slots, table, lens, starts, first
        ),
    ];
    let codes0 = view![
        coded0[S.ROW * (S.PAGE * p + i) + el][t < n, _ < 1, el < S.STAYS, p < pages, i < S.PAGE] holds fp8_e4m3
        live (0 <= slots[t]) where slots[t] <= S.PAGE * p + i && S.PAGE * p + i <= slots[t]
    ];
    let scales0 = view![
        coded0[S.ROW * (S.PAGE * p + i) + S.STAYS + el][t < n, _ < 1, el < S.STAYS / S.SCALE, p < pages, i < S.PAGE] holds ue8m0
        live (0 <= slots[t]) where slots[t] <= S.PAGE * p + i && S.PAGE * p + i <= slots[t]
    ];
    let floats0 = view![
        turned0[S.TURNED_ROW * (S.PAGE * p + i) + S.TURNED_AT + size(F) * el][t < n, _ < 1, el < S.TURNED, p < pages, i < S.PAGE]
        live (0 <= slots[t]) where slots[t] <= S.PAGE * p + i && S.PAGE * p + i <= slots[t]
    ];
    writes![at l: codes0, scales0, floats0,
        coded0[S.ROW * (S.PAGE * p + i) + S.STAYS + S.STAYS / S.SCALE + el][t < n, _ < 1, el < S.ROW - S.STAYS - S.STAYS / S.SCALE, p < pages, i < S.PAGE] holds ue8m0
            live (0 <= slots[t]) where slots[t] <= S.PAGE * p + i && S.PAGE * p + i <= slots[t],
    ];
    let codes1 = view![
        coded1[S.ROW * (S.PAGE * p + i) + el][t < n, _ < 1, el < S.STAYS, p < pages, i < S.PAGE] holds fp8_e4m3
        live (0 <= slots[t]) where slots[t] <= S.PAGE * p + i && S.PAGE * p + i <= slots[t]
    ];
    let scales1 = view![
        coded1[S.ROW * (S.PAGE * p + i) + S.STAYS + el][t < n, _ < 1, el < S.STAYS / S.SCALE, p < pages, i < S.PAGE] holds ue8m0
        live (0 <= slots[t]) where slots[t] <= S.PAGE * p + i && S.PAGE * p + i <= slots[t]
    ];
    let floats1 = view![
        turned1[S.TURNED_ROW * (S.PAGE * p + i) + S.TURNED_AT + size(F) * el][t < n, _ < 1, el < S.TURNED, p < pages, i < S.PAGE]
        live (0 <= slots[t]) where slots[t] <= S.PAGE * p + i && S.PAGE * p + i <= slots[t]
    ];
    writes![at l: codes1, scales1, floats1,
        coded1[S.ROW * (S.PAGE * p + i) + S.STAYS + S.STAYS / S.SCALE + el][t < n, _ < 1, el < S.ROW - S.STAYS - S.STAYS / S.SCALE, p < pages, i < S.PAGE] holds ue8m0
            live (0 <= slots[t]) where slots[t] <= S.PAGE * p + i && S.PAGE * p + i <= slots[t],
    ];
    let codes2 = view![
        coded2[S.ROW * (S.PAGE * p + i) + el][t < n, _ < 1, el < S.STAYS, p < pages, i < S.PAGE] holds fp8_e4m3
        live (0 <= slots[t]) where slots[t] <= S.PAGE * p + i && S.PAGE * p + i <= slots[t]
    ];
    let scales2 = view![
        coded2[S.ROW * (S.PAGE * p + i) + S.STAYS + el][t < n, _ < 1, el < S.STAYS / S.SCALE, p < pages, i < S.PAGE] holds ue8m0
        live (0 <= slots[t]) where slots[t] <= S.PAGE * p + i && S.PAGE * p + i <= slots[t]
    ];
    let floats2 = view![
        turned2[S.TURNED_ROW * (S.PAGE * p + i) + S.TURNED_AT + size(F) * el][t < n, _ < 1, el < S.TURNED, p < pages, i < S.PAGE]
        live (0 <= slots[t]) where slots[t] <= S.PAGE * p + i && S.PAGE * p + i <= slots[t]
    ];
    writes![at l: codes2, scales2, floats2,
        coded2[S.ROW * (S.PAGE * p + i) + S.STAYS + S.STAYS / S.SCALE + el][t < n, _ < 1, el < S.ROW - S.STAYS - S.STAYS / S.SCALE, p < pages, i < S.PAGE] holds ue8m0
            live (0 <= slots[t]) where slots[t] <= S.PAGE * p + i && S.PAGE * p + i <= slots[t],
    ];
    let codes3 = view![
        coded3[S.ROW * (S.PAGE * p + i) + el][t < n, _ < 1, el < S.STAYS, p < pages, i < S.PAGE] holds fp8_e4m3
        live (0 <= slots[t]) where slots[t] <= S.PAGE * p + i && S.PAGE * p + i <= slots[t]
    ];
    let scales3 = view![
        coded3[S.ROW * (S.PAGE * p + i) + S.STAYS + el][t < n, _ < 1, el < S.STAYS / S.SCALE, p < pages, i < S.PAGE] holds ue8m0
        live (0 <= slots[t]) where slots[t] <= S.PAGE * p + i && S.PAGE * p + i <= slots[t]
    ];
    let floats3 = view![
        turned3[S.TURNED_ROW * (S.PAGE * p + i) + S.TURNED_AT + size(F) * el][t < n, _ < 1, el < S.TURNED, p < pages, i < S.PAGE]
        live (0 <= slots[t]) where slots[t] <= S.PAGE * p + i && S.PAGE * p + i <= slots[t]
    ];
    writes![at l: codes3, scales3, floats3,
        coded3[S.ROW * (S.PAGE * p + i) + S.STAYS + S.STAYS / S.SCALE + el][t < n, _ < 1, el < S.ROW - S.STAYS - S.STAYS / S.SCALE, p < pages, i < S.PAGE] holds ue8m0
            live (0 <= slots[t]) where slots[t] <= S.PAGE * p + i && S.PAGE * p + i <= slots[t],
    ];
    let codes4 = view![
        coded4[S.ROW * (S.PAGE * p + i) + el][t < n, _ < 1, el < S.STAYS, p < pages, i < S.PAGE] holds fp8_e4m3
        live (0 <= slots[t]) where slots[t] <= S.PAGE * p + i && S.PAGE * p + i <= slots[t]
    ];
    let scales4 = view![
        coded4[S.ROW * (S.PAGE * p + i) + S.STAYS + el][t < n, _ < 1, el < S.STAYS / S.SCALE, p < pages, i < S.PAGE] holds ue8m0
        live (0 <= slots[t]) where slots[t] <= S.PAGE * p + i && S.PAGE * p + i <= slots[t]
    ];
    let floats4 = view![
        turned4[S.TURNED_ROW * (S.PAGE * p + i) + S.TURNED_AT + size(F) * el][t < n, _ < 1, el < S.TURNED, p < pages, i < S.PAGE]
        live (0 <= slots[t]) where slots[t] <= S.PAGE * p + i && S.PAGE * p + i <= slots[t]
    ];
    writes![at l: codes4, scales4, floats4,
        coded4[S.ROW * (S.PAGE * p + i) + S.STAYS + S.STAYS / S.SCALE + el][t < n, _ < 1, el < S.ROW - S.STAYS - S.STAYS / S.SCALE, p < pages, i < S.PAGE] holds ue8m0
            live (0 <= slots[t]) where slots[t] <= S.PAGE * p + i && S.PAGE * p + i <= slots[t],
    ];
    let codes5 = view![
        coded5[S.ROW * (S.PAGE * p + i) + el][t < n, _ < 1, el < S.STAYS, p < pages, i < S.PAGE] holds fp8_e4m3
        live (0 <= slots[t]) where slots[t] <= S.PAGE * p + i && S.PAGE * p + i <= slots[t]
    ];
    let scales5 = view![
        coded5[S.ROW * (S.PAGE * p + i) + S.STAYS + el][t < n, _ < 1, el < S.STAYS / S.SCALE, p < pages, i < S.PAGE] holds ue8m0
        live (0 <= slots[t]) where slots[t] <= S.PAGE * p + i && S.PAGE * p + i <= slots[t]
    ];
    let floats5 = view![
        turned5[S.TURNED_ROW * (S.PAGE * p + i) + S.TURNED_AT + size(F) * el][t < n, _ < 1, el < S.TURNED, p < pages, i < S.PAGE]
        live (0 <= slots[t]) where slots[t] <= S.PAGE * p + i && S.PAGE * p + i <= slots[t]
    ];
    writes![at l: codes5, scales5, floats5,
        coded5[S.ROW * (S.PAGE * p + i) + S.STAYS + S.STAYS / S.SCALE + el][t < n, _ < 1, el < S.ROW - S.STAYS - S.STAYS / S.SCALE, p < pages, i < S.PAGE] holds ue8m0
            live (0 <= slots[t]) where slots[t] <= S.PAGE * p + i && S.PAGE * p + i <= slots[t],
    ];
    let codes6 = view![
        coded6[S.ROW * (S.PAGE * p + i) + el][t < n, _ < 1, el < S.STAYS, p < pages, i < S.PAGE] holds fp8_e4m3
        live (0 <= slots[t]) where slots[t] <= S.PAGE * p + i && S.PAGE * p + i <= slots[t]
    ];
    let scales6 = view![
        coded6[S.ROW * (S.PAGE * p + i) + S.STAYS + el][t < n, _ < 1, el < S.STAYS / S.SCALE, p < pages, i < S.PAGE] holds ue8m0
        live (0 <= slots[t]) where slots[t] <= S.PAGE * p + i && S.PAGE * p + i <= slots[t]
    ];
    let floats6 = view![
        turned6[S.TURNED_ROW * (S.PAGE * p + i) + S.TURNED_AT + size(F) * el][t < n, _ < 1, el < S.TURNED, p < pages, i < S.PAGE]
        live (0 <= slots[t]) where slots[t] <= S.PAGE * p + i && S.PAGE * p + i <= slots[t]
    ];
    writes![at l: codes6, scales6, floats6,
        coded6[S.ROW * (S.PAGE * p + i) + S.STAYS + S.STAYS / S.SCALE + el][t < n, _ < 1, el < S.ROW - S.STAYS - S.STAYS / S.SCALE, p < pages, i < S.PAGE] holds ue8m0
            live (0 <= slots[t]) where slots[t] <= S.PAGE * p + i && S.PAGE * p + i <= slots[t],
    ];
    let codes7 = view![
        coded7[S.ROW * (S.PAGE * p + i) + el][t < n, _ < 1, el < S.STAYS, p < pages, i < S.PAGE] holds fp8_e4m3
        live (0 <= slots[t]) where slots[t] <= S.PAGE * p + i && S.PAGE * p + i <= slots[t]
    ];
    let scales7 = view![
        coded7[S.ROW * (S.PAGE * p + i) + S.STAYS + el][t < n, _ < 1, el < S.STAYS / S.SCALE, p < pages, i < S.PAGE] holds ue8m0
        live (0 <= slots[t]) where slots[t] <= S.PAGE * p + i && S.PAGE * p + i <= slots[t]
    ];
    let floats7 = view![
        turned7[S.TURNED_ROW * (S.PAGE * p + i) + S.TURNED_AT + size(F) * el][t < n, _ < 1, el < S.TURNED, p < pages, i < S.PAGE]
        live (0 <= slots[t]) where slots[t] <= S.PAGE * p + i && S.PAGE * p + i <= slots[t]
    ];
    writes![at l: codes7, scales7, floats7,
        coded7[S.ROW * (S.PAGE * p + i) + S.STAYS + S.STAYS / S.SCALE + el][t < n, _ < 1, el < S.ROW - S.STAYS - S.STAYS / S.SCALE, p < pages, i < S.PAGE] holds ue8m0
            live (0 <= slots[t]) where slots[t] <= S.PAGE * p + i && S.PAGE * p + i <= slots[t],
    ];
    let [pos] = ports![pos];
    let [row0, turns0] = ports![row0, flat(turns0, n)];
    let angles0: [_; S.TURNED] = op("coral/lookup", [1, TABLE_ROWS, S.TURNED], [pos, turns0]);
    let cos0: [_; S.TURNED / 2] = op("coral/slice", [1, S.TURNED, 0, S.TURNED / 2], [angles0]);
    let sin0: [_; S.TURNED / 2] = op(
        "coral/slice",
        [1, S.TURNED, S.TURNED / 2, S.TURNED / 2],
        [angles0],
    );
    let stays0: [_; S.STAYS] = op("coral/slice", [1, S.STAYS + S.TURNED, 0, S.STAYS], [row0]);
    let made_codes0: [_; S.STAYS] = op("coral/mx-codes", [S.STAYS, S.SCALE, BITS, LEAST], [stays0]);
    let made_scales0: [_; S.STAYS / S.SCALE] =
        op("coral/mx-scales", [S.STAYS, S.SCALE, BITS, LEAST], [stays0]);
    let ends0: [_; S.TURNED] = op(
        "coral/slice",
        [1, S.STAYS + S.TURNED, S.STAYS, S.TURNED],
        [row0],
    );
    let made_floats0: [_; S.TURNED] = op(
        "coral/rotate-pairs",
        [1, 1, S.TURNED, code(F)],
        [ends0, cos0, sin0],
    );
    output![codes0] = store(
        "coral/mx-codes",
        [S.STAYS, S.SCALE, BITS, LEAST],
        made_codes0,
    );
    output![scales0] = store(
        "coral/mx-scales",
        [S.STAYS, S.SCALE, BITS, LEAST],
        made_scales0,
    );
    output![floats0] = store(
        "coral/rotate-pairs",
        [1, 1, S.TURNED, code(F)],
        made_floats0,
    );
    let [row1, turns1] = ports![row1, flat(turns1, n)];
    let angles1: [_; S.TURNED] = op("coral/lookup", [1, TABLE_ROWS, S.TURNED], [pos, turns1]);
    let cos1: [_; S.TURNED / 2] = op("coral/slice", [1, S.TURNED, 0, S.TURNED / 2], [angles1]);
    let sin1: [_; S.TURNED / 2] = op(
        "coral/slice",
        [1, S.TURNED, S.TURNED / 2, S.TURNED / 2],
        [angles1],
    );
    let stays1: [_; S.STAYS] = op("coral/slice", [1, S.STAYS + S.TURNED, 0, S.STAYS], [row1]);
    let made_codes1: [_; S.STAYS] = op("coral/mx-codes", [S.STAYS, S.SCALE, BITS, LEAST], [stays1]);
    let made_scales1: [_; S.STAYS / S.SCALE] =
        op("coral/mx-scales", [S.STAYS, S.SCALE, BITS, LEAST], [stays1]);
    let ends1: [_; S.TURNED] = op(
        "coral/slice",
        [1, S.STAYS + S.TURNED, S.STAYS, S.TURNED],
        [row1],
    );
    let made_floats1: [_; S.TURNED] = op(
        "coral/rotate-pairs",
        [1, 1, S.TURNED, code(F)],
        [ends1, cos1, sin1],
    );
    output![codes1] = store(
        "coral/mx-codes",
        [S.STAYS, S.SCALE, BITS, LEAST],
        made_codes1,
    );
    output![scales1] = store(
        "coral/mx-scales",
        [S.STAYS, S.SCALE, BITS, LEAST],
        made_scales1,
    );
    output![floats1] = store(
        "coral/rotate-pairs",
        [1, 1, S.TURNED, code(F)],
        made_floats1,
    );
    let [row2, turns2] = ports![row2, flat(turns2, n)];
    let angles2: [_; S.TURNED] = op("coral/lookup", [1, TABLE_ROWS, S.TURNED], [pos, turns2]);
    let cos2: [_; S.TURNED / 2] = op("coral/slice", [1, S.TURNED, 0, S.TURNED / 2], [angles2]);
    let sin2: [_; S.TURNED / 2] = op(
        "coral/slice",
        [1, S.TURNED, S.TURNED / 2, S.TURNED / 2],
        [angles2],
    );
    let stays2: [_; S.STAYS] = op("coral/slice", [1, S.STAYS + S.TURNED, 0, S.STAYS], [row2]);
    let made_codes2: [_; S.STAYS] = op("coral/mx-codes", [S.STAYS, S.SCALE, BITS, LEAST], [stays2]);
    let made_scales2: [_; S.STAYS / S.SCALE] =
        op("coral/mx-scales", [S.STAYS, S.SCALE, BITS, LEAST], [stays2]);
    let ends2: [_; S.TURNED] = op(
        "coral/slice",
        [1, S.STAYS + S.TURNED, S.STAYS, S.TURNED],
        [row2],
    );
    let made_floats2: [_; S.TURNED] = op(
        "coral/rotate-pairs",
        [1, 1, S.TURNED, code(F)],
        [ends2, cos2, sin2],
    );
    output![codes2] = store(
        "coral/mx-codes",
        [S.STAYS, S.SCALE, BITS, LEAST],
        made_codes2,
    );
    output![scales2] = store(
        "coral/mx-scales",
        [S.STAYS, S.SCALE, BITS, LEAST],
        made_scales2,
    );
    output![floats2] = store(
        "coral/rotate-pairs",
        [1, 1, S.TURNED, code(F)],
        made_floats2,
    );
    let [row3, turns3] = ports![row3, flat(turns3, n)];
    let angles3: [_; S.TURNED] = op("coral/lookup", [1, TABLE_ROWS, S.TURNED], [pos, turns3]);
    let cos3: [_; S.TURNED / 2] = op("coral/slice", [1, S.TURNED, 0, S.TURNED / 2], [angles3]);
    let sin3: [_; S.TURNED / 2] = op(
        "coral/slice",
        [1, S.TURNED, S.TURNED / 2, S.TURNED / 2],
        [angles3],
    );
    let stays3: [_; S.STAYS] = op("coral/slice", [1, S.STAYS + S.TURNED, 0, S.STAYS], [row3]);
    let made_codes3: [_; S.STAYS] = op("coral/mx-codes", [S.STAYS, S.SCALE, BITS, LEAST], [stays3]);
    let made_scales3: [_; S.STAYS / S.SCALE] =
        op("coral/mx-scales", [S.STAYS, S.SCALE, BITS, LEAST], [stays3]);
    let ends3: [_; S.TURNED] = op(
        "coral/slice",
        [1, S.STAYS + S.TURNED, S.STAYS, S.TURNED],
        [row3],
    );
    let made_floats3: [_; S.TURNED] = op(
        "coral/rotate-pairs",
        [1, 1, S.TURNED, code(F)],
        [ends3, cos3, sin3],
    );
    output![codes3] = store(
        "coral/mx-codes",
        [S.STAYS, S.SCALE, BITS, LEAST],
        made_codes3,
    );
    output![scales3] = store(
        "coral/mx-scales",
        [S.STAYS, S.SCALE, BITS, LEAST],
        made_scales3,
    );
    output![floats3] = store(
        "coral/rotate-pairs",
        [1, 1, S.TURNED, code(F)],
        made_floats3,
    );
    let [row4, turns4] = ports![row4, flat(turns4, n)];
    let angles4: [_; S.TURNED] = op("coral/lookup", [1, TABLE_ROWS, S.TURNED], [pos, turns4]);
    let cos4: [_; S.TURNED / 2] = op("coral/slice", [1, S.TURNED, 0, S.TURNED / 2], [angles4]);
    let sin4: [_; S.TURNED / 2] = op(
        "coral/slice",
        [1, S.TURNED, S.TURNED / 2, S.TURNED / 2],
        [angles4],
    );
    let stays4: [_; S.STAYS] = op("coral/slice", [1, S.STAYS + S.TURNED, 0, S.STAYS], [row4]);
    let made_codes4: [_; S.STAYS] = op("coral/mx-codes", [S.STAYS, S.SCALE, BITS, LEAST], [stays4]);
    let made_scales4: [_; S.STAYS / S.SCALE] =
        op("coral/mx-scales", [S.STAYS, S.SCALE, BITS, LEAST], [stays4]);
    let ends4: [_; S.TURNED] = op(
        "coral/slice",
        [1, S.STAYS + S.TURNED, S.STAYS, S.TURNED],
        [row4],
    );
    let made_floats4: [_; S.TURNED] = op(
        "coral/rotate-pairs",
        [1, 1, S.TURNED, code(F)],
        [ends4, cos4, sin4],
    );
    output![codes4] = store(
        "coral/mx-codes",
        [S.STAYS, S.SCALE, BITS, LEAST],
        made_codes4,
    );
    output![scales4] = store(
        "coral/mx-scales",
        [S.STAYS, S.SCALE, BITS, LEAST],
        made_scales4,
    );
    output![floats4] = store(
        "coral/rotate-pairs",
        [1, 1, S.TURNED, code(F)],
        made_floats4,
    );
    let [row5, turns5] = ports![row5, flat(turns5, n)];
    let angles5: [_; S.TURNED] = op("coral/lookup", [1, TABLE_ROWS, S.TURNED], [pos, turns5]);
    let cos5: [_; S.TURNED / 2] = op("coral/slice", [1, S.TURNED, 0, S.TURNED / 2], [angles5]);
    let sin5: [_; S.TURNED / 2] = op(
        "coral/slice",
        [1, S.TURNED, S.TURNED / 2, S.TURNED / 2],
        [angles5],
    );
    let stays5: [_; S.STAYS] = op("coral/slice", [1, S.STAYS + S.TURNED, 0, S.STAYS], [row5]);
    let made_codes5: [_; S.STAYS] = op("coral/mx-codes", [S.STAYS, S.SCALE, BITS, LEAST], [stays5]);
    let made_scales5: [_; S.STAYS / S.SCALE] =
        op("coral/mx-scales", [S.STAYS, S.SCALE, BITS, LEAST], [stays5]);
    let ends5: [_; S.TURNED] = op(
        "coral/slice",
        [1, S.STAYS + S.TURNED, S.STAYS, S.TURNED],
        [row5],
    );
    let made_floats5: [_; S.TURNED] = op(
        "coral/rotate-pairs",
        [1, 1, S.TURNED, code(F)],
        [ends5, cos5, sin5],
    );
    output![codes5] = store(
        "coral/mx-codes",
        [S.STAYS, S.SCALE, BITS, LEAST],
        made_codes5,
    );
    output![scales5] = store(
        "coral/mx-scales",
        [S.STAYS, S.SCALE, BITS, LEAST],
        made_scales5,
    );
    output![floats5] = store(
        "coral/rotate-pairs",
        [1, 1, S.TURNED, code(F)],
        made_floats5,
    );
    let [row6, turns6] = ports![row6, flat(turns6, n)];
    let angles6: [_; S.TURNED] = op("coral/lookup", [1, TABLE_ROWS, S.TURNED], [pos, turns6]);
    let cos6: [_; S.TURNED / 2] = op("coral/slice", [1, S.TURNED, 0, S.TURNED / 2], [angles6]);
    let sin6: [_; S.TURNED / 2] = op(
        "coral/slice",
        [1, S.TURNED, S.TURNED / 2, S.TURNED / 2],
        [angles6],
    );
    let stays6: [_; S.STAYS] = op("coral/slice", [1, S.STAYS + S.TURNED, 0, S.STAYS], [row6]);
    let made_codes6: [_; S.STAYS] = op("coral/mx-codes", [S.STAYS, S.SCALE, BITS, LEAST], [stays6]);
    let made_scales6: [_; S.STAYS / S.SCALE] =
        op("coral/mx-scales", [S.STAYS, S.SCALE, BITS, LEAST], [stays6]);
    let ends6: [_; S.TURNED] = op(
        "coral/slice",
        [1, S.STAYS + S.TURNED, S.STAYS, S.TURNED],
        [row6],
    );
    let made_floats6: [_; S.TURNED] = op(
        "coral/rotate-pairs",
        [1, 1, S.TURNED, code(F)],
        [ends6, cos6, sin6],
    );
    output![codes6] = store(
        "coral/mx-codes",
        [S.STAYS, S.SCALE, BITS, LEAST],
        made_codes6,
    );
    output![scales6] = store(
        "coral/mx-scales",
        [S.STAYS, S.SCALE, BITS, LEAST],
        made_scales6,
    );
    output![floats6] = store(
        "coral/rotate-pairs",
        [1, 1, S.TURNED, code(F)],
        made_floats6,
    );
    let [row7, turns7] = ports![row7, flat(turns7, n)];
    let angles7: [_; S.TURNED] = op("coral/lookup", [1, TABLE_ROWS, S.TURNED], [pos, turns7]);
    let cos7: [_; S.TURNED / 2] = op("coral/slice", [1, S.TURNED, 0, S.TURNED / 2], [angles7]);
    let sin7: [_; S.TURNED / 2] = op(
        "coral/slice",
        [1, S.TURNED, S.TURNED / 2, S.TURNED / 2],
        [angles7],
    );
    let stays7: [_; S.STAYS] = op("coral/slice", [1, S.STAYS + S.TURNED, 0, S.STAYS], [row7]);
    let made_codes7: [_; S.STAYS] = op("coral/mx-codes", [S.STAYS, S.SCALE, BITS, LEAST], [stays7]);
    let made_scales7: [_; S.STAYS / S.SCALE] =
        op("coral/mx-scales", [S.STAYS, S.SCALE, BITS, LEAST], [stays7]);
    let ends7: [_; S.TURNED] = op(
        "coral/slice",
        [1, S.STAYS + S.TURNED, S.STAYS, S.TURNED],
        [row7],
    );
    let made_floats7: [_; S.TURNED] = op(
        "coral/rotate-pairs",
        [1, 1, S.TURNED, code(F)],
        [ends7, cos7, sin7],
    );
    output![codes7] = store(
        "coral/mx-codes",
        [S.STAYS, S.SCALE, BITS, LEAST],
        made_codes7,
    );
    output![scales7] = store(
        "coral/mx-scales",
        [S.STAYS, S.SCALE, BITS, LEAST],
        made_scales7,
    );
    output![floats7] = store(
        "coral/rotate-pairs",
        [1, 1, S.TURNED, code(F)],
        made_floats7,
    );
}

/// What a rank makes its part of an entry of, kept until the block closes: of each position its own
/// eighth of a row of values and of a row of gates, by its own rows of two matrices, in 32 bits,
/// stored at `slots[t]` of the rank's own pool; one below 0 is stored nowhere. A gate is kept with
/// the number of its place in the block added, `places`, a row for each of the `BLOCK` places, so
/// an entry is made of kept rows alone. Both stand in one array, a row's values before its gates,
/// and one launch stores both. No two live rows have one place.
///
/// A value or gate that is no number stays one in 32 bits, and the entry made of it is none, as
/// [`window_rows`] stores a row that is none.
#[part]
pub fn raw_rows<
    const S: CompressorRows,
    const BLOCK: usize,
    const HIDDEN: usize,
    const TERMS: usize,
    const RANKS: usize,
    n: Live<ROWS>,
    s: Live<REQS>,
    pages: Live<PAGES, 1>,
    held: Param,
>(
    l: Launch,
    values0: In![f32; n, S.WIDTH],
    values1: In![f32; n, S.WIDTH],
    values2: In![f32; n, S.WIDTH],
    values3: In![f32; n, S.WIDTH],
    values4: In![f32; n, S.WIDTH],
    values5: In![f32; n, S.WIDTH],
    values6: In![f32; n, S.WIDTH],
    values7: In![f32; n, S.WIDTH],
    gates0: In![f32; n, S.WIDTH],
    gates1: In![f32; n, S.WIDTH],
    gates2: In![f32; n, S.WIDTH],
    gates3: In![f32; n, S.WIDTH],
    gates4: In![f32; n, S.WIDTH],
    gates5: In![f32; n, S.WIDTH],
    gates6: In![f32; n, S.WIDTH],
    gates7: In![f32; n, S.WIDTH],
    places0: In![f32; BLOCK, S.WIDTH],
    places1: In![f32; BLOCK, S.WIDTH],
    places2: In![f32; BLOCK, S.WIDTH],
    places3: In![f32; BLOCK, S.WIDTH],
    places4: In![f32; BLOCK, S.WIDTH],
    places5: In![f32; BLOCK, S.WIDTH],
    places6: In![f32; BLOCK, S.WIDTH],
    places7: In![f32; BLOCK, S.WIDTH],
    pos: In![i64; n],
    raw0: Pool![f32; pages],
    raw1: Pool![f32; pages],
    raw2: Pool![f32; pages],
    raw3: Pool![f32; pages],
    raw4: Pool![f32; pages],
    raw5: Pool![f32; pages],
    raw6: Pool![f32; pages],
    raw7: Pool![f32; pages],
    slots: In![i64; n],
    table: Table![i32; REQS of held <= S.MAX_SLOTS, S.TABLE_ROW],
    lens: Facts![i32; REQS],
    starts: Facts![i32; REQS + 1],
    first: Facts![i32; REQS],
) {
    checks![RANKS == 8, TERMS == 2, S.AT + 2 * S.WIDTH <= S.ROW];
    items![n];
    requires![at l:
        forall |t < n| 0 <= pos[t],
        slid_slots::<{ S.PAGE }, { S.TABLE_ROW }, { S.MAX_LEN }, { S.MAX_SLOTS }, n, s, pages, held>(
            slots, table, lens, starts, first
        ),
    ];
    let kept_values0 = view![
        raw0[size(f32) * (S.ROW * (S.PAGE * p + i) + S.AT + el)][t < n, _ < 1, el < S.WIDTH, p < pages, i < S.PAGE]
        live (0 <= slots[t]) where slots[t] <= S.PAGE * p + i && S.PAGE * p + i <= slots[t]
    ];
    let kept_gates0 = view![
        raw0[size(f32) * (S.ROW * (S.PAGE * p + i) + S.AT + S.WIDTH + el)][t < n, _ < 1, el < S.WIDTH, p < pages, i < S.PAGE]
        live (0 <= slots[t]) where slots[t] <= S.PAGE * p + i && S.PAGE * p + i <= slots[t]
    ];
    writes![at l: kept_values0, kept_gates0];
    let kept_values1 = view![
        raw1[size(f32) * (S.ROW * (S.PAGE * p + i) + S.AT + el)][t < n, _ < 1, el < S.WIDTH, p < pages, i < S.PAGE]
        live (0 <= slots[t]) where slots[t] <= S.PAGE * p + i && S.PAGE * p + i <= slots[t]
    ];
    let kept_gates1 = view![
        raw1[size(f32) * (S.ROW * (S.PAGE * p + i) + S.AT + S.WIDTH + el)][t < n, _ < 1, el < S.WIDTH, p < pages, i < S.PAGE]
        live (0 <= slots[t]) where slots[t] <= S.PAGE * p + i && S.PAGE * p + i <= slots[t]
    ];
    writes![at l: kept_values1, kept_gates1];
    let kept_values2 = view![
        raw2[size(f32) * (S.ROW * (S.PAGE * p + i) + S.AT + el)][t < n, _ < 1, el < S.WIDTH, p < pages, i < S.PAGE]
        live (0 <= slots[t]) where slots[t] <= S.PAGE * p + i && S.PAGE * p + i <= slots[t]
    ];
    let kept_gates2 = view![
        raw2[size(f32) * (S.ROW * (S.PAGE * p + i) + S.AT + S.WIDTH + el)][t < n, _ < 1, el < S.WIDTH, p < pages, i < S.PAGE]
        live (0 <= slots[t]) where slots[t] <= S.PAGE * p + i && S.PAGE * p + i <= slots[t]
    ];
    writes![at l: kept_values2, kept_gates2];
    let kept_values3 = view![
        raw3[size(f32) * (S.ROW * (S.PAGE * p + i) + S.AT + el)][t < n, _ < 1, el < S.WIDTH, p < pages, i < S.PAGE]
        live (0 <= slots[t]) where slots[t] <= S.PAGE * p + i && S.PAGE * p + i <= slots[t]
    ];
    let kept_gates3 = view![
        raw3[size(f32) * (S.ROW * (S.PAGE * p + i) + S.AT + S.WIDTH + el)][t < n, _ < 1, el < S.WIDTH, p < pages, i < S.PAGE]
        live (0 <= slots[t]) where slots[t] <= S.PAGE * p + i && S.PAGE * p + i <= slots[t]
    ];
    writes![at l: kept_values3, kept_gates3];
    let kept_values4 = view![
        raw4[size(f32) * (S.ROW * (S.PAGE * p + i) + S.AT + el)][t < n, _ < 1, el < S.WIDTH, p < pages, i < S.PAGE]
        live (0 <= slots[t]) where slots[t] <= S.PAGE * p + i && S.PAGE * p + i <= slots[t]
    ];
    let kept_gates4 = view![
        raw4[size(f32) * (S.ROW * (S.PAGE * p + i) + S.AT + S.WIDTH + el)][t < n, _ < 1, el < S.WIDTH, p < pages, i < S.PAGE]
        live (0 <= slots[t]) where slots[t] <= S.PAGE * p + i && S.PAGE * p + i <= slots[t]
    ];
    writes![at l: kept_values4, kept_gates4];
    let kept_values5 = view![
        raw5[size(f32) * (S.ROW * (S.PAGE * p + i) + S.AT + el)][t < n, _ < 1, el < S.WIDTH, p < pages, i < S.PAGE]
        live (0 <= slots[t]) where slots[t] <= S.PAGE * p + i && S.PAGE * p + i <= slots[t]
    ];
    let kept_gates5 = view![
        raw5[size(f32) * (S.ROW * (S.PAGE * p + i) + S.AT + S.WIDTH + el)][t < n, _ < 1, el < S.WIDTH, p < pages, i < S.PAGE]
        live (0 <= slots[t]) where slots[t] <= S.PAGE * p + i && S.PAGE * p + i <= slots[t]
    ];
    writes![at l: kept_values5, kept_gates5];
    let kept_values6 = view![
        raw6[size(f32) * (S.ROW * (S.PAGE * p + i) + S.AT + el)][t < n, _ < 1, el < S.WIDTH, p < pages, i < S.PAGE]
        live (0 <= slots[t]) where slots[t] <= S.PAGE * p + i && S.PAGE * p + i <= slots[t]
    ];
    let kept_gates6 = view![
        raw6[size(f32) * (S.ROW * (S.PAGE * p + i) + S.AT + S.WIDTH + el)][t < n, _ < 1, el < S.WIDTH, p < pages, i < S.PAGE]
        live (0 <= slots[t]) where slots[t] <= S.PAGE * p + i && S.PAGE * p + i <= slots[t]
    ];
    writes![at l: kept_values6, kept_gates6];
    let kept_values7 = view![
        raw7[size(f32) * (S.ROW * (S.PAGE * p + i) + S.AT + el)][t < n, _ < 1, el < S.WIDTH, p < pages, i < S.PAGE]
        live (0 <= slots[t]) where slots[t] <= S.PAGE * p + i && S.PAGE * p + i <= slots[t]
    ];
    let kept_gates7 = view![
        raw7[size(f32) * (S.ROW * (S.PAGE * p + i) + S.AT + S.WIDTH + el)][t < n, _ < 1, el < S.WIDTH, p < pages, i < S.PAGE]
        live (0 <= slots[t]) where slots[t] <= S.PAGE * p + i && S.PAGE * p + i <= slots[t]
    ];
    writes![at l: kept_values7, kept_gates7];
    let [pos] = ports![pos];
    let [values0, gates0, places0] = ports![values0, gates0, flat(places0, n)];
    let place0: [_; S.WIDTH] = op("coral/lookup-in-block", [BLOCK, S.WIDTH], [pos, places0]);
    let gated0: [_; S.WIDTH] = op("coral/add", [S.WIDTH, TERMS, code(f32)], [gates0, place0]);
    output![kept_values0] = store("coral/matmul", [1, S.WIDTH, HIDDEN, code(f32)], values0);
    output![kept_gates0] = store("coral/add", [S.WIDTH, TERMS, code(f32)], gated0);
    let [values1, gates1, places1] = ports![values1, gates1, flat(places1, n)];
    let place1: [_; S.WIDTH] = op("coral/lookup-in-block", [BLOCK, S.WIDTH], [pos, places1]);
    let gated1: [_; S.WIDTH] = op("coral/add", [S.WIDTH, TERMS, code(f32)], [gates1, place1]);
    output![kept_values1] = store("coral/matmul", [1, S.WIDTH, HIDDEN, code(f32)], values1);
    output![kept_gates1] = store("coral/add", [S.WIDTH, TERMS, code(f32)], gated1);
    let [values2, gates2, places2] = ports![values2, gates2, flat(places2, n)];
    let place2: [_; S.WIDTH] = op("coral/lookup-in-block", [BLOCK, S.WIDTH], [pos, places2]);
    let gated2: [_; S.WIDTH] = op("coral/add", [S.WIDTH, TERMS, code(f32)], [gates2, place2]);
    output![kept_values2] = store("coral/matmul", [1, S.WIDTH, HIDDEN, code(f32)], values2);
    output![kept_gates2] = store("coral/add", [S.WIDTH, TERMS, code(f32)], gated2);
    let [values3, gates3, places3] = ports![values3, gates3, flat(places3, n)];
    let place3: [_; S.WIDTH] = op("coral/lookup-in-block", [BLOCK, S.WIDTH], [pos, places3]);
    let gated3: [_; S.WIDTH] = op("coral/add", [S.WIDTH, TERMS, code(f32)], [gates3, place3]);
    output![kept_values3] = store("coral/matmul", [1, S.WIDTH, HIDDEN, code(f32)], values3);
    output![kept_gates3] = store("coral/add", [S.WIDTH, TERMS, code(f32)], gated3);
    let [values4, gates4, places4] = ports![values4, gates4, flat(places4, n)];
    let place4: [_; S.WIDTH] = op("coral/lookup-in-block", [BLOCK, S.WIDTH], [pos, places4]);
    let gated4: [_; S.WIDTH] = op("coral/add", [S.WIDTH, TERMS, code(f32)], [gates4, place4]);
    output![kept_values4] = store("coral/matmul", [1, S.WIDTH, HIDDEN, code(f32)], values4);
    output![kept_gates4] = store("coral/add", [S.WIDTH, TERMS, code(f32)], gated4);
    let [values5, gates5, places5] = ports![values5, gates5, flat(places5, n)];
    let place5: [_; S.WIDTH] = op("coral/lookup-in-block", [BLOCK, S.WIDTH], [pos, places5]);
    let gated5: [_; S.WIDTH] = op("coral/add", [S.WIDTH, TERMS, code(f32)], [gates5, place5]);
    output![kept_values5] = store("coral/matmul", [1, S.WIDTH, HIDDEN, code(f32)], values5);
    output![kept_gates5] = store("coral/add", [S.WIDTH, TERMS, code(f32)], gated5);
    let [values6, gates6, places6] = ports![values6, gates6, flat(places6, n)];
    let place6: [_; S.WIDTH] = op("coral/lookup-in-block", [BLOCK, S.WIDTH], [pos, places6]);
    let gated6: [_; S.WIDTH] = op("coral/add", [S.WIDTH, TERMS, code(f32)], [gates6, place6]);
    output![kept_values6] = store("coral/matmul", [1, S.WIDTH, HIDDEN, code(f32)], values6);
    output![kept_gates6] = store("coral/add", [S.WIDTH, TERMS, code(f32)], gated6);
    let [values7, gates7, places7] = ports![values7, gates7, flat(places7, n)];
    let place7: [_; S.WIDTH] = op("coral/lookup-in-block", [BLOCK, S.WIDTH], [pos, places7]);
    let gated7: [_; S.WIDTH] = op("coral/add", [S.WIDTH, TERMS, code(f32)], [gates7, place7]);
    output![kept_values7] = store("coral/matmul", [1, S.WIDTH, HIDDEN, code(f32)], values7);
    output![kept_gates7] = store("coral/add", [S.WIDTH, TERMS, code(f32)], gated7);
}

/// [`raw_rows`] of two compressors at once, the attention's and its index's: a position has one row
/// in one array, the first one's values and gates and then the second one's.
///
/// **An entry here is made of two blocks**, so a rank's numbers of a row are an eighth of those for
/// the earlier block and then an eighth of those for the row's own, one run after the other. So are
/// its rows of the matrices and its columns of the tables of places.
///
/// The numbers behind the second one's gates, up to the next row, are written as zeros and nobody
/// reads them, so a text stores a whole row and fetches none of it first.
#[part]
pub fn raw_rows_of_two<
    const S: CompressorRows,
    const T: CompressorRows,
    const BLOCK: usize,
    const HIDDEN: usize,
    const TERMS: usize,
    const RANKS: usize,
    n: Live<ROWS>,
    s: Live<REQS>,
    pages: Live<PAGES, 1>,
    held: Param,
>(
    l: Launch,
    values0: In![f32; n, S.WIDTH],
    values1: In![f32; n, S.WIDTH],
    values2: In![f32; n, S.WIDTH],
    values3: In![f32; n, S.WIDTH],
    values4: In![f32; n, S.WIDTH],
    values5: In![f32; n, S.WIDTH],
    values6: In![f32; n, S.WIDTH],
    values7: In![f32; n, S.WIDTH],
    gates0: In![f32; n, S.WIDTH],
    gates1: In![f32; n, S.WIDTH],
    gates2: In![f32; n, S.WIDTH],
    gates3: In![f32; n, S.WIDTH],
    gates4: In![f32; n, S.WIDTH],
    gates5: In![f32; n, S.WIDTH],
    gates6: In![f32; n, S.WIDTH],
    gates7: In![f32; n, S.WIDTH],
    values_2_0: In![f32; n, T.WIDTH],
    values_2_1: In![f32; n, T.WIDTH],
    values_2_2: In![f32; n, T.WIDTH],
    values_2_3: In![f32; n, T.WIDTH],
    values_2_4: In![f32; n, T.WIDTH],
    values_2_5: In![f32; n, T.WIDTH],
    values_2_6: In![f32; n, T.WIDTH],
    values_2_7: In![f32; n, T.WIDTH],
    gates_2_0: In![f32; n, T.WIDTH],
    gates_2_1: In![f32; n, T.WIDTH],
    gates_2_2: In![f32; n, T.WIDTH],
    gates_2_3: In![f32; n, T.WIDTH],
    gates_2_4: In![f32; n, T.WIDTH],
    gates_2_5: In![f32; n, T.WIDTH],
    gates_2_6: In![f32; n, T.WIDTH],
    gates_2_7: In![f32; n, T.WIDTH],
    places0: In![f32; BLOCK, S.WIDTH],
    places1: In![f32; BLOCK, S.WIDTH],
    places2: In![f32; BLOCK, S.WIDTH],
    places3: In![f32; BLOCK, S.WIDTH],
    places4: In![f32; BLOCK, S.WIDTH],
    places5: In![f32; BLOCK, S.WIDTH],
    places6: In![f32; BLOCK, S.WIDTH],
    places7: In![f32; BLOCK, S.WIDTH],
    places_2_0: In![f32; BLOCK, T.WIDTH],
    places_2_1: In![f32; BLOCK, T.WIDTH],
    places_2_2: In![f32; BLOCK, T.WIDTH],
    places_2_3: In![f32; BLOCK, T.WIDTH],
    places_2_4: In![f32; BLOCK, T.WIDTH],
    places_2_5: In![f32; BLOCK, T.WIDTH],
    places_2_6: In![f32; BLOCK, T.WIDTH],
    places_2_7: In![f32; BLOCK, T.WIDTH],
    pos: In![i64; n],
    raw0: Pool![f32; pages],
    raw1: Pool![f32; pages],
    raw2: Pool![f32; pages],
    raw3: Pool![f32; pages],
    raw4: Pool![f32; pages],
    raw5: Pool![f32; pages],
    raw6: Pool![f32; pages],
    raw7: Pool![f32; pages],
    slots: In![i64; n],
    table: Table![i32; REQS of held <= S.MAX_SLOTS, S.TABLE_ROW],
    lens: Facts![i32; REQS],
    starts: Facts![i32; REQS + 1],
    first: Facts![i32; REQS],
) {
    checks![
        RANKS == 8,
        TERMS == 2,
        S.AT + 2 * S.WIDTH <= S.ROW,
        T.AT + 2 * T.WIDTH <= T.ROW,
        T.ROW == S.ROW,
        T.PAGE == S.PAGE,
        S.AT + 2 * S.WIDTH <= T.AT,
        T.AT + 2 * T.WIDTH + 1 <= S.ROW
    ];
    items![n];
    requires![at l:
        forall |t < n| 0 <= pos[t],
        slid_slots::<{ S.PAGE }, { S.TABLE_ROW }, { S.MAX_LEN }, { S.MAX_SLOTS }, n, s, pages, held>(
            slots, table, lens, starts, first
        ),
    ];
    let kept_values0 = view![
        raw0[size(f32) * (S.ROW * (S.PAGE * p + i) + S.AT + el)][t < n, _ < 1, el < S.WIDTH, p < pages, i < S.PAGE]
        live (0 <= slots[t]) where slots[t] <= S.PAGE * p + i && S.PAGE * p + i <= slots[t]
    ];
    let kept_gates0 = view![
        raw0[size(f32) * (S.ROW * (S.PAGE * p + i) + S.AT + S.WIDTH + el)][t < n, _ < 1, el < S.WIDTH, p < pages, i < S.PAGE]
        live (0 <= slots[t]) where slots[t] <= S.PAGE * p + i && S.PAGE * p + i <= slots[t]
    ];
    let kept_values_2_0 = view![
        raw0[size(f32) * (S.ROW * (S.PAGE * p + i) + T.AT + el)][t < n, _ < 1, el < T.WIDTH, p < pages, i < S.PAGE]
        live (0 <= slots[t]) where slots[t] <= S.PAGE * p + i && S.PAGE * p + i <= slots[t]
    ];
    let kept_gates_2_0 = view![
        raw0[size(f32) * (S.ROW * (S.PAGE * p + i) + T.AT + T.WIDTH + el)][t < n, _ < 1, el < T.WIDTH, p < pages, i < S.PAGE]
        live (0 <= slots[t]) where slots[t] <= S.PAGE * p + i && S.PAGE * p + i <= slots[t]
    ];
    writes![at l: kept_values0, kept_gates0, kept_values_2_0, kept_gates_2_0,
        raw0[size(f32) * (S.ROW * (S.PAGE * p + i) + T.AT + 2 * T.WIDTH + el)]
            [t < n, _ < 1, el < S.ROW - T.AT - 2 * T.WIDTH, p < pages, i < S.PAGE]
            live (0 <= slots[t]) where slots[t] <= S.PAGE * p + i && S.PAGE * p + i <= slots[t],
    ];
    let kept_values1 = view![
        raw1[size(f32) * (S.ROW * (S.PAGE * p + i) + S.AT + el)][t < n, _ < 1, el < S.WIDTH, p < pages, i < S.PAGE]
        live (0 <= slots[t]) where slots[t] <= S.PAGE * p + i && S.PAGE * p + i <= slots[t]
    ];
    let kept_gates1 = view![
        raw1[size(f32) * (S.ROW * (S.PAGE * p + i) + S.AT + S.WIDTH + el)][t < n, _ < 1, el < S.WIDTH, p < pages, i < S.PAGE]
        live (0 <= slots[t]) where slots[t] <= S.PAGE * p + i && S.PAGE * p + i <= slots[t]
    ];
    let kept_values_2_1 = view![
        raw1[size(f32) * (S.ROW * (S.PAGE * p + i) + T.AT + el)][t < n, _ < 1, el < T.WIDTH, p < pages, i < S.PAGE]
        live (0 <= slots[t]) where slots[t] <= S.PAGE * p + i && S.PAGE * p + i <= slots[t]
    ];
    let kept_gates_2_1 = view![
        raw1[size(f32) * (S.ROW * (S.PAGE * p + i) + T.AT + T.WIDTH + el)][t < n, _ < 1, el < T.WIDTH, p < pages, i < S.PAGE]
        live (0 <= slots[t]) where slots[t] <= S.PAGE * p + i && S.PAGE * p + i <= slots[t]
    ];
    writes![at l: kept_values1, kept_gates1, kept_values_2_1, kept_gates_2_1,
        raw1[size(f32) * (S.ROW * (S.PAGE * p + i) + T.AT + 2 * T.WIDTH + el)]
            [t < n, _ < 1, el < S.ROW - T.AT - 2 * T.WIDTH, p < pages, i < S.PAGE]
            live (0 <= slots[t]) where slots[t] <= S.PAGE * p + i && S.PAGE * p + i <= slots[t],
    ];
    let kept_values2 = view![
        raw2[size(f32) * (S.ROW * (S.PAGE * p + i) + S.AT + el)][t < n, _ < 1, el < S.WIDTH, p < pages, i < S.PAGE]
        live (0 <= slots[t]) where slots[t] <= S.PAGE * p + i && S.PAGE * p + i <= slots[t]
    ];
    let kept_gates2 = view![
        raw2[size(f32) * (S.ROW * (S.PAGE * p + i) + S.AT + S.WIDTH + el)][t < n, _ < 1, el < S.WIDTH, p < pages, i < S.PAGE]
        live (0 <= slots[t]) where slots[t] <= S.PAGE * p + i && S.PAGE * p + i <= slots[t]
    ];
    let kept_values_2_2 = view![
        raw2[size(f32) * (S.ROW * (S.PAGE * p + i) + T.AT + el)][t < n, _ < 1, el < T.WIDTH, p < pages, i < S.PAGE]
        live (0 <= slots[t]) where slots[t] <= S.PAGE * p + i && S.PAGE * p + i <= slots[t]
    ];
    let kept_gates_2_2 = view![
        raw2[size(f32) * (S.ROW * (S.PAGE * p + i) + T.AT + T.WIDTH + el)][t < n, _ < 1, el < T.WIDTH, p < pages, i < S.PAGE]
        live (0 <= slots[t]) where slots[t] <= S.PAGE * p + i && S.PAGE * p + i <= slots[t]
    ];
    writes![at l: kept_values2, kept_gates2, kept_values_2_2, kept_gates_2_2,
        raw2[size(f32) * (S.ROW * (S.PAGE * p + i) + T.AT + 2 * T.WIDTH + el)]
            [t < n, _ < 1, el < S.ROW - T.AT - 2 * T.WIDTH, p < pages, i < S.PAGE]
            live (0 <= slots[t]) where slots[t] <= S.PAGE * p + i && S.PAGE * p + i <= slots[t],
    ];
    let kept_values3 = view![
        raw3[size(f32) * (S.ROW * (S.PAGE * p + i) + S.AT + el)][t < n, _ < 1, el < S.WIDTH, p < pages, i < S.PAGE]
        live (0 <= slots[t]) where slots[t] <= S.PAGE * p + i && S.PAGE * p + i <= slots[t]
    ];
    let kept_gates3 = view![
        raw3[size(f32) * (S.ROW * (S.PAGE * p + i) + S.AT + S.WIDTH + el)][t < n, _ < 1, el < S.WIDTH, p < pages, i < S.PAGE]
        live (0 <= slots[t]) where slots[t] <= S.PAGE * p + i && S.PAGE * p + i <= slots[t]
    ];
    let kept_values_2_3 = view![
        raw3[size(f32) * (S.ROW * (S.PAGE * p + i) + T.AT + el)][t < n, _ < 1, el < T.WIDTH, p < pages, i < S.PAGE]
        live (0 <= slots[t]) where slots[t] <= S.PAGE * p + i && S.PAGE * p + i <= slots[t]
    ];
    let kept_gates_2_3 = view![
        raw3[size(f32) * (S.ROW * (S.PAGE * p + i) + T.AT + T.WIDTH + el)][t < n, _ < 1, el < T.WIDTH, p < pages, i < S.PAGE]
        live (0 <= slots[t]) where slots[t] <= S.PAGE * p + i && S.PAGE * p + i <= slots[t]
    ];
    writes![at l: kept_values3, kept_gates3, kept_values_2_3, kept_gates_2_3,
        raw3[size(f32) * (S.ROW * (S.PAGE * p + i) + T.AT + 2 * T.WIDTH + el)]
            [t < n, _ < 1, el < S.ROW - T.AT - 2 * T.WIDTH, p < pages, i < S.PAGE]
            live (0 <= slots[t]) where slots[t] <= S.PAGE * p + i && S.PAGE * p + i <= slots[t],
    ];
    let kept_values4 = view![
        raw4[size(f32) * (S.ROW * (S.PAGE * p + i) + S.AT + el)][t < n, _ < 1, el < S.WIDTH, p < pages, i < S.PAGE]
        live (0 <= slots[t]) where slots[t] <= S.PAGE * p + i && S.PAGE * p + i <= slots[t]
    ];
    let kept_gates4 = view![
        raw4[size(f32) * (S.ROW * (S.PAGE * p + i) + S.AT + S.WIDTH + el)][t < n, _ < 1, el < S.WIDTH, p < pages, i < S.PAGE]
        live (0 <= slots[t]) where slots[t] <= S.PAGE * p + i && S.PAGE * p + i <= slots[t]
    ];
    let kept_values_2_4 = view![
        raw4[size(f32) * (S.ROW * (S.PAGE * p + i) + T.AT + el)][t < n, _ < 1, el < T.WIDTH, p < pages, i < S.PAGE]
        live (0 <= slots[t]) where slots[t] <= S.PAGE * p + i && S.PAGE * p + i <= slots[t]
    ];
    let kept_gates_2_4 = view![
        raw4[size(f32) * (S.ROW * (S.PAGE * p + i) + T.AT + T.WIDTH + el)][t < n, _ < 1, el < T.WIDTH, p < pages, i < S.PAGE]
        live (0 <= slots[t]) where slots[t] <= S.PAGE * p + i && S.PAGE * p + i <= slots[t]
    ];
    writes![at l: kept_values4, kept_gates4, kept_values_2_4, kept_gates_2_4,
        raw4[size(f32) * (S.ROW * (S.PAGE * p + i) + T.AT + 2 * T.WIDTH + el)]
            [t < n, _ < 1, el < S.ROW - T.AT - 2 * T.WIDTH, p < pages, i < S.PAGE]
            live (0 <= slots[t]) where slots[t] <= S.PAGE * p + i && S.PAGE * p + i <= slots[t],
    ];
    let kept_values5 = view![
        raw5[size(f32) * (S.ROW * (S.PAGE * p + i) + S.AT + el)][t < n, _ < 1, el < S.WIDTH, p < pages, i < S.PAGE]
        live (0 <= slots[t]) where slots[t] <= S.PAGE * p + i && S.PAGE * p + i <= slots[t]
    ];
    let kept_gates5 = view![
        raw5[size(f32) * (S.ROW * (S.PAGE * p + i) + S.AT + S.WIDTH + el)][t < n, _ < 1, el < S.WIDTH, p < pages, i < S.PAGE]
        live (0 <= slots[t]) where slots[t] <= S.PAGE * p + i && S.PAGE * p + i <= slots[t]
    ];
    let kept_values_2_5 = view![
        raw5[size(f32) * (S.ROW * (S.PAGE * p + i) + T.AT + el)][t < n, _ < 1, el < T.WIDTH, p < pages, i < S.PAGE]
        live (0 <= slots[t]) where slots[t] <= S.PAGE * p + i && S.PAGE * p + i <= slots[t]
    ];
    let kept_gates_2_5 = view![
        raw5[size(f32) * (S.ROW * (S.PAGE * p + i) + T.AT + T.WIDTH + el)][t < n, _ < 1, el < T.WIDTH, p < pages, i < S.PAGE]
        live (0 <= slots[t]) where slots[t] <= S.PAGE * p + i && S.PAGE * p + i <= slots[t]
    ];
    writes![at l: kept_values5, kept_gates5, kept_values_2_5, kept_gates_2_5,
        raw5[size(f32) * (S.ROW * (S.PAGE * p + i) + T.AT + 2 * T.WIDTH + el)]
            [t < n, _ < 1, el < S.ROW - T.AT - 2 * T.WIDTH, p < pages, i < S.PAGE]
            live (0 <= slots[t]) where slots[t] <= S.PAGE * p + i && S.PAGE * p + i <= slots[t],
    ];
    let kept_values6 = view![
        raw6[size(f32) * (S.ROW * (S.PAGE * p + i) + S.AT + el)][t < n, _ < 1, el < S.WIDTH, p < pages, i < S.PAGE]
        live (0 <= slots[t]) where slots[t] <= S.PAGE * p + i && S.PAGE * p + i <= slots[t]
    ];
    let kept_gates6 = view![
        raw6[size(f32) * (S.ROW * (S.PAGE * p + i) + S.AT + S.WIDTH + el)][t < n, _ < 1, el < S.WIDTH, p < pages, i < S.PAGE]
        live (0 <= slots[t]) where slots[t] <= S.PAGE * p + i && S.PAGE * p + i <= slots[t]
    ];
    let kept_values_2_6 = view![
        raw6[size(f32) * (S.ROW * (S.PAGE * p + i) + T.AT + el)][t < n, _ < 1, el < T.WIDTH, p < pages, i < S.PAGE]
        live (0 <= slots[t]) where slots[t] <= S.PAGE * p + i && S.PAGE * p + i <= slots[t]
    ];
    let kept_gates_2_6 = view![
        raw6[size(f32) * (S.ROW * (S.PAGE * p + i) + T.AT + T.WIDTH + el)][t < n, _ < 1, el < T.WIDTH, p < pages, i < S.PAGE]
        live (0 <= slots[t]) where slots[t] <= S.PAGE * p + i && S.PAGE * p + i <= slots[t]
    ];
    writes![at l: kept_values6, kept_gates6, kept_values_2_6, kept_gates_2_6,
        raw6[size(f32) * (S.ROW * (S.PAGE * p + i) + T.AT + 2 * T.WIDTH + el)]
            [t < n, _ < 1, el < S.ROW - T.AT - 2 * T.WIDTH, p < pages, i < S.PAGE]
            live (0 <= slots[t]) where slots[t] <= S.PAGE * p + i && S.PAGE * p + i <= slots[t],
    ];
    let kept_values7 = view![
        raw7[size(f32) * (S.ROW * (S.PAGE * p + i) + S.AT + el)][t < n, _ < 1, el < S.WIDTH, p < pages, i < S.PAGE]
        live (0 <= slots[t]) where slots[t] <= S.PAGE * p + i && S.PAGE * p + i <= slots[t]
    ];
    let kept_gates7 = view![
        raw7[size(f32) * (S.ROW * (S.PAGE * p + i) + S.AT + S.WIDTH + el)][t < n, _ < 1, el < S.WIDTH, p < pages, i < S.PAGE]
        live (0 <= slots[t]) where slots[t] <= S.PAGE * p + i && S.PAGE * p + i <= slots[t]
    ];
    let kept_values_2_7 = view![
        raw7[size(f32) * (S.ROW * (S.PAGE * p + i) + T.AT + el)][t < n, _ < 1, el < T.WIDTH, p < pages, i < S.PAGE]
        live (0 <= slots[t]) where slots[t] <= S.PAGE * p + i && S.PAGE * p + i <= slots[t]
    ];
    let kept_gates_2_7 = view![
        raw7[size(f32) * (S.ROW * (S.PAGE * p + i) + T.AT + T.WIDTH + el)][t < n, _ < 1, el < T.WIDTH, p < pages, i < S.PAGE]
        live (0 <= slots[t]) where slots[t] <= S.PAGE * p + i && S.PAGE * p + i <= slots[t]
    ];
    writes![at l: kept_values7, kept_gates7, kept_values_2_7, kept_gates_2_7,
        raw7[size(f32) * (S.ROW * (S.PAGE * p + i) + T.AT + 2 * T.WIDTH + el)]
            [t < n, _ < 1, el < S.ROW - T.AT - 2 * T.WIDTH, p < pages, i < S.PAGE]
            live (0 <= slots[t]) where slots[t] <= S.PAGE * p + i && S.PAGE * p + i <= slots[t],
    ];
    let [pos] = ports![pos];
    let [values0, gates0, places0] = ports![values0, gates0, flat(places0, n)];
    let place0: [_; S.WIDTH] = op("coral/lookup-in-block", [BLOCK, S.WIDTH], [pos, places0]);
    let gated0: [_; S.WIDTH] = op("coral/add", [S.WIDTH, TERMS, code(f32)], [gates0, place0]);
    output![kept_values0] = store("coral/matmul", [1, S.WIDTH, HIDDEN, code(f32)], values0);
    output![kept_gates0] = store("coral/add", [S.WIDTH, TERMS, code(f32)], gated0);
    let [values_2_0, gates_2_0, places_2_0] = ports![values_2_0, gates_2_0, flat(places_2_0, n)];
    let place_2_0: [_; T.WIDTH] = op("coral/lookup-in-block", [BLOCK, T.WIDTH], [pos, places_2_0]);
    let gated_2_0: [_; T.WIDTH] = op(
        "coral/add",
        [T.WIDTH, TERMS, code(f32)],
        [gates_2_0, place_2_0],
    );
    output![kept_values_2_0] = store("coral/matmul", [1, T.WIDTH, HIDDEN, code(f32)], values_2_0);
    output![kept_gates_2_0] = store("coral/add", [T.WIDTH, TERMS, code(f32)], gated_2_0);
    let [values1, gates1, places1] = ports![values1, gates1, flat(places1, n)];
    let place1: [_; S.WIDTH] = op("coral/lookup-in-block", [BLOCK, S.WIDTH], [pos, places1]);
    let gated1: [_; S.WIDTH] = op("coral/add", [S.WIDTH, TERMS, code(f32)], [gates1, place1]);
    output![kept_values1] = store("coral/matmul", [1, S.WIDTH, HIDDEN, code(f32)], values1);
    output![kept_gates1] = store("coral/add", [S.WIDTH, TERMS, code(f32)], gated1);
    let [values_2_1, gates_2_1, places_2_1] = ports![values_2_1, gates_2_1, flat(places_2_1, n)];
    let place_2_1: [_; T.WIDTH] = op("coral/lookup-in-block", [BLOCK, T.WIDTH], [pos, places_2_1]);
    let gated_2_1: [_; T.WIDTH] = op(
        "coral/add",
        [T.WIDTH, TERMS, code(f32)],
        [gates_2_1, place_2_1],
    );
    output![kept_values_2_1] = store("coral/matmul", [1, T.WIDTH, HIDDEN, code(f32)], values_2_1);
    output![kept_gates_2_1] = store("coral/add", [T.WIDTH, TERMS, code(f32)], gated_2_1);
    let [values2, gates2, places2] = ports![values2, gates2, flat(places2, n)];
    let place2: [_; S.WIDTH] = op("coral/lookup-in-block", [BLOCK, S.WIDTH], [pos, places2]);
    let gated2: [_; S.WIDTH] = op("coral/add", [S.WIDTH, TERMS, code(f32)], [gates2, place2]);
    output![kept_values2] = store("coral/matmul", [1, S.WIDTH, HIDDEN, code(f32)], values2);
    output![kept_gates2] = store("coral/add", [S.WIDTH, TERMS, code(f32)], gated2);
    let [values_2_2, gates_2_2, places_2_2] = ports![values_2_2, gates_2_2, flat(places_2_2, n)];
    let place_2_2: [_; T.WIDTH] = op("coral/lookup-in-block", [BLOCK, T.WIDTH], [pos, places_2_2]);
    let gated_2_2: [_; T.WIDTH] = op(
        "coral/add",
        [T.WIDTH, TERMS, code(f32)],
        [gates_2_2, place_2_2],
    );
    output![kept_values_2_2] = store("coral/matmul", [1, T.WIDTH, HIDDEN, code(f32)], values_2_2);
    output![kept_gates_2_2] = store("coral/add", [T.WIDTH, TERMS, code(f32)], gated_2_2);
    let [values3, gates3, places3] = ports![values3, gates3, flat(places3, n)];
    let place3: [_; S.WIDTH] = op("coral/lookup-in-block", [BLOCK, S.WIDTH], [pos, places3]);
    let gated3: [_; S.WIDTH] = op("coral/add", [S.WIDTH, TERMS, code(f32)], [gates3, place3]);
    output![kept_values3] = store("coral/matmul", [1, S.WIDTH, HIDDEN, code(f32)], values3);
    output![kept_gates3] = store("coral/add", [S.WIDTH, TERMS, code(f32)], gated3);
    let [values_2_3, gates_2_3, places_2_3] = ports![values_2_3, gates_2_3, flat(places_2_3, n)];
    let place_2_3: [_; T.WIDTH] = op("coral/lookup-in-block", [BLOCK, T.WIDTH], [pos, places_2_3]);
    let gated_2_3: [_; T.WIDTH] = op(
        "coral/add",
        [T.WIDTH, TERMS, code(f32)],
        [gates_2_3, place_2_3],
    );
    output![kept_values_2_3] = store("coral/matmul", [1, T.WIDTH, HIDDEN, code(f32)], values_2_3);
    output![kept_gates_2_3] = store("coral/add", [T.WIDTH, TERMS, code(f32)], gated_2_3);
    let [values4, gates4, places4] = ports![values4, gates4, flat(places4, n)];
    let place4: [_; S.WIDTH] = op("coral/lookup-in-block", [BLOCK, S.WIDTH], [pos, places4]);
    let gated4: [_; S.WIDTH] = op("coral/add", [S.WIDTH, TERMS, code(f32)], [gates4, place4]);
    output![kept_values4] = store("coral/matmul", [1, S.WIDTH, HIDDEN, code(f32)], values4);
    output![kept_gates4] = store("coral/add", [S.WIDTH, TERMS, code(f32)], gated4);
    let [values_2_4, gates_2_4, places_2_4] = ports![values_2_4, gates_2_4, flat(places_2_4, n)];
    let place_2_4: [_; T.WIDTH] = op("coral/lookup-in-block", [BLOCK, T.WIDTH], [pos, places_2_4]);
    let gated_2_4: [_; T.WIDTH] = op(
        "coral/add",
        [T.WIDTH, TERMS, code(f32)],
        [gates_2_4, place_2_4],
    );
    output![kept_values_2_4] = store("coral/matmul", [1, T.WIDTH, HIDDEN, code(f32)], values_2_4);
    output![kept_gates_2_4] = store("coral/add", [T.WIDTH, TERMS, code(f32)], gated_2_4);
    let [values5, gates5, places5] = ports![values5, gates5, flat(places5, n)];
    let place5: [_; S.WIDTH] = op("coral/lookup-in-block", [BLOCK, S.WIDTH], [pos, places5]);
    let gated5: [_; S.WIDTH] = op("coral/add", [S.WIDTH, TERMS, code(f32)], [gates5, place5]);
    output![kept_values5] = store("coral/matmul", [1, S.WIDTH, HIDDEN, code(f32)], values5);
    output![kept_gates5] = store("coral/add", [S.WIDTH, TERMS, code(f32)], gated5);
    let [values_2_5, gates_2_5, places_2_5] = ports![values_2_5, gates_2_5, flat(places_2_5, n)];
    let place_2_5: [_; T.WIDTH] = op("coral/lookup-in-block", [BLOCK, T.WIDTH], [pos, places_2_5]);
    let gated_2_5: [_; T.WIDTH] = op(
        "coral/add",
        [T.WIDTH, TERMS, code(f32)],
        [gates_2_5, place_2_5],
    );
    output![kept_values_2_5] = store("coral/matmul", [1, T.WIDTH, HIDDEN, code(f32)], values_2_5);
    output![kept_gates_2_5] = store("coral/add", [T.WIDTH, TERMS, code(f32)], gated_2_5);
    let [values6, gates6, places6] = ports![values6, gates6, flat(places6, n)];
    let place6: [_; S.WIDTH] = op("coral/lookup-in-block", [BLOCK, S.WIDTH], [pos, places6]);
    let gated6: [_; S.WIDTH] = op("coral/add", [S.WIDTH, TERMS, code(f32)], [gates6, place6]);
    output![kept_values6] = store("coral/matmul", [1, S.WIDTH, HIDDEN, code(f32)], values6);
    output![kept_gates6] = store("coral/add", [S.WIDTH, TERMS, code(f32)], gated6);
    let [values_2_6, gates_2_6, places_2_6] = ports![values_2_6, gates_2_6, flat(places_2_6, n)];
    let place_2_6: [_; T.WIDTH] = op("coral/lookup-in-block", [BLOCK, T.WIDTH], [pos, places_2_6]);
    let gated_2_6: [_; T.WIDTH] = op(
        "coral/add",
        [T.WIDTH, TERMS, code(f32)],
        [gates_2_6, place_2_6],
    );
    output![kept_values_2_6] = store("coral/matmul", [1, T.WIDTH, HIDDEN, code(f32)], values_2_6);
    output![kept_gates_2_6] = store("coral/add", [T.WIDTH, TERMS, code(f32)], gated_2_6);
    let [values7, gates7, places7] = ports![values7, gates7, flat(places7, n)];
    let place7: [_; S.WIDTH] = op("coral/lookup-in-block", [BLOCK, S.WIDTH], [pos, places7]);
    let gated7: [_; S.WIDTH] = op("coral/add", [S.WIDTH, TERMS, code(f32)], [gates7, place7]);
    output![kept_values7] = store("coral/matmul", [1, S.WIDTH, HIDDEN, code(f32)], values7);
    output![kept_gates7] = store("coral/add", [S.WIDTH, TERMS, code(f32)], gated7);
    let [values_2_7, gates_2_7, places_2_7] = ports![values_2_7, gates_2_7, flat(places_2_7, n)];
    let place_2_7: [_; T.WIDTH] = op("coral/lookup-in-block", [BLOCK, T.WIDTH], [pos, places_2_7]);
    let gated_2_7: [_; T.WIDTH] = op(
        "coral/add",
        [T.WIDTH, TERMS, code(f32)],
        [gates_2_7, place_2_7],
    );
    output![kept_values_2_7] = store("coral/matmul", [1, T.WIDTH, HIDDEN, code(f32)], values_2_7);
    output![kept_gates_2_7] = store("coral/add", [T.WIDTH, TERMS, code(f32)], gated_2_7);
}
