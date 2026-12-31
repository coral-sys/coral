// Where the unpacked entries of each request begin, for DeepSeek-V4-Flash's attention over the entries that an index chose, in a step of prompts (own; sm_90 library entry v4_unpacked_from_i32). vLLM has none: it unpacks every entry of a text.
//
// Row t of request r, starts[r] <= t < starts[r + 1], reads `columns` entries at the most of the closed[t] that its request has there. So a request needs no more than the smaller of two numbers: all that its last row has, or `columns` for each of
// its rows. A long prompt takes the first, a word of an answer behind a long text the second. Together no step needs more than `columns` a row, however long its texts are.
//
// Attention may go over the step in `pieces` of `piece` rows, each unpacking its own entries over those of the one before, so that there need be room for one piece alone: `places`. Piece p has a row of requests + 1 words in `from`:
//   from[p][r]          the first place of request r where all its entries are unpacked, in their own order
//                       -1 - that place where each row that r has in the piece has `columns` places of its own, in the order of its choice
//   from[p][requests]   how many places are unpacked for the piece
// Where the whole step has room at once, piece 0 unpacks it and the others nothing: they say the places of the same entries, and from[p][requests] is 0. A request without a row has no place. Grid 1, block 1.

extern "C" __global__ void __launch_bounds__(1)
    coral_v4_unpacked_from(const int* __restrict__ starts, const int* __restrict__ closed, int* __restrict__ from, int requests, int columns, int piece, int pieces, int places) {
    // What request r needs for its rows from `lo` to `hi`, and whether all its entries are the fewer.
    const auto needs = [&](int lo, int hi, bool& all) {
        const int own = hi > lo ? closed[hi - 1] : 0, each = hi > lo ? (hi - lo) * columns : 0;
        all = own <= each;
        return all ? own : each;
    };
    bool all;
    long long step = 0;
    for (int r = 0; r < requests; r++) step += needs(starts[r], starts[r + 1], all);
    const bool at_once = step <= places;
    for (int p = 0; p < pieces; p++, from += requests + 1) {
        const int first = p * piece, behind = first + piece;
        int taken = 0;
        for (int r = 0; r < requests; r++) {
            const int begin = starts[r], end = starts[r + 1], lo = begin > first ? begin : first, hi = end < behind ? end : behind;
            const int n = at_once ? needs(begin, end, all) : needs(lo, hi, all);
            // The places of a request's rows before this piece stand in front of its own there.
            const int before = at_once && hi > lo ? (lo - begin) * columns : 0;
            from[r] = all ? taken : -1 - taken - before;
            taken += n;
        }
        from[requests] = at_once && p ? 0 : taken;
    }
}
