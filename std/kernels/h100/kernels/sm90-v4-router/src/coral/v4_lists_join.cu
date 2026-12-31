// Eight layers' lists of experts in one buffer, layer behind layer (own; sm_90 library entry v4_lists_join_i32). When each card chooses DeepSeek-V4-Flash's experts itself, the cards' lists are compared at
// the end of a step. A step keeps each layer's list in a buffer of its own, and one gather over the cards takes one buffer. This kernel is this project's and not vLLM's, whose cards never compare what they chose.
//   joined[l * numbers + i] = list l [i]   for l < 8, i < numbers, where list l is not null; of a null list nothing is read and nothing is written
// It forms no address from a number that it reads. Grid (ceil(numbers / 32)), block 256: 32 threads a list.

extern "C" __global__ void __launch_bounds__(256)
    coral_v4_lists_join(const int* __restrict__ list0, const int* __restrict__ list1, const int* __restrict__ list2, const int* __restrict__ list3, const int* __restrict__ list4, const int* __restrict__ list5,
                        const int* __restrict__ list6, const int* __restrict__ list7, int* __restrict__ joined, int numbers) {
    const int l = threadIdx.x / 32, i = blockIdx.x * 32 + threadIdx.x % 32;
    if (i >= numbers) return;
    const int* from = nullptr;
    switch (l) {
        case 0: from = list0; break;
        case 1: from = list1; break;
        case 2: from = list2; break;
        case 3: from = list3; break;
        case 4: from = list4; break;
        case 5: from = list5; break;
        case 6: from = list6; break;
        default: from = list7;
    }
    if (!from) return;
    joined[l * numbers + i] = from[i];
}
