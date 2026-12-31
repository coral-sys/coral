# pairs

## Role

A program for one H100: does a kernel leave the same bytes when another one of the same step runs beside it? A captured graph of two lines lets two launches run at once that no wait of the plan orders. The launches are those of one card of four in steps of DeepSeek-V4 with one layer of each kind, written down on the pretend driver by
`tests/fake-driver/tests/record_h100_deepseek4`. The numbers are made up, so no weights are needed.

What it compares, what each round does, what is planted and what it cannot say stand at the head of `pairs.py`.

## Trust

Outside the claim, and nothing depends on it: evidence for the trust assumption `kernel-contracts` where two launches of a card run at once, and for `graph-edges` where a graph forks and joins.

## Entry points

- `pairs.py`: the program, plain Python and the CUDA driver. `python3 -I pairs.py OUT [--minutes 4.5] [--card 0] [--lt <libcublasLt.so.13>]`. The last line is its verdict: RIGHT 0, WRONG 1, REFUSED 2, PART 3.
- `helper.cu`: four small kernels of its own, for made-up numbers and for comparing. No server loads them.
- `stand_in.c`: a stand-in for the driver, so that the whole program is walked without a card: `--stand-in ./stand_in.so`. It runs no kernel, so a verdict on it says nothing of a kernel.
- `pack.py`: makes the folder that goes to a machine with a card.

On a machine: one H100 with nothing on it, Python 3.8 or later with no package, and the pinned `libcublasLt.so.13` for the products. The packed folder's sums are checked at the start. Some 10 GB of the card hold the step and up to
12 GB what is compared; the program itself takes 2 GB of the host's memory.

```
python3 -I pairs.py OUT --lt <folder>/libcublasLt.so.13
```

Walked without a card: `python3 -I pairs.py OUT --stand-in ./stand_in.so --lt ./stand_in.so`; its verdict begins with REHEARSED. With `--plant pair` it has to be WRONG.

## Limits

The two that run at once are always a pair: three at once, or a longer overlap than one launch each, is not asked. The sums over the cards are not made. What a launch touches is what its contract says.
