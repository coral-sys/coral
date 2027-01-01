"""The sizes of attention over pages of latents that are dealt to the chips. A new size is one more line of `SIZES`."""
import dataclasses
import functools

from kernels.latent.pins import CHIP, GAIN, Size
from kernels.latent_part import kernel
from kernels.latent_part.steps import steps
from tpubuild.lower import Kernel

__all__ = ["CHIP", "SIZES", "Part", "asked_for", "kernels"]


@dataclasses.dataclass(frozen=True)
class Part(Size):
    """One chip's: `H` are all heads, `P` the pages of all chips together."""

    chips: int = 8

    @property
    def name(self) -> str:
        return super().name.replace("_bf16_", f"x{self.chips}_bf16_")

    def call(self, **blocks):
        return functools.partial(kernel.attend_latent_part, **self.meaning, **(dict(running=self.running, prompts=self.prompts) | blocks))

    def shapes(self):
        return kernel.shapes(**self.sizes, chips=self.chips)


#: blocks (rows of queries, pages) at once, by `times.py` on the chip, for the steps of so many rows. At 20,000 positions a request (1, 2) is 3 % slower than (1, 4), at 1,000 to 7,000 it is quicker by 8 to 18 %: small
#: steps have few writers with long texts, and those of 128 and 256 rows many with short ones
RUNNING = {128: (1, 2), 256: (1, 2)}
PROMPTS = {256: (64, 2), 512: (64, 2), 1024: (64, 2), 2048: (64, 2)}

SIZES = [
    # DeepSeek-V2-Lite on 8 chips, all 16 heads on each. A step has a row at least of each request that it names, so a small one names no more than its rows.
    # The large ones have lists for 32 requests too: a step that reads prompts beside few that write names no more
    Part("v6e", H=16, N=128, E=64, L=512, V=128, C=256, R=rows, Q=requests, M=512, P=20480, gain=GAIN, running=RUNNING.get(rows, (1, 4)), prompts=PROMPTS.get(rows, (32, 4)))
    for rows, requests in ((32, 32), (64, 64), (128, 128), (256, 256), (512, 256), (2048, 256), (1024, 256), (512, 32), (1024, 32), (2048, 32))
]


def asked_for(parser) -> list[Part]:
    """The sizes that a command line asks for: all, or those of some rows and requests."""
    parser.add_argument("--rows", type=int, action="append", help="only the steps of so many rows; may be given more than once")
    parser.add_argument("--requests", type=int, action="append", help="only the steps with lists for so many requests; may be given more than once")
    args = parser.parse_args()
    return [s for s in SIZES if (args.rows is None or s.R in args.rows) and (args.requests is None or s.Q in args.requests)]


def kernels() -> list[Kernel]:
    return [Kernel("attend_latent_part", f"attend_latent_part_{s.name}", s.generation, s.call(), s.shapes(), {"gain": s.gain}, served=True, steps=functools.partial(steps, s)) for s in SIZES]
