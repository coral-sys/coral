"""The sizes of attention over pages of latents. A new size is one more line of `SIZES`."""
import dataclasses
import fractions
import functools

from kernels.latent import kernel
from kernels.latent.steps import steps
from tpubuild.lower import Kernel


@dataclasses.dataclass(frozen=True)
class Size:
    """One chip's."""

    generation: str
    H: int  # heads
    N: int  # numbers of a head's query and key without position
    E: int  # those with position
    L: int  # numbers of a latent
    V: int  # numbers of a head's value
    C: int  # positions of a page
    R: int  # rows of the step
    Q: int  # requests
    M: int  # pages of a request
    P: int  # pages of the pool
    gain: fractions.Fraction
    running: kernel.Blocks
    prompts: kernel.Blocks

    @property
    def name(self) -> str:
        return f"h{self.H}n{self.N}e{self.E}l{self.L}v{self.V}_c{self.C}r{self.R}q{self.Q}m{self.M}p{self.P}_bf16_{self.generation}"

    @property
    def sizes(self) -> dict[str, int]:
        return {n: getattr(self, n) for n in "HNELVCRQMP"}

    @property
    def meaning(self) -> dict:
        """What the kernel and its twin take beside their arguments."""
        return dict(nope=self.N, gain=float(self.gain))

    def shapes(self):
        return kernel.shapes(**self.sizes)

    def call(self, **blocks):
        return functools.partial(kernel.attend_latent_read, **self.meaning, **(dict(running=self.running, prompts=self.prompts) | blocks))


#: DeepSeek-V2-Lite's gain of the scores, the very number that `coral/std/models/deepseek2/src/config.rs` reads out of its `config.json`
GAIN = fractions.Fraction(1_419_538_855_528_081, 1 << 50)

#: how the chip of these sizes names itself
CHIP = "TPU v6 lite"

SIZES = [
    # DeepSeek-V2-Lite, cut over 8 chips: 2 of the 16 heads. A request may have 131,072 positions
    Size("v6e", H=2, N=128, E=64, L=512, V=128, C=128, R=rows, Q=32, M=1024, P=5120, gain=GAIN, running=(1, 8), prompts=prompts)
    for rows, prompts in ((32, (16, 8)), (512, (128, 8)))
]


def kernels() -> list[Kernel]:
    return [
        Kernel("attend_latent_read", f"attend_latent_read_{s.name}", s.generation, s.call(), s.shapes(), {"gain": s.gain}, served=True, steps=functools.partial(steps, s))
        for s in SIZES
    ]
