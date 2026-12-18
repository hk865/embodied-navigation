"""固定每个截面的噪声和选点，检查局部线性化作用范围。"""

import numpy as np
from evaluate import evaluate, run
from stimulus import snapshot, synthetic


def trials(inputs):
    for amplitude in (.25, .5, 1., 2.):
        for scene in ("rich", "periodic"):
            for i in range(64):
                seed = 72410+i
                s = synthetic(scene, np.random.default_rng(seed), amplitude)
                yield from evaluate(f"{scene}_{amplitude}", seed, s)
        for path in sorted(inputs.glob("*.npz")):
            scene, i = path.stem.split("_")
            seed = int(i)+11301
            s = snapshot(path, np.random.default_rng(seed), amplitude)
            yield from evaluate(f"{scene}_{amplitude}", seed, s)


if __name__ == "__main__":
    run(trials, __doc__)
