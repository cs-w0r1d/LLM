"""RAE 解码器的噪声增强消融，比较干净输入和偏移输入的重建误差。"""

import numpy as np


def main():
    rng = np.random.default_rng(910)
    n = 32768
    scales = np.array([1.0, 0.5, 0.2, 0.1])
    tau = 0.4
    clean = rng.normal(size=(n, len(scales)))
    latent = clean * scales
    perturbation = rng.normal(size=latent.shape)
    test = rng.normal(size=clean.shape)
    z = test * scales
    noisy_z = z + 0.2 * rng.normal(size=z.shape)
    settings = [
        ("干净", np.zeros((n, 1)), 0.0),
        ("均匀", rng.uniform(0, tau, (n, 1)), tau**2 / 3),
        ("半正态", np.abs(rng.normal(0, tau, (n, 1))), tau**2),
    ]
    print("增强分布、噪声二阶矩、最弱维度增益、干净 MSE、带噪 MSE")
    scores = []
    for name, amplitude, variance in settings:
        corrupted = latent + amplitude * perturbation
        decoder = np.linalg.lstsq(corrupted, clean, rcond=None)[0]
        gain = scales / (scales**2 + variance)
        empirical = np.array([np.mean((v @ decoder - test)**2) for v in (z, noisy_z)])
        theory = np.array([
            np.mean((scales * gain - 1)**2 + test_std**2 * gain**2)
            for test_std in (0, 0.2)
        ])
        np.testing.assert_allclose(empirical, theory, atol=0.025)
        np.testing.assert_allclose(amplitude.var() + amplitude.mean()**2, variance, atol=0.004)
        np.testing.assert_allclose(np.diag(decoder), gain, atol=0.04)
        scores.append(empirical)
        print(name, *(f"{v:.5f}" for v in (np.mean(amplitude**2), decoder[-1, -1], *empirical)))
    assert scores[0][0] < scores[1][0] < scores[2][0]
    assert scores[1][1] < scores[2][1] < scores[0][1]


if __name__ == "__main__":
    main()
