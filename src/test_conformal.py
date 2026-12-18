"""Monte-Carlo check that CRC delivers E[test risk] <= alpha.

We simulate exchangeable per-unit comfort-violation curves L_i(lambda) that are monotone
non-increasing in lambda, split into calibration/test, run crc_threshold on calibration,
and measure realized test risk. Averaged over many trials, test risk must be <= alpha.
"""
import numpy as np

from conformal import crc_threshold, defer


def simulate(alpha=0.1, n_cal=200, n_test=200, L=51, trials=400, seed=0):
    rng = np.random.default_rng(seed)
    lambdas = np.linspace(0.0, 1.0, L)
    test_risks = []
    chosen = []
    for _ in range(trials):
        # each unit has a random "difficulty" d_i; violation prob decreases with lambda.
        n = n_cal + n_test
        d = rng.uniform(0.2, 0.8, size=n)                      # base violation rate
        # expected loss curve per unit: d_i * (1 - lambda)**1.5  (monotone decreasing)
        curves = d[:, None] * (1.0 - lambdas[None, :]) ** 1.5  # (n, L)
        # realized losses: ONE threshold per unit shared across lambda, so each unit's
        # realized loss curve is monotone non-increasing in lambda (CRC assumption).
        u = rng.uniform(size=(n, 1))
        losses = (u < curves).astype(float)
        cal, test = losses[:n_cal], losses[n_cal:]
        lam_hat, k_hat = crc_threshold(lambdas, cal, alpha, B=1.0)
        test_risks.append(test[:, k_hat].mean())
        chosen.append(lam_hat)
    return np.array(test_risks), np.array(chosen), lambdas


def main():
    ok_all = True
    for alpha in (0.05, 0.1, 0.2):
        tr, ch, _ = simulate(alpha=alpha)
        mean_risk = tr.mean()
        # finite-sample: E[risk] <= alpha; allow tiny MC noise margin
        passed = mean_risk <= alpha + 0.01
        ok_all &= passed
        print(f"alpha={alpha:>4}: mean test risk={mean_risk:.4f} "
              f"(<= alpha? {'PASS' if passed else 'FAIL'}), "
              f"mean lambda_hat={ch.mean():.3f}, frac trials risk<=alpha={np.mean(tr<=alpha):.2f}")

    # sanity: defer() interpolates correctly
    a = defer(np.array([1.0, 1.0]), np.array([0.0, 0.0]), 0.25)
    assert np.allclose(a, [0.75, 0.75]), a
    print("defer() interpolation: PASS")
    print("ALL PASS" if ok_all else "SOME FAILED")
    return 0 if ok_all else 1


if __name__ == "__main__":
    raise SystemExit(main())
