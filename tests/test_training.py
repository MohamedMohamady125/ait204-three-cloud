"""Numerical test: the trained slope recovers the synthetic ground truth."""

from api.training import train_linear_regression


def _row(slope=3.5, intercept=-1.0, noise=0.5, n_points=500, seed=7):
    return {
        "slope": slope,
        "intercept": intercept,
        "noise": noise,
        "n_points": n_points,
        "seed": seed,
    }


def test_trained_slope_recovers_ground_truth_within_tolerance():
    result = train_linear_regression(
        dataset_row=_row(), lr=0.01, batch_size=32, epochs=200
    )
    assert result.status == "complete"
    assert abs(result.weight - 3.5) < 0.1
    assert abs(result.bias - (-1.0)) < 0.2
    assert result.r2 > 0.98
    # Loss telemetry recorded for every epoch that ran.
    assert len(result.loss_history) == 200
    # Loss decreased overall.
    assert result.loss_history[-1] < result.loss_history[0]


def test_high_learning_rate_diverges():
    result = train_linear_regression(
        dataset_row=_row(), lr=5.0, batch_size=32, epochs=50
    )
    assert result.status == "diverged"
    assert result.mse is None
