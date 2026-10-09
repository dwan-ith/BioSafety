"""03_ude_surrogate.py — fit the Hill-fit UDE surrogate on a synthetic trajectory.

Run from the repo root:  python examples/03_ude_surrogate.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np  # noqa: E402
from simulation.deterministic import simulate_deterministic  # noqa: E402
from diffsim.ude_trainer import UDETrainer, predict_ude  # noqa: E402

if __name__ == "__main__":
    sim = simulate_deterministic(
        "", parameters={"tx_A": 1.4, "Kd": 1.1, "n": 2.2},
        sim_time=200.0, num_points=51, backend="scipy",
    )
    traj = {
        "time": sim["time"].tolist(),
        "A": sim["result_highA"]["A"].tolist(),
        "B": sim["result_highA"]["B"].tolist(),
    }
    trainer = UDETrainer(hidden_units=8, seed=0, prefer_julia=False)
    res = trainer.train([traj], n_epochs_adam=20, n_epochs_bfgs=10)
    print("backend:", res.backend, "| final loss: %.6f" % res.final_loss)
    print("learned weights:", res.weights)
    pred = predict_ude(res, np.array([1.0, 5.0]), np.array([5.0, 1.0]))
    print("phi_A:", pred["phi_A"], "phi_B:", pred["phi_B"])
