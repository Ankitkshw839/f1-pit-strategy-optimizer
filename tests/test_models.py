"""Unit tests for model registry versioning, pit-loss estimation, and safety car priors."""
from __future__ import annotations

from pathlib import Path
import pandas as pd
from sklearn.linear_model import Ridge

from src.models.model_registry import ModelRegistry
from src.models.pit_loss import CircuitEmpiricalPitLossModel
from src.models.safety_car import CircuitSmoothedSCModel


def test_model_registry_preserves_versions(tmp_path: Path):
    reg = ModelRegistry(tmp_path)
    m1 = Ridge(alpha=1.0)
    m2 = Ridge(alpha=2.0)
    reg.save_model("deg_model", m1, {"version": 1})
    reg.save_model("deg_model", m2, {"version": 2})

    loaded, meta = reg.load_model("deg_model")
    assert loaded.alpha == 2.0
    assert meta["version"] == 2
    archived = list((tmp_path / "versions").glob("deg_model_*_prev.joblib"))
    assert len(archived) == 1


def test_pit_loss_and_sc_priors():
    pits = pd.DataFrame([
        {"circuit_short_name": "Lusail", "net_pit_loss_sec": 24.5, "pit_duration": 26.8, "stop_duration": 2.6, "is_valid_net_loss": True},
        {"circuit_short_name": "Lusail", "net_pit_loss_sec": 25.1, "pit_duration": 27.2, "stop_duration": 2.8, "is_valid_net_loss": True},
    ])
    pm = CircuitEmpiricalPitLossModel().fit(pits)
    prof = pm.estimate_circuit_profile("Lusail", sc_discount=0.48, vsc_discount=0.65)
    assert prof["sc_net_pit_loss_sec"] < prof["vsc_net_pit_loss_sec"] < prof["green_net_pit_loss_sec"]

    races = pd.DataFrame([
        {"circuit_short_name": "Lusail", "had_safety_car": True},
        {"circuit_short_name": "Lusail", "had_safety_car": False},
        {"circuit_short_name": "Monza", "had_safety_car": True},
    ])
    scm = CircuitSmoothedSCModel("had_safety_car", prior_strength=2.0).fit(races)
    probs = scm.predict_proba(pd.DataFrame([{"circuit_short_name": "Lusail"}]))
    assert 0.0 < probs[0, 1] < 1.0
