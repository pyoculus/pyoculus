"""Check ownership of analytic field perturbation settings."""

import pytest

pytest.importorskip("jax")
from pyoculus.fields import AnalyticCylindricalBfield as Field


def test_reuse_perturbations_with_partial_center():
    spec = dict(type="maxwell-boltzmann", m=6, n=-1, d=2.0, amplitude=0.1, Z=3)
    inputs = [spec]
    first = Field(6, 0, 1.16, 1.2, inputs)
    second = Field(7, 1, 1.16, 1.2, inputs)
    first.set_amplitude(0, 0.2)
    first.remove_perturbation()

    assert inputs == [spec]
    assert "R" not in spec
    assert spec["amplitude"] == 0.1
    assert second.perturbations_args == [dict(spec, R=7)]


def test_adding_and_replacing_perturbations_preserves_inputs():
    first = Field(6, 0, 1.16, 1.2)
    second = Field(6, 0, 1.16, 1.2)
    spec = dict(type="maxwell-boltzmann", m=6, n=-1, d=2.0, amplitude=0.1, R=6, Z=0)
    first.add_perturbation(spec)
    try:
        first.set_amplitude(0, 0.2)
        assert second.amplitudes == []
        assert spec["amplitude"] == 0.1
        first.set_perturbation(0, spec)
        first.amplitudes = [0.3]
        assert spec["amplitude"] == 0.1
    finally:
        first.remove_perturbation()


def test_new_axis_defaults_do_not_leak_to_caller(monkeypatch):
    from types import SimpleNamespace
    from pyoculus.maps import CylindricalBfieldSection

    monkeypatch.setattr(
        CylindricalBfieldSection, "without_axis",
        lambda field, guess: SimpleNamespace(R0=7, Z0=1),
    )
    loop = dict(type="circular-current-loop", R=8, Z=-2, amplitude=0.2)
    mode = dict(type="maxwell-boltzmann", m=6, n=-1, d=2.0, amplitude=0.1, R=9)
    field = Field.with_new_axis(6, 0, 1.16, 1.2, [loop, mode])

    assert "Z" not in mode
    assert field.perturbations_args == [loop, dict(mode, Z=1)]
