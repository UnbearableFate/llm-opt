"""Named development streams and input-only experimental design."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .systems import FAMILIES, validate_input

TRAIN_STEPS = 1024
TUNE_STEPS = 512
TEST_STEPS = 256
FIR_LAGS = 128
FIR_CONDITION_LIMIT = 100.0
TARGET_RMS = 0.02
AMPLITUDES = (0.03125, 0.0625)
REPLICATES = 8

STREAMS = (
    "system",
    "train_input",
    "train_noise",
    "tune_input",
    "tune_noise",
    "test_input",
    "test_noise",
    "direction_noise",
    "diagnostic_input",
    "diagnostic_noise",
    "oracle_noise",
)


@dataclass(frozen=True)
class Cell:
    family: str
    dimension: int
    seed: int

    def __post_init__(self) -> None:
        if self.family not in FAMILIES or self.dimension not in (16, 128) or self.seed < 0:
            raise ValueError("require a development family, dimension 16 or 128 and seed >= 0")

    def rng(self, owner: str, *indices: int) -> np.random.Generator:
        # Stable namespaces. Adding draws in one owner cannot advance another stream.
        key = (self.dimension, FAMILIES.index(self.family), STREAMS.index(owner), *indices)
        return np.random.default_rng(np.random.SeedSequence(self.seed, spawn_key=key))

    def noise(self, owner: str, steps: int, *indices: int) -> np.ndarray:
        return self.rng(owner, *indices).standard_normal((steps, self.dimension))


def lagged(x: np.ndarray, taps: int, *, first_lag: int = 0) -> np.ndarray:
    """(step, tap) array, with zero prehistory at every branch launch."""
    padded = np.pad(x, (taps - 1 + first_lag, 0))
    windows = np.lib.stride_tricks.sliding_window_view(padded, taps)
    return windows[: x.size, ::-1]


def rms(x: np.ndarray) -> float:
    return float(np.linalg.norm(x.ravel()) / np.sqrt(x.size))


def excitation(
    rng: np.random.Generator, steps: int
) -> tuple[dict[str, np.ndarray], tuple[int, ...]]:
    """Random-phase tones and centered random signs, all in absolute epsilon units."""
    bins = tuple(max(1, round(steps / period)) for period in (224, 61, 17, 5))
    t = np.arange(steps)
    smooth = sum(np.sin(2 * np.pi * k * t / steps + rng.uniform(0, 2 * np.pi)) for k in bins)
    white = rng.choice((-1.0, 1.0), size=steps)
    white -= white.mean()
    signals = {"smooth": smooth, "white": white}
    signals = {key: TARGET_RMS * u / rms(u) for key, u in signals.items()}
    u = 0.60 * signals["smooth"] + 0.80 * signals["white"]
    signals["excitation"] = TARGET_RMS * u / rms(u)
    for u in signals.values():
        validate_input(u)
    return signals, bins


def excitation_report(u: np.ndarray, bins: tuple[int, ...]) -> dict:
    amplitudes = 2 * np.abs(np.fft.rfft(u)) / u.size
    s = np.linalg.svd(lagged(u, FIR_LAGS), compute_uv=False)
    rank = int(np.count_nonzero(s > 1e-10 * s[0]))
    resolved = sum(amplitudes[k] >= TARGET_RMS / 4 for k in bins)
    condition = float(s[0] / s[-1]) if rank == FIR_LAGS else None
    return {
        "rms_epsilon": rms(u),
        "peak_epsilon": float(np.max(np.abs(u))),
        "tone_bins": bins,
        "tone_period_steps": [u.size / k for k in bins],
        "tone_amplitudes": [float(amplitudes[k]) for k in bins],
        "resolved_tone_count": int(resolved),
        "fir_design_rank": rank,
        "fir_design_condition": condition,
    }


@dataclass(frozen=True)
class Waveform:
    shape: str
    sign: int
    amplitude: float
    epsilon: np.ndarray

    @property
    def name(self) -> str:
        return f"{self.shape}_{'pos' if self.sign > 0 else 'neg'}_{self.amplitude:g}"


def held_out(cell: Cell) -> list[Waveform]:
    waves = []
    for shape in ("bipolar", "step_recovery"):
        rng = cell.rng("test_input", int(shape == "step_recovery"))
        plateau = int(rng.integers(66, 89))
        template = np.zeros(TEST_STEPS)
        template[:plateau] = 1
        if shape == "bipolar":
            template[plateau : 2 * plateau] = -1
        for sign in (-1, 1):
            for amplitude in AMPLITUDES:
                waves.append(Waveform(shape, sign, amplitude, sign * amplitude * template))
    return waves
