"""Exact reversible exponent encoding; contains no board strategy."""

import numpy as np

MAX_EXPONENT = 62
EXPONENT_SCALE = 16


def encode_board(board) -> np.ndarray:
    raw = np.asarray(board)
    if raw.shape != (16,) or not np.issubdtype(raw.dtype, np.integer):
        raise ValueError("Board must contain exactly 16 integer cells")
    values = [int(value) for value in raw]
    if any(
        value < 0 or value > 2**MAX_EXPONENT or value == 1 or (value != 0 and value & (value - 1))
        for value in values
    ):
        raise ValueError("Cells must be zero or powers of two from 2 through 2**62")
    return np.array(
        [(v.bit_length() - 1) / EXPONENT_SCALE if v else 0.0 for v in values], dtype=np.float32
    )


def decode_board(observation) -> np.ndarray:
    obs = np.asarray(observation)
    if obs.shape != (16,) or not np.issubdtype(obs.dtype, np.floating):
        raise ValueError("Encoded observation must contain exactly 16 floating point cells")
    scaled = obs.astype(np.float64) * EXPONENT_SCALE
    if (
        not np.isfinite(scaled).all()
        or (scaled < 0).any()
        or (scaled > MAX_EXPONENT).any()
        or not np.equal(scaled, np.floor(scaled)).all()
    ):
        raise ValueError("Observation must lie on the finite exponent encoding lattice")
    return np.array([1 << int(v) if v else 0 for v in scaled], dtype=np.int64)
