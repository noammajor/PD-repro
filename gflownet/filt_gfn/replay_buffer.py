"""Replay buffer of terminal states, mirroring synflownet/data/replay_buffer.py.

Entries are compact -- ``(target_idx, edge_code)`` -- because a terminal state
is fully implied by its codes: adjacency is ``edge_code >= 0``, quotas are all
served, k = n (see ``actions.terminal_from_codes``).  Storing terminals rather
than trajectories keeps the buffer tiny AND makes every draw fresh: backward
trajectories are re-sampled per draw with the exact uniform P_B (~3 parents
per state), so one stored terminal yields many distinct training trajectories.

Seeding: each training target's SOURCE graph (compliant with its own diagram
by construction) enters at startup via ``terminal_state_from_adj``, whose
randomised parity assignment also varies which valid code labeling is stored.
Growth: completed on-policy rollouts push their terminals, ring-buffer style.
"""

from __future__ import annotations

from typing import List, Tuple

import numpy as np


class ReplayBuffer:
    """Fixed-capacity ring buffer with a warmup gate, as SynFlowNet's."""

    def __init__(self, capacity: int = 5000, warmup: int = 32):
        assert warmup <= capacity, "ReplayBuffer warmup must be <= capacity"
        self.capacity = capacity
        self.warmup = warmup
        self.buffer: List[Tuple[int, np.ndarray]] = []
        self.position = 0

    def push(self, target_idx: int, edge_code: np.ndarray) -> None:
        if len(self.buffer) < self.capacity:
            self.buffer.append(None)  # type: ignore[arg-type]
        self.buffer[self.position] = (int(target_idx), edge_code.copy())
        self.position = (self.position + 1) % self.capacity

    def can_sample(self) -> bool:
        return len(self.buffer) >= self.warmup

    def sample(self, n: int, rng) -> List[Tuple[int, np.ndarray]]:
        """n entries drawn uniformly with replacement."""
        idx = rng.integers(len(self.buffer), size=n)
        return [self.buffer[int(i)] for i in idx]

    def __len__(self) -> int:
        return len(self.buffer)

    # -- checkpointing ------------------------------------------------------
    # A stored edge_code is a dense (N, N) int64 matrix, ~127 kB at N = 126, so a
    # full buffer would be ~0.6 GB.  Each is saved as its upper-triangle edges and
    # codes instead (int16), a few hundred bytes, and rebuilt exactly on load.

    def state_dict(self) -> dict:
        entries = []
        for ti, code in self.buffer:
            iu, iv = np.nonzero(np.triu(code >= 0, 1))
            entries.append((int(ti), int(code.shape[0]), iu.astype(np.int16),
                            iv.astype(np.int16), code[iu, iv].astype(np.int16)))
        return {"capacity": self.capacity, "warmup": self.warmup,
                "position": self.position, "entries": entries}

    def load_state_dict(self, state: dict) -> None:
        self.capacity, self.warmup = state["capacity"], state["warmup"]
        self.position = state["position"]
        self.buffer = []
        for ti, n, iu, iv, c in state["entries"]:
            code = np.full((n, n), -1, dtype=np.int64)
            code[iu, iv] = code[iv, iu] = c
            self.buffer.append((ti, code))
