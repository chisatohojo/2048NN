"""Extend the preserved sweep engine with founder metadata and a transition policy."""

from unittest.mock import patch

from learning_2048.gen2.lineage_cap import CapSelection
from learning_2048.gen2.replay import require
from scripts import phase74_train


class CappedTrainer(phase74_train.SweepTrainer):
    def __init__(self, *args, enabled=True, expected_initial=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.selection = CapSelection() if enabled else None
        self.expected_initial = expected_initial

    def run(self):
        if self.selection is None:
            return super().run()
        # The Phase 7.4 entry point has a single coordinator and is frozen by
        # earlier source hashes. Substitute only its transition for this scope.
        with patch.object(phase74_train, "next_population", self.selection):
            return super().run()

    def founder_metadata(self, generation, record):
        if generation == 0 and self.expected_initial is not None:
            require(
                all(record[key] == self.expected_initial[key] for key in ("population", "rng")),
                "Initial population or evolution RNG does not match the frozen control",
            )
        return self.selection.at_generation(generation, [p["id"] for p in record["population"]])

    def save(self, name, generation, slot, record):
        if self.selection is not None and name == "populations":
            record["founder_cap"] = self.founder_metadata(generation, record)
        return super().save(name, generation, slot, record)

    def load(self, name, generation, slot=0):
        record = super().load(name, generation, slot)
        if self.selection is not None and name == "populations" and record is not None:
            require(
                record["founder_cap"] == self.founder_metadata(generation, record),
                "Founder checkpoint mismatch",
            )
        return record
