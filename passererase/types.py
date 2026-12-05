from dataclasses import dataclass, field

import numpy as np


@dataclass
class Person:
    id: int
    box: np.ndarray
    mask: np.ndarray
    confidence: float
    features: dict = field(default_factory=dict)


@dataclass
class Decision:
    subjects: list[int]
    bystanders: list[int]
    uncertain: list[int]
    method: str
    evidence: dict = field(default_factory=dict)

    def validate(self, people: list[Person]):
        known = {p.id for p in people}
        groups = [set(self.subjects), set(self.bystanders), set(self.uncertain)]
        if any(len(group) != len(items) for group, items in zip(groups, [self.subjects, self.bystanders, self.uncertain])):
            raise ValueError("Duplicate person ID in decision")
        if groups[0] & groups[1] or groups[0] & groups[2] or groups[1] & groups[2]:
            raise ValueError("Subject, bystander, and uncertain IDs must be disjoint")
        if set.union(*groups) != known:
            raise ValueError("Decision must classify each detected person exactly once")

    @property
    def protected(self):
        return self.subjects + self.uncertain
