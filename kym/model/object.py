from dataclasses import dataclass, field


@dataclass
class Object:
    """A candidate object in the knowledge base (a dish, job, disease, ...).

    See architecture.md section 2. `labels` is free-form metadata (display name,
    tags); `prior_weight` biases this object's ignorance prior.
    """

    id: str
    labels: dict[str, str] = field(default_factory=dict)
    prior_weight: float = 1.0
