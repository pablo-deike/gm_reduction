"""Container for a generated synthetic mixture and its ground truth."""

from dataclasses import dataclass, field

from gmtorch._gaussian_mixture import GaussianMixture

from src.training import extract_gm_params


@dataclass
class SyntheticMixture:
    """A generated input mixture together with the references a reducer is scored against.

    Attributes
    ----------
    gm
        The pre-reduction "original mixture" — the data point fed to the GMR pipeline.
    true_mean
        The mixture's true first moment, ``gm.expectation()``, as a nested list.
    true_cov
        The mixture's true second central moment, ``gm.covariance()``, as a nested list.
        Together with ``true_mean`` this is the reference the moment-preservation
        objective is scored against.
    metadata
        Free-form provenance: the structural knobs used by the sampler, or — for the
        digital-twin step — the timestep, ground-truth state and true regime.
    """

    gm: GaussianMixture
    true_mean: list
    true_cov: list
    metadata: dict = field(default_factory=dict)

    @classmethod
    def from_gm(cls, gm: GaussianMixture, metadata: dict | None = None) -> "SyntheticMixture":
        """Build a sample from a GM, computing its true moments via gmtorch."""
        return cls(
            gm=gm,
            true_mean=gm.expectation().detach().tolist(),
            true_cov=gm.covariance().detach().tolist(),
            metadata=metadata or {},
        )

    def to_dict(self) -> dict:
        """Serialize to a plain-Python dict that pickles cleanly (mirrors experiment results)."""
        return {
            "gm": extract_gm_params(self.gm),
            "true_mean": self.true_mean,
            "true_cov": self.true_cov,
            "metadata": self.metadata,
        }
