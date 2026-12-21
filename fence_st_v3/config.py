from dataclasses import dataclass, asdict
import json
import math

@dataclass(frozen=True)
class Config:
    rank: int = 64
    reference_rank: int = 12
    use_reference: bool = True
    repeats: int = 2
    tv_steps: int = 160
    tv_strengths: tuple = (0.0, 0.15, 0.5, 1.5)
    gains: tuple = (0.0, 0.5, 0.75, 1.0)
    contrast_weight: float = 0.5
    selection_margin: float = 1.0
    residual_keep: float = 0.25
    cpu_threads: int = 4
    deterministic: bool = True
    max_dense_entries: int = 40_000_000
    program_alphas: tuple = (0.25, 0.5, 0.75, 1.0)   # local addition: mixture weights tried by the gate

    def __post_init__(self):
        values=(*self.tv_strengths,*self.gains,self.contrast_weight,self.selection_margin,self.residual_keep)
        if not all(math.isfinite(v) for v in values):
            raise ValueError('Configuration values must be finite')
        for k in ('rank', 'repeats', 'tv_steps', 'cpu_threads', 'max_dense_entries'):
            if not isinstance(getattr(self,k), int) or getattr(self,k) < 1:
                raise ValueError(f'{k} must be a positive integer')
        if self.reference_rank < 0 or not 0 <= self.residual_keep <= 1:
            raise ValueError('Invalid reference rank / residual retention')
        if self.contrast_weight < 0 or self.selection_margin < 0:
            raise ValueError('Invalid selection parameters')
        if not self.tv_strengths or 0 not in self.tv_strengths or any(v < 0 for v in self.tv_strengths):
            raise ValueError('TV strengths must include zero and be nonnegative')
        if not self.program_alphas or any(not 0 < v <= 1 for v in self.program_alphas):
            raise ValueError("program_alphas must be in (0,1]")
        if not self.gains or 1 not in self.gains or any(not 0 <= v <= 1 for v in self.gains):
            raise ValueError('Gains must be in [0,1] and include one')

    @classmethod
    def load(cls, path=None):
        return cls(**json.load(open(path))) if path else cls()

    def to_dict(self):
        return asdict(self)
