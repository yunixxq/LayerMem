"""Configuration for the two-track LayerMem pipeline."""

from dataclasses import dataclass, field
from typing import Any, Dict, Optional


@dataclass
class EmbedderConfig:
    model_name: str = "openai"
    model: Optional[str] = "text-embedding-3-small"
    api_key: Optional[str] = None
    base_url: Optional[str] = None
    openai_base_url: Optional[str] = None
    embedding_dims: Optional[int] = 1536
    pass_dimensions: bool = False
    verify_ssl: bool = True
    model_kwargs: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.base_url is None:
            self.base_url = self.openai_base_url


@dataclass
class LLMConfig:
    model_name: str = "openai"
    api_type: str = "responses"
    model: Optional[str] = None
    api_key: Optional[str] = None
    base_url: Optional[str] = None
    temperature: float = 0.1
    max_tokens: int = 2048
    top_p: float = 1.0
    do_sample: bool = False
    trust_remote_code: bool = True
    device_map: Any = None
    verify_ssl: bool = True


@dataclass
class LayerMemConfig:
    embedder: EmbedderConfig = field(default_factory=EmbedderConfig)
    llm: LLMConfig = field(default_factory=LLMConfig)

    buffer_turn_threshold: int = 10
    buffer_token_threshold: int = 4096

    theta_cluster: float = 0.75
    theta_retrieval: float = 0.6
    top_k: int = 10
    candidate_multiplier: int = 4
    rrf_k: int = 60

    # One count threshold drives all promotions in the revised design.
    K_count: int = 2
    # Read compatibility for old configuration files. New code does not use
    # these values to split topics or choose different promotion thresholds.
    K1: Optional[int] = None
    K2: Optional[int] = None
    K3: Optional[int] = None

    qdrant_path: str = "./data/qdrant"
    collection_name: str = "layermem"
    sparse_dim: int = 2 ** 20
    on_disk: bool = True

    def __post_init__(self) -> None:
        if self.K_count < 2:
            raise ValueError("K_count must be at least 2")
        if not 0 <= self.theta_cluster <= 1:
            raise ValueError("theta_cluster must be between 0 and 1")
        if not 0 <= self.theta_retrieval <= 1:
            raise ValueError("theta_retrieval must be between 0 and 1")
        if self.top_k < 1 or self.candidate_multiplier < 1:
            raise ValueError("top_k and candidate_multiplier must be positive")
