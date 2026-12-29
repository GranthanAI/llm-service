"""RETRIEVAL_GRPC_DEADLINE_MS: the retrieval client's own deadline, and the warning when it does not exceed the server's."""
from app.config.settings import LLMServiceConfig


def _config(**kwargs) -> LLMServiceConfig:
    return LLMServiceConfig(_env_file=None, **kwargs)


def test_unset_or_blank_uses_the_shared_deadline():
    for config in (_config(grpc_deadline_ms=2000), _config(grpc_deadline_ms=2000, retrieval_grpc_deadline_ms="")):
        assert config.retrieval_deadline_ms == 2000
        assert config.retrieval_deadline_warning() is None


def test_own_value_applies_to_retrieval_only():
    config = _config(grpc_deadline_ms=2000, retrieval_grpc_deadline_ms=4000, retrieval_server_deadline_ms=3000)
    assert (config.retrieval_deadline_ms, config.grpc_deadline_ms) == (4000, 2000)
    assert config.retrieval_deadline_warning() is None


def test_deadline_inside_the_server_deadline_warns():
    assert "RETRIEVAL_GRPC_DEADLINE_MS" in _config(retrieval_server_deadline_ms=3000).retrieval_deadline_warning()
