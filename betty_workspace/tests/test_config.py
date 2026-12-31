"""config.py 테스트. 실제 .env는 읽지 않는다(use_dotenv=False)."""

import pytest

from preciguard import config
from preciguard.config import MissingEnvError, Settings, load_settings

FAKE_ENV = {
    "FURIOSA_RNGD_API": "sk-test-secret-key",
    "RNGD_BASE_URL": "https://chat.example.invalid/v1",
    "RNGD_CHAT_MODEL": "test/chat-model",
    "RNGD_EMBED_BASE_URL": "https://embed.example.invalid/v1",
    "LOCAL_EMBED_MODEL": "test/embed-model",
}


@pytest.fixture
def fake_env(monkeypatch):
    for name, value in FAKE_ENV.items():
        monkeypatch.setenv(name, value)
    for name in config.NODE_MODEL_ENV_VARS:  # 실제 환경의 노드별 모델 값이 섞이지 않게
        monkeypatch.delenv(name, raising=False)
    monkeypatch.delenv("RNGD_EMBED_MODEL", raising=False)
    monkeypatch.delenv("RAG_MIN_SIMILARITY", raising=False)
    return monkeypatch


def test_min_similarity_default_and_env(fake_env):
    assert load_settings(use_dotenv=False).min_similarity == config.DEFAULT_MIN_SIMILARITY == 0.55
    fake_env.setenv("RAG_MIN_SIMILARITY", "0.6")
    assert load_settings(use_dotenv=False).min_similarity == 0.6
    fake_env.setenv("RAG_MIN_SIMILARITY", "높음")
    with pytest.raises(MissingEnvError, match="RAG_MIN_SIMILARITY"):
        load_settings(use_dotenv=False)


def test_embed_model_is_local_and_rngd_embed_is_optional(fake_env):
    fake_env.delenv("LOCAL_EMBED_MODEL")
    fake_env.delenv("RNGD_EMBED_BASE_URL")
    fake_env.setenv("RNGD_EMBED_MODEL", "furiosa-ai/Qwen3-Embedding-8B")  # 예전 값이 남아 있어도 쓰지 않는다
    s = load_settings(use_dotenv=False)
    assert s.embed_model == config.DEFAULT_EMBED_MODEL == "jhgan/ko-sbert-multitask"
    assert s.embed_base_url == ""
    assert "RNGD_EMBED_MODEL" not in config.REQUIRED_ENV_VARS


def test_load_settings_reads_env(fake_env):
    s = load_settings(use_dotenv=False)
    assert isinstance(s, Settings)
    assert s.api_key == FAKE_ENV["FURIOSA_RNGD_API"]
    assert s.chat_base_url == FAKE_ENV["RNGD_BASE_URL"]
    assert s.embed_base_url == FAKE_ENV["RNGD_EMBED_BASE_URL"]
    assert s.chat_model == "test/chat-model"
    assert s.embed_model == "test/embed-model"


def test_defaults(fake_env):
    s = load_settings(use_dotenv=False)
    assert s.top_k == 3  # 관리자에게 보여줄 비슷한 사례 수
    assert s.generate_max_tokens == 2048


def test_overrides(fake_env):
    s = load_settings(use_dotenv=False, top_k=5, generate_reasoning=False)
    assert s.top_k == 5
    assert s.generate_reasoning is False


@pytest.mark.parametrize("missing", config.REQUIRED_ENV_VARS)
def test_missing_env_names_variable(fake_env, missing):
    fake_env.delenv(missing)
    with pytest.raises(MissingEnvError) as exc:
        load_settings(use_dotenv=False)
    message = str(exc.value)
    assert missing in message
    for value in FAKE_ENV.values():
        assert value not in message


def test_repr_hides_secrets(fake_env):
    text = repr(load_settings(use_dotenv=False))
    assert FAKE_ENV["FURIOSA_RNGD_API"] not in text
    assert FAKE_ENV["RNGD_BASE_URL"] not in text
    assert FAKE_ENV["RNGD_EMBED_BASE_URL"] not in text
    assert "test/chat-model" in text


def test_paths_are_absolute_under_workspace():
    ws = config.WORKSPACE_DIR
    assert ws.is_absolute()
    assert ws.name == "betty_workspace"
    for path in (
        config.KNOWLEDGE_PATH,
        config.CHROMA_DIR,
        config.RESULTS_DIR,
    ):
        assert path.is_absolute()
        assert ws in path.parents


def test_find_dotenv_upward(tmp_path):
    (tmp_path / ".env").write_text("X=1", encoding="utf-8")
    nested = tmp_path / "a" / "b"
    nested.mkdir(parents=True)
    assert config.find_dotenv_upward(nested) == tmp_path / ".env"


def test_node_models_default_to_chat_model(fake_env):
    s = load_settings(use_dotenv=False)
    assert s.depth_model == s.scene_model == s.generate_model == "test/chat-model"


def test_node_models_from_env(fake_env):
    fake_env.setenv("RNGD_DEPTH_MODEL", "test/depth-model")
    fake_env.setenv("RNGD_GENERATE_MODEL", "  test/generate-model  ")
    fake_env.setenv("RNGD_SCENE_MODEL", "")  # 비우면 채팅 모델
    s = load_settings(use_dotenv=False)
    assert s.depth_model == "test/depth-model"
    assert s.generate_model == "test/generate-model"
    assert s.scene_model == "test/chat-model"


def test_node_models_override_and_direct_settings(fake_env):
    fake_env.setenv("RNGD_DEPTH_MODEL", "test/depth-model")
    assert load_settings(use_dotenv=False, depth_model="test/other").depth_model == "test/other"
    s = Settings(api_key="k", chat_base_url="u", embed_base_url="u", chat_model="c", embed_model="e",
                 scene_model="v")
    assert (s.depth_model, s.scene_model, s.generate_model) == ("c", "v", "c")
