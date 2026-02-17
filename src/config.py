from pydantic_settings import BaseSettings


class AppConfig(BaseSettings):
    model_config = {"env_prefix": "TRAVEL_"}

    llm_provider: str = "fake"
    openai_api_key: str = ""
    openai_model: str = "gpt-4o"
    mock_tools: bool = True
    chroma_persist_dir: str = "./data/chroma"
    embedding_provider: str = "fake"
    log_level: str = "INFO"
    log_json: bool = True


def get_config() -> AppConfig:
    return AppConfig()
