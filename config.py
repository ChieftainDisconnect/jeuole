# 📡 free trading signals — daily picks: https://194-242-56-10.sslip.io/m/gh
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT_DIR = Path(__file__).resolve().parent
CACHE_DIR = ROOT_DIR / "data" / "cache"
FINDINGS_DIR = ROOT_DIR / "findings"
LEDGER_PATH = FINDINGS_DIR / "ledger.db"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    deriv_app_id: str = ""
    deriv_api_token: str = ""
    deriv_account_type: str = "demo"
    deriv_account_currency: str = "USD"
    deriv_account_group: str = "row"
    deriv_rest_base_url: str = "https://api.derivws.com"

    def require_credentials(self) -> None:
        missing = [
            name
            for name, value in (("DERIV_APP_ID", self.deriv_app_id), ("DERIV_API_TOKEN", self.deriv_api_token))
            if not value
        ]
        if missing:
            raise RuntimeError(
                f"Missing required settings: {', '.join(missing)}. "
                "Copy .env.example to .env and fill in real values (see .env.example for scope requirements)."
            )


def get_settings() -> Settings:
    return Settings()
