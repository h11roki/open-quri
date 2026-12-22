"""Bedrock のクライアントの作成と、起動時の認証情報の確認のテスト"""

from pathlib import Path

import pytest

from src.infrastructure.bedrock_client import create_bedrock_client

_EXPIRED_SSO_PROFILE = """
[profile my-profile]
sso_session = my-session
sso_account_id = 000000000000
sso_role_name = my-role
region = eu-west-1

[sso-session my-session]
sso_start_url = https://example.com/start
sso_region = us-east-1
"""


class TestCreateBedrockClient:
    def test_指定したプロファイルの認証情報とリージョンを使う(self, isolated_aws: Path) -> None:
        isolated_aws.write_text(
            "[profile my-profile]\naws_access_key_id = fake\naws_secret_access_key = fake\n"
            "region = eu-west-1\n",
            encoding="utf-8",
        )

        client = create_bedrock_client(profile="my-profile", region="us-east-1")

        assert client.meta.service_model.service_name == "bedrock-runtime"
        assert client.meta.region_name == "us-east-1"

    def test_SSOにログインしていなければプロファイルを指定したログインのコマンドを示す(
        self, isolated_aws: Path, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        monkeypatch.setenv("HOME", str(tmp_path))
        isolated_aws.write_text(_EXPIRED_SSO_PROFILE, encoding="utf-8")

        with pytest.raises(RuntimeError, match="aws sso login --profile my-profile"):
            create_bedrock_client(profile="my-profile", region="us-east-1")

    @pytest.mark.usefixtures("isolated_aws")
    def test_プロファイルがなければその名前を示す(self) -> None:
        with pytest.raises(RuntimeError, match="missing-profile"):
            create_bedrock_client(profile="missing-profile", region="us-east-1")

    @pytest.mark.usefixtures("isolated_aws")
    def test_認証情報がどこにもなければAWS_PROFILEの設定も案内する(self) -> None:
        with pytest.raises(RuntimeError, match="AWS_PROFILE"):
            create_bedrock_client(profile="", region="us-east-1")

    @pytest.mark.parametrize("region", ["", "us-east-1 "], ids=["空", "末尾に空白"])
    def test_リージョンが正しくなければAWS_REGIONを示す(
        self, isolated_aws: Path, region: str
    ) -> None:
        isolated_aws.write_text(
            "[default]\naws_access_key_id = fake\naws_secret_access_key = fake\n", encoding="utf-8"
        )

        with pytest.raises(RuntimeError, match="AWS_REGION"):
            create_bedrock_client(profile="", region=region)
