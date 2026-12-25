"""Bedrock Runtime のクライアントの作成"""

import boto3
from botocore.client import BaseClient
from botocore.exceptions import BotoCoreError, ClientError


def create_bedrock_client(*, profile: str, region: str) -> BaseClient:
    """認証情報を取り出せることを確かめてから、クライアントを作る。

    boto3 は認証情報を最初の呼び出しまで確かめない。質問されてから失敗すると画面には一般的な
    エラーしか出ないため、起動時に確かめる。

    Raises:
        RuntimeError: 認証情報を取得できない場合（ログインの方法を案内する）、
            またはリージョンが正しくない場合
    """
    try:
        session = boto3.Session(profile_name=profile or None, region_name=region)
        credentials = session.get_credentials()
        if credentials is None:
            raise RuntimeError(_credentials_error(profile, "認証情報が見つかりません"))
        credentials.get_frozen_credentials()
    except (BotoCoreError, ClientError) as e:
        raise RuntimeError(_credentials_error(profile, str(e))) from e
    try:
        return session.client("bedrock-runtime")
    except (BotoCoreError, ValueError) as e:
        raise RuntimeError(f"AWS_REGION の値 {region!r} では Bedrock に接続できません: {e}") from e


def _credentials_error(profile: str, reason: str) -> str:
    return (
        f"AWS の認証情報を取得できませんでした（LLM_PROVIDER か EMBEDDING_PROVIDER が bedrock）: {reason}\n"
        "SSO を使う場合は、.env か環境変数の AWS_PROFILE にプロファイルを設定し、"
        "次のコマンドでログインしてください:\n"
        f"  aws sso login --profile {profile or '<your-profile>'}"
    )
