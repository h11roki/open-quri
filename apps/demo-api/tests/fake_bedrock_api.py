"""Bedrock Runtime の HTTP だけを差し替えるテスト部品

boto3 のクライアント、pydantic-ai の Bedrock 実装はそのまま使い、送信の直前で用意した応答を返す。
"""

import io
import json
import struct
import zlib
from collections.abc import Iterator
from urllib.parse import unquote, urlsplit

import boto3
from botocore.awsrequest import AWSPreparedRequest, AWSResponse
from botocore.client import BaseClient

from src.infrastructure.embeddings import BEDROCK_EMBEDDING_MODEL
from tests.conftest import FakeEmbedder


class _RawBody(io.BytesIO):
    """urllib3 の応答のうち、botocore が読む形だけを持つ本文"""

    def stream(self, *_args: object, **_kwargs: object) -> Iterator[bytes]:
        yield self.read()


def _event_stream_message(event_type: str, payload: dict) -> bytes:
    headers = b"".join(
        struct.pack("!B", len(name)) + name + struct.pack("!BH", 7, len(value)) + value
        for name, value in (
            (b":event-type", event_type.encode()),
            (b":content-type", b"application/json"),
            (b":message-type", b"event"),
        )
    )
    body = json.dumps(payload).encode()
    prelude = struct.pack("!II", 16 + len(headers) + len(body), len(headers))
    message = prelude + struct.pack("!I", zlib.crc32(prelude)) + headers + body
    return message + struct.pack("!I", zlib.crc32(message))


def model_turn(
    *text_deltas: str,
    tool: tuple[str, dict] | None = None,
    input_tokens: int = 10,
    output_tokens: int = 5,
) -> bytes:
    """本文の差分と、あればツール呼び出し 1 つからなる ConverseStream の応答"""
    events: list[tuple[str, dict]] = [("messageStart", {"role": "assistant"})]
    events += [
        ("contentBlockDelta", {"contentBlockIndex": 0, "delta": {"text": text}})
        for text in text_deltas
    ]
    if text_deltas:
        events.append(("contentBlockStop", {"contentBlockIndex": 0}))
    if tool is not None:
        name, args = tool
        events += [
            (
                "contentBlockStart",
                {
                    "contentBlockIndex": 1,
                    "start": {"toolUse": {"toolUseId": f"tool-{name}", "name": name}},
                },
            ),
            (
                "contentBlockDelta",
                {"contentBlockIndex": 1, "delta": {"toolUse": {"input": json.dumps(args)}}},
            ),
            ("contentBlockStop", {"contentBlockIndex": 1}),
        ]
    events += [
        ("messageStop", {"stopReason": "tool_use" if tool else "end_turn"}),
        (
            "metadata",
            {
                "usage": {
                    "inputTokens": input_tokens,
                    "outputTokens": output_tokens,
                    "totalTokens": input_tokens + output_tokens,
                },
                "metrics": {"latencyMs": 1},
            },
        ),
    ]
    return b"".join(_event_stream_message(event_type, payload) for event_type, payload in events)


class FakeBedrockApi:
    """会話の応答は用意した順に返し、埋め込みはフェイク埋め込みで返す

    turns に例外を入れると、その要求で例外を上げる(認証切れなど、送信の前に起きる失敗の再現用)。
    """

    def __init__(
        self,
        turns: list[bytes | Exception] | None = None,
        *,
        denied_paths: tuple[str, ...] = (),
    ):
        self._turns = list(turns or [])
        self._denied_paths = denied_paths
        self._embedder = FakeEmbedder(BEDROCK_EMBEDDING_MODEL)
        self.converse_requests: list[dict] = []
        self.embed_requests: list[tuple[str, dict]] = []

    def create_client(self) -> BaseClient:
        client = boto3.Session(
            aws_access_key_id="fake", aws_secret_access_key="fake", region_name="us-east-1"
        ).client("bedrock-runtime")
        client.meta.events.register("before-send.bedrock-runtime", self._respond)
        return client

    def _respond(self, request: AWSPreparedRequest, **_kwargs: object) -> AWSResponse:
        _, model, operation = unquote(urlsplit(request.url).path).strip("/").split("/")
        body = json.loads(request.body)
        if operation in self._denied_paths:
            return AWSResponse(
                request.url,
                403,
                {"x-amzn-errortype": "AccessDeniedException", "content-type": "application/json"},
                _RawBody(b'{"message": "not authorized"}'),
            )
        if operation == "invoke":
            self.embed_requests.append((model, body))
            payload = {
                "embedding": self._embedder._vector(body["inputText"]),
                "inputTextTokenCount": 1,
            }
            return AWSResponse(
                request.url,
                200,
                {"content-type": "application/json"},
                _RawBody(json.dumps(payload).encode()),
            )
        self.converse_requests.append(body)
        turn = self._turns.pop(0)
        if isinstance(turn, Exception):
            raise turn
        return AWSResponse(
            request.url,
            200,
            {"content-type": "application/vnd.amazon.eventstream"},
            _RawBody(turn),
        )
