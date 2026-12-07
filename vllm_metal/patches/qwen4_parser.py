# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Qwen4 protocol rules on top of vLLM's Qwen3 streaming parser."""

from __future__ import annotations

from dataclasses import replace
from functools import cache
from typing import TYPE_CHECKING, Any

from vllm.parser.engine.adapters import make_adapters
from vllm.parser.engine.parser_engine_config import ParserEngineConfig, ParserState
from vllm.parser.qwen3 import Qwen3Parser, qwen3_config

if TYPE_CHECKING:
    from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest
    from vllm.entrypoints.openai.responses.protocol import ResponsesRequest
    from vllm.tokenizers import TokenizerLike
    from vllm.tool_parsers.abstract_tool_parser import Tool


@cache
def _qwen4_config(thinking: bool) -> ParserEngineConfig:
    config = qwen3_config(
        thinking,
        name=Qwen4Parser.CONFIG_NAME,
        turn_boundary_tokens=Qwen4Parser.TURN_BOUNDARIES,
    )
    # Qwen4 reserves the tool-call wrapper; bare XML can appear in an answer.
    transitions = dict(config.transitions)
    del transitions[(ParserState.CONTENT, "FUNC_PREFIX")]
    return replace(config, transitions=transitions)


class Qwen4Parser(Qwen3Parser):
    CONFIG_NAME = "qwen4"

    def __init__(
        self,
        tokenizer: TokenizerLike,
        tools: list[Tool] | None = None,
        **kwargs: Any,
    ) -> None:
        chat_kwargs = dict(kwargs.get("chat_template_kwargs") or {})
        # Match Qwen4Renderer's precedence and the native encoder's off mode.
        toggle = chat_kwargs.get("thinking", chat_kwargs.get("enable_thinking"))
        thinking = toggle is not False and chat_kwargs.get("reasoning_effort") not in (
            "off",
            "none",
        )
        chat_kwargs["enable_thinking"] = thinking
        kwargs["chat_template_kwargs"] = chat_kwargs
        kwargs.setdefault("parser_engine_config", _qwen4_config(thinking))
        super().__init__(tokenizer, tools, **kwargs)

    def adjust_request(
        self, request: ChatCompletionRequest | ResponsesRequest
    ) -> ChatCompletionRequest | ResponsesRequest:
        request = super().adjust_request(request)
        # The slow tokenizer otherwise inserts a space after control tokens.
        if "spaces_between_special_tokens" not in request.model_fields_set:
            request.spaces_between_special_tokens = False
        return request


Qwen4ReasoningParser, Qwen4ToolParser = make_adapters(Qwen4Parser)
