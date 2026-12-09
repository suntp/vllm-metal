# SPDX-License-Identifier: Apache-2.0
"""Use Qwen4's native chat encoder and preserve parsed media for vLLM."""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING

from vllm.exceptions import VLLMValidationError
from vllm.renderers.base import BaseRenderer
from vllm.renderers.chat_utils import parse_chat_messages, parse_chat_messages_async
from vllm.renderers.inputs import DictPrompt
from vllm.renderers.inputs.preprocess import parse_dec_only_prompt
from vllm.tokenizers import TokenizerLike
from vllm.utils.async_utils import make_async
from vllm.utils.func_utils import supports_kw

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.inputs import MultiModalDataDict, MultiModalUUIDDict
    from vllm.renderers.chat_utils import (
        ChatCompletionMessageParam,
        ConversationMessage,
    )
    from vllm.renderers.params import ChatParams


def _continue_reasoning(
    message: ConversationMessage, options: Mapping[str, object]
) -> bool:
    content = message.get("content")
    # An explicit empty string is an answer prefix. Null content with
    # reasoning continues inside the thinking block.
    return (
        (content is None or content == [])
        and bool(message.get("reasoning_content") or message.get("reasoning"))
        and not message.get("tool_calls")
        and options.get("enable_thinking") is not False
        and options.get("reasoning_effort") != "off"
    )


def _open_assistant_turn(
    tokens: list[int], tokenizer: TokenizerLike, *, continue_reasoning: bool
) -> list[int]:
    # Keep the native encoder's distinction between literal text and control
    # tokens. Only remove the controls that close the final assistant turn.
    vocab = tokenizer.get_vocab()
    newline = tokenizer.encode("\n", add_special_tokens=False)
    end = len(tokens)
    if newline and tokens[-len(newline) :] == newline:
        end -= len(newline)
    if end == 0 or tokens[end - 1] != vocab.get("<|im_end|>"):
        raise VLLMValidationError(
            "Qwen4 native chat encoding did not end with an assistant turn terminator.",
            parameter="continue_final_message",
        )
    end -= 1
    if continue_reasoning:
        if end == 0 or tokens[end - 1] != vocab.get("</think>"):
            raise VLLMValidationError(
                "Qwen4 native chat encoding did not end with a reasoning block.",
                parameter="continue_final_message",
            )
        end -= 1
    return tokens[:end]


class Qwen4Renderer(BaseRenderer[TokenizerLike]):
    def __init__(self, config: VllmConfig, tokenizer: TokenizerLike | None) -> None:
        super().__init__(config, tokenizer)
        self._encode_async = make_async(self._encode, executor=self._executor)

    def _encode(
        self,
        conversation: list[ConversationMessage],
        params: ChatParams,
        mm_data: MultiModalDataDict | None,
        mm_uuids: MultiModalUUIDDict | None,
    ) -> DictPrompt:
        tokenizer = self.get_tokenizer()
        apply_chat_template = tokenizer.apply_chat_template
        if not supports_kw(
            apply_chat_template, "enable_thinking", allow_var_kwargs=False
        ):
            raise VLLMValidationError(
                "Qwen4 chat requires the checkpoint's native tokenizer.",
                parameter="tokenizer_mode",
            )

        kwargs = params.get_apply_chat_template_kwargs()
        if kwargs.pop("chat_template", None) is not None:
            raise VLLMValidationError(
                "Qwen4 uses native chat encoding.", parameter="chat_template"
            )
        continuing = bool(kwargs.pop("continue_final_message", False))
        if continuing:
            if kwargs.get("add_generation_prompt"):
                raise VLLMValidationError(
                    "Cannot set both `continue_final_message` and "
                    "`add_generation_prompt` to True.",
                    parameter="continue_final_message",
                )
            if not conversation or conversation[-1]["role"] != "assistant":
                raise VLLMValidationError(
                    "Qwen4 continuation requires a final assistant message.",
                    parameter="continue_final_message",
                )
            kwargs["add_generation_prompt"] = False
        if "thinking" in kwargs:
            kwargs["enable_thinking"] = kwargs.pop("thinking")
        if kwargs.get("reasoning_effort") == "none":
            kwargs["reasoning_effort"] = "off"
        continue_reasoning = continuing and _continue_reasoning(
            conversation[-1], kwargs
        )
        kwargs = {
            key: value
            for key, value in kwargs.items()
            if supports_kw(apply_chat_template, key, allow_var_kwargs=False)
        }
        kwargs["tokenize"] = True
        prompt = parse_dec_only_prompt(apply_chat_template(conversation, **kwargs))
        if continuing:
            if "prompt_token_ids" not in prompt:
                raise VLLMValidationError(
                    "Qwen4 continuation requires native prompt token IDs.",
                    parameter="continue_final_message",
                )
            prompt["prompt_token_ids"] = _open_assistant_turn(
                prompt["prompt_token_ids"],
                tokenizer,
                continue_reasoning=continue_reasoning,
            )
        if mm_data is not None:
            prompt["multi_modal_data"] = mm_data
        if mm_uuids is not None:
            prompt["multi_modal_uuids"] = mm_uuids
        return prompt

    def render_messages(
        self, messages: list[ChatCompletionMessageParam], params: ChatParams
    ) -> tuple[list[ConversationMessage], DictPrompt]:
        conversation, mm_data, mm_uuids = parse_chat_messages(
            messages,
            self.model_config,
            content_format="openai",
            media_io_kwargs=params.media_io_kwargs,
            mm_processor_kwargs=params.mm_processor_kwargs,
        )
        return conversation, self._encode(conversation, params, mm_data, mm_uuids)

    async def render_messages_async(
        self, messages: list[ChatCompletionMessageParam], params: ChatParams
    ) -> tuple[list[ConversationMessage], DictPrompt]:
        conversation, mm_data, mm_uuids = await parse_chat_messages_async(
            messages,
            self.model_config,
            content_format="openai",
            media_io_kwargs=params.media_io_kwargs,
            mm_processor_kwargs=params.mm_processor_kwargs,
        )
        return conversation, await self._encode_async(
            conversation, params, mm_data, mm_uuids
        )
