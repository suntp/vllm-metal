# SPDX-License-Identifier: Apache-2.0
"""Use Qwen4's native chat encoder and preserve parsed media for vLLM."""

from __future__ import annotations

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
        apply_chat_template = self.get_tokenizer().apply_chat_template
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
        if kwargs.pop("continue_final_message", False):
            raise VLLMValidationError(
                "Qwen4 cannot continue a final message.",
                parameter="continue_final_message",
            )
        if "thinking" in kwargs:
            kwargs["enable_thinking"] = kwargs.pop("thinking")
        if kwargs.get("reasoning_effort") == "none":
            kwargs["reasoning_effort"] = "off"
        kwargs = {
            key: value
            for key, value in kwargs.items()
            if supports_kw(apply_chat_template, key, allow_var_kwargs=False)
        }
        kwargs["tokenize"] = True
        prompt = parse_dec_only_prompt(apply_chat_template(conversation, **kwargs))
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
