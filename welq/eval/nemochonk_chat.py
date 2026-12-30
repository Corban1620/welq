"""Compatibility wrapper: canonical NemoChonk v15 formatting lives in welq.chat.nemochonk_v15."""
from __future__ import annotations
from welq.chat.nemochonk_v15 import (  # noqa: F401
    FORMAT_VERSION, DEFAULT_REASONING_EFFORT, VALID_REASONING_EFFORTS,
    validate_reasoning_effort, parse_tool_schemas, parse_legacy_function_calls,
    parse_function_responses, normalize_conversation, render_nemochonk_text,
    encode_nemochonk_conversation, encode_chat, NemoChonkOutputParser,
    parse_nemochonk_output,
)
from welq.chat.nemochonk_v15 import (  # noqa: F401
    _wrap_tool, _parse_quoted_string, _parse_call_body, _content_text,
    _normalize_tool_calls, _tool_call_text, _header_end,
)
