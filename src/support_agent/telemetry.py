"""Tracing with OpenTelemetry, following the GenAI semantic conventions.

Pinned convention version: OTel GenAI semconv as of semantic-conventions-genai v0.x
(Development status, attribute names may change; this file is the only place they live).

Tracing is on when OTEL_EXPORTER_OTLP_ENDPOINT is set (e.g. Langfuse's OTLP endpoint,
https://cloud.langfuse.com/api/public/otel, with OTEL_EXPORTER_OTLP_HEADERS for auth).
Otherwise every function here is a cheap no-op.
"""

from __future__ import annotations

import contextlib
import os
from typing import Any, Iterator

GENAI_SEMCONV_NOTE = "gen_ai.* attributes per OTel GenAI semconv (Development), pinned 2026-12"

_tracer = None


def setup(service_name: str = "support-agent") -> bool:
    """Configure the global tracer. Returns True if traces will be exported."""
    global _tracer
    if not os.environ.get("OTEL_EXPORTER_OTLP_ENDPOINT"):
        return False
    try:
        from opentelemetry import trace
        from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
        from opentelemetry.sdk.resources import Resource
        from opentelemetry.sdk.trace import TracerProvider
        from opentelemetry.sdk.trace.export import BatchSpanProcessor
    except ImportError:
        return False
    provider = TracerProvider(resource=Resource.create({"service.name": service_name}))
    provider.add_span_processor(BatchSpanProcessor(OTLPSpanExporter()))
    trace.set_tracer_provider(provider)
    _tracer = trace.get_tracer("support_agent")
    return True


@contextlib.contextmanager
def span(name: str, **attrs: Any) -> Iterator[Any]:
    if _tracer is None:
        yield None
        return
    with _tracer.start_as_current_span(name) as s:
        for k, v in attrs.items():
            if v is not None:
                s.set_attribute(k, v)
        yield s


def set_attrs(s: Any, **attrs: Any) -> None:
    if s is None:
        return
    for k, v in attrs.items():
        if v is not None:
            s.set_attribute(k, v)


def llm_span_attrs(resp: Any) -> dict:
    """GenAI attributes for a finished model call."""
    return {
        "gen_ai.request.model": getattr(resp, "model", None),
        "gen_ai.usage.input_tokens": getattr(resp, "prompt_tokens", None),
        "gen_ai.usage.output_tokens": getattr(resp, "completion_tokens", None),
        "gen_ai.response.finish_reasons": [resp.finish_reason] if getattr(resp, "finish_reason", None) else None,
        "app.cost_usd": getattr(resp, "cost", None),
        "app.cached": getattr(resp, "cached", None),
        "app.fallback_used": getattr(resp, "fallback_used", None),
    }
