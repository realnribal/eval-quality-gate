"""Instrumentation OpenTelemetry et export OTLP (compatible Langfuse & JSONL local)."""

import base64
import json
import os
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from opentelemetry import trace
from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import ReadableSpan, TracerProvider
from opentelemetry.sdk.trace.export import (
    BatchSpanProcessor,
    SimpleSpanProcessor,
    SpanExporter,
    SpanExportResult,
)


class JsonlFileSpanExporter(SpanExporter):
    """Exporteur OpenTelemetry écrivant chaque span terminé dans un fichier JSONL."""

    def __init__(self, output_path: Path) -> None:
        self.output_path = output_path
        self.output_path.parent.mkdir(parents=True, exist_ok=True)

    def export(self, spans: Sequence[ReadableSpan]) -> SpanExportResult:
        lines: list[str] = []
        for span in spans:
            ctx = span.context
            parent = span.parent
            start_ns = span.start_time or 0
            end_ns = span.end_time or start_ns
            record: dict[str, Any] = {
                "name": span.name,
                "trace_id": f"{ctx.trace_id:032x}" if ctx else "",
                "span_id": f"{ctx.span_id:016x}" if ctx else "",
                "parent_span_id": f"{parent.span_id:016x}" if parent else None,
                "start_time_unix_nano": start_ns,
                "end_time_unix_nano": end_ns,
                "duration_ms": round((end_ns - start_ns) / 1_000_000, 3),
                "status": span.status.status_code.name,
                "attributes": dict(span.attributes or {}),
            }
            lines.append(json.dumps(record, ensure_ascii=False))
        with self.output_path.open("a", encoding="utf-8") as fh:
            fh.write("\n".join(lines) + "\n")
        return SpanExportResult.SUCCESS

    def shutdown(self) -> None:
        return None


def resolve_otlp_config() -> tuple[str, dict[str, str]] | None:
    """Résout l'endpoint OTLP et les headers (Langfuse ou collecteur OTel standard)."""
    otlp_endpoint = os.getenv("OTEL_EXPORTER_OTLP_ENDPOINT", "").strip()
    if otlp_endpoint:
        endpoint = (
            otlp_endpoint
            if otlp_endpoint.endswith("/v1/traces")
            else f"{otlp_endpoint.rstrip('/')}/v1/traces"
        )
        return endpoint, {}

    pk = os.getenv("LANGFUSE_PUBLIC_KEY", "").strip()
    sk = os.getenv("LANGFUSE_SECRET_KEY", "").strip()
    if pk and sk:
        host = os.getenv("LANGFUSE_HOST", "https://cloud.langfuse.com").rstrip("/")
        token = base64.b64encode(f"{pk}:{sk}".encode()).decode("ascii")
        return f"{host}/api/public/otel/v1/traces", {"Authorization": f"Basic {token}"}

    return None


def setup_telemetry(
    service_name: str = "eval-quality-gate",
    trace_file: Path | None = None,
) -> tuple[trace.Tracer, Callable[[], None]]:
    """Initialise un TracerProvider isolé avec export JSONL et/ou OTLP Langfuse."""
    resource = Resource.create({"service.name": service_name})
    provider = TracerProvider(resource=resource)

    effective_file = trace_file
    if effective_file is None and os.getenv("EQG_TRACE_FILE"):
        effective_file = Path(os.environ["EQG_TRACE_FILE"])

    if effective_file is not None:
        if effective_file.exists():
            effective_file.unlink()
        provider.add_span_processor(SimpleSpanProcessor(JsonlFileSpanExporter(effective_file)))

    otlp_cfg = resolve_otlp_config()
    if otlp_cfg is not None:
        endpoint, headers = otlp_cfg
        exporter = OTLPSpanExporter(endpoint=endpoint, headers=headers)
        provider.add_span_processor(BatchSpanProcessor(exporter))

    tracer = provider.get_tracer("eqg.telemetry", "0.1.0")
    return tracer, provider.shutdown
