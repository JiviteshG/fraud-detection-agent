"""OpenTelemetry spans. Exported only when OTEL_EXPORTER_OTLP_ENDPOINT is set."""

import functools
import os

from opentelemetry import trace

tracer = trace.get_tracer("fraud_agent")


def setup_tracing(service: str) -> None:
    if not os.environ.get("OTEL_EXPORTER_OTLP_ENDPOINT"):
        return
    from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
    from opentelemetry.sdk.resources import Resource
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import BatchSpanProcessor

    provider = TracerProvider(resource=Resource.create({"service.name": service}))
    provider.add_span_processor(BatchSpanProcessor(OTLPSpanExporter()))
    trace.set_tracer_provider(provider)


def traced(name: str):
    def wrap(fn):
        @functools.wraps(fn)
        def inner(state):
            with tracer.start_as_current_span(name) as span:
                if "case_id" in state:
                    span.set_attribute("case.id", state["case_id"])
                return fn(state)

        return inner

    return wrap
