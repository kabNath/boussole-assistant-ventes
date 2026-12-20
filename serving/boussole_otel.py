"""Opt-in OTLP instrumentation. Never attach request text, SQL, rows or exception bodies."""
from functools import wraps
import os

def enable(s, mode):
    from opentelemetry import trace
    from opentelemetry.sdk.resources import Resource
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import BatchSpanProcessor
    from opentelemetry.exporter.otlp.proto.grpc.trace_exporter import OTLPSpanExporter
    provider = TracerProvider(resource=Resource.create({"service.name": "boussole-" + mode}))
    provider.add_span_processor(BatchSpanProcessor(
        OTLPSpanExporter(endpoint=os.environ["OTEL_EXPORTER_OTLP_ENDPOINT"]),
        schedule_delay_millis=500))
    tracer = provider.get_tracer("boussole.serving")

    def wrap(obj, attr, name):
        original = getattr(obj, attr)
        @wraps(original)
        def call(*args, **kwargs):
            with tracer.start_as_current_span("boussole." + name, record_exception=False,
                                              set_status_on_exception=False) as span:
                if name == "http":
                    print("BOUSSOLE_TRACE=%032x" % span.get_span_context().trace_id, flush=True)
                if name == "agent.step":
                    action = args[1] if len(args) > 1 else kwargs.get("action")
                    if action in ("run_sql", "list_tables", "describe_table", "sample_values",
                                  "verify", "answer", "decline"):
                        span.set_attribute("boussole.action", action)
                try:
                    result = original(*args, **kwargs)
                except Exception:
                    span.set_status(trace.StatusCode.ERROR)
                    raise
                if name in ("sql.answer", "agent.answer") and isinstance(result, dict):
                    if "error" in result:
                        span.set_status(trace.StatusCode.ERROR)
                    for k in ("generation_ms", "queued_ms", "generated_tokens", "verified"):
                        if isinstance(result.get(k), (int, float, bool)):
                            span.set_attribute("boussole." + k, result[k])
                return result
        setattr(obj, attr, call)

    class QueueLock:
        def __init__(self, lock):
            self.lock = lock
        def __enter__(self):
            with tracer.start_as_current_span("boussole.queue"):
                self.lock.acquire()
            return self
        def __exit__(self, *args):
            self.lock.release()

    engine = s.Handler.engine
    engine._lock = QueueLock(engine._lock)
    wrap(s.Handler, "do_POST", "http")
    if mode == "sql":
        wrap(s.Engine, "answer", "sql.answer")
        wrap(s.Engine, "_generate", "sql.generate")
        wrap(s.RW, "_run", "sql.execute")
    else:
        wrap(s.AgenticEngine, "answer", "agent.answer")
        wrap(s.POL.LLMPolicy, "act", "agent.generate")
        wrap(s.ENV.BoussoleEnv, "step", "agent.step")
