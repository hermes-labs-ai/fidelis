"""Persistent Chroma settings for explicitly targeted offline maintenance."""

from chromadb.config import Settings
from chromadb.telemetry.product import ProductTelemetryClient, ProductTelemetryEvent
from overrides import override


class OfflineTelemetry(ProductTelemetryClient):
    """Avoid Chroma 0.5 reading its home telemetry ID even when disabled."""

    @override
    def capture(self, event: ProductTelemetryEvent) -> None:
        pass


def offline_settings(*, migrations: str = "validate") -> Settings:
    return Settings(
        anonymized_telemetry=False,
        chroma_product_telemetry_impl="fidelis.chroma_offline.OfflineTelemetry",
        chroma_otel_collection_endpoint="",
        chroma_otel_granularity="none",
        migrations=migrations,
        _env_file=None,
    )
