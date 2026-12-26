"""Framework-free backend domain services (zero FastAPI imports)."""

from backend.app.services import input_guard

__all__ = ["input_guard"]
