"""Exception types shared across modules."""
from __future__ import annotations


class CookingControllerError(Exception):
    """Base class for all application errors."""


class AIServiceError(CookingControllerError):
    """Gemini is unavailable, not configured, timed out or returned an API error."""


class InvalidAIResponse(AIServiceError):
    """Gemini answered, but the output was invalid even after one corrective retry."""


class SimulatorError(CookingControllerError):
    """A command cannot be applied to the simulated cooker (e.g. capacity exceeded)."""


class ExecutionBlocked(CookingControllerError):
    """The execution gate refused to start or continue a plan."""
