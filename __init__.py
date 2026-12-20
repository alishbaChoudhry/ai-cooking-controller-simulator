"""AI-Powered Automatic Cooking Controller and Live Simulator.

Modules
-------
constants      hard-coded safety limits
schemas        data schema + strict structural validation
validation     allergy / ingredient / pre-flight / recovery validation
simulator      deterministic cooker simulation
controller     execution gate, safety overrides, recovery limit
planner        predefined recipes + Gemini plan generation
critic         Gemini review + mandatory Python validation
recovery       Gemini single-action recovery proposal
gemini_client  Gemini API wrapper and strict JSON policy
config         environment / secrets handling
"""

__version__ = "1.0.0"
