"""LLM output contracts. IDs and timestamps we already know are never asked of the model."""

from typing import Literal
from uuid import UUID

from pydantic import BaseModel, Field

Severity = Literal["LOW", "MEDIUM", "HIGH", "CRITICAL"]
Certainty = Literal["suspected", "possible", "confirmed_by_visual_evidence", "inconclusive"]
SEVERITY_RANK: dict[str, int] = {"LOW": 0, "MEDIUM": 1, "HIGH": 2, "CRITICAL": 3}


class PersonObservation(BaseModel):
    person_reference: str = Field(description="Neutral label such as 'Person 1'")
    appearance_description: str
    clothing_description: str
    position: str
    posture: str
    observable_activity: str


class ObjectObservation(BaseModel):
    object_name: str
    category: str
    confidence: float = Field(ge=0, le=1)
    position: str
    description: str


class ActionObservation(BaseModel):
    actor: str
    action: str


class InteractionObservation(BaseModel):
    participants: list[str]
    description: str


class EnvironmentObservation(BaseModel):
    setting: Literal["indoor", "outdoor", "unknown"]
    scene_type: str
    lighting: str
    visibility: str
    conditions: str


class EventObservation(BaseModel):
    event_type: str
    description: str
    severity: Severity
    certainty: Certainty
    confidence: float = Field(ge=0, le=1)
    evidence: list[str]


class SafetyAssessment(BaseModel):
    risk_detected: bool
    risk_categories: list[str]
    risk_level: Literal["NONE", "LOW", "MEDIUM", "HIGH", "CRITICAL"]
    explanation: str
    requires_alert: bool


class FrameObservation(BaseModel):
    scene_description: str = Field(min_length=1)
    people: list[PersonObservation]
    objects: list[ObjectObservation]
    actions: list[ActionObservation]
    interactions: list[InteractionObservation]
    environment: EnvironmentObservation
    events: list[EventObservation]
    safety_assessment: SafetyAssessment
    confidence: float = Field(ge=0, le=1)


class BatchFrameObservation(FrameObservation):
    frame_index: int = Field(description="The number of the frame this describes")


class BatchObservation(BaseModel):
    frames: list[BatchFrameObservation]


class FrameAnalysis(FrameObservation):
    media_id: UUID
    frame_id: UUID
    timestamp_seconds: float


class TemporalEvent(EventObservation):
    start_timestamp: float
    end_timestamp: float
    ongoing: bool = Field(description="True if still happening in the last frame shown")


class TemporalAssessment(BaseModel):
    events: list[TemporalEvent]
