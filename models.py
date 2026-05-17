# models.py
# structured data models for the application

from __future__ import annotations
from pydantic import BaseModel, Field
from typing import Optional


class TimeLineEntry(BaseModel):
    """ Stores an event in the timeline"""

    date: str = Field(description = "The date of the event") # when it happened
    event: str = Field(description = "Short description of the event") # short label for the event
    details: str = Field(description = "Concise description of the event") # what actually happened
    source_document: str = Field(description = "The source document / filename for this event") # which document this came from
    symptoms: Optional[str] = Field(default = None, description = "List of symptoms associated with this event") # pain scores if mentioned


class SearchResult(BaseModel):
    """ Stores a search result for a given query returned by retrieval tool """
    # used internally in Python to handle retrieval results cleanly

    document: str # which document the chunk came from
    content: str # the actual text of the chunk
    score: float # how relevant BM25 thinks it is


class InjuryTimeline(BaseModel):
    """ Stores the entire injury timeline for a patient """
    # this is the main data structure that will be used to generate the final report

    claimant_name: str = Field(description = "Full name of the claimant") # name of the patient
    incident_date: str = Field(description = "Date of the incident") # when the injury occurred
    incident_summary: str = Field(description = "Brief summary of the incident") # brief description of how the injury happened
    timeline: list[TimeLineEntry] = Field(description = "List of events in the injury timeline in chronological order") # the full list of TimelineEntry objects
    prognosis: str = Field(description = "Prognosis for the injury as stated by the physician") # what doctors said about recovery
    documents_used: list[str] = Field(description = "List of source documents used to construct the timeline") # which documents were used to build the timeline
    notes: Optional[str] = Field(default = None, description = "Additional notes or comments about the timeline") # any extra notes
