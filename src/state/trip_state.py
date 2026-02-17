from __future__ import annotations

import uuid
from datetime import date, datetime
from enum import Enum
from typing import Any

from pydantic import BaseModel, Field


class BookingStatus(str, Enum):
    PENDING = "pending"
    SEARCHING = "searching"
    OPTIONS_FOUND = "options_found"
    SELECTED = "selected"
    PRICE_VERIFIED = "price_verified"
    BOOKED = "booked"
    FAILED = "failed"


class PaymentStatus(str, Enum):
    NOT_STARTED = "not_started"
    INTENT_CREATED = "intent_created"
    CONFIRMED = "confirmed"
    FAILED = "failed"
    REFUNDED = "refunded"


class TravelDates(BaseModel):
    start: date | None = None
    end: date | None = None
    flex_window: int = 0  # days of flexibility


class Traveler(BaseModel):
    name: str
    age: int | None = None
    passport_number: str | None = None


class FlightOption(BaseModel):
    flight_id: str
    airline: str
    departure: str
    arrival: str
    departure_time: str
    arrival_time: str
    price: float
    currency: str = "USD"
    stops: int = 0
    duration_minutes: int | None = None


class FlightState(BaseModel):
    options: list[FlightOption] = Field(default_factory=list)
    selected_option: FlightOption | None = None
    pricing_valid_until: datetime | None = None
    booking_status: BookingStatus = BookingStatus.PENDING
    booking_id: str | None = None


class HotelOption(BaseModel):
    hotel_id: str
    name: str
    location: str
    price_per_night: float
    currency: str = "USD"
    rating: float | None = None
    amenities: list[str] = Field(default_factory=list)


class HotelState(BaseModel):
    options: list[HotelOption] = Field(default_factory=list)
    selected_option: HotelOption | None = None
    booking_status: BookingStatus = BookingStatus.PENDING
    booking_id: str | None = None


class Attraction(BaseModel):
    attraction_id: str
    name: str
    location: str
    price: float = 0.0
    currency: str = "USD"
    booked: bool = False


class PaymentState(BaseModel):
    status: PaymentStatus = PaymentStatus.NOT_STARTED
    idempotency_key: str | None = None
    payment_intent_id: str | None = None
    total_amount: float | None = None
    currency: str = "USD"


class AuditEntry(BaseModel):
    timestamp: datetime = Field(default_factory=datetime.utcnow)
    node: str
    action: str
    details: dict[str, Any] = Field(default_factory=dict)
    prompt_version: str | None = None


class TripState(BaseModel):
    session_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    user_id: str = ""
    destination: str = ""
    dates: TravelDates = Field(default_factory=TravelDates)
    travelers: list[Traveler] = Field(default_factory=list)
    budget: float | None = None
    constraints: dict[str, Any] = Field(default_factory=dict)
    flight: FlightState = Field(default_factory=FlightState)
    hotel: HotelState = Field(default_factory=HotelState)
    attractions: list[Attraction] = Field(default_factory=list)
    payment: PaymentState = Field(default_factory=PaymentState)
    itinerary_summary: str = ""
    audit_log: list[AuditEntry] = Field(default_factory=list)
    current_node: str = ""
    error: str | None = None
    escalation: bool = False
