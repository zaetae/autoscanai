#!/usr/bin/env python3
"""
Patient Authentication Service

Handles Patient ID + PIN authentication with bcrypt hashing.
Provides session token management and rate limiting.

Author: AutoScanAI Team
"""

import secrets
import re
from datetime import datetime, timedelta
from typing import Optional, Dict, Tuple
from dataclasses import dataclass, field

try:
    import bcrypt
    BCRYPT_AVAILABLE = True
except ImportError:
    BCRYPT_AVAILABLE = False
    import hashlib

from .models import Patient, SessionToken
from .database import PatientDatabase


# Configuration
BCRYPT_COST_FACTOR = 12  # Number of bcrypt rounds (2^12 = 4096 iterations)
SESSION_EXPIRY_HOURS = 24
MAX_LOGIN_ATTEMPTS = 5
LOCKOUT_DURATION_MINUTES = 15
TOKEN_LENGTH = 64  # Characters in session token


@dataclass
class LoginAttempt:
    """Track login attempts for rate limiting."""
    patient_id: str
    attempts: int = 0
    last_attempt: datetime = field(default_factory=datetime.now)
    locked_until: Optional[datetime] = None


class AuthenticationError(Exception):
    """Authentication-related errors."""
    pass


class PatientAuthService:
    """
    Patient authentication service.

    Provides:
    - Patient ID + PIN registration
    - Secure login with bcrypt verification
    - Session token management
    - Rate limiting / lockout protection
    """

    def __init__(self, database: PatientDatabase):
        """
        Initialize authentication service.

        Args:
            database: PatientDatabase instance for data access
        """
        self.db = database
        self._sessions: Dict[str, SessionToken] = {}
        self._login_attempts: Dict[str, LoginAttempt] = {}

    # =====================================================================
    # REGISTRATION
    # =====================================================================

    def register_patient(
        self,
        patient_id: str,
        pin: str,
        metadata: Optional[Dict] = None
    ) -> Tuple[Patient, SessionToken]:
        """
        Register a new patient.

        Args:
            patient_id: Human-readable patient identifier (e.g., "PAT-2024-001")
            pin: 4-8 digit PIN
            metadata: Optional additional patient info

        Returns:
            Tuple of (Patient, SessionToken) on success

        Raises:
            AuthenticationError: If validation fails or patient exists
        """
        # Validate patient ID format
        self._validate_patient_id(patient_id)

        # Validate PIN
        self._validate_pin(pin)

        # Check if patient already exists
        if self.db.patient_exists(patient_id):
            raise AuthenticationError(f"Patient ID '{patient_id}' already registered")

        # Hash PIN
        pin_hash = self._hash_pin(pin)

        # Create patient
        patient = self.db.create_patient(
            patient_id=patient_id,
            pin_hash=pin_hash,
            metadata=metadata
        )

        # Create session token
        token = self._create_session(patient)

        return patient, token

    def _validate_patient_id(self, patient_id: str) -> None:
        """Validate patient ID format."""
        if not patient_id:
            raise AuthenticationError("Patient ID is required")

        if len(patient_id) < 3 or len(patient_id) > 50:
            raise AuthenticationError("Patient ID must be 3-50 characters")

        # Allow alphanumeric, hyphens, and underscores
        if not re.match(r'^[A-Za-z0-9_-]+$', patient_id):
            raise AuthenticationError(
                "Patient ID can only contain letters, numbers, hyphens, and underscores"
            )

    def _validate_pin(self, pin: str) -> None:
        """Validate PIN format."""
        if not pin:
            raise AuthenticationError("PIN is required")

        if not pin.isdigit():
            raise AuthenticationError("PIN must contain only digits")

        if len(pin) < 4 or len(pin) > 8:
            raise AuthenticationError("PIN must be 4-8 digits")

    # =====================================================================
    # LOGIN / AUTHENTICATION
    # =====================================================================

    def login(self, patient_id: str, pin: str) -> Tuple[Patient, SessionToken]:
        """
        Authenticate patient with ID and PIN.

        Args:
            patient_id: Patient identifier
            pin: Patient PIN

        Returns:
            Tuple of (Patient, SessionToken) on success

        Raises:
            AuthenticationError: If authentication fails
        """
        # Check rate limiting
        self._check_rate_limit(patient_id)

        # Get patient
        patient = self.db.get_patient_by_id(patient_id)

        if patient is None:
            self._record_failed_attempt(patient_id)
            raise AuthenticationError("Invalid patient ID or PIN")

        # Verify PIN
        if not self._verify_pin(pin, patient.pin_hash):
            self._record_failed_attempt(patient_id)
            raise AuthenticationError("Invalid patient ID or PIN")

        # Clear failed attempts on successful login
        self._clear_login_attempts(patient_id)

        # Create session
        token = self._create_session(patient)

        return patient, token

    def logout(self, token: str) -> bool:
        """
        Invalidate a session token.

        Args:
            token: Session token to invalidate

        Returns:
            True if token was invalidated
        """
        if token in self._sessions:
            del self._sessions[token]
            return True
        return False

    def validate_session(self, token: str) -> Optional[Patient]:
        """
        Validate session token and return associated patient.

        Args:
            token: Session token to validate

        Returns:
            Patient object if valid, None otherwise
        """
        session = self._sessions.get(token)

        if session is None:
            return None

        if session.is_expired():
            del self._sessions[token]
            return None

        return self.db.get_patient_by_db_id(session.patient_db_id)

    def get_session(self, token: str) -> Optional[SessionToken]:
        """
        Get session info by token.

        Args:
            token: Session token

        Returns:
            SessionToken if valid, None otherwise
        """
        session = self._sessions.get(token)

        if session is None or session.is_expired():
            return None

        return session

    # =====================================================================
    # PASSWORD HASHING
    # =====================================================================

    def _hash_pin(self, pin: str) -> str:
        """Hash PIN using bcrypt."""
        if BCRYPT_AVAILABLE:
            salt = bcrypt.gensalt(rounds=BCRYPT_COST_FACTOR)
            return bcrypt.hashpw(pin.encode('utf-8'), salt).decode('utf-8')
        else:
            # Fallback to SHA-256 if bcrypt not available
            # NOTE: This is less secure than bcrypt
            return hashlib.sha256(pin.encode('utf-8')).hexdigest()

    def _verify_pin(self, pin: str, pin_hash: str) -> bool:
        """Verify PIN against hash."""
        if BCRYPT_AVAILABLE:
            try:
                return bcrypt.checkpw(pin.encode('utf-8'), pin_hash.encode('utf-8'))
            except Exception:
                return False
        else:
            # Fallback verification
            return hashlib.sha256(pin.encode('utf-8')).hexdigest() == pin_hash

    # =====================================================================
    # SESSION MANAGEMENT
    # =====================================================================

    def _create_session(self, patient: Patient) -> SessionToken:
        """Create new session token for patient."""
        token = secrets.token_urlsafe(TOKEN_LENGTH)
        now = datetime.now()

        session = SessionToken(
            token=token,
            patient_db_id=patient.id,
            patient_id=patient.patient_id,
            created_at=now,
            expires_at=now + timedelta(hours=SESSION_EXPIRY_HOURS)
        )

        self._sessions[token] = session
        return session

    def refresh_session(self, token: str) -> Optional[SessionToken]:
        """
        Refresh session expiry time.

        Args:
            token: Session token to refresh

        Returns:
            Updated SessionToken or None if invalid
        """
        session = self._sessions.get(token)

        if session is None or session.is_expired():
            return None

        # Extend expiry
        session.expires_at = datetime.now() + timedelta(hours=SESSION_EXPIRY_HOURS)
        return session

    # =====================================================================
    # RATE LIMITING
    # =====================================================================

    def _check_rate_limit(self, patient_id: str) -> None:
        """Check if patient is rate limited."""
        attempt = self._login_attempts.get(patient_id)

        if attempt is None:
            return

        # Check if locked out
        if attempt.locked_until and datetime.now() < attempt.locked_until:
            remaining = (attempt.locked_until - datetime.now()).seconds // 60
            raise AuthenticationError(
                f"Account temporarily locked. Try again in {remaining + 1} minutes."
            )

        # Reset if lockout expired
        if attempt.locked_until and datetime.now() >= attempt.locked_until:
            self._clear_login_attempts(patient_id)

    def _record_failed_attempt(self, patient_id: str) -> None:
        """Record failed login attempt."""
        attempt = self._login_attempts.get(patient_id)

        if attempt is None:
            attempt = LoginAttempt(patient_id=patient_id)
            self._login_attempts[patient_id] = attempt

        attempt.attempts += 1
        attempt.last_attempt = datetime.now()

        # Lock account if too many attempts
        if attempt.attempts >= MAX_LOGIN_ATTEMPTS:
            attempt.locked_until = datetime.now() + timedelta(minutes=LOCKOUT_DURATION_MINUTES)

    def _clear_login_attempts(self, patient_id: str) -> None:
        """Clear login attempts for patient."""
        if patient_id in self._login_attempts:
            del self._login_attempts[patient_id]

    # =====================================================================
    # PIN MANAGEMENT
    # =====================================================================

    def change_pin(
        self,
        patient_id: str,
        current_pin: str,
        new_pin: str
    ) -> bool:
        """
        Change patient PIN.

        Args:
            patient_id: Patient identifier
            current_pin: Current PIN for verification
            new_pin: New PIN to set

        Returns:
            True if PIN changed successfully

        Raises:
            AuthenticationError: If verification fails
        """
        # Verify current credentials
        patient = self.db.get_patient_by_id(patient_id)

        if patient is None:
            raise AuthenticationError("Patient not found")

        if not self._verify_pin(current_pin, patient.pin_hash):
            raise AuthenticationError("Current PIN is incorrect")

        # Validate new PIN
        self._validate_pin(new_pin)

        # Hash and update
        new_hash = self._hash_pin(new_pin)

        # Update in database (need to add this method)
        from .database import PatientDatabase
        with self.db._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute(
                "UPDATE patients SET pin_hash = ? WHERE patient_id = ?",
                (new_hash, patient_id)
            )
            return cursor.rowcount > 0

    # =====================================================================
    # UTILITY METHODS
    # =====================================================================

    def generate_patient_id(self, prefix: str = "PAT") -> str:
        """
        Generate a unique patient ID.

        Args:
            prefix: ID prefix (default: "PAT")

        Returns:
            Unique patient ID like "PAT-2024-001"
        """
        year = datetime.now().year
        base_id = f"{prefix}-{year}-"

        # Find next available number
        counter = 1
        while self.db.patient_exists(f"{base_id}{counter:03d}"):
            counter += 1

        return f"{base_id}{counter:03d}"

    def cleanup_expired_sessions(self) -> int:
        """
        Remove expired sessions from memory.

        Returns:
            Number of sessions removed
        """
        now = datetime.now()
        expired = [
            token for token, session in self._sessions.items()
            if session.expires_at < now
        ]

        for token in expired:
            del self._sessions[token]

        return len(expired)

    def get_active_session_count(self) -> int:
        """Get number of active (non-expired) sessions."""
        now = datetime.now()
        return sum(1 for s in self._sessions.values() if s.expires_at > now)
