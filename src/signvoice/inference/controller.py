"""Manage application state for the SignVoice inference pipeline.

Defines the application modes, the snapshot submitted for translation, and the
controller that holds the current query, response, and error.
"""

from dataclasses import dataclass, field
from enum import Enum, auto
from threading import RLock


class AppMode(Enum):
    """Represent the current application mode.

    Members:
        LISTENING: Glosses can be added and the query can be submitted.
        EDITING: Correction letters can be added.
        PROCESSING: A query has been submitted and awaits a response.
        SPEAKING: A response has been stored and is being handled.
        ERROR: An error has been recorded.
        STOPPED: The application has been stopped.
    """

    LISTENING = auto()
    EDITING = auto()
    PROCESSING = auto()
    SPEAKING = auto()
    ERROR = auto()
    STOPPED = auto()


@dataclass
class QuerySubmission:
    """Store a copy of a query submitted for translation.

    Attributes:
        glosses (list[str]): Dynamic sign glosses in the order they were added.
        corrections (str): Letters added in editing mode.
    """

    glosses: list[str]
    corrections: str


@dataclass
class Controller:
    """Manage application modes and the current translation query.

    Public methods use a reentrant lock to guard state access. Direct attribute
    access is not locked.

    Attributes:
        mode (AppMode): Current application mode.
        glosses (list[str]): Uppercase dynamic sign glosses.
        corrections (str): Uppercase letters added in editing mode.
        response (str): Stored English response, or an empty string.
        error (str): Stored error message, or an empty string.
    """

    mode: AppMode = AppMode.LISTENING
    glosses: list[str] = field(default_factory=list)
    corrections: str = ""
    response: str = ""
    error: str = ""

    def __post_init__(self):
        """Create the lock after dataclass initialization."""

        self._lock = RLock()

    def add_gloss(self, gloss: str) -> None:
        """Append a gloss in uppercase while listening.

        Empty values and calls in other modes are ignored.

        Args:
            gloss (str): Recognized sign gloss.
        """
        with self._lock:
            if self.mode != AppMode.LISTENING:
                return

            if gloss:
                self.glosses.append(gloss.upper())

    def add_letter(self, letter: str) -> None:
        """Append a letter in uppercase while editing.

        Empty values and calls in other modes are ignored.

        Args:
            letter (str): Recognized letter.
        """
        with self._lock:
            if self.mode != AppMode.EDITING:
                return

            if letter:
                self.corrections += letter.upper()

    def enter_edit_mode(self) -> bool:
        """Switch from listening to editing and clear the error.

        Returns:
            bool: ``True`` if the mode changed; otherwise, ``False``.
        """
        with self._lock:
            if self.mode != AppMode.LISTENING:
                return False

            self.mode = AppMode.EDITING
            self.error = ""
            return True

    def finish_editing(self) -> bool:
        """Return from editing to listening.

        Returns:
            bool: ``True`` if the mode changed; otherwise, ``False``.
        """
        with self._lock:
            if self.mode != AppMode.EDITING:
                return False

            self.mode = AppMode.LISTENING
            return True

    def backspace(self) -> None:
        """Delete the last item from the buffer for the current mode.

        Removes a letter while editing or a gloss while listening. Other modes are
        unaffected.
        """
        with self._lock:
            if self.mode == AppMode.EDITING:
                self.corrections = self.corrections[:-1]

            elif self.mode == AppMode.LISTENING and self.glosses:
                self.glosses.pop()

    def clear_query(self) -> None:
        """Clear the query, response, and error while listening or editing."""
        with self._lock:
            if self.mode in (AppMode.LISTENING, AppMode.EDITING):
                self.glosses.clear()
                self.corrections = ""
                self.response = ""
                self.error = ""

    def submit_query(self) -> QuerySubmission | None:
        """Copy the current query and enter processing mode.

        The buffers are kept until the response is finished or the query is cleared.

        Returns:
            QuerySubmission | None: Submitted query, or ``None`` if the mode is not
            listening or both buffers are empty.
        """
        with self._lock:
            if self.mode != AppMode.LISTENING:
                return None

            if not self.glosses and not self.corrections:
                return None

            submission = QuerySubmission(
                glosses=self.glosses.copy(),
                corrections=self.corrections,
            )

            self.mode = AppMode.PROCESSING
            self.error = ""

            return submission

    def set_response(self, response: str) -> None:
        """Store a response and enter speaking mode from any mode.

        Args:
            response (str): English response.
        """
        with self._lock:
            self.response = response
            self.mode = AppMode.SPEAKING

    def finish_response(self) -> None:
        """Enter listening mode and clear the query buffers.

        The response is kept. The current mode is not checked.
        """
        with self._lock:
            self.mode = AppMode.LISTENING
            self.glosses.clear()
            self.corrections = ""

    def set_error(self, message: str) -> None:
        """Store an error message and enter error mode from any mode.

        Args:
            message (str): Error description.
        """
        with self._lock:
            self.error = message
            self.mode = AppMode.ERROR

    def recover(self) -> None:
        """Clear the error and enter listening mode.

        The query buffers and response are kept. The current mode is not checked.
        """
        with self._lock:
            self.error = ""
            self.mode = AppMode.LISTENING

    def stop(self) -> None:
        """Enter stopped mode."""
        with self._lock:
            self.mode = AppMode.STOPPED

    def snapshot(self) -> dict:
        """Return a copy of the state taken under the lock.

        Returns:
            dict[str, AppMode | list[str] | str]: Values keyed by ``mode``,
            ``glosses``, ``corrections``, ``response``, and ``error``.
        """
        with self._lock:
            return {
                "mode": self.mode,
                "glosses": self.glosses.copy(),
                "corrections": self.corrections,
                "response": self.response,
                "error": self.error,
            }