"""Coordinate real-time sign recognition and translation for SignVoice.

Connects camera input, feature extraction, sign segmentation, model inference,
prediction smoothing, and application state. In listening mode, dynamic features
are segmented and classified as glosses. In editing mode, static features are
classified as letters. Translation and speech run on a background thread so the
camera loop does not wait for them.

Typical usage:

    inference = SignVoiceInference(
        static_model=static_model,
        dynamic_model=dynamic_model,
        static_smoother=static_smoother,
        dynamic_smoother=dynamic_smoother,
        feature_extractor=feature_extractor,
        segmenter=segmenter,
        llm_service=llm_service,
    )
    inference.run()
"""

from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from enum import Enum, auto
from typing import Protocol

import cv2
import numpy as np

from signvoice.inference.controller import (
    AppMode,
    Controller,
    QuerySubmission,
)


@dataclass
class FrameFeatures:
    """Store the features extracted from one camera frame.

    Attributes:
        static (np.ndarray | None): Feature vector for the static MLP, or ``None``
            when unavailable.
        dynamic (np.ndarray | None): Feature vector for the dynamic LSTM pipeline,
            or ``None`` when unavailable.
    """

    static: np.ndarray | None
    dynamic: np.ndarray | None


class FeatureExtractor(Protocol):
    """Define the interface for frame-based feature extraction.

    Implementations return the features used by the static and dynamic models.

    Methods:
        process: Extract features from a camera frame.
    """

    def process(self, frame: np.ndarray) -> FrameFeatures | None:
        """Extract static and dynamic features from a frame.

        Args:
            frame (np.ndarray): Camera image. The application passes it horizontally
                flipped.

        Returns:
            FrameFeatures | None: Extracted features, or ``None`` when no features are
            available for the frame.
        """
        ...


class SignSegmenter(Protocol):
    """Define the interface for dynamic sign segmentation.

    Implementations collect per-frame features and return completed sequences.

    Methods:
        update: Add features and return a sequence when one is complete.
        reset: Discard the current sequence.
    """

    def update(
        self,
        features: np.ndarray,
    ) -> np.ndarray | None:
        """Add one frame of features to the current sequence.

        Args:
            features (np.ndarray): Dynamic features from one frame.

        Returns:
            np.ndarray | None: Completed sign sequence, or ``None`` if no sequence is
            ready.
        """
        ...

    def reset(self) -> None:
        """Clear the current sequence."""
        ...


class PipelineStage(Enum):
    """Represent the stage of background query processing.

    Members:
        IDLE: No translation or speech task is being tracked.
        TRANSLATING: Waiting for the translation task.
        SPEAKING: Waiting for the speech task.
    """

    IDLE = auto()
    TRANSLATING = auto()
    SPEAKING = auto()


class SignVoiceInference:
    """Coordinate real-time sign recognition and translation.

    Routes camera features to the model for the active application mode and sends
    submitted queries through translation and optional speech.

    Attributes:
        static_model (object): Static model wrapper providing ``predict_proba()``.
        dynamic_model (object): Dynamic model wrapper providing ``predict_proba()``.
        static_smoother (PredictionSmoother): Smoother for letter predictions.
        dynamic_smoother (PredictionSmoother): Smoother for gloss predictions.
        feature_extractor (FeatureExtractor): Per-frame feature extractor.
        segmenter (SignSegmenter): Dynamic sign segmenter.
        llm_service (object): Service providing ``translate_gloss()``.
        tts_service (object | None): Service providing ``speak()``, or ``None``.
        controller (Controller): Application state controller.
        camera_index (int): OpenCV camera device index.
        window_name (str): Title of the display window.
        executor (ThreadPoolExecutor): Single worker for translation and speech.
        translation_future (Future | None): Tracked translation task.
        speech_future (Future | None): Tracked speech task.
        pipeline_stage (PipelineStage): Current background processing stage.
    """

    def __init__(
        self,
        static_model,
        dynamic_model,
        static_smoother,
        dynamic_smoother,
        feature_extractor: FeatureExtractor,
        segmenter: SignSegmenter,
        llm_service,
        tts_service=None,
        camera_index: int = 0,
        window_name: str = "SignVoice",
    ):
        """Initialize the application without opening the camera.

        Args:
            static_model (object): Static model wrapper providing ``predict_proba()``.
            dynamic_model (object): Dynamic model wrapper providing ``predict_proba()``.
            static_smoother (PredictionSmoother): Smoother for letter predictions.
            dynamic_smoother (PredictionSmoother): Smoother for gloss predictions.
            feature_extractor (FeatureExtractor): Per-frame feature extractor.
            segmenter (SignSegmenter): Dynamic sign segmenter.
            llm_service (object): Service providing ``translate_gloss()``.
            tts_service (object | None): Optional speech service. If ``None``,
                responses are not spoken.
            camera_index (int): OpenCV camera device index.
            window_name (str): Title of the display window.
        """

        self.static_model = static_model
        self.dynamic_model = dynamic_model

        self.static_smoother = static_smoother
        self.dynamic_smoother = dynamic_smoother

        self.feature_extractor = feature_extractor
        self.segmenter = segmenter

        self.llm_service = llm_service
        self.tts_service = tts_service

        self.controller = Controller()

        self.camera_index = camera_index
        self.window_name = window_name

        # One worker keeps background tasks running one at a time.
        self.executor = ThreadPoolExecutor(max_workers=1)

        self.translation_future: Future | None = None
        self.speech_future: Future | None = None

        self.pipeline_stage = PipelineStage.IDLE

        self._previous_mode = self.controller.mode
        self._running = False

    def _handle_mode_change(self) -> None:
        """Reset temporal inference state after a mode change.

        Clears both smoothers and the segmenter so earlier predictions do not carry
        into the new mode.
        """
        current_mode = self.controller.snapshot()["mode"]

        if current_mode == self._previous_mode:
            return

        self.static_smoother.reset()
        self.dynamic_smoother.reset()
        self.segmenter.reset()

        self._previous_mode = current_mode

    def _process_static(self, features: np.ndarray) -> None:
        """Classify static features and add any emitted letter to the controller.

        Args:
            features (np.ndarray): Static feature vector.
        """
        probabilities = self.static_model.predict_proba(features)

        result = self.static_smoother.update(
            probabilities,
            timestamp=__import__("time").monotonic(),
        )

        if result.emitted and result.label is not None:
            self.controller.add_letter(result.label)

    def _process_dynamic(self, features: np.ndarray) -> None:
        """Segment dynamic features and classify each completed sequence.

        An emitted label is added to the controller as a gloss. Sequences that are
        empty or not two-dimensional are ignored.

        Args:
            features (np.ndarray): Dynamic features from one frame.
        """
        sequence = self.segmenter.update(features)

        if sequence is None:
            return

        sequence = np.asarray(sequence, dtype=np.float32)

        if sequence.ndim != 2 or sequence.shape[0] == 0:
            return

        probabilities = self.dynamic_model.predict_proba(sequence)

        result = self.dynamic_smoother.update(
            probabilities,
            timestamp=__import__("time").monotonic(),
        )

        if result.emitted and result.label is not None:
            self.controller.add_gloss(result.label)

    def _process_frame(self, frame: np.ndarray) -> None:
        """Extract features and route them according to the active mode.

        Frames are ignored outside listening and editing modes.

        Args:
            frame (np.ndarray): Camera image.
        """
        state = self.controller.snapshot()
        mode = state["mode"]

        if mode not in (AppMode.LISTENING, AppMode.EDITING):
            return

        features = self.feature_extractor.process(frame)

        if features is None:
            if mode == AppMode.EDITING:
                self.static_smoother.skip()

            return

        if mode == AppMode.LISTENING:
            if features.dynamic is not None:
                self._process_dynamic(features.dynamic)

        elif mode == AppMode.EDITING:
            if features.static is not None:
                self._process_static(features.static)
            else:
                self.static_smoother.skip()

    def _translate(self, submission: QuerySubmission) -> str:
        """Translate a submitted query using the LLM service.

        Args:
            submission (QuerySubmission): Glosses and corrections to translate.

        Returns:
            str: Response from the translation service.
        """
        return self.llm_service.translate_gloss(
            glosses=submission.glosses,
            corrections=submission.corrections,
        )

    def _submit_query(self) -> None:
        """Submit the current query for background translation.

        Does nothing further if the controller returns no submission.
        """
        submission = self.controller.submit_query()

        if submission is None:
            return

        self.translation_future = self.executor.submit(
            self._translate,
            submission,
        )

        self.pipeline_stage = PipelineStage.TRANSLATING

    def _poll_background_tasks(self) -> None:
        """Advance the pipeline when a background task has finished.

        A completed translation is stored and, if a speech service exists, spoken.
        Task failures and empty responses are reported to the controller.
        """
        if self.pipeline_stage == PipelineStage.TRANSLATING:
            if (
                self.translation_future is None
                or not self.translation_future.done()
            ):
                return

            try:
                response = self.translation_future.result()

                if not response:
                    raise ValueError("LLM returned an empty response.")

                self.controller.set_response(response)

                if self.tts_service is not None:
                    self.speech_future = self.executor.submit(
                        self.tts_service.speak,
                        response,
                    )

                    self.pipeline_stage = PipelineStage.SPEAKING
                else:
                    self.controller.finish_response()
                    self.pipeline_stage = PipelineStage.IDLE

            except Exception as exc:
                self.controller.set_error(str(exc))
                self.pipeline_stage = PipelineStage.IDLE

        elif self.pipeline_stage == PipelineStage.SPEAKING:
            if self.speech_future is None:
                return

            if not self.speech_future.done():
                return

            try:
                self.speech_future.result()
                self.controller.finish_response()

            except Exception as exc:
                self.controller.set_error(str(exc))

            finally:
                self.pipeline_stage = PipelineStage.IDLE
                self.speech_future = None
                self.translation_future = None

    def _handle_key(self, key: int) -> None:
        """Apply the keyboard command for the current mode.

        ``q`` quits in any mode. Listening mode supports ``e`` (edit), Enter (submit),
        ``c`` (clear), and Backspace. Editing mode supports Esc (finish), ``c``, and
        Backspace. Error mode supports ``r`` (recover).

        Args:
            key (int): Key code returned by ``cv2.waitKey()``.
        """
        key &= 0xFF

        if key == ord("q"):
            self._running = False
            self.controller.stop()
            return

        mode = self.controller.snapshot()["mode"]

        if mode == AppMode.LISTENING:

            if key == ord("e"):
                self.controller.enter_edit_mode()

            elif key == 13:  # ENTER
                self._submit_query()

            elif key == ord("c"):
                self.controller.clear_query()

            elif key == 8:  # BACKSPACE
                self.controller.backspace()

        elif mode == AppMode.EDITING:

            if key == 27:  # ESC
                self.controller.finish_editing()

            elif key == 8:
                self.controller.backspace()

            elif key == ord("c"):
                self.controller.clear_query()

        elif mode == AppMode.ERROR:

            if key == ord("r"):
                self.controller.recover()

    def _draw_interface(self, frame: np.ndarray) -> np.ndarray:
        """Draw the application state onto a frame.

        Args:
            frame (np.ndarray): Camera image, modified in place.

        Returns:
            np.ndarray: The same frame with the text overlay.
        """
        state = self.controller.snapshot()

        mode = state["mode"].name
        glosses = " ".join(state["glosses"])
        corrections = state["corrections"]
        response = state["response"]
        error = state["error"]

        cv2.putText(
            frame,
            f"Mode: {mode}",
            (20, 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2,
        )

        cv2.putText(
            frame,
            f"Glosses: {glosses[-70:]}",
            (20, 75),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 255),
            1,
        )

        cv2.putText(
            frame,
            f"Corrections: {corrections[-50:]}",
            (20, 110),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 255),
            1,
        )

        if response:
            cv2.putText(
                frame,
                f"English: {response[:65]}",
                (20, 150),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (0, 255, 255),
                1,
            )

        if error:
            cv2.putText(
                frame,
                f"Error: {error[:65]}",
                (20, 190),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 0, 255),
                1,
            )

        return frame


    def run(self) -> None:
        """Run the camera loop until quit or a frame cannot be read.

        Releases the camera, closes OpenCV windows, and shuts down the executor on
        exit without waiting for a running task.

        Raises:
            RuntimeError: If the camera cannot be opened.
        """
        camera = cv2.VideoCapture(self.camera_index)

        if not camera.isOpened():
            raise RuntimeError("Unable to open camera.")

        self._running = True

        try:
            while self._running:
                success, frame = camera.read()

                if not success:
                    break

                # Mirror the image; features are extracted from this flipped frame.
                frame = cv2.flip(frame, 1)

                self._handle_mode_change()

                self._process_frame(frame)

                self._poll_background_tasks()

                frame = self._draw_interface(frame)

                cv2.imshow(self.window_name, frame)

                key = cv2.waitKey(1)

                if key != -1:
                    self._handle_key(key)

        finally:
            self._running = False
            camera.release()
            cv2.destroyAllWindows()
            self.executor.shutdown(
                wait=False,
                cancel_futures=True,
            )