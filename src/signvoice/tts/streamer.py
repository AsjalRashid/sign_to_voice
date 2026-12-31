import queue
import re
import threading
from typing import Iterator
from signvoice.tts.tts_client import BaseTTS


class LLMVoiceStreamer:
    """Streams LLM text chunks into a TTS engine sentence-by-sentence."""

    # Splits on ., !, ?, or newlines followed by whitespace
    SENTENCE_END = re.compile(r"(?<=[.!?\n])\s+")

    def __init__(self, tts: BaseTTS):
        self.tts = tts
        self._sentence_queue: queue.Queue[str | None] = queue.Queue()

    def _audio_worker(self) -> None:
        """Background worker that synthesizes and plays queued sentences."""
        while True:
            sentence = self._sentence_queue.get()
            if sentence is None:  # Poison pill to stop worker
                self._sentence_queue.task_done()
                break
            try:
                self.tts.speak(sentence)
            finally:
                self._sentence_queue.task_done()

    def stream_and_speak(self, token_stream: Iterator[str]) -> str:
        """
        Consumes an iterator of LLM text chunks, prints them, and speaks
        each complete sentence as soon as it forms. Returns the full response.
        """
        worker = threading.Thread(target=self._audio_worker, daemon=True)
        worker.start()

        buffer = ""
        full_response: list[str] = []

        for chunk in token_stream:
            print(chunk, end="", flush=True)
            buffer += chunk
            full_response.append(chunk)

            # Extract any completed sentences from the buffer
            parts = self.SENTENCE_END.split(buffer)
            if len(parts) > 1:
                for complete_sentence in parts[:-1]:
                    cleaned = complete_sentence.strip()
                    if cleaned:
                        self._sentence_queue.put(cleaned)
                buffer = parts[-1]  # Keep the incomplete trailing fragment

        # Flush any remaining text after the LLM finishes
        if buffer.strip():
            self._sentence_queue.put(buffer.strip())

        # Signal worker to finish and wait for all audio to complete
        self._sentence_queue.put(None)
        worker.join()
        print()
        return "".join(full_response)
