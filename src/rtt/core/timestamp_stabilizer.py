"""Timestamp-based transcript stabilization engine.

Uses word timestamps to commit transcripts based on time horizon,
not position-based string matching. This provides robust streaming
accumulation even when ASR outputs vary at decode boundaries.
"""

import asyncio
from typing import Optional

from ..config.logging_config import get_logger
from .events import Hypothesis, StabilizedOutput, WordTime

logger = get_logger(__name__)


class TimestampStabilizer:
    """Stabilizes streaming transcripts using sample-position-based deduplication.

    Uses absolute audio sample positions to prevent duplicates in overlapping windows:
    1. Tracks the last committed sample position (monotonic cursor)
    2. Only commits words whose timestamps correspond to NEW audio beyond the cursor
    3. Uses frame-accurate timestamp-to-sample mapping from Parakeet TDT

    This eliminates the need for fuzzy text matching and handles overlaps robustly.
    """

    def __init__(
        self,
        commit_horizon_ms: int = 450,
        edge_margin_ms: int = 120,
        sample_rate: int = 16000,
    ) -> None:
        """Initialize the timestamp stabilizer.

        Args:
            commit_horizon_ms: Time horizon for commitment (default 450ms)
            edge_margin_ms: Boundary risk filter margin (default 120ms)
            sample_rate: Audio sample rate in Hz (for sample position tracking)
        """
        self.commit_horizon_ms = commit_horizon_ms
        self.edge_margin_ms = edge_margin_ms
        self.sample_rate = sample_rate

        # State tracking
        self.committed_words: list[WordTime] = []
        self.unstable_words: list[WordTime] = []
        self.last_emit_text: str = ""

        # Sample position tracking for overlap resolution
        # This tracks the END position of the last committed word in absolute samples
        self.committed_sample_end: int = 0

        # Lock for thread safety
        self._lock = asyncio.Lock()

        logger.info(
            "timestamp_stabilizer_initialized",
            commit_horizon_ms=commit_horizon_ms,
            edge_margin_ms=edge_margin_ms,
            sample_rate=sample_rate,
        )

    async def process_partial(
        self, hypothesis: Hypothesis, t_now_ms: int
    ) -> StabilizedOutput:
        """Process a partial hypothesis using sample-position-based deduplication.

        Args:
            hypothesis: Current ASR hypothesis with word timestamps
            t_now_ms: Current session time in milliseconds

        Returns:
            StabilizedOutput with stable and unstable words
        """
        async with self._lock:
            # Compute safe commit cutoff
            t_safe_ms = t_now_ms - self.commit_horizon_ms

            # Convert committed sample position to time for reference
            committed_time_ms = int((self.committed_sample_end / self.sample_rate) * 1000)

            logger.debug(
                "stabilizer_processing_partial",
                t_now_ms=t_now_ms,
                t_safe_ms=t_safe_ms,
                hypothesis_words=len(hypothesis.words),
                hypothesis_window_start=hypothesis.window_start_ms,
                hypothesis_window_end=hypothesis.window_end_ms,
                committed_count=len(self.committed_words),
                committed_sample_end=self.committed_sample_end,
                committed_time_ms=committed_time_ms,
            )

            # Filter words using SAMPLE POSITION to prevent duplicates
            # Only consider words whose START time is AFTER our committed position
            new_words_only = [
                w for w in hypothesis.words
                if w.start_ms >= committed_time_ms
            ]

            logger.debug(
                "sample_position_filter",
                total_hypothesis_words=len(hypothesis.words),
                after_position_filter=len(new_words_only),
                committed_time_threshold=committed_time_ms,
            )

            # Find safe words (beyond commit horizon) from new words only
            safe_words = [
                w for w in new_words_only
                if w.end_ms <= t_safe_ms
            ]

            # Apply boundary risk filter
            safe_words = [
                w for w in safe_words
                if (t_now_ms - w.end_ms) >= self.edge_margin_ms
            ]

            logger.debug(
                "safe_words_computed",
                after_horizon_filter=len(safe_words),
                after_edge_filter=len(safe_words),
            )

            # Add newly committed words
            if safe_words:
                self.committed_words.extend(safe_words)

                # Update committed sample position based on the last committed word
                last_word = safe_words[-1]
                self.committed_sample_end = int((last_word.end_ms / 1000.0) * self.sample_rate)

                logger.debug(
                    "words_committed",
                    newly_committed=len(safe_words),
                    total_committed=len(self.committed_words),
                    new_committed_sample_end=self.committed_sample_end,
                    last_committed_word=last_word.word,
                    last_committed_end_ms=last_word.end_ms,
                )

            # Compute unstable tail (words after last committed time)
            t_commit_end = committed_time_ms
            if self.committed_words:
                t_commit_end = self.committed_words[-1].end_ms

            unstable_words = [
                w for w in hypothesis.words
                if w.start_ms >= t_commit_end
            ]

            self.unstable_words = unstable_words

            # Build text representations
            stable_text = self._join_words(self.committed_words)
            unstable_text = self._join_words(unstable_words)

            output = StabilizedOutput(
                stable_words=self.committed_words.copy(),
                unstable_words=unstable_words,
                stable_text=stable_text,
                unstable_text=unstable_text,
                is_final=False,
            )

            logger.debug(
                "stabilizer_output",
                stable_text_len=len(stable_text),
                unstable_text_len=len(unstable_text),
                stable_words=len(self.committed_words),
                unstable_words=len(unstable_words),
            )

            return output

    async def finalize(
        self, hypothesis: Hypothesis, t_now_ms: int
    ) -> StabilizedOutput:
        """Finalize the current utterance by committing all remaining words.

        Args:
            hypothesis: Final ASR hypothesis
            t_now_ms: Current session time in milliseconds

        Returns:
            StabilizedOutput with all words committed
        """
        async with self._lock:
            # Convert committed sample position to time
            committed_time_ms = int((self.committed_sample_end / self.sample_rate) * 1000)

            logger.info(
                "stabilizer_finalizing",
                hypothesis_words=len(hypothesis.words),
                committed_count=len(self.committed_words),
                committed_time_ms=committed_time_ms,
            )

            # For finalization, commit ALL remaining new words
            # Still use sample position filter to avoid duplicates
            new_words = [
                w for w in hypothesis.words
                if w.start_ms >= committed_time_ms
            ]

            # Add all newly committed words
            if new_words:
                self.committed_words.extend(new_words)

                # Update sample position
                last_word = new_words[-1]
                self.committed_sample_end = int((last_word.end_ms / 1000.0) * self.sample_rate)

            # Build final text
            stable_text = self._join_words(self.committed_words)

            logger.info(
                "stabilizer_finalized",
                total_committed_words=len(self.committed_words),
                newly_committed=len(new_words),
                final_text_len=len(stable_text),
                final_sample_end=self.committed_sample_end,
            )

            output = StabilizedOutput(
                stable_words=self.committed_words.copy(),
                unstable_words=[],
                stable_text=stable_text,
                unstable_text="",
                is_final=True,
            )

            # Reset for next utterance
            self.committed_words = []
            self.unstable_words = []
            self.last_emit_text = ""
            self.committed_sample_end = int((t_now_ms / 1000.0) * self.sample_rate)

            return output


    def _join_words(self, words: list[WordTime]) -> str:
        """Join words into text string.

        Args:
            words: List of words

        Returns:
            Space-joined text
        """
        return " ".join(w.word for w in words)

    async def reset(self) -> None:
        """Reset the stabilizer state.

        Clears all committed and unstable words and resets sample position.
        """
        async with self._lock:
            logger.debug(
                "stabilizer_reset",
                committed_words=len(self.committed_words),
                unstable_words=len(self.unstable_words),
                committed_sample_end=self.committed_sample_end,
            )

            self.committed_words = []
            self.unstable_words = []
            self.last_emit_text = ""
            self.committed_sample_end = 0

    def get_committed_count(self) -> int:
        """Get the number of committed words.

        Returns:
            Number of committed words
        """
        return len(self.committed_words)

    def get_committed_text(self) -> str:
        """Get the committed transcript text.

        Returns:
            Space-joined committed words
        """
        return self._join_words(self.committed_words)
