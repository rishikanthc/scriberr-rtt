"""Token stabilization engine using Longest Common Prefix (LCP) algorithm."""

import asyncio
from typing import Optional

from ..config.logging_config import get_logger
from .events import TranscriptDelta

logger = get_logger(__name__)


class TranscriptStabilizer:
    """Stabilizes streaming transcripts using sliding window left-edge tracking.

    With sliding window inference, the audio buffer and token sequences shift over time.
    As new audio comes in, old audio (and its tokens) fall off the left edge of the window.

    Algorithm:
    1. Find the overlap between previous and current token sequences
    2. Commit tokens from previous that have fallen off the left edge (no longer in current window)
    3. This provides smooth streaming accumulation during continuous speech

    Note: stability_k parameter is maintained for API compatibility but with sliding windows,
    tokens are committed based on window edge rather than stability counting.
    """

    def __init__(self, stability_k: int = 3) -> None:
        """Initialize the transcript stabilizer.

        Args:
            stability_k: Number of consecutive ticks a token must remain
                        unchanged to be considered stable/committed

        Raises:
            ValueError: If stability_k is not positive
        """
        if stability_k < 1:
            raise ValueError(f"stability_k must be at least 1, got {stability_k}")

        self.stability_k = stability_k

        # State tracking
        self.committed_tokens: list[str] = []  # Cumulative committed tokens across session
        self.previous_tokens: list[str] = []  # Tokens from previous tick
        self.prev_committed_count: int = 0  # How many tokens from previous_tokens we've committed
        self.stability_counter: dict[int, int] = {}  # Unused but kept for compatibility

        # Lock for thread safety
        self._lock = asyncio.Lock()

        logger.info("stabilizer_initialized", stability_k=stability_k)

    async def process_partial(self, tokens: list[str]) -> TranscriptDelta:
        """Process a partial transcript using sliding window left-edge tracking.

        Args:
            tokens: Current token sequence from ASR model (from sliding window)

        Returns:
            TranscriptDelta with committed and unstable tokens
        """
        async with self._lock:
            newly_committed: list[str] = []

            # First iteration - nothing to commit yet
            if len(self.previous_tokens) == 0:
                self.previous_tokens = tokens.copy()

                logger.debug(
                    "stabilizer_first_iteration",
                    token_count=len(tokens),
                )

                return TranscriptDelta(
                    committed_tokens=self.committed_tokens.copy(),
                    unstable_tokens=tokens,
                    is_final=False,
                )

            # Find where previous tokens overlap with current tokens
            # The overlap represents the portion still in the sliding window
            overlap_start_idx = self._find_window_overlap(self.previous_tokens, tokens)

            logger.debug(
                "stabilizer_processing",
                current_tokens=len(tokens),
                previous_tokens=len(self.previous_tokens),
                overlap_start=overlap_start_idx,
                prev_committed_count=self.prev_committed_count,
                committed_count=len(self.committed_tokens),
            )

            # Tokens from previous[0:overlap_start_idx] have fallen off the left edge
            # We need to commit any of these that we haven't already committed
            # prev_committed_count tracks how many tokens from previous_tokens we've already processed
            if overlap_start_idx > self.prev_committed_count:
                for i in range(self.prev_committed_count, overlap_start_idx):
                    newly_committed.append(self.previous_tokens[i])
                    logger.debug(
                        "token_committed_left_edge",
                        position=i,
                        token=self.previous_tokens[i],
                    )

            # Add newly committed tokens to cumulative list
            self.committed_tokens.extend(newly_committed)

            # Update tracking: we've now committed overlap_start_idx tokens from previous
            # But when we update previous_tokens to current tokens, we reset this count
            # because previous_tokens will be a completely new set of tokens
            self.prev_committed_count = 0  # Reset because we're about to update previous_tokens

            # All current tokens are unstable (still in the sliding window)
            unstable_tokens = tokens.copy()

            # Update previous tokens for next iteration
            self.previous_tokens = tokens.copy()

            delta = TranscriptDelta(
                committed_tokens=self.committed_tokens.copy(),
                unstable_tokens=unstable_tokens,
                is_final=False,
            )

            logger.debug(
                "stabilizer_delta",
                newly_committed=len(newly_committed),
                total_committed=len(self.committed_tokens),
                unstable=len(unstable_tokens),
            )

            return delta

    async def finalize(self, tokens: list[str]) -> TranscriptDelta:
        """Finalize the current utterance and commit all remaining tokens.

        Instead of running a new inference, we simply commit all the tokens
        from the last partial update (committed + unstable). This prevents
        losing words due to inference variability.

        Args:
            tokens: Not used - we commit what we already have from previous_tokens

        Returns:
            TranscriptDelta with all tokens committed and is_final=True
        """
        async with self._lock:
            # Commit all tokens from the last partial update
            # This includes already committed tokens + any unstable tokens
            final_committed = self.previous_tokens.copy()

            logger.info(
                "stabilizer_finalized",
                total_tokens=len(final_committed),
                previously_committed=len(self.committed_tokens),
                newly_committed_unstable=len(final_committed) - len(self.committed_tokens),
            )

            delta = TranscriptDelta(
                committed_tokens=final_committed,
                unstable_tokens=[],
                is_final=True,
            )

            # Reset state for next utterance
            self.committed_tokens = []
            self.previous_tokens = []
            self.prev_committed_count = 0
            self.stability_counter = {}

            return delta

    def _find_window_overlap(self, prev_tokens: list[str], curr_tokens: list[str]) -> int:
        """Find where previous tokens overlap with current tokens in sliding window.

        As the sliding window moves forward, we're looking for the longest suffix
        of prev_tokens that matches a prefix of curr_tokens. This represents the
        portion of audio that's still in the current window.

        Example:
            prev: ["hello", "world", "how", "are"]
            curr: ["how", "are", "you", "doing"]
            overlap starts at index 2 in prev (["how", "are"] matches start of curr)

        Args:
            prev_tokens: Previous token sequence
            curr_tokens: Current token sequence

        Returns:
            Index in prev_tokens where overlap starts. If no overlap, returns len(prev_tokens).
        """
        if not prev_tokens or not curr_tokens:
            return len(prev_tokens)

        # Try to find the longest suffix of prev that matches a prefix of curr
        # Start from the beginning of prev and check each possible overlap position
        for start_idx in range(len(prev_tokens)):
            # Check if prev[start_idx:] matches the beginning of curr
            remaining_prev = prev_tokens[start_idx:]
            max_compare = min(len(remaining_prev), len(curr_tokens))

            match = True
            for i in range(max_compare):
                if remaining_prev[i] != curr_tokens[i]:
                    match = False
                    break

            if match:
                # Found the overlap point
                logger.debug(
                    "window_overlap_found",
                    overlap_start=start_idx,
                    prev_suffix=remaining_prev[:max_compare],
                    curr_prefix=curr_tokens[:max_compare],
                )
                return start_idx

        # No overlap found - entire previous sequence has left the window
        logger.debug(
            "window_no_overlap",
            prev_tokens=prev_tokens,
            curr_tokens=curr_tokens,
        )
        return len(prev_tokens)

    async def reset(self) -> None:
        """Reset the stabilizer state.

        Clears all committed tokens, previous tokens, and stability counters.
        This should be called when starting a new session or after an error.
        """
        async with self._lock:
            logger.debug(
                "stabilizer_reset",
                committed_tokens=len(self.committed_tokens),
                stability_counter_size=len(self.stability_counter),
            )

            self.committed_tokens = []
            self.previous_tokens = []
            self.prev_committed_count = 0
            self.stability_counter = {}

    def get_committed_count(self) -> int:
        """Get the number of committed tokens.

        Returns:
            Number of tokens that have been committed
        """
        return len(self.committed_tokens)

    def get_committed_text(self) -> str:
        """Get the committed transcript text.

        Returns:
            Space-joined committed tokens
        """
        return " ".join(self.committed_tokens)
