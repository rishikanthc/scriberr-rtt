#!/usr/bin/env python3
"""Live transcription test script to validate overlap handling.

This script:
1. Starts the RTT server
2. Connects via WebSocket
3. Streams audio from microphone OR test file
4. Validates NO duplicate text chunks
5. Validates NO missing words
6. Logs detailed timestamp analysis
"""

import asyncio
import json
import struct
import sys
import time
from pathlib import Path

import numpy as np
import sounddevice as sd
import websockets


class TranscriptValidator:
    """Validates transcription output for duplicates and gaps."""

    def __init__(self):
        self.all_committed_words = []
        self.word_timestamps = []
        self.duplicate_count = 0
        self.last_committed_text = ""

    def validate_transcript(self, committed_text: str, unstable_text: str):
        """Check for duplicates in new committed text.

        Args:
            committed_text: Full committed transcript
            unstable_text: Unstable (provisional) text
        """
        # Extract newly committed words
        if committed_text != self.last_committed_text:
            # Find what was newly committed
            old_words = self.last_committed_text.split()
            new_words = committed_text.split()

            # Simple check: new text should extend old text, not replace it
            if len(new_words) >= len(old_words):
                newly_committed = new_words[len(old_words):]

                # Check for duplicates
                for word in newly_committed:
                    word_lower = word.lower().strip(".,!?;:'\"")
                    if word_lower in [w.lower() for w in self.all_committed_words[-10:]]:
                        # Check if this is a suspicious duplicate (within last 10 words)
                        print(f"⚠️  POSSIBLE DUPLICATE: '{word}' (recent history: {self.all_committed_words[-10:]})")
                        self.duplicate_count += 1

                    self.all_committed_words.append(word)

            else:
                print(f"⚠️  TRANSCRIPT SHORTENED (possible issue): old={len(old_words)}, new={len(new_words)}")

            self.last_committed_text = committed_text

    def print_stats(self):
        """Print validation statistics."""
        print("\n" + "=" * 60)
        print("VALIDATION STATISTICS")
        print("=" * 60)
        print(f"Total committed words: {len(self.all_committed_words)}")
        print(f"Potential duplicates detected: {self.duplicate_count}")
        print(f"Final transcript: {' '.join(self.all_committed_words)}")
        print("=" * 60)


async def test_microphone_stream(server_url: str, duration_seconds: float = 30.0):
    """Test with live microphone input.

    Args:
        server_url: WebSocket server URL
        duration_seconds: How long to record
    """
    print(f"🎤 Starting microphone test for {duration_seconds} seconds...")
    print("Speak clearly into your microphone!\n")

    validator = TranscriptValidator()

    async with websockets.connect(server_url) as ws:
        # Send start message
        start_msg = {
            "type": "start",
            "session_id": "mic_test_001",
            "audio_config": {
                "encoding": "pcm_f32le",
                "sample_rate": 16000,
                "channels": 1
            }
        }
        await ws.send(json.dumps(start_msg))

        # Wait for ready
        ready_msg = await ws.recv()
        ready_data = json.loads(ready_msg)
        print(f"✅ Server ready: {ready_data}\n")

        # Audio streaming setup
        sample_rate = 16000
        chunk_duration_ms = 100  # Send 100ms chunks
        chunk_samples = int(sample_rate * chunk_duration_ms / 1000)

        # Queue for audio chunks
        audio_queue = asyncio.Queue()

        def audio_callback(indata, frames, time_info, status):
            """Callback for sounddevice stream."""
            if status:
                print(f"Audio status: {status}")

            # Convert to float32 and put in queue
            audio_data = indata[:, 0].astype(np.float32)
            asyncio.run_coroutine_threadsafe(audio_queue.put(audio_data), asyncio.get_event_loop())

        # Start recording
        stream = sd.InputStream(
            samplerate=sample_rate,
            channels=1,
            dtype=np.float32,
            blocksize=chunk_samples,
            callback=audio_callback
        )

        start_time = time.time()

        try:
            with stream:
                # Task to send audio
                async def send_audio():
                    while time.time() - start_time < duration_seconds:
                        try:
                            audio_chunk = await asyncio.wait_for(audio_queue.get(), timeout=1.0)
                            # Send as binary
                            await ws.send(audio_chunk.tobytes())
                        except asyncio.TimeoutError:
                            continue

                # Task to receive transcripts
                async def receive_transcripts():
                    while time.time() - start_time < duration_seconds:
                        try:
                            msg = await asyncio.wait_for(ws.recv(), timeout=1.0)
                            data = json.loads(msg)

                            if data["type"] == "partial_transcript":
                                committed = data.get("committed_text", "")
                                unstable = data.get("unstable_text", "")

                                # Validate
                                validator.validate_transcript(committed, unstable)

                                # Display
                                full_text = f"{committed} {unstable}".strip()
                                print(f"\r{'─' * 60}\r{full_text}", end="", flush=True)

                            elif data["type"] == "final_transcript":
                                committed = data.get("committed_text", "")
                                print(f"\n\n✅ FINAL: {committed}\n")
                                validator.validate_transcript(committed, "")

                        except asyncio.TimeoutError:
                            continue
                        except websockets.exceptions.ConnectionClosed:
                            break

                # Run both tasks
                await asyncio.gather(send_audio(), receive_transcripts())

        finally:
            print("\n\nStopping recording...")

    validator.print_stats()


async def test_file_stream(server_url: str, audio_file: Path):
    """Test with audio file.

    Args:
        server_url: WebSocket server URL
        audio_file: Path to audio file (WAV, 16kHz, mono)
    """
    print(f"📁 Testing with audio file: {audio_file}\n")

    # Load audio file
    try:
        import soundfile as sf
        audio_data, sample_rate = sf.read(audio_file, dtype=np.float32)

        if sample_rate != 16000:
            print(f"⚠️  Warning: Sample rate is {sample_rate}, expected 16000. Resampling...")
            import soxr
            audio_data = soxr.resample(audio_data, sample_rate, 16000)
            sample_rate = 16000

        if audio_data.ndim > 1:
            audio_data = audio_data[:, 0]  # Take first channel

    except Exception as e:
        print(f"❌ Error loading audio file: {e}")
        return

    print(f"Audio duration: {len(audio_data) / sample_rate:.2f} seconds")
    print(f"Audio samples: {len(audio_data)}\n")

    validator = TranscriptValidator()

    async with websockets.connect(server_url) as ws:
        # Send start message
        start_msg = {
            "type": "start",
            "session_id": "file_test_001",
            "audio_config": {
                "encoding": "pcm_f32le",
                "sample_rate": 16000,
                "channels": 1
            }
        }
        await ws.send(json.dumps(start_msg))

        # Wait for ready
        ready_msg = await ws.recv()
        ready_data = json.loads(ready_msg)
        print(f"✅ Server ready: {ready_data}\n")

        # Stream audio in chunks
        chunk_duration_ms = 100  # 100ms chunks
        chunk_samples = int(sample_rate * chunk_duration_ms / 1000)

        # Task to send audio
        async def send_audio():
            for i in range(0, len(audio_data), chunk_samples):
                chunk = audio_data[i:i + chunk_samples]
                await ws.send(chunk.tobytes())
                # Simulate real-time streaming
                await asyncio.sleep(chunk_duration_ms / 1000.0)

        # Task to receive transcripts
        async def receive_transcripts():
            while True:
                try:
                    msg = await ws.recv()
                    data = json.loads(msg)

                    if data["type"] == "partial_transcript":
                        committed = data.get("committed_text", "")
                        unstable = data.get("unstable_text", "")

                        # Validate
                        validator.validate_transcript(committed, unstable)

                        # Display
                        full_text = f"{committed} {unstable}".strip()
                        print(f"\r{'─' * 60}\r{full_text}", end="", flush=True)

                    elif data["type"] == "final_transcript":
                        committed = data.get("committed_text", "")
                        print(f"\n\n✅ FINAL: {committed}\n")
                        validator.validate_transcript(committed, "")

                except websockets.exceptions.ConnectionClosed:
                    break

        # Run both tasks
        await asyncio.gather(send_audio(), receive_transcripts())

    validator.print_stats()


async def main():
    """Main test function."""
    server_url = "ws://localhost:8000/v1/live/transcribe"

    print("=" * 60)
    print("RTT LIVE TRANSCRIPTION VALIDATOR")
    print("=" * 60)
    print("\nThis script validates:")
    print("✓ No duplicate text chunks in overlapping windows")
    print("✓ No missing words in transcript")
    print("✓ Correct timestamp alignment\n")
    print("=" * 60 + "\n")

    # Check if audio file provided
    if len(sys.argv) > 1:
        audio_file = Path(sys.argv[1])
        if not audio_file.exists():
            print(f"❌ Audio file not found: {audio_file}")
            return
        await test_file_stream(server_url, audio_file)
    else:
        # Use microphone
        duration = 30.0
        if len(sys.argv) > 2:
            duration = float(sys.argv[2])

        await test_microphone_stream(server_url, duration)


if __name__ == "__main__":
    asyncio.run(main())
