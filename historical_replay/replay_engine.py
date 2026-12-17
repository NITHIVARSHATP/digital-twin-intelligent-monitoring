"""
F.A.I.R. Historical Replay Engine

Replays the approved, preprocessed F.A.I.R. window-feature dataset in
chronological order. Each emitted record represents one 100 ms analysis
window, NOT a raw 51.2 kHz sensor sample stream.

Input:
    data_engineering/04_final_dataset/FAIR_preprocessed_all.csv

Run a short demonstration:
    python historical_replay/replay_engine.py --speed 100 --limit 20

Run the complete replay:
    python historical_replay/replay_engine.py --speed 10

Controls in interactive mode:
    p = pause
    r = resume
    s = stop
    + = increase speed
    - = decrease speed

The callback interface can later be connected to Firebase without changing
the data-loading and replay-order logic.
"""

from __future__ import annotations

import argparse
import threading
import time
from pathlib import Path
from typing import Callable, Optional

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATASET = (
    PROJECT_ROOT
    / "data_engineering"
    / "04_final_dataset"
    / "FAIR_preprocessed_all.csv"
)

REQUIRED_COLUMNS = [
    "phase",
    "recording",
    "window_index",
    "start_time_s",
    "end_time_s",
    "sampling_frequency_hz",
    "samples_in_window",
    "Date",
    "vibration_rms",
    "vibration_peak_abs",
    "vibration_crest_factor",
    "vibration_dominant_frequency_hz",
    "vibration_band_power_0_4000_hz",
    "vibration_band_power_4000_8000_hz",
    "vibration_band_power_8000_16000_hz",
    "vibration_band_power_16000_25600_hz",
    "speed_rpm",
    "Current",
    "Voltage",
    "temp_mot",
    "temp_amb",
]


class HistoricalReplayEngine:
    """Threaded chronological replay with pause, resume, stop and speed control."""

    def __init__(
        self,
        csv_path: Path | str = DEFAULT_DATASET,
        on_record: Optional[Callable[[dict], None]] = None,
        speed: float = 10.0,
    ) -> None:
        self.csv_path = Path(csv_path)
        self.on_record = on_record or self._print_record
        self._validate_speed(speed)
        self._speed = float(speed)

        self._data = self._load_dataset()
        self._thread: Optional[threading.Thread] = None
        self._stop_event = threading.Event()
        self._resume_event = threading.Event()
        self._resume_event.set()
        self._lock = threading.RLock()

        self._state = "ready"
        self._current_index = 0
        self._error: Optional[BaseException] = None

    @staticmethod
    def _validate_speed(speed: float) -> None:
        if speed <= 0:
            raise ValueError("Replay speed must be greater than zero.")

    def _load_dataset(self) -> pd.DataFrame:
        if not self.csv_path.is_file():
            raise FileNotFoundError(
                f"Replay dataset not found:\n{self.csv_path}\n"
                "Run the preprocessing pipeline first."
            )

        df = pd.read_csv(self.csv_path)
        missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
        if missing:
            raise ValueError(f"Dataset is missing required columns: {missing}")

        # Date is the source recording timestamp. start_time_s is the
        # window offset within that recording.
        DATE_FORMAT = "%d/%m/%Y %H:%M:%S,%f"

        df["_recording_datetime"] = pd.to_datetime(
            df["Date"],
            format=DATE_FORMAT,
            errors="coerce"
        )
        if df["_recording_datetime"].isna().any():
            examples = df.loc[
                df["_recording_datetime"].isna(), "Date"
            ].head(5).tolist()
            raise ValueError(f"Unparseable Date values. Examples: {examples}")

        df["_event_datetime"] = (
            df["_recording_datetime"]
            + pd.to_timedelta(pd.to_numeric(df["start_time_s"]), unit="s")
        )

        if df[["recording", "window_index", "_event_datetime"]].isna().any().any():
            raise ValueError("Missing recording, window index or event timestamp.")

        if df.duplicated(["recording", "window_index"]).any():
            raise ValueError("Duplicate recording/window rows found.")

        df = df.sort_values(
            ["_event_datetime", "recording", "window_index"]
        ).reset_index(drop=True)

        if not df["_event_datetime"].is_monotonic_increasing:
            raise RuntimeError("Chronological sorting validation failed.")

        return df

    @property
    def state(self) -> str:
        with self._lock:
            return self._state

    @property
    def speed(self) -> float:
        with self._lock:
            return self._speed

    @property
    def total_records(self) -> int:
        return len(self._data)

    @property
    def current_index(self) -> int:
        with self._lock:
            return self._current_index

    @property
    def error(self) -> Optional[BaseException]:
        return self._error

    def set_speed(self, speed: float) -> None:
        self._validate_speed(speed)
        with self._lock:
            self._speed = float(speed)

    def start(self) -> None:
        with self._lock:
            if self._thread and self._thread.is_alive():
                raise RuntimeError("Replay is already running.")
            if self._state == "completed":
                raise RuntimeError("Replay completed. Call stop() to reset it.")
            self._stop_event.clear()
            self._resume_event.set()
            self._state = "running"
            self._thread = threading.Thread(
                target=self._run,
                name="FAIR-Historical-Replay",
                daemon=True,
            )
            self._thread.start()

    def pause(self) -> None:
        with self._lock:
            if self._state == "running":
                self._resume_event.clear()
                self._state = "paused"

    def resume(self) -> None:
        with self._lock:
            if self._state == "paused":
                self._state = "running"
                self._resume_event.set()

    def stop(self, reset: bool = True) -> None:
        self._stop_event.set()
        self._resume_event.set()
        thread = self._thread
        if thread and thread.is_alive() and thread is not threading.current_thread():
            thread.join(timeout=5)

        with self._lock:
            self._state = "ready"
            if reset:
                self._current_index = 0
            self._thread = None

    def wait_until_finished(self, timeout: Optional[float] = None) -> bool:
        thread = self._thread
        if thread:
            thread.join(timeout=timeout)
            return not thread.is_alive()
        return self.state == "completed"

    def _run(self) -> None:
        try:
            previous_event_time = None

            while self._current_index < len(self._data):
                if self._stop_event.is_set():
                    break

                self._resume_event.wait()
                if self._stop_event.is_set():
                    break

                row = self._data.iloc[self._current_index]
                event_time = row["_event_datetime"]

                if previous_event_time is not None:
                    original_gap = max(
                        0.0, (event_time - previous_event_time).total_seconds()
                    )
                    # Re-check pause/stop and speed in short intervals so
                    # controls remain responsive even across long source gaps.
                    remaining = original_gap
                    while remaining > 0:
                        if self._stop_event.is_set():
                            break
                        self._resume_event.wait()
                        if self._stop_event.is_set():
                            break
                        with self._lock:
                            current_speed = self._speed
                        chunk = min(remaining, 0.25 * current_speed)
                        wait_seconds = chunk / current_speed
                        time.sleep(wait_seconds)
                        remaining -= chunk

                if self._stop_event.is_set():
                    break

                self._resume_event.wait()
                if self._stop_event.is_set():
                    break

                payload = row.drop(
                    labels=["_recording_datetime", "_event_datetime"]
                ).to_dict()
                payload["event_timestamp"] = event_time.isoformat()
                payload["replay_index"] = self._current_index
                payload["replay_total"] = len(self._data)
                payload["replay_speed"] = self.speed
                payload["data_mode"] = "historical_fair"

                self.on_record(payload)

                previous_event_time = event_time
                with self._lock:
                    self._current_index += 1

            with self._lock:
                if self._stop_event.is_set():
                    self._state = "stopped"
                else:
                    self._state = "completed"

        except BaseException as exc:
            self._error = exc
            with self._lock:
                self._state = "error"

    @staticmethod
    def _print_record(record: dict) -> None:
        print(
            f"[{record['replay_index'] + 1}/{record['replay_total']}] "
            f"{record['event_timestamp']} | "
            f"{record['phase']} | "
            f"{record['recording']} | "
            f"window={record['window_index']} | "
            f"vibration_rms={record['vibration_rms']:.5f} | "
            f"speed={record['speed_rpm']}"
        )


def interactive_demo(speed: float, limit: Optional[int]) -> None:
    """Small command-line demonstration of replay controls."""
    emitted = 0
    emitted_lock = threading.Lock()

    def callback(record: dict) -> None:
        nonlocal emitted
        HistoricalReplayEngine._print_record(record)
        with emitted_lock:
            emitted += 1

    engine = HistoricalReplayEngine(on_record=callback, speed=speed)

    if limit is not None:
        if limit <= 0:
            raise ValueError("--limit must be a positive integer.")
        engine._data = engine._data.head(limit).reset_index(drop=True)

    print(f"Loaded {engine.total_records} replay windows.")
    print(f"Starting at {engine.speed:g}x speed.")
    print("Commands: p=pause, r=resume, s=stop, +=faster, -=slower")

    engine.start()

    try:
        while engine.state in {"running", "paused"}:
            command = input("> ").strip().lower()
            if command == "p":
                engine.pause()
                print("Paused.")
            elif command == "r":
                engine.resume()
                print("Resumed.")
            elif command == "s":
                engine.stop()
                print("Stopped and reset.")
                break
            elif command == "+":
                engine.set_speed(min(engine.speed * 2, 1000))
                print(f"Speed: {engine.speed:g}x")
            elif command == "-":
                engine.set_speed(max(engine.speed / 2, 0.1))
                print(f"Speed: {engine.speed:g}x")
            elif command == "":
                continue
            else:
                print("Unknown command. Use p, r, s, + or -.")
    except (KeyboardInterrupt, EOFError):
        engine.stop()
        print("\nReplay stopped.")

    if engine.state == "completed":
        print("Replay completed.")
    elif engine.error:
        raise RuntimeError("Replay failed.") from engine.error


def main() -> None:
    parser = argparse.ArgumentParser(description="F.A.I.R. historical replay engine")
    parser.add_argument(
        "--csv",
        type=Path,
        default=DEFAULT_DATASET,
        help="Path to FAIR_preprocessed_all.csv",
    )
    parser.add_argument(
        "--speed",
        type=float,
        default=10.0,
        help="Playback speed multiplier (default: 10x).",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=20,
        help="Number of rows for the initial demonstration; use 0 for all rows.",
    )
    args = parser.parse_args()

    limit = None if args.limit == 0 else args.limit
    interactive_demo(speed=args.speed, limit=limit)


if __name__ == "__main__":
    main()
