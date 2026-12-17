
import time
import unittest

from historical_replay.replay_engine import HistoricalReplayEngine


class TestHistoricalReplayEngine(unittest.TestCase):

    def setUp(self):
        self.received_records = []

        self.engine = HistoricalReplayEngine(
            speed=10,
            on_record=self.received_records.append
        )

        # Limit tests to a small dataset for quick execution.
        self.engine._data = self.engine._data.head(20).reset_index(drop=True)

    def tearDown(self):
        self.engine.stop()

    def test_dataset_loads(self):
        self.assertEqual(self.engine.total_records, 20)

    def test_records_are_chronological(self):
        timestamps = self.engine._data["_event_datetime"]
        self.assertTrue(timestamps.is_monotonic_increasing)

    def test_replay_completes(self):
        self.engine.start()
        self.assertTrue(self.engine.wait_until_finished(timeout=10))
        self.assertEqual(self.engine.state, "completed")
        self.assertEqual(len(self.received_records), 20)

    def test_pause_and_resume(self):
        self.engine.set_speed(0.1)
        self.engine.start()

        deadline = time.time() + 5
        while self.engine.current_index < 2 and time.time() < deadline:
            time.sleep(0.01)

        self.engine.pause()
        paused_index = self.engine.current_index

        time.sleep(0.3)
        self.assertEqual(self.engine.current_index, paused_index)

        self.engine.resume()

        deadline = time.time() + 5
        while self.engine.current_index <= paused_index and time.time() < deadline:
            time.sleep(0.01)

        self.assertGreater(self.engine.current_index, paused_index)

    def test_stop_resets_replay(self):
        self.engine.set_speed(0.1)
        self.engine.start()

        deadline = time.time() + 5
        while self.engine.current_index < 2 and time.time() < deadline:
            time.sleep(0.01)

        self.engine.stop()

        self.assertEqual(self.engine.current_index, 0)
        self.assertEqual(self.engine.state, "ready")

    def test_speed_validation(self):
        with self.assertRaises(ValueError):
            self.engine.set_speed(0)


if __name__ == "__main__":
    unittest.main(verbosity=2)


