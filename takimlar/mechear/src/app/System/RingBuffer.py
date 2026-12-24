import threading

import numpy as np


class RingBuffer:
    """Thread-safe buffer holding the most recent samples of every channel."""

    def __init__(self, capacity: int, channels: int):
        self.data = np.zeros((capacity, channels), dtype=np.float32)
        self.capacity, self.channels = capacity, channels
        self.pos = 0
        self.filled = 0
        self.lock = threading.Lock()

    def Write(self, block: np.ndarray):
        n = len(block)
        with self.lock:
            end = self.pos + n
            if end <= self.capacity:
                self.data[self.pos:end] = block
            else:
                k = self.capacity - self.pos
                self.data[self.pos:] = block[:k]
                self.data[:n - k] = block[k:]
            self.pos = end % self.capacity
            self.filled = min(self.capacity, self.filled + n)

    def Last(self, n: int):
        """Most recent n samples, shape (n, channels), or None while fewer are available."""
        with self.lock:
            if self.filled < n:
                return None
            idx = (self.pos - n + np.arange(n)) % self.capacity
            return self.data[idx].copy()
