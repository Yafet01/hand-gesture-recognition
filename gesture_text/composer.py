"""Turn a noisy stream of per-frame gesture predictions into typed text.

A gesture types its phrase once it has been the clear majority of recent frames
for long enough. It then has to be released (another gesture, or no hand)
before it can type again, so holding a sign does not repeat it.
"""
import json
from collections import Counter, deque
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class Composer:
    phrases: dict[str, str]          # gesture label -> text it types; labels not listed type nothing
    window: int = 15                 # frames considered in the vote
    hold: int = 12                   # votes the winning gesture needs within the window
    min_confidence: float = 0.8      # frames below this count as "no gesture"
    text: list[str] = field(default_factory=list)
    _votes: deque = field(init=False)
    _armed: bool = field(default=True, init=False)
    _last: str | None = field(default=None, init=False)

    def __post_init__(self):
        self._votes = deque(maxlen=self.window)

    @classmethod
    def from_file(cls, path: Path, **kw) -> "Composer":
        return cls(json.loads(Path(path).read_text(encoding="utf-8")), **kw)

    def update(self, label: str | None, confidence: float = 1.0) -> str | None:
        """Feed one frame. Returns the phrase if this frame typed one."""
        self._votes.append(label if label and confidence >= self.min_confidence else None)
        winner, count = Counter(self._votes).most_common(1)[0]
        stable = winner if count >= self.hold else None
        # another steady gesture, or the typed one all but gone: a few flickering frames are not a release
        released = stable is None and self._votes.count(self._last) <= self.window - self.hold
        if released or (stable is not None and stable != self._last):
            self._armed, self._last = True, stable
        if stable and self._armed and stable in self.phrases:
            self._armed = False
            self.text.append(self.phrases[stable])
            return self.phrases[stable]
        return None

    def progress(self) -> float:
        """How close the leading gesture is to typing, 0 to 1, for an on-screen bar."""
        if not self._armed or not self._votes:
            return 0.0
        winner, count = Counter(self._votes).most_common(1)[0]
        return min(1.0, count / self.hold) if winner in self.phrases else 0.0

    def leading(self) -> str | None:
        winner, _ = Counter(self._votes).most_common(1)[0] if self._votes else (None, 0)
        return winner

    def backspace(self):
        if self.text:
            self.text.pop()

    def clear(self):
        self.text.clear()

    @property
    def message(self) -> str:
        return " ".join(self.text)
