import threading
from collections import defaultdict


class MetricsRegistry:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._requests: dict[tuple[str, str, int], int] = defaultdict(int)

    def observe_http(self, method: str, path: str, status_code: int) -> None:
        with self._lock:
            self._requests[(method, path, status_code)] += 1

    def render_prometheus(self) -> str:
        lines = [
            "# HELP pulsechurn_http_requests_total Total HTTP requests",
            "# TYPE pulsechurn_http_requests_total counter",
        ]
        with self._lock:
            for (m, p, s), c in sorted(self._requests.items()):
                lines.append(f'pulsechurn_http_requests_total{{method="{m}",path="{p}",status="{s}"}} {c}')
        return "\n".join(lines) + "\n"


metrics_registry = MetricsRegistry()
