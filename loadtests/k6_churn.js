import http from "k6/http";
import { check, sleep } from "k6";

export const options = {
  vus: 15,
  duration: "20s",
  thresholds: { http_req_duration: ["p(95)<250"], http_req_failed: ["rate<0.01"] },
};

const BASE = __ENV.API_URL || "http://127.0.0.1:8000";

export default function () {
  check(http.get(`${BASE}/api/v1/health`), { "health 200": (r) => r.status === 200 });
  check(http.get(`${BASE}/api/v1/model-card`), { "model-card 200": (r) => r.status === 200 });
  sleep(0.3);
}
