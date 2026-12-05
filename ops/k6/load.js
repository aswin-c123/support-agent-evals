// Load test: k6 run -e BASE=http://localhost:8000 -e KEY=<service key> ops/k6/load.js
// Run the service with LLM_MODE=mock to measure the service itself without spending model quota,
// or live (paid tier) to find where provider 429s start. Ramps RPS until latency degrades.
import http from "k6/http";
import { check } from "k6";

export const options = {
  scenarios: {
    ramp: {
      executor: "ramping-arrival-rate",
      startRate: 1, timeUnit: "1s", preAllocatedVUs: 50, maxVUs: 200,
      stages: [
        { target: 2, duration: "1m" }, { target: 5, duration: "1m" },
        { target: 10, duration: "1m" }, { target: 20, duration: "1m" },
      ],
    },
  },
  thresholds: { http_req_duration: ["p(95)<30000"], http_req_failed: ["rate<0.01"] },
};

const MESSAGES = [
  "Hi, I want to return the lamp I bought last week.",
  "Can you cancel my order? I ordered it by mistake.",
  "I need to change the shipping address on my pending order.",
  "I'd like to exchange my keyboard for one with clicky switches.",
];

export default function () {
  const msg = MESSAGES[Math.floor(Math.random() * MESSAGES.length)];
  const res = http.post(`${__ENV.BASE || "http://localhost:8000"}/v1/chat`, JSON.stringify({ message: msg }), {
    headers: { "Content-Type": "application/json", Authorization: `Bearer ${__ENV.KEY || ""}` },
  });
  check(res, { "status 200": (r) => r.status === 200, "has prompt_version": (r) => r.status !== 200 || !!r.json("meta.prompt_version") });
}
