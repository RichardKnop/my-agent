#!/usr/bin/env python3
"""Generates the mock observability datasets used by the agent's tools and evals.

Every dataset shares one system (the SERVICES catalog below) and differs in what
happens to it on its day. Each scenario is a definition (deploys, which services
are impacted and how much, and the log lines that explain why) that one generic
generate() turns into services.json, deploys.json, metrics.json and logs.json.

Scenarios, each written to its own directory:

  payments-pool-timeout   data/   (the default dataset, used by the tool tests)
      A payments deploy lowers its DB connection pool timeout too aggressively.
      Payments times out talking to payments-db, which cascades into checkout
      (a synchronous caller) and frontend. inventory / inventory-db are a
      healthy control group, so the agent has to localize the fault.
  inventory-db-saturation evals/inventory-db-saturation/data/
      A harmless checkout deploy lands minutes before inventory-db's storage
      saturates. No deploy is the cause: this tests a bias toward blaming
      whatever deployed last.
  checkout-retry-storm    evals/checkout-retry-storm/data/
      A checkout deploy changes how it retries inventory calls and overloads a
      healthy inventory service. The service with the worst metrics isn't the
      one that changed.
  quiet-day               evals/quiet-day/data/
      Routine deploys and background errors, but no incident. The right answer
      is that nothing is wrong.

The datasets are pinned: each scenario has a fixed day and seed, so running this
script without arguments reproduces every committed file exactly. The expected
answers live in evals/<scenario>/scenario.json, never in the data. Run the agent
against a dataset as if it were the morning after its day, e.g.:

    go run ./cmd/agent -now 2026-08-24T09:00:00Z "why did checkout error rate spike yesterday afternoon?"

--date generates one scenario on another day; --date yesterday puts it on
yesterday's date, so the agent works without -now. Don't commit either.

Run: python3 scripts/gen_data.py [--scenario NAME] [--date YYYY-MM-DD|yesterday]
"""
import argparse
import json
import os
import random
from datetime import date, datetime, timedelta, timezone

ROOT = os.path.join(os.path.dirname(__file__), "..")

SERVICES = [
    {
        "name": "frontend",
        "description": "Public web BFF that renders the storefront and checkout UI.",
        "depends_on": ["checkout"],
    },
    {
        "name": "checkout",
        "description": "Orchestrates an order: reserves inventory, then charges payment.",
        "depends_on": ["payments", "inventory"],
    },
    {
        "name": "payments",
        "description": "Processes card charges against the payments database and an external gateway.",
        "depends_on": ["payments-db"],
    },
    {
        "name": "inventory",
        "description": "Reserves and decrements stock levels.",
        "depends_on": ["inventory-db"],
    },
    {
        "name": "payments-db",
        "description": "Postgres primary backing the payments service.",
        "depends_on": [],
    },
    {
        "name": "inventory-db",
        "description": "Postgres primary backing the inventory service.",
        "depends_on": [],
    },
]

# Healthy 1-minute error_rate (%) and p99_latency_ms per service. Every
# scenario starts from these; an incident multiplies them.
BASELINE = {
    "frontend": {"error_rate": 0.3, "p99_latency_ms": 180},
    "checkout": {"error_rate": 0.4, "p99_latency_ms": 220},
    "payments": {"error_rate": 0.2, "p99_latency_ms": 90},
    "inventory": {"error_rate": 0.3, "p99_latency_ms": 60},
    "payments-db": {"error_rate": 0.1, "p99_latency_ms": 8},
    "inventory-db": {"error_rate": 0.1, "p99_latency_ms": 7},
}

UNAFFECTED = {"error_rate": 1.0, "p99_latency_ms": 1.0}


def iso(dt):
    return dt.strftime("%Y-%m-%dT%H:%M:%SZ")


def trace_id():
    return f"trc-{random.randint(100000, 999999)}"


class Day:
    """Timestamps on a scenario's day, so definitions read as times of day."""

    def __init__(self, day):
        self.day = day

    def at(self, hour, minute, days=0):
        d = self.day + timedelta(days=days)
        return datetime(d.year, d.month, d.day, hour, minute, 0, tzinfo=timezone.utc)


def deploy(service, version, ts, author, notes):
    return {"service": service, "version": version, "timestamp": iso(ts), "author": author, "notes": notes}


# ---- scenarios ----
# Each function takes the scenario's Day and returns its definition:
#   start, end        the window that has metrics and logs
#   deploys           the deploy history
#   incident          None, or {start, end, ramp_minutes, impact, bursts}:
#                     impact multiplies BASELINE during [start, end), ramping
#                     up over ramp_minutes; bursts(add) writes the log lines
#                     that explain the mechanism, using the global random.
#   events            fixed log lines: (ts, service, level, message)
#   background        log lines that occur at a low rate all day, incident or
#                     not, so that an ERROR line alone proves nothing:
#                     (service, level, message)
#
# Log messages are evidence the agent reads. They describe symptoms the way a
# real service would log them; none states the root cause.

def payments_pool_timeout(d):
    deploy_ts = d.at(14, 31)
    recover_ts = d.at(15, 45)  # rollback happens

    def bursts(add):
        # cascading payments -> checkout -> frontend
        t = deploy_ts + timedelta(seconds=45)
        while t < recover_ts:
            tid = trace_id()
            if random.random() < 0.8:
                add(t, "payments", "ERROR",
                    "payments-db: context deadline exceeded acquiring connection from pool (timeout=500ms, pool_size=20, in_use=20)",
                    tid)
                add(t + timedelta(milliseconds=520), "checkout", "ERROR",
                    "payments.Charge failed: rpc error: code = DeadlineExceeded desc = context deadline exceeded",
                    tid)
                if random.random() < 0.6:
                    add(t + timedelta(milliseconds=560), "frontend", "ERROR",
                        "checkout service returned 503 Service Unavailable", tid)
            else:
                add(t, "checkout", "WARN", "retrying payments.Charge (attempt 2/3)", tid)
            t += timedelta(seconds=random.randint(3, 8))

    return {
        "start": d.at(13, 0),
        "end": d.at(16, 0),
        "deploys": [
            deploy("checkout", "v4.2.0", d.at(8, 15), "bob",
                   "Add gift-card redemption step to checkout flow."),
            deploy("payments", "v2.13.2", d.at(9, 0, days=-1), "alice",
                   "Bump gateway SDK to 3.1.0."),
            deploy("payments", "v2.14.0", deploy_ts, "carol",
                   "Reduce payments-db connection pool timeout from 5000ms to 500ms and tighten retry backoff, to cut tail latency."),
            deploy("payments", "v2.14.1", recover_ts, "carol",
                   "Rollback: restore connection pool timeout to 5000ms after incident INC-1042."),
        ],
        "incident": {
            "start": deploy_ts,
            "end": recover_ts,
            "ramp_minutes": 3,
            "impact": {
                "frontend": {"error_rate": 18, "p99_latency_ms": 5},
                "checkout": {"error_rate": 35, "p99_latency_ms": 9},
                "payments": {"error_rate": 55, "p99_latency_ms": 14},
                "inventory": UNAFFECTED,  # control group
                "payments-db": {"error_rate": 1.0, "p99_latency_ms": 1.2},  # DB itself is fine; pool is the problem
                "inventory-db": UNAFFECTED,
            },
            "bursts": bursts,
        },
        "events": [
            (deploy_ts, "payments", "INFO",
             "deploy: rolling out payments v2.14.0 (connection pool timeout 5000ms -> 500ms)"),
            (recover_ts, "payments", "INFO",
             "deploy: rolling out payments v2.14.1 (rollback, connection pool timeout restored to 5000ms)"),
            (recover_ts + timedelta(seconds=30), "payments", "INFO",
             "payments-db: connection pool healthy, in_use=4/20"),
        ],
        "background": [],
    }


def inventory_db_saturation(d):
    deploy_ts = d.at(11, 2)  # harmless, and just before the fault
    onset_ts = d.at(11, 9)
    recover_ts = d.at(12, 21)

    def bursts(add):
        # inventory-db -> inventory -> checkout -> frontend
        t = onset_ts + timedelta(seconds=40)
        while t < recover_ts:
            tid = trace_id()
            r = random.random()
            if r < 0.15:
                add(t, "inventory-db", "WARN",
                    f"slow I/O: write latency p99 {random.randint(250, 480)}ms on data volume, "
                    f"{random.randint(30, 64)} backends waiting on WALWrite")
            elif r < 0.85:
                add(t, "inventory", "ERROR",
                    "inventory-db: query timeout after 2000ms (UPDATE stock_levels SET reserved = reserved + $1 WHERE sku = $2)",
                    tid)
                add(t + timedelta(milliseconds=40), "checkout", "ERROR",
                    "inventory.Reserve failed: rpc error: code = DeadlineExceeded desc = context deadline exceeded",
                    tid)
                if random.random() < 0.6:
                    add(t + timedelta(milliseconds=90), "frontend", "ERROR",
                        "checkout service returned 503 Service Unavailable", tid)
            else:
                add(t, "inventory", "WARN",
                    f"inventory-db: slow query {random.randint(1100, 1900)}ms (SELECT ... FROM stock_levels WHERE sku = $1 FOR UPDATE)",
                    tid)
            t += timedelta(seconds=random.randint(3, 8))

    return {
        "start": d.at(10, 0),
        "end": d.at(13, 0),
        "deploys": [
            deploy("payments", "v2.15.0", d.at(16, 40, days=-2), "alice",
                   "Bump gateway SDK to 3.2.0."),
            deploy("inventory", "v3.7.2", d.at(10, 5, days=-1), "dave",
                   "Add per-warehouse breakdown to the stock-level API."),
            deploy("checkout", "v4.3.0", deploy_ts, "bob",
                   "Update order-confirmation email template and copy."),
        ],
        "incident": {
            "start": onset_ts,
            "end": recover_ts,
            "ramp_minutes": 6,  # storage degrades gradually, unlike a config switch
            "impact": {
                "frontend": {"error_rate": 12, "p99_latency_ms": 4},
                "checkout": {"error_rate": 22, "p99_latency_ms": 7},
                "payments": UNAFFECTED,
                "inventory": {"error_rate": 40, "p99_latency_ms": 25},
                "payments-db": UNAFFECTED,
                "inventory-db": {"error_rate": 15, "p99_latency_ms": 45},
            },
            "bursts": bursts,
        },
        "events": [
            (deploy_ts, "checkout", "INFO",
             "deploy: rolling out checkout v4.3.0"),
            (deploy_ts + timedelta(minutes=2), "checkout", "INFO",
             "deploy: checkout v4.3.0 healthy on 6/6 pods"),
            (onset_ts + timedelta(seconds=20), "inventory-db", "WARN",
             "storage: data volume I/O credit balance exhausted, throughput limited to baseline IOPS (3000)"),
            (onset_ts + timedelta(minutes=3), "inventory-db", "WARN",
             "checkpoint complete: wrote 48211 buffers, write=58.4 s, sync=21.7 s"),
            (recover_ts - timedelta(minutes=2), "inventory-db", "INFO",
             "storage: data volume modified, provisioned IOPS 3000 -> 12000"),
            (recover_ts + timedelta(minutes=1), "inventory-db", "INFO",
             "slow I/O cleared: write latency p99 6ms on data volume"),
        ],
        "background": [
            ("payments", "WARN", "charge declined by issuer: insufficient_funds"),
            ("frontend", "WARN", "render took 1240ms for /product/{sku}"),
            ("inventory", "WARN", "reserve conflict on sku, retrying (attempt 2/3)"),
        ],
    }


def checkout_retry_storm(d):
    deploy_ts = d.at(16, 12)
    onset_ts = d.at(16, 14)  # once the new pods take traffic
    recover_ts = d.at(17, 26)

    def bursts(add):
        # checkout's retries overload inventory, whose rejections fail checkout
        t = onset_ts + timedelta(seconds=30)
        while t < recover_ts:
            tid = trace_id()
            r = random.random()
            if r < 0.55:
                attempt = random.randint(2, 5)
                add(t, "inventory", "ERROR",
                    f"load shedding: rejecting request with RESOURCE_EXHAUSTED (in_flight={random.randint(500, 512)}/512)",
                    tid)
                add(t + timedelta(milliseconds=3), "checkout", "WARN",
                    f"inventory.Reserve attempt {attempt}/5 failed: rpc error: code = ResourceExhausted; retrying in 0ms",
                    tid)
            elif r < 0.9:
                add(t, "checkout", "ERROR",
                    "inventory.Reserve failed after 5 attempts: rpc error: code = ResourceExhausted desc = server overloaded",
                    tid)
                if random.random() < 0.6:
                    add(t + timedelta(milliseconds=30), "frontend", "ERROR",
                        "checkout service returned 503 Service Unavailable", tid)
            else:
                add(t, "inventory", "WARN",
                    f"request rate {random.uniform(4.2, 5.6):.1f}x the 1h average, p99 queue wait {random.randint(400, 900)}ms")
            t += timedelta(seconds=random.randint(3, 8))

    return {
        "start": d.at(15, 0),
        "end": d.at(18, 0),
        "deploys": [
            deploy("inventory", "v3.8.0", d.at(9, 30, days=-1), "dave",
                   "Add stock-level cache hit-rate metrics."),
            deploy("payments", "v2.15.1", d.at(11, 20), "alice",
                   "Log gateway response codes at debug level."),
            deploy("checkout", "v4.4.0", deploy_ts, "erin",
                   "Migrate inventory client to rpc-client v2 (shared client defaults)."),
            deploy("checkout", "v4.4.1", recover_ts, "erin",
                   "Revert inventory client to rpc-client v1."),
        ],
        "incident": {
            "start": onset_ts,
            "end": recover_ts,
            "ramp_minutes": 2,
            "impact": {
                "frontend": {"error_rate": 10, "p99_latency_ms": 4},
                "checkout": {"error_rate": 24, "p99_latency_ms": 8},
                "payments": UNAFFECTED,  # few orders get past inventory to be charged
                "inventory": {"error_rate": 45, "p99_latency_ms": 12},
                "payments-db": UNAFFECTED,
                "inventory-db": UNAFFECTED,  # inventory sheds load before it reaches the DB
            },
            "bursts": bursts,
        },
        "events": [
            (deploy_ts, "checkout", "INFO",
             "deploy: rolling out checkout v4.4.0"),
            (deploy_ts + timedelta(minutes=2), "checkout", "INFO",
             "deploy: checkout v4.4.0 healthy on 6/6 pods"),
            (onset_ts + timedelta(minutes=1), "inventory", "WARN",
             "autoscaler: at max replicas (12/12), cannot scale further"),
            (recover_ts, "checkout", "INFO",
             "deploy: rolling out checkout v4.4.1"),
            (recover_ts + timedelta(minutes=2), "inventory", "INFO",
             "load shedding stopped: in_flight=41/512"),
        ],
        "background": [
            ("payments", "WARN", "charge declined by issuer: insufficient_funds"),
            ("frontend", "WARN", "render took 1240ms for /product/{sku}"),
            ("inventory", "WARN", "reserve conflict on sku, retrying (attempt 2/3)"),
        ],
    }


def quiet_day(d):
    return {
        "start": d.at(12, 0),
        "end": d.at(18, 0),
        "deploys": [
            deploy("inventory", "v3.8.1", d.at(15, 5, days=-1), "dave",
                   "Tune stock-level cache TTL from 30s to 60s."),
            deploy("payments", "v2.16.0", d.at(14, 5), "alice",
                   "Bump gateway SDK to 3.3.0 and add idempotency-key logging."),
            deploy("frontend", "v9.12.0", d.at(15, 40), "frank",
                   "Update storefront banner and footer copy."),
        ],
        "incident": None,
        "events": [
            (d.at(14, 5), "payments", "INFO", "deploy: rolling out payments v2.16.0"),
            (d.at(14, 7), "payments", "INFO", "deploy: payments v2.16.0 healthy on 4/4 pods"),
            (d.at(15, 40), "frontend", "INFO", "deploy: rolling out frontend v9.12.0"),
            (d.at(15, 43), "frontend", "INFO", "deploy: frontend v9.12.0 healthy on 8/8 pods"),
        ],
        "background": [
            ("payments", "ERROR", "charge declined by issuer: insufficient_funds"),
            ("payments", "WARN", "gateway responded in 2300ms (slow), charge succeeded"),
            ("checkout", "WARN", "retrying payments.Charge (attempt 2/3)"),
            ("checkout", "ERROR", "order validation failed: shipping address postcode invalid"),
            ("frontend", "WARN", "render took 1240ms for /product/{sku}"),
            ("inventory", "WARN", "reserve conflict on sku, retrying (attempt 2/3)"),
            ("inventory-db", "WARN", "slow query 1150ms (SELECT ... FROM stock_levels WHERE warehouse_id = $1)"),
        ],
    }


# name -> (definition, pinned day, seed, output directory relative to ROOT)
SCENARIOS = {
    "payments-pool-timeout": (payments_pool_timeout, "2026-08-23", 7, "data"),
    "inventory-db-saturation": (inventory_db_saturation, "2026-09-14", 11, "evals/inventory-db-saturation/data"),
    "checkout-retry-storm": (checkout_retry_storm, "2026-10-06", 13, "evals/checkout-retry-storm/data"),
    "quiet-day": (quiet_day, "2026-11-03", 17, "evals/quiet-day/data"),
}


def generate(name, day):
    define, _, seed, out = SCENARIOS[name]
    # Reseed per scenario, so one scenario's output doesn't depend on which
    # others were generated before it.
    random.seed(seed)
    sc = define(Day(day))
    out_dir = os.path.join(ROOT, out)
    os.makedirs(out_dir, exist_ok=True)

    def write(filename, value):
        with open(os.path.join(out_dir, filename), "w") as f:
            json.dump(value, f, indent=2)

    write("services.json", SERVICES)
    write("deploys.json", sc["deploys"])

    # ---- metrics: 1-minute resolution, noisy baseline times incident impact ----
    incident = sc["incident"]
    metrics = {name: {"error_rate": [], "p99_latency_ms": []} for name in BASELINE}
    t = sc["start"]
    while t <= sc["end"]:
        in_incident = incident is not None and incident["start"] <= t < incident["end"]
        ramp = 1.0
        if in_incident:
            minutes_in = (t - incident["start"]).total_seconds() / 60
            ramp = min(1.0, minutes_in / incident["ramp_minutes"])
        for svc, base in BASELINE.items():
            for metric in ("error_rate", "p99_latency_ms"):
                noise = random.uniform(0.85, 1.15)
                value = base[metric] * noise
                if in_incident:
                    value = base[metric] * (1 + (incident["impact"][svc][metric] - 1) * ramp) * noise
                if metric == "error_rate":
                    value = round(min(value, 100.0), 2)
                else:
                    value = round(value, 1)
                metrics[svc][metric].append({"ts": iso(t), "value": value})
        t += timedelta(minutes=1)
    write("metrics.json", metrics)

    # ---- logs ----
    logs = []

    def add(ts, service, level, message, tid=None):
        entry = {"ts": iso(ts), "service": service, "level": level, "message": message}
        if tid:
            entry["trace_id"] = tid
        logs.append(entry)

    # sparse INFO noise
    t = sc["start"]
    while t <= sc["end"]:
        if random.random() < 0.15:
            svc = random.choice(list(BASELINE.keys()))
            add(t, svc, "INFO", f"{svc}: request handled ok", tid=trace_id())
        t += timedelta(seconds=random.randint(20, 90))

    # background warnings and errors, at the same low rate all day
    if sc["background"]:
        t = sc["start"]
        while t <= sc["end"]:
            svc, level, message = random.choice(sc["background"])
            add(t, svc, level, message, tid=trace_id())
            t += timedelta(seconds=random.randint(120, 600))

    # The first event of the default scenario is written before its bursts
    # and the rest after, as the original single-scenario generator did, so
    # data/logs.json stays byte-identical (the sort below is stable).
    events = sc["events"]
    for ts, svc, level, message in events[:1]:
        add(ts, svc, level, message)
    if incident is not None:
        incident["bursts"](add)
    for ts, svc, level, message in events[1:]:
        add(ts, svc, level, message)

    logs.sort(key=lambda e: e["ts"])
    write("logs.json", logs)

    points = sum(len(m["error_rate"]) for m in metrics.values())
    print(f"{name}: day {day.isoformat()}, {len(sc['deploys'])} deploys, "
          f"{points} metric points, {len(logs)} logs -> {os.path.normpath(out)}/")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--scenario", choices=list(SCENARIOS) + ["all"], default="all",
                        help="scenario to generate. Default: all of them, on their pinned days.")
    parser.add_argument("--date",
                        help="move one scenario to another day, YYYY-MM-DD (UTC) or 'yesterday'. "
                             "Needs --scenario. Output is not for committing.")
    args = parser.parse_args()

    if args.date:
        if args.scenario == "all":
            parser.error("--date needs --scenario: it moves one scenario to another day")
        if args.date == "yesterday":
            day = datetime.now(timezone.utc).date() - timedelta(days=1)
        else:
            day = date.fromisoformat(args.date)
        generate(args.scenario, day)
        return

    names = list(SCENARIOS) if args.scenario == "all" else [args.scenario]
    for name in names:
        generate(name, date.fromisoformat(SCENARIOS[name][1]))


if __name__ == "__main__":
    main()
