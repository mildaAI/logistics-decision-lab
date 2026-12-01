"""Christmas Logistics Decision Lab | Utenos kolegija Erasmus+ BIP.

Run: python -m streamlit run app.py
Install: python -m pip install streamlit numpy pandas matplotlib

Educational scenario model, not a route planner, legal compliance checker or live forecast.
No network calls. Optional n8n JSON import; results can be exported for n8n.

Version 2 (workshop 2 December 2026):
- four team cases (yogurt / NARBUTAS x Germany / Sweden), each with its own delivery window
- road-only or road + ferry routing (missed ferry = wait for the next departure)
- missed delivery-slot penalty in addition to the hourly lateness cost
- "Reality check" unlocked by the lecturer's code (board-meeting competition)
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, asdict, replace
from datetime import datetime, timedelta, time as dtime
from pathlib import Path
from zoneinfo import ZoneInfo

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Christmas Logistics Decision Lab", page_icon="🚚", layout="wide", initial_sidebar_state="collapsed")
LT = ZoneInfo("Europe/Vilnius")
N = 5000
SEED = 20261218
DELIVERY_DATE = datetime(2026, 12, 18)

# ----------------------------------------------------------------------------------------------
# Team cases. All route times, ferry times and costs are ILLUSTRATIVE defaults that teams must
# replace with their own task results (route, schedule and price from tasks 3-7).
# ----------------------------------------------------------------------------------------------
CASES = {
    "yog_de": dict(
        label="Rokiškio pienas · yogurt → Lidl, Neckarsulm (Germany)",
        cargo="chilled yogurt (0…+6 °C)", origin="Utena (Lithuania)", destination="Lidl, Neckarsulm, Germany",
        dest_tz="Europe/Berlin", window=(6, 11), unit="EUR pallets", capacity_unit="pallet positions per truck",
        required=40.0, capacity=33.0, trucks=2, mode="Road only", distance=1400.0, moving=21.0,
        to_port=4.5, crossing=14.0, from_port=4.5, cost=1700.0, late_rate=85.0, slot_penalty=800.0,
        cargo_label="Cargo incident probability per truck (%) · temperature excursion",
        cargo_cost=1600.0, depart=(16, 12), early=8.0, language="German", local_cargo="gekühltem Joghurt",
    ),
    "yog_se": dict(
        label="Rokiškio pienas · yogurt → Lidl, Örebro (Sweden)",
        cargo="chilled yogurt (0…+6 °C)", origin="Utena (Lithuania)", destination="Lidl, Örebro, Sweden",
        dest_tz="Europe/Stockholm", window=(6, 11), unit="EUR pallets", capacity_unit="pallet positions per truck",
        required=40.0, capacity=33.0, trucks=2, mode="Road + ferry", distance=900.0, moving=21.0,
        to_port=4.5, crossing=14.0, from_port=4.5, cost=2000.0, late_rate=85.0, slot_penalty=800.0,
        cargo_label="Cargo incident probability per truck (%) · temperature excursion",
        cargo_cost=1600.0, depart=(16, 12), early=3.0, language="Swedish", local_cargo="kyld yoghurt",
    ),
    "nar_de": dict(
        label="NARBUTAS · office furniture → Langenhagen (Germany)",
        cargo="office furniture (non-stackable units)", origin="Ukmergė (Lithuania)",
        destination="BüroProjekt Nord GmbH, Langenhagen, Germany",
        dest_tz="Europe/Berlin", window=(8, 12), unit="loading metres (LDM) · your task 1 result",
        capacity_unit="usable loading metres per truck", required=13.0, capacity=13.6, trucks=1,
        mode="Road only", distance=1250.0, moving=17.0, to_port=4.0, crossing=14.0, from_port=2.5,
        cost=1600.0, late_rate=120.0, slot_penalty=1500.0,
        cargo_label="Cargo incident probability per truck (%) · damaged packaging",
        cargo_cost=1200.0, depart=(17, 6), early=6.0, language="German", local_cargo="Büromöbeln",
    ),
    "nar_se": dict(
        label="NARBUTAS · office furniture → Malmö (Sweden)",
        cargo="office furniture (non-stackable units)", origin="Ukmergė (Lithuania)",
        destination="Nordic Workspace AB, Malmö, Sweden",
        dest_tz="Europe/Stockholm", window=(8, 12), unit="loading metres (LDM) · your task 1 result",
        capacity_unit="usable loading metres per truck", required=13.0, capacity=13.6, trucks=1,
        mode="Road + ferry", distance=700.0, moving=17.0, to_port=4.0, crossing=14.0, from_port=2.5,
        cost=1800.0, late_rate=120.0, slot_penalty=1500.0,
        cargo_label="Cargo incident probability per truck (%) · damaged packaging",
        cargo_cost=1200.0, depart=(16, 12), early=3.0, language="Swedish", local_cargo="kontorsmöbler",
    ),
}

# Task numbers in the students' assignments (Rokiškio pienas / Narbutas).
TASKS = {"yog": dict(cargo="1–2", route="3", price="5", schedule="6", reliability="9"),
         "nar": dict(cargo="1–2", route="4", price="6", schedule="7", reliability="10")}

# Lecturer codes for the board-meeting "Reality check" (realised 18 December).
def _secret(name: str, local_default: str) -> str:
    """Codes are stored in Streamlit Cloud 'Secrets' (not in GitHub). Local runs use simple test codes."""
    try:
        return str(st.secrets[name]).strip().upper()
    except Exception:
        return local_default


_SCENARIOS = {
    "CALM": dict(name="Calm December", congestion=0.0, incident=0.0, ramp=0.0, ferry=0.0),
    "PEAK": dict(name="Typical Christmas peak", congestion=5.0, incident=0.0, ramp=1.5, ferry=2.0),
    "STORM": dict(name="Severe peak with Baltic storm", congestion=8.0, incident=3.0, ramp=2.5, ferry=10.0),
}
REALITIES = {_secret(f"{k}_CODE", f"TEST-{k}"): v for k, v in _SCENARIOS.items()}


@dataclass(frozen=True)
class Plan:
    case: str
    departure_iso: str   # Origin local time, after loading and ready to depart
    distance_km: float
    moving_hours: float  # Road only: total driving time. From routing tool or declared assumption
    required_capacity: float
    truck_capacity: float
    trucks: int
    drivers_per_truck: int
    transport_cost_per_truck: float
    congestion_probability: float
    congestion_max_hours: float
    road_incident_probability: float
    ramp_probability: float
    cargo_probability: float
    late_cost_per_truck_hour: float
    missed_slot_penalty: float
    cargo_incident_cost: float
    mode: str = "Road only"
    to_port_hours: float = 0.0
    ferry_departure: str = "21:00"   # daily departure, Lithuania local time
    checkin_hours: float = 1.0
    ferry_gap_hours: float = 24.0
    crossing_hours: float = 0.0
    from_port_hours: float = 0.0
    ferry_disruption_probability: float = 0.0
    ferry_disruption_max_hours: float = 0.0
    early_hours: float = 0.0
    ramp_booking: bool = False
    cargo_protection: bool = False
    extra_cost: float = 0.0
    team: str = ""
    source: str = "Educational manual input"
    student_arrival_iso: str = ""   # team's own planned arrival (destination local time), for comparison only


def hours_to_timedelta(hours: float) -> timedelta:
    return timedelta(seconds=float(hours) * 3600)


def window_bounds(case: str) -> tuple[datetime, datetime]:
    c = CASES[case]
    tz = ZoneInfo(c["dest_tz"])
    opening = datetime(2026, 12, 18, c["window"][0], 0, tzinfo=tz)
    deadline = datetime(2026, 12, 18, c["window"][1], 0, tzinfo=tz)
    return opening, deadline


def driving_schedule(moving_hours: float, drivers: int) -> tuple[float, float, float]:
    """Illustrative conservative scheduling heuristic, NOT EU legal compliance certification.

    Single: 4.5h drive + 45m break, max 9h driving/day then 11h daily rest.
    Team: alternate drivers every <=4.5h; up to 18h combined driving then 9h rest.
    Simplifications exclude extended/reduced periods, weekly limits, 30h multi-manning
    window and precise duty / availability classification. Must be checked externally.
    """
    remaining = float(moving_hours)
    breaks = rests = 0.0
    if drivers == 1:
        while remaining > 1e-9:
            day_drive = min(9.0, remaining)
            if day_drive > 4.5 + 1e-9:
                breaks += 0.75
            remaining -= day_drive
            if remaining > 1e-9:
                rests += 11.0
    else:
        while remaining > 1e-9:
            block = min(18.0, remaining)
            remaining -= block
            if remaining > 1e-9:
                rests += 9.0
    return moving_hours + breaks + rests, breaks, rests


def is_ferry(plan: Plan) -> bool:
    return plan.mode == "Road + ferry"


def plan_baseline(plan: Plan) -> dict:
    """Undisrupted schedule. Hours are measured from the (possibly earlier) departure."""
    opening, deadline = window_bounds(plan.case)
    departure = datetime.fromisoformat(plan.departure_iso).replace(tzinfo=LT) - hours_to_timedelta(plan.early_hours)
    out = {"departure": departure, "ferry": is_ferry(plan)}
    if is_ferry(plan):
        e1, b1, r1 = driving_schedule(plan.to_port_hours, plan.drivers_per_truck)
        e2, b2, r2 = driving_schedule(plan.from_port_hours, plan.drivers_per_truck)
        port_arrival = departure + hours_to_timedelta(e1)
        hh, mm = (int(x) for x in plan.ferry_departure.split(":"))
        ready_at_port = port_arrival + hours_to_timedelta(plan.checkin_hours)
        first = datetime.combine(ready_at_port.astimezone(LT).date(), dtime(hh, mm)).replace(tzinfo=LT)
        while first < ready_at_port:
            first += hours_to_timedelta(plan.ferry_gap_hours)
        ferry_offset = (first - departure).total_seconds() / 3600
        # Ferry crossing is treated as the driver's daily rest (simplified).
        arrival_offset = ferry_offset + plan.crossing_hours + e2
        out.update({
            "e1": e1, "e2": e2, "breaks": b1 + b2, "rests": r1 + r2,
            "port_arrival": port_arrival, "ferry_departure": first, "ferry_offset": ferry_offset,
            "wait_at_port": (first - port_arrival).total_seconds() / 3600,
        })
    else:
        elapsed, breaks, rests = driving_schedule(plan.moving_hours, plan.drivers_per_truck)
        arrival_offset = elapsed
        out.update({"breaks": breaks, "rests": rests})
    arrival = (departure + hours_to_timedelta(arrival_offset)).astimezone(ZoneInfo(CASES[plan.case]["dest_tz"]))
    out.update({
        "arrival": arrival, "elapsed": arrival_offset,
        "buffer_hours": (deadline - arrival).total_seconds() / 3600,
        "required_trucks": int(math.ceil(plan.required_capacity / plan.truck_capacity - 1e-9)),
        "deadline_offset": (deadline - departure).total_seconds() / 3600,
        "opening_offset": (opening - departure).total_seconds() / 3600,
    })
    return out


def arrival_offsets(plan: Plan, base: dict, congestion, incident, ferry_delay, inc_before_port):
    """Arrival time (hours after departure) for given disruption arrays (vectorised)."""
    if not base["ferry"]:
        return base["elapsed"] + congestion + incident, np.zeros_like(congestion, dtype=bool)
    road_total = plan.to_port_hours + plan.from_port_hours
    share_pre = plan.to_port_hours / road_total if road_total > 0 else 0.0
    cong_pre, cong_post = congestion * share_pre, congestion * (1 - share_pre)
    inc_pre = np.where(inc_before_port, incident, 0.0)
    inc_post = incident - inc_pre
    port_ready = base["e1"] + cong_pre + inc_pre + plan.checkin_hours
    k = np.maximum(0.0, np.ceil((port_ready - base["ferry_offset"] - 1e-9) / plan.ferry_gap_hours))
    ferry_dep = base["ferry_offset"] + k * plan.ferry_gap_hours
    arrival = ferry_dep + plan.crossing_hours + ferry_delay + base["e2"] + cong_post + inc_post
    return arrival, k > 0


# Illustrative cost of each plan-B measure (charged automatically, per truck).
SECOND_DRIVER_COST = 650.0
EARLY_COST_PER_HOUR = 25.0     # truck and driver time, waiting and parking
RAMP_BOOKING_COST = 100.0
CARGO_PROTECTION_COST = 150.0


def mitigation_cost(plan: Plan) -> float:
    per_truck = (max(plan.drivers_per_truck - 1, 0) * SECOND_DRIVER_COST
                 + plan.early_hours * EARLY_COST_PER_HOUR
                 + (RAMP_BOOKING_COST if plan.ramp_booking else 0.0)
                 + (CARGO_PROTECTION_COST if plan.cargo_protection else 0.0))
    return plan.trucks * per_truck


def costs(plan: Plan, late_by_truck, cargo_events):
    fixed_cost = plan.trucks * plan.transport_cost_per_truck + mitigation_cost(plan) + plan.extra_cost
    late_cost = plan.late_cost_per_truck_hour * np.sum(late_by_truck, axis=1)
    slot_cost = plan.missed_slot_penalty * np.sum(late_by_truck > 1e-9, axis=1)
    cargo_cost = plan.cargo_incident_cost * cargo_events
    return fixed_cost, fixed_cost + late_cost + slot_cost + cargo_cost


def diagnose(late_by_truck, congestion, incident, ramp, missed_ferry, ferry_delay, base) -> dict:
    """Share of ALL simulated days in which the shipment was late AND a given disruption happened."""
    late_any = np.any(late_by_truck > 1e-9, axis=1)
    n = len(late_any)
    ramp_on_late_truck = np.any((ramp > 0) & (late_by_truck > 1e-9), axis=1)
    causes = {
        "Traffic congestion": late_any & (congestion[:, 0] > 0),
        "Accident / road closure": late_any & (incident[:, 0] > 0),
        "Queue at the customer's ramp": late_any & ramp_on_late_truck,
    }
    if base["ferry"]:
        causes["Missed the planned ferry"] = late_any & missed_ferry[:, 0]
        causes["Ferry delay / storm"] = late_any & (ferry_delay[:, 0] > 0)
    out = {k: 100.0 * float(np.mean(v)) for k, v in causes.items()}
    per_truck = [100.0 * float(np.mean(late_by_truck[:, i] > 1e-9)) for i in range(late_by_truck.shape[1])]
    return {"causes": out, "per_truck_late_pct": per_truck, "n": n}


def simulate(plan: Plan, seed: int = SEED, n: int = N) -> dict:
    """Paired simulations use the same random streams for both strategies.

    Congestion, major incident and ferry disruption are shared by all trucks. Ramp and cargo
    events are truck-specific. Delays are illustrative, conditional on input assumptions.
    """
    rng = np.random.default_rng(seed)
    u_cong = rng.random((n, 1))
    u_inc = rng.random((n, 1))
    u_ramp = rng.random((n, plan.trucks))
    u_cargo = rng.random((n, plan.trucks))
    u_severity = rng.random((n, 1))
    u_inc_severity = rng.random((n, 1))
    u_ramp_severity = rng.random((n, plan.trucks))
    # Additional streams (drawn after the original ones, so road-only results are unchanged)
    u_inc_loc = rng.random((n, 1))
    u_ferry = rng.random((n, 1))
    u_ferry_sev = rng.random((n, 1))

    p_cong = plan.congestion_probability
    p_inc = plan.road_incident_probability
    p_ramp = plan.ramp_probability * (0.5 if plan.ramp_booking else 1.0)
    p_cargo = plan.cargo_probability * (0.45 if plan.cargo_protection else 1.0)

    # Peak-road congestion: 0 or a right-skewed illustrative severity (0.5 to max) hours.
    congestion = np.where(u_cong < p_cong, 0.5 + (plan.congestion_max_hours - 0.5) * np.sqrt(u_severity), 0.0)
    incident = np.where(u_inc < p_inc, 1.0 + 5.0 * u_inc_severity, 0.0)
    ramp = np.where(u_ramp < p_ramp, 0.25 + 2.75 * u_ramp_severity, 0.0)
    ferry_delay = np.where(u_ferry < plan.ferry_disruption_probability,
                           1.0 + max(plan.ferry_disruption_max_hours - 1.0, 0.0) * u_ferry_sev, 0.0) \
        if is_ferry(plan) else np.zeros((n, 1))
    road_total = plan.to_port_hours + plan.from_port_hours
    share_pre = plan.to_port_hours / road_total if road_total > 0 else 0.0
    inc_before_port = u_inc_loc < share_pre

    base = plan_baseline(plan)
    arrival, missed_ferry = arrival_offsets(plan, base, congestion, incident, ferry_delay, inc_before_port)
    # Early arrivals wait for the receiving window; ramp queues still apply.
    ready = np.maximum(arrival, base["opening_offset"]) + ramp
    late_by_truck = np.maximum(ready - base["deadline_offset"], 0.0)
    late_any = np.any(late_by_truck > 1e-9, axis=1)
    worst_late = np.max(late_by_truck, axis=1)
    cargo_events = np.sum(u_cargo < p_cargo, axis=1)
    fixed_cost, total_cost = costs(plan, late_by_truck, cargo_events)
    return {
        "baseline": base,
        "late_pct": 100.0 * float(np.mean(late_any)),
        "on_time_pct": 100.0 * float(np.mean(~late_any)),
        "mean_late_hours": float(np.mean(worst_late)),
        "conditional_late_hours": float(np.mean(worst_late[late_any])) if np.any(late_any) else 0.0,
        "p90_late_hours": float(np.quantile(worst_late, 0.9)),
        "missed_ferry_pct": 100.0 * float(np.mean(missed_ferry)) if base["ferry"] else None,
        "cargo_pct": 100.0 * float(np.mean(cargo_events > 0)),
        "fixed_cost": fixed_cost,
        "expected_cost": float(np.mean(total_cost)),
        "p90_cost": float(np.quantile(total_cost, 0.9)),
        "late_hours_samples": worst_late,
        "cost_samples": total_cost,
        "late_samples": late_any,
        "diagnosis": diagnose(late_by_truck, congestion, incident, ramp, missed_ferry, ferry_delay, base),
    }


def realise(plan: Plan, reality: dict) -> dict:
    """One fixed 'realised 18 December' (lecturer's board-meeting reveal). Incident before port."""
    base = plan_baseline(plan)
    one = np.ones((1, 1))
    arrival, missed = arrival_offsets(plan, base, one * reality["congestion"], one * reality["incident"],
                                      one * (reality["ferry"] if base["ferry"] else 0.0), one > 0)
    ramp_h = reality["ramp"] * (0.5 if plan.ramp_booking else 1.0)
    ready = np.maximum(arrival, base["opening_offset"]) + ramp_h
    late = np.repeat(np.maximum(ready - base["deadline_offset"], 0.0), plan.trucks, axis=1)
    _, total = costs(plan, late, np.zeros(1))
    arr_dt = base["departure"] + hours_to_timedelta(float(ready[0, 0]))
    return {"ready": arr_dt.astimezone(ZoneInfo(CASES[plan.case]["dest_tz"])),
            "late_h": float(late[0, 0]), "missed_ferry": bool(missed[0, 0]), "total_cost": float(total[0])}


def euro(x: float) -> str:
    return f"€{x:,.0f}"


def report_record(plan: Plan, result: dict) -> dict:
    b = result["baseline"]
    rec = {
        "plan": asdict(plan),
        "baseline_arrival_destination_local": b["arrival"].isoformat(),
        "scheduled_elapsed_hours": round(b["elapsed"], 2),
        "estimated_break_hours": round(b["breaks"], 2),
        "estimated_daily_rest_hours": round(b["rests"], 2),
        "time_buffer_hours": round(b["buffer_hours"], 2),
        "late_probability_percent": round(result["late_pct"], 2),
        "on_time_probability_percent": round(result["on_time_pct"], 2),
        "conditional_lateness_hours": round(result["conditional_late_hours"], 2),
        "cargo_incident_probability_percent": round(result["cargo_pct"], 2),
        "fixed_cost_eur": round(result["fixed_cost"], 2),
        "expected_total_cost_eur": round(result["expected_cost"], 2),
        "p90_total_cost_eur": round(result["p90_cost"], 2),
    }
    if b["ferry"]:
        rec["planned_ferry_departure_lt"] = b["ferry_departure"].isoformat()
        rec["missed_ferry_probability_percent"] = round(result["missed_ferry_pct"], 2)
    return rec


def customer_messages(case: str, late_pct: float) -> tuple[str, str]:
    c = CASES[case]
    win = f"{c['window'][0]:02d}:00–{c['window'][1]:02d}:00"
    en = ("Subject: Delivery risk review — " + c["destination"] + "\n\nDear Customer,\n\n"
          f"We are reviewing the planned delivery of {c['cargo']} on 18 December 2026 "
          f"between {win} local time. Our internal planning review indicates an increased "
          "risk of delay. This is not a confirmed disruption. We are verifying the route, "
          "driver schedule and mitigation options. We will notify you promptly if the delivery plan changes. "
          "Could you please confirm the planned unloading window?\n\n"
          "Kind regards,\nLogistics Coordination Team")
    if c["language"] == "German":
        local = ("Betreff: Lieferrisiko – geplante Anlieferung am 18. Dezember 2026\n\n"
                 "Sehr geehrte Damen und Herren,\n\n"
                 f"wir überprüfen derzeit die geplante Anlieferung von {c['local_cargo']} am 18. Dezember 2026 "
                 f"im Zeitfenster {win} Uhr. Unsere interne Szenarioanalyse weist auf ein erhöhtes "
                 "Verspätungsrisiko hin. Es handelt sich nicht um eine bestätigte Störung. Wir prüfen Route, "
                 "Fahrerplanung und Gegenmaßnahmen. Bei Änderungen des Lieferplans informieren wir Sie umgehend. "
                 "Könnten Sie bitte das vorgesehene Entladefenster bestätigen?\n\n"
                 "Mit freundlichen Grüßen\nLogistik-Koordination")
    else:
        local = ("Ämne: Leveransrisk – planerad leverans den 18 december 2026\n\n"
                 "Hej,\n\n"
                 f"Vi ser just nu över den planerade leveransen av {c['local_cargo']} den 18 december 2026 "
                 f"inom tidsfönstret {win}. Vår interna scenarioanalys visar en förhöjd risk för försening. "
                 "Det rör sig inte om en bekräftad störning. Vi kontrollerar rutt, förarplanering och åtgärder "
                 "och informerar er omgående om leveransplanen ändras. Kan ni bekräfta "
                 "det planerade lossningsfönstret?\n\n"
                 "Med vänliga hälsningar\nLogistikkoordinering")
    return en, local


# ----------------------------------------------------------------------------------------------
# Market conditions: fixed for everyone (students cannot change them). Teaching assumptions.
# ----------------------------------------------------------------------------------------------
NORMAL, PEAK = "Normal December week", "🎄 Christmas peak · 18 December"
REGIMES = {
    NORMAL: dict(congestion=0.20, congestion_max=3.0, incident=0.04, ramp=0.10, cargo=0.04, ferry=0.03, ferry_max=4.0),
    PEAK: dict(congestion=0.55, congestion_max=7.0, incident=0.08, ramp=0.30, cargo=0.08, ferry=0.10, ferry_max=10.0),
}


def with_market(p: Plan, regime: str) -> Plan:
    r = REGIMES[regime]
    ferry = is_ferry(p)
    return replace(p, congestion_probability=r["congestion"], congestion_max_hours=r["congestion_max"],
                   road_incident_probability=r["incident"], ramp_probability=r["ramp"], cargo_probability=r["cargo"],
                   ferry_disruption_probability=r["ferry"] if ferry else 0.0,
                   ferry_disruption_max_hours=r["ferry_max"] if ferry else 0.0)


@st.cache_data(show_spinner=False, max_entries=200)
def run_pair(p_a: Plan, p_b: Plan) -> tuple[dict, dict]:
    return simulate(p_a), simulate(p_b)


def show_risk_cards(case: str, regime: str, mode: str) -> None:
    r = REGIMES[regime]
    peak = regime == PEAK
    yog = case.startswith("yog")
    cards = [
        ("🚦", "Traffic congestion", f"{r['congestion']:.0%} chance · +0.5 to {r['congestion_max']:g} h",
         "Pre-Christmas retail deliveries, holiday traffic and winter roads." if peak else "Ordinary December traffic."),
        ("💥", "Accident / road closure", f"{r['incident']:.0%} chance · +1 to 6 h",
         "More accidents on icy, crowded motorways." if peak else "Occasional incidents."),
        ("🏭", "Queue at the customer's ramp", f"{r['ramp']:.0%} per truck · 15 min to 3 h",
         ("Lidl distribution centres work at maximum capacity before Christmas." if yog else
          "Customer sites are busy finishing projects before the holidays.") if peak else "Normal unloading."),
    ]
    if mode == "Road + ferry":
        cards.append(("⛴️", "Ferry delay / Baltic storm", f"{r['ferry']:.0%} chance · up to +{r['ferry_max']:g} h",
                      "Full ferries and winter storms. Miss the ferry and you wait for the next one." if peak
                      else "Mostly on schedule."))
    cards.append(("❄️" if yog else "📦", "Temperature excursion" if yog else "Damaged packaging",
                  f"{r['cargo']:.0%} per truck",
                  ("Reefer units under stress in long waits." if yog else "Rushed loading and handling.") if peak
                  else "Low baseline risk."))
    cols = st.columns(len(cards))
    for col, (icon, title, value, why) in zip(cols, cards):
        with col.container(border=True):
            st.markdown(f"**{icon} {title}**")
            st.markdown(f"### {value.split(' · ')[0]}")
            st.caption((value.split(' · ')[1] + " · " if " · " in value else "") + why)


def plan_summary(p: Plan, r: dict) -> dict:
    x = r["baseline"]
    out = {
        "departure_lithuania": x["departure"].strftime("%d %b %H:%M"),
        "drivers_per_truck": p.drivers_per_truck,
        "trucks": p.trucks,
        "route": p.mode + (f", ferry {p.ferry_departure} LT" if is_ferry(p) else ""),
        "baseline_arrival_destination": x["arrival"].strftime("%d %b %H:%M"),
        "time_buffer_hours": round(x["buffer_hours"], 1),
        "on_time_probability_pct": round(r["on_time_pct"], 1),
        "average_lateness_if_late_hours": round(r["conditional_late_hours"], 1),
        "carrier_price_per_vehicle_eur": round(p.transport_cost_per_truck),
        "pure_freight_cost_eur": round(p.trucks * p.transport_cost_per_truck),
        "fixed_cost_eur": round(r["fixed_cost"]),
        "expected_total_cost_eur": round(r["expected_cost"]),
        "p90_total_cost_eur": round(r["p90_cost"]),
    }
    if x["ferry"]:
        out["missed_ferry_probability_pct"] = round(r["missed_ferry_pct"], 1)
    return out


def compact_export(team, case, regime, p_a, p_b, r_a, r_b, premium, a_normal_on_time) -> dict:
    c = CASES[case]
    m = REGIMES[regime]
    return {
        "schema_version": "christmas-logistics-3.0",
        "team": team.strip(), "case": c["label"], "cargo": c["cargo"], "origin": c["origin"],
        "destination": c["destination"], "customer_language": c["language"],
        "delivery_window": f"Friday 18 December 2026, {c['window'][0]:02d}:00-{c['window'][1]:02d}:00 local time",
        "market_conditions": regime.replace("🎄 ", ""),
        "market_risks": {"congestion_probability_pct": round(m["congestion"] * 100), "congestion_max_delay_h": m["congestion_max"],
                         "road_incident_probability_pct": round(m["incident"] * 100),
                         "ramp_queue_probability_per_truck_pct": round(m["ramp"] * 100),
                         "cargo_incident_probability_per_truck_pct": round(m["cargo"] * 100)}
                        | ({"ferry_disruption_probability_pct": round(m["ferry"] * 100)} if is_ferry(p_a) else {}),
        "customer_contract": {"late_cost_per_truck_hour_eur": c["late_rate"], "missed_slot_penalty_per_truck_eur": c["slot_penalty"],
                              "cargo_incident_cost_eur": c["cargo_cost"]},
        "plan_a_original": plan_summary(p_a, r_a) | {"on_time_probability_normal_week_pct": round(a_normal_on_time, 1),
                                                     "route_distance_km": round(p_a.distance_km),
                                                     "team_planned_arrival": p_a.student_arrival_iso or "not provided"},
        "plan_b_improved": plan_summary(p_b, r_b) | {"measures": {
            "depart_earlier_hours": p_b.early_hours, "second_driver": p_b.drivers_per_truck > 1,
            "unloading_slot_booked": p_b.ramp_booking, "cargo_protection": p_b.cargo_protection,
            "other_costs_eur": p_b.extra_cost}},
        "comparison": {"reliability_gain_pp": round(r_b["on_time_pct"] - r_a["on_time_pct"], 1),
                       "expected_cost_change_eur": round(r_b["expected_cost"] - r_a["expected_cost"]),
                       "plan_b_resilience_premium_pct": round(premium, 1),
                       "premium_formula": "expected total cost of plan B / pure freight cost of plan B - 1"},
        "board_rule": "Plan B must be at least 90% on time in the Christmas peak, using the team's own data; the team closest to its best possible plan B (lowest premium) wins",
        "scenarios": N, "scenario_meaning": "simulated variations of the same delivery on 18 December, not calendar days",
        "model_status": "Educational Monte Carlo model with illustrative assumptions; not a forecast or legal compliance check",
        "requires_human_approval": True,
    }


def results_card_html(e: dict) -> str:
    import html as _h
    A, B, cmp_ = e["plan_a_original"], e["plan_b_improved"], e["comparison"]
    meas = B["measures"]
    changes = ", ".join(x for x in [
        f"depart {meas['depart_earlier_hours']:g} h earlier" if meas["depart_earlier_hours"] else "",
        "second driver" if meas["second_driver"] else "", "unloading slot booked" if meas["unloading_slot_booked"] else "",
        "cargo protection" if meas["cargo_protection"] else "",
        f"other costs €{meas['other_costs_eur']:,.0f}" if meas["other_costs_eur"] else ""] if x) or "no changes"
    ok = B["on_time_probability_pct"] >= BOARD_MIN_ON_TIME
    row = lambda k, a, b: f"<tr><td>{k}</td><td>{a}</td><td><b>{b}</b></td></tr>"  # noqa: E731
    rows = "".join([
        row("Departure (Lithuania)", A["departure_lithuania"], B["departure_lithuania"]),
        row("Drivers per truck", A["drivers_per_truck"], B["drivers_per_truck"]),
        row("Arrival if nothing goes wrong", A["baseline_arrival_destination"], B["baseline_arrival_destination"]),
        row("Time buffer to end of window", f"{A['time_buffer_hours']} h", f"{B['time_buffer_hours']} h"),
        row("On time · normal December week", f"{A['on_time_probability_normal_week_pct']}%", "—"),
        row("On time · Christmas peak", f"{A['on_time_probability_pct']}%", f"{B['on_time_probability_pct']}%"),
        row("Expected total cost", f"€{A['expected_total_cost_eur']:,}", f"€{B['expected_total_cost_eur']:,}"),
        row("P90 total cost (90th percentile)", f"€{A['p90_total_cost_eur']:,}", f"€{B['p90_total_cost_eur']:,}"),
    ])
    return f"""<!DOCTYPE html><html><head><meta charset="utf-8"><title>Results card · {_h.escape(e['team'])}</title>
<style>body{{font-family:Arial,sans-serif;background:#eef1f5;margin:0;padding:30px;color:#1f2937}}
.card{{max-width:900px;margin:auto;background:#fff;border-radius:16px;overflow:hidden;box-shadow:0 4px 20px #0002}}
.top{{background:#14324f;color:#fff;padding:22px 30px}}.top small{{color:#f5b942;letter-spacing:2px}}
h1{{margin:6px 0 4px;font-size:26px}}.sub{{color:#cbd5e1;font-size:14px}}
.kpis{{display:flex;gap:14px;padding:22px 30px 6px}}.k{{flex:1;background:#f3f4f6;border-radius:12px;padding:14px;text-align:center}}
.k b{{display:block;font-size:28px;margin-top:4px}}.k span{{font-size:12px;color:#6b7280;text-transform:uppercase}}
table{{width:calc(100% - 60px);margin:16px 30px;border-collapse:collapse;font-size:15px}}
th,td{{padding:9px 10px;border-bottom:1px solid #e5e7eb;text-align:left}}th{{background:#f9fafb;font-size:13px;color:#6b7280}}
.box{{margin:6px 30px 24px;padding:14px 16px;border-radius:10px;background:{'#e8f5e9' if ok else '#fdecea'};font-size:15px}}
.foot{{padding:12px 30px;background:#f3f4f6;font-size:12px;color:#6b7280}}</style></head><body><div class="card">
<div class="top"><small>CHRISTMAS LOGISTICS DECISION LAB · INITIAL PLAN vs IMPROVED PLAN</small>
<h1>{_h.escape(e['team'] or 'Team')}</h1><div class="sub">{_h.escape(e['cargo'])} · {_h.escape(e['origin'])} → {_h.escape(e['destination'])}
<br>{_h.escape(e['delivery_window'])} · simulated in: {_h.escape(e['market_conditions'])}</div></div>
<div class="kpis"><div class="k"><span>On time · peak</span><b>{A['on_time_probability_pct']}% → {B['on_time_probability_pct']}%</b></div>
<div class="k"><span>Expected total cost</span><b>€{A['expected_total_cost_eur']:,} → €{B['expected_total_cost_eur']:,}</b></div>
<div class="k"><span>Resilience premium · plan B</span><b>{cmp_['plan_b_resilience_premium_pct']:+.1f}%</b></div></div>
<table><tr><th></th><th>Initial plan A</th><th>Improved plan B</th></tr>{rows}</table>
<div class="box"><b>What we changed:</b> {_h.escape(changes)}.<br><b>Board rule (≥ 90% on time in the peak):</b> {'met ✅' if ok else 'not met ❌'}</div>
<div class="foot">Monte Carlo simulation: {e['scenarios']:,} simulated scenarios of the same delivery, with illustrative teaching assumptions; not a forecast or a legal compliance check. Utenos kolegija · Erasmus+ BIP 2026</div>
</div></body></html>"""


# ----------------------------------------------------------------------------------------------
# Board submissions: shared by all users of the same running app (all teams on Streamlit Cloud).
# Kept in memory and mirrored to a local JSON file. Lost if the app is rebooted -> download CSV.
# ----------------------------------------------------------------------------------------------
BOARD_MIN_ON_TIME = 90.0
LECTURER_CODE = _secret("LECTURER_CODE", "TEST-BOARD")
BOARD_FILE = Path(__file__).with_name("board_submissions.json")


@st.cache_resource
def board_store() -> dict:
    try:
        return json.loads(BOARD_FILE.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def save_submission(rec: dict) -> None:
    store = board_store()
    store[rec["team"].lower()] = rec
    try:
        BOARD_FILE.write_text(json.dumps(store, ensure_ascii=False, indent=1), encoding="utf-8")
    except OSError:
        pass


def premium_pct(p: Plan, expected_cost: float) -> float:
    freight = p.trucks * p.transport_cost_per_truck
    return 100.0 * (expected_cost / freight - 1.0) if freight > 0 else float("nan")


def uses_defaults(p: Plan) -> bool:
    """True if the team did not change any number of its plan A (all illustrative defaults)."""
    c = CASES[p.case]
    dep = datetime.fromisoformat(p.departure_iso)
    same = [p.transport_cost_per_truck == c["cost"], p.trucks == c["trucks"], p.truck_capacity == c["capacity"],
            p.required_capacity == c["required"], dep.day == c["depart"][0], dep.hour == c["depart"][1], dep.minute == 0]
    if is_ferry(p):
        same += [p.to_port_hours == c["to_port"], p.from_port_hours == c["from_port"], p.crossing_hours == c["crossing"],
                 p.ferry_departure == "21:00"]
    else:
        same += [p.moving_hours == c["moving"]]
    return all(same)


def best_plan_b(base: Plan) -> dict | None:
    """Search the cheapest plan B (lowest premium) that meets the board rule in the Christmas peak."""
    best = None
    for early in [float(h) for h in range(0, 13)]:
        for drv in (1, 2):
            for ramp in (False, True):
                for prot in (False, True):
                    cand = with_market(replace(base, early_hours=early, drivers_per_truck=drv, ramp_booking=ramp,
                                               cargo_protection=prot, extra_cost=0.0), PEAK)
                    r = simulate(cand)
                    if r["on_time_pct"] < BOARD_MIN_ON_TIME:
                        continue
                    prem = premium_pct(cand, r["expected_cost"])
                    if best is None or prem < best["premium"] - 1e-9:
                        best = dict(premium=round(prem, 1), on_time=round(r["on_time_pct"], 1), early=early,
                                    drivers=drv, ramp=ramp, protection=prot)
    return best


def best_text(bp: dict | None) -> str:
    if bp is None:
        return "no plan B reaches 90%"
    parts = [f"{bp['early']:g} h earlier" if bp["early"] else "same departure", f"{bp['drivers']} driver(s)"]
    if bp["ramp"]:
        parts.append("slot booked")
    if bp["protection"]:
        parts.append("cargo protection")
    return ", ".join(parts) + f" → {bp['on_time']}% on time, premium {bp['premium']:+.1f}%"


def render_board(reality: dict | None) -> None:
    store = board_store()
    st.subheader("🏆 Board results · all teams")
    st.caption(f"Board rule: plan B must be **≥ {BOARD_MIN_ON_TIME:.0f}% on time** in the Christmas peak and use the team's own data. "
               "For each team's own plan A the app searches a **limited set of candidate Plan B measures** (lowest premium that meets the rule). "
               "The team that came **closest to the best plan found by the limited teaching-model search** wins.")
    if not store:
        st.info("No submissions yet.")
        return
    rows = []
    for rec in store.values():
        ok = rec["b_on_time"] >= BOARD_MIN_ON_TIME
        bp = rec.get("best")
        gap = (rec["b_premium"] - bp["premium"]) if (bp and ok) else float("nan")
        eligible = ok and not rec.get("defaults") and bp is not None
        row = {"Team": rec["team"], "Case": CASES[rec["case"]]["label"].split(" · ")[1] if " · " in CASES[rec["case"]]["label"] else rec["case"],
               "A on time": f"{rec['a_on_time']:.1f}%", "B on time": f"{rec['b_on_time']:.1f}%",
               "Rule ≥90%": "✅" if ok else "❌",
               "Own data": "⚠️ default values" if rec.get("defaults") else "✅",
               "Team premium": f"{rec['b_premium']:+.1f}%",
               "Best possible": f"{bp['premium']:+.1f}%" if bp else "—",
               "Gap": gap, "_eligible": eligible, "Submitted": rec["submitted"]}
        if reality is not None:
            pb = Plan(**rec["plan_b"])
            r = realise(pb, reality)
            row["Realised B"] = "ON TIME" if r["late_h"] <= 1e-9 else f"LATE {r['late_h']:.1f} h"
            row["Realised cost"] = euro(r["total_cost"])
        row["_best_text"] = best_text(bp)
        rows.append(row)
    df = pd.DataFrame(rows)
    df["_sortgap"] = df["Gap"].fillna(1e9)
    df = df.sort_values(["_eligible", "_sortgap", "Submitted"], ascending=[False, True, True]).reset_index(drop=True)
    rank, ranks = 0, []
    for el in df["_eligible"]:
        if el:
            rank += 1
            ranks.append(str(rank))
        else:
            ranks.append("—")
    df.insert(0, "Rank", ranks)
    df["Gap"] = df["Gap"].map(lambda x: "—" if pd.isna(x) else f"{x:.1f} pp")
    winners = df[df["_eligible"]]
    show = df.drop(columns=["_eligible", "_sortgap", "_best_text"])
    st.dataframe(show, hide_index=True, use_container_width=True)
    if len(winners):
        w = winners.iloc[0]
        st.success(f"🏆 **Winner: {w['Team']}** · {w['B on time']} on time · premium {w['Team premium']} · "
                   f"only {w['Gap']} above its best possible plan"
                   + (f" · realised: {w['Realised B']}" if reality is not None else ""))
    else:
        st.warning("No team meets the board rule with its own data yet.")
    with st.expander("🔍 Debrief · the best possible plan B for each team"):
        for _, r_ in df.iterrows():
            st.markdown(f"**{r_['Team']}** · {r_['Case']}: {r_['_best_text']}")
    if reality is not None:
        st.caption(f"Realised 18 December: {reality['name']}. One day can be lucky or unlucky; the ranking is based on "
                   "the simulated distribution.")
    with st.expander("🤖 Send a team's results to n8n (copy JSON)"):
        teams_with_export = [r["team"] for r in store.values() if "export" in r]
        if not teams_with_export:
            st.info("No JSON yet. Submissions made with an older version of the app have no JSON: submit the plan again.")
        if teams_with_export:
            default_i = teams_with_export.index(winners.iloc[0]["Team"]) if len(winners) and winners.iloc[0]["Team"] in teams_with_export else 0
            pick = st.selectbox("Team", teams_with_export, index=default_i, key="n8n_team")
            st.caption("Click the copy icon at the top right of the box, then paste into the n8n chat.")
            st.code(json.dumps(store[pick.lower()]["export"], ensure_ascii=False, indent=1), language="json")
    st.download_button("⬇ Download all results (CSV) · do this after the board meeting",
                       show.to_csv(index=False).encode("utf-8"),
                       file_name="board_results.csv", mime="text/csv")
    st.divider()


# ==============================================================================================
with st.sidebar:
    st.markdown("**Lecturer**")
    lecturer = st.text_input("Lecturer code", type="password", key="lecturer_code")
    if lecturer and lecturer.strip().upper() == LECTURER_CODE:
        board_reality_code = st.selectbox("Reality for the board", ["(not revealed)"] + list(REALITIES), key="board_reality")
        if st.button("🔄 Refresh board"):
            st.rerun()
    elif lecturer:
        st.error("Wrong code.")

st.title("🚚 Christmas Logistics Decision Lab")
IS_LECTURER = bool(lecturer) and lecturer.strip().upper() == LECTURER_CODE
if IS_LECTURER:
    render_board(REALITIES.get(board_reality_code))
st.caption("From Business Problem to AI-Powered Workflow · Utenos kolegija Erasmus+ BIP")
hero = Path(__file__).with_name("christmas_logistics_banner.png")
if hero.exists():
    st.image(str(hero), use_container_width=True)
st.info("**Teaching model, not a forecast.** Disruption probabilities and penalties are illustrative assumptions; "
        "the driver schedule is simplified and is not an EU compliance check.")

with st.expander("❓ How does the simulator work? (read this first)"):
    st.markdown("""
**1. Your plan on paper.** You enter your transport plan from tasks 1–7. The simulator adds mandatory driver
breaks and daily rest and calculates when the trucks arrive if **nothing goes wrong**. The difference to the end
of the delivery window is your **time buffer**.

**2. 5,000 possible "18 Decembers".** Before Christmas, things go wrong: congestion, a road accident, a queue at
the customer's ramp, a delayed or missed ferry, a cargo problem. The simulator drives your plan **5,000 times**,
each time with a different random combination of these events (using the probabilities you can see in the form).

**3. Results.** It counts in how many of the 5,000 runs **all trucks arrived on time**, how late they were when
they were late, and what the plan **really cost**: freight + extra driver + improvements + late hours +
missed-slot penalty + cargo incidents.

**4. Plan A vs plan B.** Plan A is your original plan. Plan B is your improvement (earlier departure, second
driver, booked ramp, cargo protection). Both plans face **exactly the same 5,000 scenarios**, so the comparison is fair.

**5. Your decision.** A plan is good when it survives uncertainty **at a reasonable cost** – not when it is 100% safe
at any price. Monte Carlo calculates; AI may help to explain and communicate; **people decide**.
""")

st.subheader("1 · Business challenge")
case_key = st.selectbox("Your team case", list(CASES.keys()), format_func=lambda k: CASES[k]["label"], key="case")
C = CASES[case_key]
OPENING, DEADLINE = window_bounds(case_key)
team = st.text_input("Team name · required to submit your plan to the board", value="", placeholder="e.g. Team 3 – Baltic Express", key="team")
st.write(f"**{C['cargo'][0].upper() + C['cargo'][1:]} · {C['origin']} → {C['destination']}**")
st.write(f"**Delivery:** Friday 18 December 2026, {C['window'][0]:02d}:00–{C['window'][1]:02d}:00 local time at destination. "
         "**Question:** Which transport plan should the logistics manager approve?")
if case_key.startswith("nar"):
    st.caption("Friday delivery: if the slot is missed, re-delivery may only be possible next working day. "
               + ("In Germany, trucks over 7.5 t may not drive on Sundays and public holidays (00:00–22:00). "
                  if C["dest_tz"] == "Europe/Berlin" else "")
               + "This is why the missed-slot penalty is high.")

if IS_LECTURER:
    with st.expander("Lecturer · import a route plan from n8n (JSON)"):
        st.caption("Accepted keys: distance_km, moving_hours, transport_cost_per_truck, source. "
                   "Use verified TomTom truck-route data where available; importing a file does not validate it. "
                   "The file supplies defaults for the form, not automatic simulation inputs.")
        route_file = st.file_uploader("n8n route-plan JSON", type=["json"])
        if route_file is not None:
            try:
                obj = json.loads(route_file.getvalue())
                route = obj.get("route", obj)
                if not isinstance(route, dict):
                    raise ValueError("JSON root / route must be an object")
                for k in ("distance_km", "moving_hours", "transport_cost_per_truck"):
                    if k in route and (not isinstance(route[k], (int, float)) or not 0 < float(route[k]) < 1000000):
                        raise ValueError(f"Invalid {k}")
                if st.button("Load JSON values into the form"):
                    for k in ("distance_km", "moving_hours", "transport_cost_per_truck"):
                        if k in route:
                            st.session_state[f"{case_key}_{k}"] = float(route[k])
                    st.session_state[f"{case_key}_source"] = str(route.get("source", "Imported n8n JSON"))[:120]
                    st.rerun()
                st.json(route, expanded=False)
            except (ValueError, TypeError, json.JSONDecodeError) as exc:
                st.error(f"Cannot import JSON: {exc}")

st.subheader("2 · Market conditions on 18 December")
regime = st.radio("Simulate your plan in", list(REGIMES), horizontal=True, key="regime",
                  help="Start with a normal week. Then switch to the Christmas peak and run again.")
mode = st.session_state.get(f"{case_key}_mode", C["mode"])
show_risk_cards(case_key, regime, mode)
st.caption("These risks are set by the market, not by you: they are the same for every team and for both of your plans. "
           "You can only change your plan.")
with st.expander("Why these numbers?"):
    st.markdown("""These are **teaching assumptions**, not market statistics. They were chosen to be plausible and the same for
every team. In a normal week, about one long trip in five gets stuck somewhere; accidents are rare but long; large
distribution centres sometimes have queues. In the Christmas peak, roads, ramps and ferries are overloaded, so the
probabilities are about two to three times higher. Penalties reflect waiting truck and driver time, a lost unloading
slot (re-booking, an extra day, retailer penalties) and rejected cargo. **In real life** you would take these numbers
from carrier statistics, the customer contract and your own delivery data. Which two would you check first?""")
c_late, c_slot, c_cargo = st.columns(3)
c_late.metric("Customer contract · late delivery", f"€{C['late_rate']:,.0f} per truck-hour")
c_slot.metric("Missed unloading slot", f"€{C['slot_penalty']:,.0f} per truck")
c_cargo.metric(C["cargo_label"].split("· ")[-1].capitalize(), f"€{C['cargo_cost']:,.0f} per incident")

st.subheader("3 · Enter your transport plan and your improvement")
T = TASKS[case_key[:3]]
st.info(f"✏️ **Enter your own results from the task** — each field says which task the number comes from. "
        f"The simulator does not plan for you: it tests the plan you made. Then click **▶ Run Simulation**.")
st.markdown("**Board rule:** your final plan B must be **at least 90% on time in the Christmas peak**, using your own data. "
            "The **resilience premium** is how much your expected total cost is above the pure freight price. "
            "The app compares a limited set of Plan B alternatives (a teaching benchmark, not a proven global optimum); "
            "the team closest to the best alternative found wins.")
mode = st.radio(f"② Route type · from task {T['route']}", ["Road only", "Road + ferry"], horizontal=True,
                index=0 if C["mode"] == "Road only" else 1, key=f"{case_key}_mode")
K = lambda name: f"{case_key}_{name}"  # noqa: E731  (case-specific widget keys)

with st.form("transport_form"):
    st.markdown("#### Plan A · your plan from the task")
    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown(f"**① Cargo & vehicles** · tasks {T['cargo']}")
        required = st.number_input(f"Cargo to carry ({C['unit'].split(' ·')[0]})", min_value=0.1, max_value=500.0,
                                   value=C["required"], step=0.1, key=K("required"))
        capacity = st.number_input(f"Usable capacity of one vehicle ({C['capacity_unit']})", min_value=0.1, max_value=100.0,
                                   value=C["capacity"], step=0.1, key=K("capacity"),
                                   help="No stacking allowed. A double-deck trailer has more positions.")
        trucks = st.number_input("Number of vehicles", min_value=1, max_value=20, value=C["trucks"], key=K("trucks"))
    with c2:
        st.markdown(f"**② Route** · task {T['route']}")
        distance = st.number_input("Route distance (km) · from your task · for information only", min_value=0.0,
                                   max_value=6000.0, value=C["distance"], step=10.0, key=K("distance_km"))
        if mode == "Road only":
            moving = st.number_input("Pure driving time, no breaks (hours) · e.g. TomTom truck route", min_value=1.0,
                                     max_value=100.0, value=C["moving"], step=0.5, key=K("moving_hours"))
            to_port = crossing = from_port = 0.0
            ferry_dep, checkin, gap = "21:00", 1.0, 24.0
        else:
            to_port = st.number_input("Driving time to the departure port (hours)", min_value=0.5, max_value=40.0,
                                      value=C["to_port"], step=0.5, key=K("to_port"))
            ferry_t = st.time_input("Ferry departure · Lithuanian time · from the timetable", value=dtime(21, 0),
                                    step=900, key=K("ferry_time"))
            ferry_dep = ferry_t.strftime("%H:%M")
            checkin = st.number_input("Check-in: be at the port … hours before departure", min_value=0.0, max_value=6.0,
                                      value=1.0, step=0.5, key=K("checkin"))
            gap = st.number_input("If you miss it, the next ferry leaves … hours later", min_value=2.0, max_value=72.0,
                                  value=24.0, step=1.0, key=K("gap"))
            crossing = st.number_input("Ferry crossing (hours) · counts as the driver's rest", min_value=1.0,
                                       max_value=40.0, value=C["crossing"], step=0.5, key=K("crossing"))
            from_port = st.number_input("Driving time from the arrival port to the customer (hours)", min_value=0.5,
                                        max_value=40.0, value=C["from_port"], step=0.5, key=K("from_port"))
            moving = to_port + from_port
    with c3:
        st.markdown(f"**③ Price** · task {T['price']} · **④ Schedule** · task {T['schedule']}")
        cost_per_truck = st.number_input("Carrier price per vehicle (€) · incl. ferry ticket if used", min_value=0.0, max_value=100000.0,
                                         value=C["cost"], step=100.0, key=K("transport_cost_per_truck"))
        depart_date = st.date_input("Departure date · after loading (Lithuania)",
                                    value=datetime(2026, 12, C["depart"][0]).date(), key=K("date"))
        depart_time = st.time_input("Departure time · after loading (Lithuania)", value=dtime(C["depart"][1], 0),
                                    step=1800, key=K("time"))
        drivers = st.selectbox("Drivers per vehicle", [1, 2], index=0, key=K("drivers"))
        own_arr_time = st.time_input("Your planned arrival on 18 Dec · destination local time · from your schedule (optional)",
                                     value=None, step=900, key=K("own_arrival"),
                                     help="Leave empty if you have no own schedule. Used only for comparison, not in the simulation.")
        st.caption("The app ESTIMATES breaks and daily rest using a simplified teaching heuristic and shows your arrival time in section 4: "
                   "compare it with your own schedule.")
    st.divider()
    st.markdown("#### Plan B · your improvement · what would you change for the Christmas peak?")
    st.caption("Plan B starts as a copy of plan A. Round 1: leave it. Round 2: change it and run again.")
    b1, b2 = st.columns([3, 2])
    with b1:
        early = st.slider("Depart earlier than plan A (hours) · €25 per vehicle-hour", 0.0, 48.0, 0.0, 0.5, key=K("early"))
        improved_drivers = st.selectbox("Drivers per vehicle · a second driver costs €650 per vehicle", [1, 2], index=([1, 2].index(st.session_state.get(K("drivers_b"), st.session_state.get(K("drivers"), 1)))), key=K("drivers_b"))
        ramp_booking = st.checkbox("Book the unloading slot · €100 per vehicle (halves the ramp-queue risk)", value=False, key=K("ramp_b"))
        protection = st.checkbox("Cargo protection / monitoring · €150 per vehicle (cargo risk −55%)", value=False, key=K("prot_b"))
        extra_cost = st.number_input("Other costs of your plan B (€) · only if you add other measures", min_value=0.0,
                                     max_value=100000.0, value=0.0, step=50.0, key=K("extra_b"))
    with b2:
        st.markdown("**Check before you decide**")
        st.write("☐ Capacity and weight limits")
        st.write("☐ Truck route and restrictions")
        st.write("☐ EU driving and rest rules")
        st.write("☐ Ferry timetable, cargo protection, documents, customer booking")
        st.caption("Prices of the measures are illustrative teaching assumptions and are added automatically.")
    submitted = st.form_submit_button("▶ Run Simulation", type="primary", use_container_width=True)

if submitted:
    base_plan = Plan(
        case=case_key, team=team,
        departure_iso=datetime.combine(depart_date, depart_time).isoformat(),
        distance_km=float(distance), moving_hours=float(moving),
        student_arrival_iso=(datetime(2026, 12, 18, own_arr_time.hour, own_arr_time.minute).isoformat() if own_arr_time else ""),
        required_capacity=float(required), truck_capacity=float(capacity), trucks=int(trucks),
        drivers_per_truck=int(drivers), transport_cost_per_truck=float(cost_per_truck),
        congestion_probability=0.0, congestion_max_hours=0.5, road_incident_probability=0.0,
        ramp_probability=0.0, cargo_probability=0.0, late_cost_per_truck_hour=C["late_rate"],
        missed_slot_penalty=C["slot_penalty"], cargo_incident_cost=C["cargo_cost"],
        mode=mode, to_port_hours=float(to_port), ferry_departure=ferry_dep, checkin_hours=float(checkin),
        ferry_gap_hours=float(gap), crossing_hours=float(crossing), from_port_hours=float(from_port),
    )
    base_improved = replace(base_plan, early_hours=float(early), drivers_per_truck=int(improved_drivers),
                            ramp_booking=ramp_booking, cargo_protection=protection, extra_cost=float(extra_cost))
    st.session_state["plans"] = (base_plan, base_improved)
    st.session_state["simulation_has_run"] = True

if "plans" not in st.session_state:
    st.warning("Set up your transport plans and click **▶ Run Simulation** to calculate results.")
    st.stop()

base_plan, base_improved = st.session_state["plans"]
if base_plan.case != case_key:
    st.warning("You changed the team case. Click **▶ Run Simulation** again to see results for this case.")
    st.stop()
plan, improved = with_market(base_plan, regime), with_market(base_improved, regime)
a, b = run_pair(plan, improved)
IS_PEAK = regime == PEAK
B_SAME = (base_improved.early_hours == 0 and base_improved.drivers_per_truck == base_plan.drivers_per_truck
          and not base_improved.ramp_booking and not base_improved.cargo_protection and base_improved.extra_cost == 0)
st.markdown(f"#### Results for: **{regime}**")
st.caption("Plan A is the original transport plan. Plan B is a proposed improvement. Both are tested under the same simulated risk assumptions; results are estimates, not real-world forecasts.")
if not IS_PEAK:
    st.info("Now switch the market conditions in section 2 to **🎄 Christmas peak · 18 December**. "
            "Your plan is kept – the results update immediately.")

st.subheader("4 · Feasibility first: does the plan make operational sense?")
capacity_ok = plan.trucks >= a["baseline"]["required_trucks"]
if not capacity_ok:
    st.error(f"**CAPACITY FAIL:** {plan.required_capacity:g} {C['unit'].split(' ·')[0]} / {plan.truck_capacity:g} per truck "
             f"require at least {a['baseline']['required_trucks']} trucks. Your plan uses {plan.trucks}. "
             "Simulation outputs below are diagnostic only; neither plan is approvable.")
else:
    st.success(f"Capacity check passed: {plan.trucks} truck(s) × {plan.truck_capacity:g} {C['capacity_unit']}. "
               "Weight, dimensions, loading geometry and legal compliance still require verification.")

rows = []
for name, result, p in (("Original A", a, plan), ("Plan B (= A, not changed yet)" if B_SAME else "Improved B", b, improved)):
    x = result["baseline"]
    row = {"Plan": name, "Drivers/truck": p.drivers_per_truck,
           "Departure (Lithuania)": x["departure"].strftime("%d Dec %H:%M")}
    if x["ferry"]:
        row.update({"Port arrival (LT)": x["port_arrival"].astimezone(LT).strftime("%d Dec %H:%M"),
                    "Ferry (LT)": x["ferry_departure"].strftime("%d Dec %H:%M"),
                    "Wait at port (h)": round(x["wait_at_port"], 1)})
    row.update({"Breaks (h)": round(x["breaks"], 2), "Daily rest (h)": round(x["rests"], 2),
                "Elapsed (h)": round(x["elapsed"], 2),
                "Baseline arrival (destination)": x["arrival"].strftime("%d Dec %H:%M"),
                f"Buffer to {C['window'][1]:02d}:00 (h)": round(x["buffer_hours"], 2)})
    rows.append(row)
st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
if base_plan.student_arrival_iso:
    own = datetime.fromisoformat(base_plan.student_arrival_iso).replace(tzinfo=ZoneInfo(C["dest_tz"]))
    app_arr = a["baseline"]["arrival"]
    diff_h = (own - app_arr).total_seconds() / 3600
    st.info(f"**Your schedule vs the app estimate (plan A):** your planned arrival **{own.strftime('%d Dec %H:%M')}** · "
            f"app estimate **{app_arr.strftime('%d Dec %H:%M')}** · difference **{diff_h:+.1f} h**. "
            "The simulation uses the app estimate. If the difference is large, compare your driving, break and rest times.")
if a["baseline"]["buffer_hours"] < 0:
    st.error("Original plan is already late **before** random disruptions. Check departure, route time, ferry and crew.")
if b["baseline"]["buffer_hours"] < 0:
    st.warning("Improved plan is also late before random disruptions. Further mitigation is needed.")
st.caption("Driver scheduling uses a transparent conservative approximation: single driver 9h/day, 45min break "
           "after 4.5h, 11h rest; two-driver heuristic up to 18h combined driving then 9h rest. On ferry routes the "
           "crossing is treated as daily rest (simplified). This is NOT an automated compliance test. Verify "
           "applicable EU rules, duty time, multi-manning conditions, weekly limits and actual tachograph schedule separately.")

st.subheader("5 · Results: does your plan survive 18 December?")
st.markdown("**How to interpret the simulation:** 90% on time means that all vehicles meet the delivery window in about 9 out of 10 simulated versions of this SAME delivery, under the assumptions entered. It is not a guarantee or a measured market probability.")

st.caption(f"Each plan was driven through the same {N:,} simulated versions of 18 December.")

FIX = {
    "Traffic congestion": "depart earlier, or a second driver (fewer rest stops, more time buffer)",
    "Accident / road closure": "depart earlier: only a bigger time buffer helps",
    "Queue at the customer's ramp": "book the unloading slot",
    "Missed the planned ferry": "depart earlier so you reach the port with more time to spare",
    "Ferry delay / storm": "a bigger buffer after the ferry: depart earlier or take an earlier ferry",
}


def verdict(name: str, r: dict) -> None:
    ok = r["on_time_pct"] >= BOARD_MIN_ON_TIME
    txt = (f"**{name}: on time in {r['on_time_pct']:.0f}% of scenarios** → "
           + ("meets the board rule (≥ 90%)." if ok else f"**fails the board rule** (≥ 90%). "
              f"In {r['late_pct']:.0f}% of scenarios at least one vehicle misses the window."))
    (st.success if ok else st.error)(txt)


v1, v2 = st.columns(2)
with v1:
    verdict("Plan A", a)
with v2:
    if B_SAME:
        st.info("**Plan B:** not changed yet. In round 2, change plan B in section 3 and run again.")
    else:
        verdict("Plan B", b)

fig_t, ax_t = plt.subplots(figsize=(12, 1.9))
tz = ZoneInfo(C["dest_tz"])
ax_t.axvspan(OPENING, DEADLINE, color="#2e7d32", alpha=0.15, label=f"Unloading window {C['window'][0]:02d}:00–{C['window'][1]:02d}:00")
pts = [("A", a["baseline"]["arrival"], "#1f77b4", 0.35)] + ([] if B_SAME else [("B", b["baseline"]["arrival"], "#ff7f0e", -0.35)])
for lab, t_arr, col, yy in pts:
    ax_t.plot([t_arr], [yy], "o", color=col, markersize=11)
    ax_t.annotate(f"Plan {lab} arrives {t_arr.strftime('%d Dec %H:%M')}", (t_arr, yy), xytext=(8, -4),
                  textcoords="offset points", fontsize=10, color=col)
lo = min([OPENING] + [p_[1] for p_ in pts]) - timedelta(hours=3)
hi = max([DEADLINE] + [p_[1] for p_ in pts]) + timedelta(hours=6)
ax_t.set_xlim(lo, hi)
ax_t.set_ylim(-1, 1)
ax_t.set_yticks([])
ax_t.xaxis.set_major_formatter(__import__("matplotlib.dates", fromlist=["DateFormatter"]).DateFormatter("%d Dec\n%H:%M", tz=tz))
ax_t.set_title(f"Arrival if nothing goes wrong · {C['destination'].split(',')[-1].strip()} local time", fontsize=11)
ax_t.legend(loc="upper right", fontsize=9)
ax_t.grid(axis="x", alpha=0.2)
fig_t.tight_layout()
st.pyplot(fig_t)
plt.close(fig_t)


def diag_block(name: str, p: Plan, r: dict) -> None:
    x, d = r["baseline"], r["diagnosis"]
    st.markdown(f"**{name}** arrives **{x['arrival'].strftime('%d Dec %H:%M')}** if nothing goes wrong: "
                f"**{x['buffer_hours']:.1f} h** before the window closes at {C['window'][1]:02d}:00. "
                + (f"When it is late, it is late by **{r['conditional_late_hours']:.1f} h** on average." if r["late_pct"] > 0.05 else ""))
    if x["ferry"]:
        port_buffer = x["wait_at_port"] - p.checkin_hours
        st.markdown(f"⛴️ **On a ferry route the critical buffer is at the port:** {name} reaches the port "
                    f"**{port_buffer:.1f} h** before check-in closes for the {x['ferry_departure'].strftime('%H:%M')} ferry. "
                    f"If a delay is longer than that, the vehicle waits **{p.ferry_gap_hours:g} h** for the next ferry.")
    if p.trucks > 1:
        st.caption("Your vehicles travel together and share the road risks; each one waits at the customer's ramp "
                   "separately. Late scenarios per vehicle: " +
                   ", ".join(f"vehicle {i + 1}: {v:.0f}%" for i, v in enumerate(d["per_truck_late_pct"])) + ".")
    causes = {k: v for k, v in d["causes"].items() if v > 0.5}
    if r["late_pct"] < 0.5 or not causes:
        st.success("Practically no late scenarios in the simulation.")
        return
    rows_ = [{"Risk present in late scenarios": k, "% of all scenarios": f"{v:.0f}%", "Where to fix it in plan B": FIX[k]}
             for k, v in sorted(causes.items(), key=lambda kv: -kv[1])]
    st.table(pd.DataFrame(rows_).set_index("Risk present in late scenarios"))


# Actionable recommendations based on the simulated result; no invented optimisation outcome.
def guidance_for_plan(p: Plan, r: dict) -> list[str]:
    guidance = []
    if r["baseline"]["buffer_hours"] < 0:
        guidance.append("The undisrupted arrival already misses the deadline: first revise the departure time, route or crew assumptions.")
    if r["on_time_pct"] < BOARD_MIN_ON_TIME:
        guidance.append("Test an earlier departure to increase the time buffer, then run the same Christmas-peak simulation again.")
        if p.drivers_per_truck == 1:
            guidance.append("Compare a second driver, but verify the real driving/rest schedule and added cost before choosing it.")
        if not p.ramp_booking:
            guidance.append("Test a planned unloading-slot reservation; the model assumes this halves ramp-queue event probability, not that the customer confirmed a booking.")
        if is_ferry(p):
            guidance.append("Check the actual ferry timetable and port check-in: an earlier departure may prevent a missed sailing.")
    if r["cargo_pct"] > 0 and not p.cargo_protection:
        guidance.append("For cargo protection, compare the additional cost with modelled cargo-incident losses; it does not directly improve on-time probability in this model.")
    return guidance

st.markdown("#### Your next action · what should you change?")
if not capacity_ok:
    st.error("⛔ DO NOT DISPATCH / REVISE: vehicle capacity is insufficient. Fix capacity before using any reliability result to approve the plan.")
elif not IS_PEAK:
    st.info("🧪 TEST THE CHRISTMAS PEAK: select Christmas peak above before making the final decision.")
elif B_SAME:
    st.warning("🛠️ REVISE: Plan B is still identical to Plan A. Read the diagnosis below, select a relevant measure, then rerun.")
elif b["on_time_pct"] < BOARD_MIN_ON_TIME:
    st.error(f"🔴 REVISE — DO NOT APPROVE PLAN B: {b['on_time_pct']:.1f}% on time is below the 90% teaching threshold. Try another Plan B and rerun.")
else:
    st.success(f"🟢 CONDITIONAL GO: Plan B reaches {b['on_time_pct']:.1f}% on time in the simulation. Check route feasibility, driver rules, bookings and contract terms before any real dispatch decision.")
if IS_PEAK and capacity_ok:
    with st.container(border=True):
        st.markdown("**Suggested experiments (not automatic decisions)**")
        for item in guidance_for_plan(improved, b):
            st.write("• " + item)
        st.caption("Change one measure at a time to see its effect on reliability AND cost. Then compare the complete Plan A and Plan B results.")

st.markdown("#### Where does your plan fail, and what can you fix?")
if B_SAME:
    diag_block("Plan A", plan, a)
else:
    w1, w2 = st.columns(2)
    with w1:
        diag_block("Plan A", plan, a)
    with w2:
        diag_block("Plan B", improved, b)
st.caption("These percentages show how often a disruption and a late delivery occurred together. They are NOT proof that the disruption caused the delay. Several disruptions may overlap in the same simulated scenario.")

st.markdown("#### What does it cost?")
k1, k2, k3 = st.columns(3)
k1.metric("On time · all vehicles", f"A {a['on_time_pct']:.0f}%  →  B {b['on_time_pct']:.0f}%",
          f"{b['on_time_pct'] - a['on_time_pct']:+.1f} pp")
k2.metric("Expected total cost incl. penalties", f"A {euro(a['expected_cost'])}  →  B {euro(b['expected_cost'])}",
          f"{b['expected_cost'] - a['expected_cost']:+,.0f} €", delta_color="inverse")
freight_ = improved.trucks * improved.transport_cost_per_truck
k3.metric("Plan B: extra cost above the freight price", f"{premium_pct(improved, b['expected_cost']):+.1f}%",
          help="Resilience premium: expected total cost of plan B compared with the pure freight price. Lower is better.")
with st.expander("💶 Understand the cost: what are we paying for?", expanded=True):
    freight_a = plan.trucks * plan.transport_cost_per_truck
    freight_b = improved.trucks * improved.transport_cost_per_truck
    rows_cost = [
        ("1 · Pure freight (vehicles × carrier price)", freight_a, freight_b),
        ("2 · Plan B measures + other costs", a["fixed_cost"] - freight_a, b["fixed_cost"] - freight_b),
        ("3 · Expected losses from disruptions (late hours, missed slot, cargo)", a["expected_cost"] - a["fixed_cost"], b["expected_cost"] - b["fixed_cost"]),
        ("4 · Expected total cost (= 1 + 2 + 3)", a["expected_cost"], b["expected_cost"]),
        ("5 · P90 total cost (90% of scenarios cost this or less)", a["p90_cost"], b["p90_cost"]),
    ]
    st.table(pd.DataFrame([(k, euro(x), euro(y)) for k, x, y in rows_cost],
                          columns=["Cost component", "Plan A", "Plan B"]).set_index("Cost component"))
    saved = (a["expected_cost"] - a["fixed_cost"]) - (b["expected_cost"] - b["fixed_cost"])
    paid = (b["fixed_cost"] - freight_b) - (a["fixed_cost"] - freight_a)
    if not B_SAME:
        st.markdown(f"**In short:** plan B pays **{euro(paid)}** more for measures and avoids **{euro(saved)}** of expected losses "
                    f"→ expected total cost changes by **{b['expected_cost'] - a['expected_cost']:+,.0f} €**.")
    st.caption("P90 means 90% of simulated total costs were at or below this value; it is NOT the worst possible cost. 'Premium' below is expected total cost above pure freight, not just the price of improvements.")

st.caption(f"**How to read it:** the pure freight price is {euro(freight_)} ({improved.trucks} × {euro(improved.transport_cost_per_truck)}). "
           f"With penalties for late scenarios and the cost of your measures, plan B costs **{euro(b['expected_cost'])}** on average, "
           f"i.e. **{premium_pct(improved, b['expected_cost']):+.0f}%** above the freight price. Plan A costs {euro(a['expected_cost'])} on average "
           "because late scenarios bring penalties. A good plan B meets the 90% rule with the smallest extra cost.")

with st.expander("Details for analysts · all figures and charts"):
    measures = [
        ("Probability ALL vehicles on time", f"{a['on_time_pct']:.1f}%", f"{b['on_time_pct']:.1f}%"),
        ("Probability at least one vehicle late", f"{a['late_pct']:.1f}%", f"{b['late_pct']:.1f}%"),
        ("Average lateness across ALL scenarios (h)", f"{a['mean_late_hours']:.2f}", f"{b['mean_late_hours']:.2f}"),
        ("Average lateness IF late (h)", f"{a['conditional_late_hours']:.2f}", f"{b['conditional_late_hours']:.2f}"),
        ("P90 lateness (hours)", f"{a['p90_late_hours']:.2f}", f"{b['p90_late_hours']:.2f}"),
    ]
    if a["missed_ferry_pct"] is not None:
        measures.append(("Probability of missing the planned ferry", f"{a['missed_ferry_pct']:.1f}%", f"{b['missed_ferry_pct']:.1f}%"))
    measures += [
        ("Probability at least one cargo incident", f"{a['cargo_pct']:.1f}%", f"{b['cargo_pct']:.1f}%"),
        ("Fixed cost: freight + measures", euro(a["fixed_cost"]), euro(b["fixed_cost"])),
        ("Expected total cost (incl. penalties)", euro(a["expected_cost"]), euro(b["expected_cost"])),
        ("P90 total cost (90th percentile)", euro(a["p90_cost"]), euro(b["p90_cost"])),
    ]
    st.table(pd.DataFrame(measures, columns=["Measure", "Plan A", "Plan B"]).set_index("Measure"))
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.8))
    axes[0].hist(a["late_hours_samples"], bins=35, alpha=0.55, label="Plan A")
    axes[0].hist(b["late_hours_samples"], bins=35, alpha=0.55, label="Plan B")
    axes[0].set(title="Shipment lateness", xlabel="Hours beyond delivery deadline", ylabel="Scenarios")
    axes[1].hist(a["cost_samples"], bins=35, alpha=0.55, label="Plan A")
    axes[1].hist(b["cost_samples"], bins=35, alpha=0.55, label="Plan B")
    axes[1].set(title="Total cost distribution", xlabel="EUR", ylabel="Scenarios")
    for ax in axes:
        ax.legend()
        ax.grid(alpha=0.2)
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)
    st.caption("**Left:** how late the shipment was in each scenario (a tall bar at 0 = on time). "
               "**Right:** what the plan really cost in each scenario; bars to the right are scenarios with penalties.")


st.subheader("6 · Proactive Customer Service · human approval required")
threshold = st.slider("Risk alert threshold (%)", 5, 95, 30, 5)
which = st.radio("Monitor", ["Original A", "Improved B"], horizontal=True)
monitored = a if which == "Original A" else b
if monitored["late_pct"] > threshold:
    st.error(f"⚠️ RISK ALERT: {monitored['late_pct']:.1f}% simulated chance of late delivery; threshold {threshold}%")
else:
    st.success(f"No threshold alert: {monitored['late_pct']:.1f}% simulated chance of late delivery; threshold {threshold}%")
msg_en, msg_local = customer_messages(case_key, monitored["late_pct"])
if monitored["late_pct"] > threshold:
    st.markdown("**What to do now:** 1) improve your plan B in section 3 and run again; 2) switch *Monitor* to "
                "*Improved B* – if the alert disappears, the plan is fixed; 3) contact the customer only if the risk "
                "stays above the threshold. The drafts below are ready; a person approves before sending.")
    t1, t2 = st.columns(2)
    t1.text_area("Customer message draft · English (not sent)", value=msg_en, height=260)
    t2.text_area(f"Customer message draft · {C['language']} (not sent) · check with a native speaker", value=msg_local, height=260)
else:
    st.info("**No customer message needed** for this plan: the risk is below your alert threshold. "
            "Keep monitoring the shipment.")
    with st.expander("See the message templates anyway"):
        st.text(msg_en)
        st.text(msg_local)
st.caption("Offline templates, not live AI. No messages are sent automatically. In the AI part of the workshop, "
           "n8n drafts the message from your results.")

st.subheader("7 · Decide and submit to the board")
st.markdown("**Team decision:** approve, revise or reject plan B. Explain feasibility, reliability gain, extra cost "
            "and the limits of the assumptions.")
plan_b_premium = premium_pct(improved, b["expected_cost"])
freight_b = improved.trucks * improved.transport_cost_per_truck
s1, s2, s3 = st.columns(3)
s1.metric("Plan B on time", f"{b['on_time_pct']:.1f}%", "meets board rule" if b["on_time_pct"] >= BOARD_MIN_ON_TIME else "below 90%",
          delta_color="normal" if b["on_time_pct"] >= BOARD_MIN_ON_TIME else "inverse")
s2.metric("Plan B expected total cost", euro(b["expected_cost"]))
s3.metric("Resilience premium", f"{plan_b_premium:+.1f}%")
s3.caption(f"= {euro(b['expected_cost'])} ÷ {euro(freight_b)} pure freight ({improved.trucks} × "
           f"{euro(improved.transport_cost_per_truck)}) − 1. Lower is better.")
a_normal, _ = run_pair(with_market(base_plan, NORMAL), with_market(base_improved, NORMAL))
export = compact_export(team, case_key, regime, plan, improved, a, b, plan_b_premium, a_normal["on_time_pct"])
if not IS_PEAK:
    st.warning("The board only accepts plans tested in the **🎄 Christmas peak**. Switch the market conditions in section 2.")
elif st.button("📤 Submit final plan to the board", type="primary", use_container_width=True):
    if not team.strip():
        st.error("Enter your team name in section 1 first.")
    else:
        save_submission({
            "team": team.strip()[:60], "case": case_key, "submitted": datetime.now(LT).strftime("%H:%M:%S"),
            "plan_a": asdict(plan), "plan_b": asdict(improved),
            "a_on_time": round(a["on_time_pct"], 1), "b_on_time": round(b["on_time_pct"], 1),
            "a_expected": round(a["expected_cost"]), "b_expected": round(b["expected_cost"]),
            "b_p90": round(b["p90_cost"]), "b_premium": round(plan_b_premium, 1), "export": export,
            "defaults": uses_defaults(base_plan), "best": best_plan_b(base_plan),
        })
        st.success(f"Submitted for {team.strip()}. You can resubmit; the latest submission counts. Watch the board on the projector.")

st.markdown("#### What must your team deliver?")
st.markdown("**Your final deliverable is the best defensible Plan B you found, not merely a JSON file.** Present (1) your Plan A inputs and source/assumptions, (2) Plan A Christmas-peak risk, (3) what you changed in Plan B and why, (4) Plan B reliability and expected/P90 costs, (5) remaining risks and a clear GO / REVISE / NO-GO recommendation. Export the JSON as the evidence package for the n8n AI audit; AI does not choose the final plan.")
st.download_button("⬇ Download results JSON for n8n", json.dumps(export, ensure_ascii=False, indent=2), file_name=f"decision_lab_{(team.strip() or 'team').replace(' ', '_')}.json", mime="application/json", use_container_width=True)

st.download_button("⬇ Download your results card (opens in any browser) · for your presentation on 4 December",
                   results_card_html(export), file_name=f"results_card_{(team.strip() or 'team').replace(' ', '_')}.html",
                   mime="text/html", use_container_width=True)
st.caption("Open the downloaded file in your browser. Take a screenshot or copy the numbers into your "
           "\"Initial Plan vs Improved Plan\" slide.")

st.subheader("8 · Board meeting · Reality check (18 December)")
code = st.text_input("Enter the code from your lecturer", value="", type="password", key="reality_code")
reality = REALITIES.get(code.strip().upper())
if not code:
    st.caption("Locked until the board meeting. Your lecturer will reveal what really happened on 18 December.")
elif reality is None:
    st.error("Unknown code.")
else:
    ra, rb = realise(plan, reality), realise(improved, reality)
    st.markdown(f"**Realised scenario: {reality['name']}** · congestion {reality['congestion']:g} h · "
                f"road incident {reality['incident']:g} h · ramp queue {reality['ramp']:g} h"
                + (f" · ferry delay {reality['ferry']:g} h" if a["baseline"]["ferry"] else ""))
    res = pd.DataFrame([
        {"Plan": "Original A", "Ready to unload": ra["ready"].strftime("%d Dec %H:%M"),
         "Late (h)": round(ra["late_h"], 2), "Missed ferry": ("yes" if ra["missed_ferry"] else "no") if a["baseline"]["ferry"] else "—",
         "Total cost": euro(ra["total_cost"])},
        {"Plan": "Improved B", "Ready to unload": rb["ready"].strftime("%d Dec %H:%M"),
         "Late (h)": round(rb["late_h"], 2), "Missed ferry": ("yes" if rb["missed_ferry"] else "no") if b["baseline"]["ferry"] else "—",
         "Total cost": euro(rb["total_cost"])},
    ])
    st.dataframe(res, hide_index=True, use_container_width=True)
    (st.success if rb["late_h"] <= 1e-9 else st.error)(
        f"Improved plan B: {'ON TIME' if rb['late_h'] <= 1e-9 else 'LATE'} · realised total cost {euro(rb['total_cost'])} "
        f"(expected in simulation: {euro(b['expected_cost'])}). Report both numbers to the board.")
    st.caption("One realised day is not a verdict on the method: a robust plan can still be unlucky, "
               "and a risky plan can be lucky. That is why decisions are judged on the distribution, not one outcome.")
