"""Deterministic, geometry-aware enough fallback engine for pre-event demos."""

from math import hypot


def _risk(score):
    return "CRITICAL" if score >= 85 else "HIGH" if score >= 65 else "MEDIUM" if score >= 40 else "LOW"


def run(config):
    attendance = max(1, int(config.get("expected_attendance", 0)))
    gates = [g for g in config.get("gates", []) if g.get("enabled", True) and g.get("type", "ENTRY") == "ENTRY"]
    if not gates:
        gates = [{"name": "Entry 1", "capacity": 900, "arrival_share": 100}]
    total_share = sum(max(1, float(g.get("arrival_share", 1))) for g in gates)
    duration = max(15, int(config.get("duration_minutes", 60)))
    pattern_factor = {"GRADUAL": .72, "NORMAL": 1.0, "HEAVY_RUSH": 1.28}.get(config.get("arrival_pattern", "NORMAL"), 1.0)
    boundary = config.get("event_boundary") or {}
    coords = (((boundary.get("geometry") or {}).get("coordinates") or [[]])[0])
    xs = [float(p[0]) for p in coords if len(p) >= 2] or [0, 1]
    ys = [float(p[1]) for p in coords if len(p) >= 2] or [0, 1]
    width, height = max(xs) - min(xs), max(ys) - min(ys)
    area = max(abs(width * height) * 1e10, 1800.0)
    snapshots, max_density = [], 0.0
    for minute in range(0, duration + 1, 2):
        progress = min(1.0, minute / max(1, duration * .55))
        occupied = attendance * progress
        gate_metrics = []
        for gate in gates:
            share = max(1, float(gate.get("arrival_share", 1))) / total_share
            people = occupied * share
            capacity = max(100, float(gate.get("capacity", 900)))
            load = people / max(capacity * max(1, duration / 60), 1)
            gate_metrics.append({"name": gate.get("name") or "Entry", "people": round(people), "load": round(load * 100, 1), "risk": _risk(min(100, load * 100))})
        zone_people = [occupied * .28, occupied * .44, occupied * .28]
        zones = []
        for index, people in enumerate(zone_people):
            density = people / area * 10000
            max_density = max(max_density, density)
            speed = max(.22, 1.35 - density * .08)
            incoming = people * (.08 if index == 0 else .05)
            outgoing = people * (.045 if index == 1 else .065)
            score = min(100, density * 8 + max(0, incoming - outgoing) / max(people, 1) * 100 + (1.35 - speed) * 20)
            zones.append({"name": f"Zone {chr(65 + index)}", "people": round(people), "density": round(density, 2), "average_speed": round(speed, 2), "flow": round(incoming - outgoing, 2), "congestion": _risk(score), "risk": _risk(score)})
        peak_zone = max(zones, key=lambda z: z["density"])
        score = min(100, max(z["density"] for z in zones) * 8 + max(g["load"] for g in gate_metrics) * .45 * pattern_factor)
        snapshots.append({"timestamp": minute * 60, "zones": zones, "gates": gate_metrics, "risk": _risk(score), "risk_score": round(score, 1), "peak_zone": peak_zone["name"]})
    final = snapshots[-1]
    concerns = []
    top_gate = max(final["gates"], key=lambda g: g["load"])
    if top_gate["load"] > 70: concerns.append(f"{top_gate['name']} receives high simulated arrival pressure.")
    if final["risk"] in {"HIGH", "CRITICAL"}: concerns.append(f"{final['peak_zone']} density is increasing while movement slows.")
    if not concerns: concerns.append("Gate loads remain distributed and simulated movement is stable.")
    return {"snapshots": snapshots, "final": final, "peak_density": round(max_density, 2), "explanation": concerns, "visualized_agents": min(900, max(80, round(attendance / 12))), "population": attendance, "engine": "deterministic-lightweight"}
