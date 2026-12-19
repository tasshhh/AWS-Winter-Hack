import { readFileSync } from "node:fs";

// Offline mock, not a real 12309 timetable. Like the backend discovery test,
// relabel the recorded 12420 route to exercise the uncommitted ScheduleOut contract.
const recorded = JSON.parse(readFileSync(new URL("../../backend/app/data/trains.json", import.meta.url)))["12420"];
const hhmm = minutes => `${String(Math.floor(minutes % 1440 / 60)).padStart(2, "0")}:${String(minutes % 60).padStart(2, "0")}`;

export function lookupSchedule(number = "12309") {
  const stops = recorded.stops.map((s, index) => ({
    station: { code: s.code, name: s.name },
    scheduled_minutes_from_origin_midnight: s.arr ?? s.dep,
    day_offset: Math.floor((s.arr ?? s.dep) / 1440),
    scheduled_time_ist: hhmm(s.arr ?? s.dep),
    scheduled_departure_ist: s.dep == null ? null : hhmm(s.dep),
    boarding_day_offset: Math.floor((s.dep ?? s.arr) / 1440),
    coverage: index === recorded.stops.length - 1 ? "terminal_carry_forward" : "baseline_only",
  }));
  return {
    train: { number, name: "Offline lookup example", origin: stops[0].station,
      terminus: stops.at(-1).station, stops: stops.length, timetable_source: "railradar_live_discovered",
      verified_current_timetable: false, model_coverage_verified: false },
    stops, warnings: ["Offline mock; not live railway information."],
  };
}
