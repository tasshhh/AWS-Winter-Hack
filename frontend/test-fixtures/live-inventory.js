import { readFileSync } from "node:fs";

// Offline inventory from the checked-out backend registry's two public data
// files. Mirrors Registry.from_files/_stop_out, never instantiates providers.
const trains = JSON.parse(readFileSync(new URL("../../backend/app/data/trains.json", import.meta.url)));
const pairs = JSON.parse(readFileSync(new URL("../../backend/app/data/ml_pairs.json", import.meta.url))).trains;

export function liveInventory() {
  const entries = Object.entries(trains).filter(([number]) => !number.startsWith("_"));
  return {
    data_mode: "live_baseline",
    trains: entries.map(([number, train]) => ({ number, name: train.name, verified_current_timetable: false })),
    stops: Object.fromEntries(entries.map(([number, train]) => [number, train.stops.map((stop, index) => ({
      station: { code: stop.code, name: stop.name },
      coverage: stop.coverage ?? (index === train.stops.length - 1 ? "terminal_carry_forward" :
        pairs[number]?.length ? "ml" : "baseline_only"),
      day_offset: Math.floor((stop.arr ?? stop.dep) / 1440),
      boarding_day_offset: Math.floor((stop.dep ?? stop.arr) / 1440),
    }))])),
  };
}
