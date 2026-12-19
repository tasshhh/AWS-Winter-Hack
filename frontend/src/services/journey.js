import { trains, forecast } from "../mock/trains.js";
export { trains };
export const today = () =>
  new Date(Date.now() + 330 * 60000).toISOString().slice(0, 10);
export const dateLabel = (date) =>
  new Date(date + "T00:00Z").toLocaleDateString("en-GB", {
    day: "numeric",
    month: "short",
    year: "numeric",
    timeZone: "UTC",
  });
export function clock(m) {
  const h = Math.floor(m / 60) % 24;
  return (
    (h % 12 || 12) +
    ":" +
    String(m % 60).padStart(2, "0") +
    (h >= 12 ? " PM" : " AM") +
    (m >= 1440 ? " +1 day" : "")
  );
}
export function match(q) {
  const term = q.trim().toLowerCase();
  return trains.filter((t) =>
    (t.id + " " + t.name).toLowerCase().includes(term),
  );
}
// Replay a sample observation stream from the boarding day. The actual events
// are independent of the prediction and are never used to calculate the ETA.
export function readJourney(j, now = Date.now()) {
  if (!j || !Number.isFinite(j.start) || !/^\d{4}-\d\d-\d\d$/.test(j.date))
    return null;
  const t = trains.find((t) => t.id === j.id);
  if (!t || !t.stops[j.from] || !t.stops[j.to] || j.to <= j.from) return null;
  const { from, to } = j,
    stops = t.stops,
    dest = stops[to];
  const offset = Math.floor(stops[from].time / 1440) * 1440;
  const obs = stops.map(
    (s, i) => s.time + t.delay + (i < 2 || !t.delay ? 0 : 5 * i),
  );
  const first = Math.min(to - 1, Math.max(from, 1));
  const minute = obs[first] + Math.floor(((j.stoppedAt || now) - j.start) / 60000);
  const completed = minute >= obs[to];
  let last = first;
  while (last < (completed ? to : to - 1) && minute >= obs[last + 1]) last++;
  const delay = obs[last] - stops[last].time;
  const scheduled = dest.time - offset;
  return {
    train: t,
    origin: stops[from],
    dest,
    completed,
    last: stops[last],
    delay,
    updated: obs[last] - offset,
    scheduled,
    carry: scheduled + delay,
    predicted: completed ? obs[to] - offset : scheduled + delay + dest.change,
    ahead: stops
      .slice(last + 1, to + 1)
      .map((s) => ({ name: s.name, weather: forecast[s.code] })),
  };
}
const key = "fog-mode.demo.v1";
export function restore() {
  try {
    const saved = JSON.parse(localStorage.getItem(key));
    return readJourney(saved) ? saved : null;
  } catch {
    return null;
  }
}
export function save(value) {
  try {
    localStorage.setItem(key, JSON.stringify(value));
    return true;
  } catch {
    return false;
  }
}
