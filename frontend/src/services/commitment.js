// Provisional demo policy. Production risk and alert state belong to the backend.
export const REFRESH_MS = 10 * 60 * 1000;
export const POLICY = [[60,85],[45,75],[30,60],[20,45],[10,30]];
export const priorityLabels = ["Flexible", "Low priority", "Important", "Very important", "Critical"];
export const noCommitment = { type: "none" };

export function updateTransferStations(c, previousDestination, destination, connectingStation = c.station) {
  if (c.type !== "connection") return c;
  const code = value => value?.trim().toUpperCase() || "";
  const changed = code(previousDestination) !== code(destination) || code(c.station) !== code(connectingStation);
  const buffer = changed && code(destination) && code(destination) !== code(connectingStation) ? "" : c.buffer;
  return { ...c, station: connectingStation, buffer };
}

export function istTimestamp(date, time) {
  if (!/^\d{4}-\d{2}-\d{2}$/.test(date || "") || !/^\d{2}:\d{2}$/.test(time || "")) return NaN;
  const ms = Date.parse(date + "T" + time + ":00+05:30");
  if (!Number.isFinite(ms) || new Date(ms + 330 * 60000).toISOString().slice(0,16) !== date + "T" + time) return NaN;
  return ms;
}

export function validateCommitment(c, boardingDate) {
  if (c?.type === "none") return "";
  if (!["connection","personal"].includes(c?.type)) return "Choose whether you have an onward commitment.";
  if (!Number.isFinite(istTimestamp(c.date,c.time)) || c.date < boardingDate)
    return "Enter a valid date and time on or after your boarding date (IST).";
  if (c.buffer === "" || !Number.isInteger(Number(c.buffer)) || +c.buffer < 0 || +c.buffer > 1440)
    return "Enter a whole-number travel or transfer buffer from 0 to 1440 minutes.";
  if (c.type === "connection") {
    if (!/^\d{5}$/.test(c.train?.trim() || "")) return "Enter a five-digit connecting train number.";
    if (!c.station?.trim()) return "Enter the connecting train boarding station.";
  } else if (!Number.isInteger(+c.priority) || +c.priority < 1 || +c.priority > 5) {
    return "Select a priority between 1 and 5.";
  }
  return "";
}

export function normalizeCommitment(c) {
  if (c.type === "none") return noCommitment;
  const common = {type:c.type, date:c.date, time:c.time, buffer:+c.buffer, priority:c.type === "connection" ? 5 : +c.priority};
  return c.type === "connection" ? {...common, train:c.train.trim(), station:c.station.trim()} : common;
}

export function alertLevel(risk, priority) {
  const [warning, critical] = POLICY[priority - 1];
  return risk >= critical ? "critical" : risk >= warning ? "warning" : "normal";
}

// Deterministic Monte Carlo solely for the mock replay, not a calibrated model.
// Identical arrival predictions and deadlines yield identical probabilities.
export function demoRisk(trip, data) {
  const c = trip.commitment;
  if (!c || c.type === "none" || validateCommitment(c,trip.date)) return null;
  const deadline = istTimestamp(c.date,c.time) - c.buffer * 60000;
  const eta = istTimestamp(trip.date,"00:00") + data.predicted * 60000;
  let seed = 73119, misses = 0;
  const random = () => {
    seed = (Math.imul(seed,1664525) + 1013904223) >>> 0;
    return (seed + 0.5) / 4294967296;
  };
  for (let i=0;i<4000;i++) {
    const residual = 30 * Math.sqrt(-2 * Math.log(random())) * Math.cos(2 * Math.PI * random());
    if (eta + residual * 60000 > deadline) misses++;
  }
  const probability = Math.round(100 * misses / 4000);
  return { probability, deadline, level:alertLevel(probability,c.type === "connection" ? 5 : +c.priority), priority:c.type === "connection" ? 5 : +c.priority };
}
export function shouldAlert(previous, current) {
  if (!current) return false;
  if (!previous) return current.level !== "normal";
  return previous.level !== current.level ||
    (current.level !== "normal" && Math.abs(current.probability - previous.probability) >= 10);
}
export function formatIst(ms) {
  return new Date(ms).toLocaleString("en-IN", {
    timeZone:"Asia/Kolkata", day:"numeric", month:"short", year:"numeric", hour:"numeric", minute:"2-digit"
  }) + " IST";
}
