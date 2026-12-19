import { istTimestamp, validateCommitment } from "./commitment.js";

export function configuration(env = {}) {
  const mode = env.VITE_JOURNEY_MODE || "standalone";
  const backendMode = env.VITE_BACKEND_MODE || "fixture";
  const apiBase = (env.VITE_API_BASE || "http://127.0.0.1:8000").replace(/\/+$/, "");
  if (!["standalone", "backend"].includes(mode) ||
      !["fixture", "live"].includes(backendMode) ||
      !/^https?:\/\/[^?#]+$/.test(apiBase)) {
    return { mode: "invalid" };
  }
  return { mode, backendMode, apiBase };
}

export const modeFamily = mode => mode === "fixture" ? "fixture" :
  ["live_baseline", "live_ml"].includes(mode) ? "live" : null;

export class JourneyError extends Error {
  constructor(code, status = 0) {
    const messages = {
      invalid_request: "Check the train, stations, dates, times and buffer, then try again.",
      unsupported_train: "This train is no longer in the available inventory. Reload the train list.",
      train_cancelled: "This train is cancelled for the selected journey date. Choose another train or date.",
      train_not_started: "This train has not started its journey yet. Live running information will be available after departure.",
      date_out_of_range: "Live information is available only for trains starting between two days before today and one day after today (IST). Check your boarding date and station.",
      tracking_session_not_found: "The saved tracking session has expired.",
      mode_mismatch: "The service data mode has changed. Tracking is paused; no sample data has been substituted.",
      monitoring: "The service could not confirm the tracking state. Your result is kept; stop tracking before starting again.",
      busy: "Another journey update is in progress. Please wait and try again.",
      replacement_required: "A journey is already being tracked. Confirm replacement first.",
      uncertain: "Tracking creation could not be confirmed. Do not start another journey yet; the request may have reached the service.",
      retry_tracking: "Tracking could not be confirmed. Retry tracking to recover the saved journey.",
      request_in_progress: "Tracking is still being confirmed. Retry tracking in a few seconds.",
      tracking_stopped: "Tracking for this journey has stopped.",
      idempotency_key_conflict: "The saved tracking request does not match the service record. Tracking is paused; do not start another journey until it has been recovered.",
      storage: "Browser storage is unavailable. Tracking cannot start safely. Enable site storage and try again.",
      browser: "This browser cannot safely coordinate tracking across tabs. Use a current browser on localhost or HTTPS.",
      endpoint: "A saved journey belongs to a different service address. Restore that configuration to stop it before starting another.",
      saved: "Saved tracking information could not be read. Do not start another journey until it has been recovered.",
      unavailable: "Journey updates are temporarily unavailable. Your last result is kept; retry when the service is available.",
    };
    super(messages[code] || messages.unavailable);
    this.code = Object.hasOwn(messages, code) ? code : "unavailable";
    this.status = status;
  }
}

export const destinationEligible = stop =>
  ["ml", "baseline_only", "terminal_carry_forward"].includes(stop?.coverage);

export class TrainLookupError extends Error {
  constructor(code) {
    const messages = {
      invalid_request: "Enter a five-digit train number, then choose Look up train.",
      unsupported_train: "This train's route is unavailable for today's origin date. Check the number or choose a listed train.",
      train_cancelled: "This train is cancelled for today's origin date. Choose a listed train.",
      date_out_of_range: "The service could not look up today's origin date. Choose a listed train or try again later.",
      malformed: "The service returned incomplete train or station information. Your selection has not changed.",
      unavailable: "The train lookup could not be confirmed. It was not retried. Your selection has not changed; try again later.",
    };
    super(messages[code] || messages.unavailable);
    this.code = Object.hasOwn(messages, code) ? code : "unavailable";
  }
}

const inventoryTrain = (train, stops) => ({
  number: train.number, name: train.name, verified: train.verified_current_timetable === true,
  stops: stops.map(s => ({ code: s.station.code, name: s.station.name,
    coverage: s.coverage, boarding_day_offset: s.boarding_day_offset })),
});

export function lookupTrain(raw, expectedNumber) {
  const validStation = s => typeof s?.code === "string" && /^[A-Z0-9]{1,8}$/.test(s.code) &&
    typeof s.name === "string" && !!s.name.trim();
  const train = raw?.train;
  const stops = raw?.stops;
  if (!train || train.number !== expectedNumber || typeof train.name !== "string" || !train.name.trim() ||
      !Array.isArray(stops) || stops.length < 2 || train.stops !== stops.length ||
      !validStation(train.origin) || !validStation(train.terminus) ||
      !stops.every(s => validStation(s?.station) && Number.isInteger(s.boarding_day_offset) &&
        s.boarding_day_offset >= 0 && ["ml", "baseline_only", "terminal_carry_forward", "none"].includes(s.coverage)) ||
      new Set(stops.map(s => s.station.code)).size !== stops.length ||
      train.origin.code !== stops[0].station.code || train.terminus.code !== stops.at(-1).station.code) {
    throw new TrainLookupError("malformed");
  }
  return inventoryTrain(train, stops);
}

export function downstreamDestinations(stops = [], from) {
  const index = stops.findIndex(s => s.code === from);
  return index < 0 ? [] : stops.slice(index + 1).filter(destinationEligible);
}

export const istToday = (now = Date.now()) => new Date(now + 330 * 60000).toISOString().slice(0, 10);

export function liveBoardingWindow(stop, now = Date.now()) {
  const offset = stop?.boarding_day_offset;
  if (!Number.isInteger(offset) || offset < 0) return null;
  const day = Date.parse(istToday(now) + "T00:00:00Z");
  const date = delta => new Date(day + (offset + delta) * 86400000).toISOString().slice(0, 10);
  return { min: date(-2), max: date(1) };
}

export function validateSelection(selected, from, to, date, live, now = Date.now()) {
  if (!downstreamDestinations(selected?.stops, from).some(s => s.code === to)) {
    throw new Error("Choose a supported destination after your boarding station.");
  }
  if (live) {
    const window = liveBoardingWindow(selected.stops.find(s => s.code === from), now);
    if (!window) throw new Error("Boarding-date information is unavailable for this station. Reload the train list before tracking.");
    if (date < window.min || date > window.max) throw new JourneyError("date_out_of_range");
  }
}

export const definitiveRejection = error =>
  (error.status === 409 && ["train_cancelled", "train_not_started"].includes(error.code)) ||
  ([400, 409, 422].includes(error.status) && error.code === "date_out_of_range");

export function mapTrackingRequest({ train, date, from, to, commitment }) {
  if (!/^\d{5}$/.test(train || "") || !/^[A-Z0-9]{1,8}$/.test(from || "") ||
      !/^[A-Z0-9]{1,8}$/.test(to || "") || from === to ||
      !Number.isFinite(istTimestamp(date, "00:00")) || date < "2020-01-01" || date > "2100-12-31") {
    throw new JourneyError("invalid_request", 422);
  }
  const issue = validateCommitment(commitment, date);
  if (issue) throw new Error(issue);
  let mapped = { type: "none" };
  if (commitment.type !== "none") {
    mapped = { type: commitment.type, date: commitment.date, time: commitment.time,
      buffer_minutes: Number(commitment.buffer) };
    if (commitment.type === "connection") {
      const station = commitment.station.trim().toUpperCase();
      if (!/^[A-Z0-9]{1,8}$/.test(station)) throw new Error("Enter the connecting station code (1-8 letters or digits).");
      mapped.connecting_train = commitment.train.trim();
      mapped.connecting_station = station;
    } else mapped.priority = Number(commitment.priority);
  }
  return { train_number: train, boarding_date: date, boarding_station: from,
    destination_station: to, commitment: mapped };
}

export const riskLabels = {
  normal: "Below alert threshold", warning: "Early warning", critical: "Critical alert",
  feasible: "Transfer / commitment was possible", infeasible: "Not enough buffer",
  missed: "Connection missed", unknown: "Outcome unconfirmed",
};
export const riskAdvice = {
  normal: "Keep checking for journey updates. This is an estimate, not a guarantee.",
  warning: "Keep an eye on the journey and prepare alternatives.",
  critical: "Consider a backup plan now.",
  feasible: "The timing allowed your transfer or commitment. This does not confirm boarding or attendance.",
  infeasible: "The arrival did not leave your requested travel or transfer buffer.",
  missed: "The connecting train departed before your train could reach the destination.",
  unknown: "The outcome could not be confirmed. Check the railway's current train status.",
};

const text = value => typeof value === "string" ? value : null;
const number = value => typeof value === "number" && Number.isFinite(value) ? value : null;
const timestamp = value => typeof value === "string" && /T.*(?:Z|[+-]\d\d:\d\d)$/.test(value) &&
  Number.isFinite(Date.parse(value)) ? value : null;
const station = value => value && ({ code: text(value.code), name: text(value.name) });
const level = value => Object.hasOwn(riskLabels, value) ? value : "unknown";

const H6_KIND = "h6_empirical_fixed_deadline";
const DEMO_KIND = "demo_simulated";
const ACTIVE_LEVELS = new Set(["normal", "warning", "critical"]);

const wholePercent = value =>
  typeof value === "number" && Number.isInteger(value) && value >= 0 && value <= 100 ? value : null;

function sanitizeInterval(interval, dest, raw) {
  if (!interval || raw.supported !== true || raw.stale === true) return null;
  if (raw.data_mode !== "live_ml" || raw.journey_status === "completed") return null;
  if (!dest || dest.prediction_status !== "available" || dest.actual_arrival != null) return null;
  if (!timestamp(dest.model_arrival)) return null;
  if (interval.method !== "h6_u1_duration" || interval.nominal_coverage !== 0.8) return null;
  const lower = timestamp(interval.lower);
  const upper = timestamp(interval.upper);
  if (!lower || !upper || Date.parse(lower) > Date.parse(upper)) return null;
  return { lower, upper, nominal_coverage: 0.8, method: "h6_u1_duration" };
}

function sanitizeProbability(raw, dest, c, departure) {
  if (!c || c.available !== true || !ACTIVE_LEVELS.has(c.risk_level)) {
    return { percent: null, kind: null };
  }
  const pct = wholePercent(c.miss_probability_percent);
  if (pct === null) return { percent: null, kind: null };

  if (raw.data_mode === "fixture") {
    return c.probability_kind === DEMO_KIND ? { percent: pct, kind: DEMO_KIND } : { percent: null, kind: null };
  }

  if (raw.data_mode === "live_ml") {
    if (c.probability_kind !== H6_KIND) return { percent: null, kind: null };
    // Enforce matching risk_basis when present on raw server response (idempotent if already projected):
    if (Object.hasOwn(c, "risk_basis") && c.risk_basis !== H6_KIND) return { percent: null, kind: null };
    if (raw.supported !== true || raw.stale === true || raw.journey_status === "completed") return { percent: null, kind: null };
    if (!dest || dest.prediction_status !== "available" || dest.actual_arrival != null || !timestamp(dest.model_arrival)) {
      return { percent: null, kind: null };
    }
    if (c.type === "connection") {
      if (departure?.departure_state === "departed" || departure?.departure_state === "unconfirmed") {
        return { percent: null, kind: null };
      }
      if (!timestamp(departure?.used)) return { percent: null, kind: null };
    }
    if (!timestamp(c.latest_safe_station_arrival)) return { percent: null, kind: null };
    return { percent: pct, kind: H6_KIND };
  }

  return { percent: null, kind: null }; // live_baseline or unknown: fail closed
}

// Only passenger fields cross into React or persistence. In particular, old
// backend warning/error strings may contain provider diagnostics.
export function passengerAssessment(raw) {
  if (!raw || typeof raw.supported !== "boolean" || !modeFamily(raw.data_mode)) {
    throw new JourneyError("unavailable");
  }
  const dest = raw.destination;
  const c = raw.commitment;
  const departure = c?.connection?.departure;
  const prob = sanitizeProbability(raw, dest, c, departure);
  const alerts = items => Array.isArray(items) ? items.map(a => {
    const at = timestamp(a?.at);
    const pct = wholePercent(a?.probability_percent ?? a?.probability);
    const k = a?.probability_kind;
    const validKind = at && pct !== null && (
      (raw.data_mode === "fixture" && k === DEMO_KIND) ||
      (raw.data_mode === "live_ml" && k === H6_KIND)
    ) ? k : null;
    return { level: level(a?.level), at, probability: validKind ? pct : null, probability_kind: validKind };
  }) : [];
  return {
    supported: raw.supported, data_mode: raw.data_mode, train_number: text(raw.train_number),
    uncovered: raw.uncovered === true || raw.unsupported_reason?.code === "destination_not_covered",
    dateOutOfRange: raw.dateOutOfRange === true || raw.unsupported_reason?.code === "date_out_of_range",
    train_name: text(raw.train_name), boarding_date: text(raw.boarding_date), origin_date: text(raw.origin_date),
    boarding_station: station(raw.boarding_station), destination_station: station(raw.destination_station),
    generated_at: timestamp(raw.generated_at), prediction_as_of: timestamp(raw.prediction_as_of),
    journey_status: raw.journey_status === "completed" ? "completed" : "in_progress",
    stale: raw.stale === true, hasWarnings: raw.hasWarnings === true || !!raw.warnings?.length,
    refresh_after_seconds: Math.max(60, number(raw.refresh_after_seconds) || 600),
    current: raw.current ? { last_station: station(raw.current.last_station),
      last_reported_at: timestamp(raw.current.last_reported_at), delay_minutes: number(raw.current.delay_minutes) } : null,
    destination: dest ? { scheduled_arrival: timestamp(dest.scheduled_arrival),
      predicted_arrival: timestamp(dest.predicted_arrival), carry_forward_arrival: timestamp(dest.carry_forward_arrival),
      model_arrival: timestamp(dest.model_arrival),
      prediction_interval: sanitizeInterval(dest.prediction_interval, dest, raw),
      actual_arrival: timestamp(dest.actual_arrival), predicted_delay_minutes: number(dest.predicted_delay_minutes),
      prediction_status: ["available", "overdue", "completed", "unavailable"].includes(dest.prediction_status) ?
        dest.prediction_status : "unavailable" } : null,
    predictions: Array.isArray(raw.predictions) ? raw.predictions.map(p => ({
      station: station(p.station), scheduled_arrival: timestamp(p.scheduled_arrival),
      predicted_arrival: timestamp(p.predicted_arrival), state: p.state === "overdue" ? "overdue" : "upcoming",
    })) : [],
    weather: { points: Array.isArray(raw.weather?.points) ? raw.weather.points.map(p => ({
      station: station(p.station), sky: text(p.sky), temperature_c: number(p.temperature_c),
    })) : [] },
    commitment: c ? { type: c.type === "connection" ? "connection" : "personal",
      available: c.available === true, priority: number(c.priority), risk_level: level(c.risk_level),
      commitment_time: timestamp(c.commitment_time), buffer_minutes: number(c.buffer_minutes),
      latest_safe_station_arrival: timestamp(c.latest_safe_station_arrival), margin_minutes: number(c.margin_minutes),
      miss_probability_percent: prob.percent,
      probability_kind: prob.kind,
      connection: c.connection ? { train_number: text(c.connection.train_number),
        boarding_station: station(c.connection.boarding_station),
        boarding_station_text: text(c.connection.boarding_station_text),
        departure: { departure_state: ["not_checked", "pending", "departed", "unconfirmed"].includes(departure?.departure_state) ?
          departure.departure_state : "unconfirmed",
        entered_time_suspect: departure?.entered_time_suspect === true,
        scheduled_verified: departure?.scheduled_verified === true,
        used: timestamp(departure?.used), scheduled: timestamp(departure?.scheduled),
        passenger_entered: timestamp(departure?.passenger_entered),
        used_source: departure?.used_source === "live_estimate" ? "live_estimate" : "passenger_entered" },
      } : null,
    } : null,
    alerts: { new: alerts(raw.alerts?.new), recent: alerts(raw.alerts?.recent) },
  };
}

export function createBackendApi(config, fetcher = globalThis.fetch) {
  async function request(path, method = "GET", body, key, signal) {
    const controller = new AbortController();
    // Lambda allows 29s, HTTP Gateway 30s. Keep 5s transport margin for every
    // method; an ambiguous timeout still needs same-key tracking recovery.
    const timer = setTimeout(() => controller.abort(), 35000);
    try {
      const response = await fetcher(config.apiBase + path, { method,
        signal: signal ? AbortSignal.any([controller.signal, signal]) : controller.signal,
        headers: body ? { "Content-Type": "application/json", ...(key ? { "Idempotency-Key": key } : {}) } : undefined,
        body: body ? JSON.stringify(body) : undefined });
      if (response.status === 204) return null;
      let data;
      try { data = await response.json(); } catch { throw new JourneyError("unavailable", response.status); }
      if (!response.ok) throw new JourneyError(data?.error?.code, response.status);
      return data;
    } catch (error) {
      if (error instanceof JourneyError) throw error;
      throw new JourneyError("unavailable");
    } finally { clearTimeout(timer); }
  }
  return {
    async inventory() {
      const data = await request("/api/v1/trains?include_stops=true");
      if (modeFamily(data.data_mode) !== config.backendMode) throw new JourneyError("mode_mismatch");
      if (!Array.isArray(data.trains) || !data.stops) throw new JourneyError("unavailable");
      return { data_mode: data.data_mode, trains: data.trains.map(t => inventoryTrain(t, data.stops[t.number] || [])) };
    },
    async lookup(number, signal) {
      if (config.mode !== "backend" || config.backendMode !== "live") throw new TrainLookupError("unavailable");
      if (!/^\d{5}$/.test(number)) throw new TrainLookupError("invalid_request");
      try {
        return lookupTrain(await request("/api/v1/trains/lookup", "POST", { train_number: number }, undefined, signal), number);
      } catch (error) {
        if (error instanceof TrainLookupError) throw error;
        throw new TrainLookupError(error instanceof JourneyError ? error.code : "unavailable");
      }
    },
    async stations(query) {
      const data = await request("/api/v1/stations?q=" + encodeURIComponent(query));
      if (!Array.isArray(data.stations)) throw new JourneyError("unavailable");
      return data.stations.map(station);
    },
    create: (body, key) => request("/api/v1/tracking", "POST", body, key),
    refresh: id => request("/api/v1/tracking/" + encodeURIComponent(id)),
    cancel: id => request("/api/v1/tracking/" + encodeURIComponent(id), "DELETE"),
  };
}
