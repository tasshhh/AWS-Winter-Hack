import { useCallback, useEffect, useRef, useState } from "react";
import { ArrowRight, ArrowUpRight, Bell, ChevronDown, MapPin, Search } from "lucide-react";
import { motion, useReducedMotion } from "motion/react";
import { Film, Credits } from "./Film";
import { CommitmentFields } from "./Commitment";
import { formatIst, updateTransferStations } from "../services/commitment.js";
import { today } from "../services/journey.js";
import { createBackendApi, downstreamDestinations, istToday, JourneyError, liveBoardingWindow,
  mapTrackingRequest, riskAdvice, riskLabels, TrainLookupError, validateSelection } from "../services/backend.js";
import { activeRecord, createTracker, TRACKING_KEY } from "../services/tracking.js";

const when = value => value ? formatIst(Date.parse(value)) : "Unavailable";
const stationName = s => s ? `${s.name || s.code} (${s.code})` : "Unavailable";
const statusLabels = { active: "Tracking while this page is visible", creating: "Confirming tracking",
  paused: "Tracking updates paused", uncertain: "Tracking not confirmed", stopped: "Tracking stopped", completed: "Final journey result",
  stopping: "Confirming stop", conflict: "Tracking updates paused",
  limit_reached: "Monitoring limit reached - outcome unconfirmed", unsupported: "Assessment unavailable" };

const IST_OFFSET_MS = 330 * 60000;

function istRounded(iso) {
  const ms = Date.parse(iso);
  if (!Number.isFinite(ms)) return null;
  const rounded = Math.round(ms / 60000) * 60000; // 17:03:30.861 -> 17:04, 18:06:21.458 -> 18:06
  const shifted = new Date(rounded + IST_OFFSET_MS).toISOString();
  const dayLabel = new Intl.DateTimeFormat("en-IN", {
    timeZone: "Asia/Kolkata", day: "numeric", month: "short",
  }).format(rounded);
  return { ms: rounded, dateKey: shifted.slice(0, 10), hhmm: shifted.slice(11, 16), dayLabel };
}

function formatArrivalRange(interval, etaIso) {
  const lo = istRounded(interval?.lower);
  const hi = istRounded(interval?.upper);
  if (!lo || !hi) return null;
  const ref = etaIso ? istRounded(etaIso) : null;
  const rollover = lo.dateKey !== hi.dateKey || (ref && (lo.dateKey !== ref.dateKey || hi.dateKey !== ref.dateKey));
  return rollover
    ? `${lo.dayLabel}, ${lo.hhmm}–${hi.dayLabel}, ${hi.hhmm} IST`
    : `${lo.hhmm}–${hi.hhmm} IST`;
}

function formatPercentDisplay(pct) {
  if (pct === 0) return "<1%";
  if (pct === 100) return ">99%";
  return `${pct}%`;
}

function formatIstClockOrDate(iso, referenceIso) {
  const t = istRounded(iso);
  if (!t) return "Unavailable";
  const ref = referenceIso ? istRounded(referenceIso) : null;
  return ref && t.dateKey !== ref.dateKey ? `${t.dayLabel}, ${t.hhmm} IST` : `${t.hhmm} IST`;
}

function BackendForm({ api, inventory, addTrain, busy, submit, reload, live }) {
  const [train, setTrain] = useState("");
  const [date, setDate] = useState(() => live ? istToday() : today());
  const [now, setNow] = useState(Date.now);
  const [from, setFrom] = useState("");
  const [to, setTo] = useState("");
  const [commitment, setCommitment] = useState({ type: "" });
  const [stations, setStations] = useState([]);
  const [stationError, setStationError] = useState("");
  const [error, setError] = useState("");
  const [lookupNumber, setLookupNumber] = useState("");
  const [lookingUp, setLookingUp] = useState(false);
  const [lookupMessage, setLookupMessage] = useState("");
  const [lookupError, setLookupError] = useState("");
  const [reloading, setReloading] = useState(false);
  const lookupRequest = useRef(null);
  const reloadRequest = useRef(false);
  const selectionRevision = useRef(0);
  const selected = inventory?.trains.find(t => t.number === train);
  const destinations = downstreamDestinations(selected?.stops, from);
  const dateWindow = live ? liveBoardingWindow(selected?.stops.find(s => s.code === from), now) : null;
  const dateIssue = live && selected && from && (!dateWindow ?
    "Boarding-date information is unavailable for this station. Reload the train list before tracking." :
    date < dateWindow.min || date > dateWindow.max ? new JourneyError("date_out_of_range").message : "");
  useEffect(() => () => {
    selectionRevision.current++;
    lookupRequest.current?.abort();
  }, []);
  function edited() {
    selectionRevision.current++;
    setLookupMessage("");
    setLookupError("");
  }
  async function lookUp() {
    if (lookupRequest.current || reloadRequest.current || busy) return;
    edited();
    if (!/^\d{5}$/.test(lookupNumber)) {
      setLookupError(new TrainLookupError("invalid_request").message);
      return;
    }
    const revision = selectionRevision.current;
    const controller = new AbortController();
    lookupRequest.current = controller;
    setLookingUp(true);
    try {
      const found = await api.lookup(lookupNumber, controller.signal);
      if (revision !== selectionRevision.current || controller.signal.aborted) return;
      addTrain(found);
      choose(found.number, found);
      setLookupMessage(`Loaded ${found.number} · ${found.name}. Choose your stations and boarding date.`);
    } catch (issue) {
      if (revision === selectionRevision.current && !controller.signal.aborted) {
        setLookupError(issue instanceof TrainLookupError ? issue.message : new TrainLookupError("unavailable").message);
      }
    } finally {
      lookupRequest.current = null;
      if (!controller.signal.aborted) setLookingUp(false);
    }
  }
  async function reloadTrains() {
    if (reloadRequest.current) return;
    edited();
    reloadRequest.current = true;
    setReloading(true);
    try { await reload(); }
    finally { reloadRequest.current = false; setReloading(false); }
  }
  useEffect(() => {
    if (!live) return;
    const update = () => setNow(Date.now());
    const timer = setInterval(update, 60000);
    window.addEventListener("focus", update);
    document.addEventListener("visibilitychange", update);
    return () => {
      clearInterval(timer);
      window.removeEventListener("focus", update);
      document.removeEventListener("visibilitychange", update);
    };
  }, [live]);
  useEffect(() => {
    if (commitment.type !== "connection") return;
    let cancelled = false;
    const timer = setTimeout(async () => {
      try {
        const suggestions = await api.stations(commitment.station || "");
        if (!cancelled) { setStations(suggestions); setStationError(""); }
      } catch {
        if (!cancelled) { setStations([]); setStationError("unavailable"); }
      }
    }, 250);
    return () => { cancelled = true; clearTimeout(timer); };
  }, [api, commitment.type, commitment.station]);
  function choose(number, found) {
    edited();
    const t = found || inventory.trains.find(item => item.number === number);
    setTrain(number);
    setFrom(t?.stops[0]?.code || "");
    setTo(downstreamDestinations(t?.stops, t?.stops[0]?.code).at(-1)?.code || "");
    setCommitment({ type: "" });
  }
  function stationField(start) {
    return <label className="field"><MapPin />
      <select aria-label={start ? "From" : "To"} required disabled={!selected || busy}
        value={start ? from : to} onChange={e => {
          edited();
          const next = start ? downstreamDestinations(selected.stops, e.target.value).at(-1)?.code || "" : e.target.value;
          if (start) setFrom(e.target.value);
          setTo(next);
          setCommitment(c => updateTransferStations(c, to, next));
        }}>
        <option value="" disabled>{start ? "From" : "To"}</option>
        {(start ? selected?.stops.slice(0, -1) : destinations)
          ?.map(s => <option key={s.code} value={s.code}>{s.name} ({s.code})</option>)}
      </select><ChevronDown className="chev" />
    </label>;
  }
  return <form onSubmit={e => {
    e.preventDefault();
    edited();
    try {
      if (!selected) throw new Error("Select a train from the available inventory.");
      validateSelection(selected, from, to, date, live);
      const request = mapTrackingRequest({ train, date, from, to, commitment });
      setError("");
      submit(request);
    } catch (issue) { setError(issue.message); }
  }}>
    <fieldset disabled={busy}>
      {live && <div className="train-lookup">
        <div className="train-lookup-controls">
          <label className="field"><Search />
            <input aria-label="Five-digit train number" aria-describedby="train-lookup-help"
              aria-invalid={!!lookupError} type="text" inputMode="numeric" autoComplete="off"
              placeholder="Five-digit train number" value={lookupNumber}
              onChange={e => { edited(); setLookupNumber(e.target.value); }}
              onKeyDown={e => { if (e.key === "Enter") e.preventDefault(); }} />
          </label>
          <button type="button" className="primary" disabled={lookingUp || reloading || !inventory || busy}
            onClick={lookUp}>{lookingUp ? "Looking up..." : "Look up train"}</button>
        </div>
        <p id="train-lookup-help" className="commitment-help">Not in the list? Load a route for today's origin date (IST). Tracking starts separately.</p>
        {lookupError && <p className="form-error" role="alert">{lookupError}</p>}
        <p className="commitment-help" role="status">{lookupMessage || (lookingUp ? "Looking up train. Please wait." : "")}</p>
      </div>}
      <div className="fields">
        <label className="field"><Search />
          <select aria-label="Train name or number" value={train} required onChange={e => choose(e.target.value)}
            disabled={!inventory}>
            <option value="" disabled>{inventory ? "Train name or number" : "Loading available trains..."}</option>
            {inventory?.trains.map(t => <option key={t.number} value={t.number}>{t.number} · {t.name}</option>)}
          </select><ChevronDown className="chev" />
        </label>
        <label className="field"><input aria-label="Boarding date" type="date" required
          min={live ? dateWindow?.min : "2020-01-01"} max={live ? dateWindow?.max : "2100-12-31"}
          value={date} onChange={e => {
            edited();
            setDate(e.target.value);
            if (commitment.date === date) setCommitment({ ...commitment, date: e.target.value });
          }} /></label>
        {stationField(true)}{stationField(false)}
      </div>
      <p className="commitment-help">Date you board at the selected station · All times IST.</p>
      {selected && !destinations.length && <p className="form-error" role="alert">
        No supported destination is available after this boarding station. Choose another boarding station or train.</p>}
      {dateIssue && <p className="form-error" role="alert">{dateIssue}</p>}
      <CommitmentFields value={commitment} change={value => { edited(); setCommitment(value); }} date={date} destination={to}
        integrated stations={stations} stationError={stationError} />
      <button type="submit" className="primary journey-submit"
        disabled={!inventory || busy || (selected && !destinations.length) || !!dateIssue}>
        {busy ? "Please wait..." : "Start tracking"} <ArrowRight />
      </button>
      {error && <p className="form-error" role="alert">{error}</p>}
      <button type="button" className="sample" disabled={reloading} onClick={reloadTrains}>Reload available trains</button>
    </fieldset>
  </form>;
}

function BackendResults({ record }) {
  const a = record.assessment;
  if (!a) return <div className="risk-panel"><h1>Journey saved</h1>
    <p>Train {record.request.train_number} · {record.request.boarding_station} → {record.request.destination_station}</p>
    <p>No assessment is available yet. Your request has been retained.</p></div>;
  const c = a.commitment;
  const departure = c?.connection?.departure;
  const interval = a.destination?.actual_arrival == null && a.destination?.prediction_status === "available"
    ? a.destination.prediction_interval : null;
  const arrivalRange = interval ? formatArrivalRange(interval, a.destination.predicted_arrival) : null;
  const intervalLowerMs = interval ? Date.parse(interval.lower) : NaN;
  const referenceNowMs = Date.parse(a.generated_at || a.prediction_as_of || "");
  const intervalLowerInPast = Number.isFinite(intervalLowerMs) && Number.isFinite(referenceNowMs) &&
    intervalLowerMs < referenceNowMs;
  const showFixtureProb = c?.miss_probability_percent != null &&
    c.probability_kind === "demo_simulated" && a.data_mode === "fixture";
  const showH6Prob = c?.miss_probability_percent != null &&
    c.probability_kind === "h6_empirical_fixed_deadline" && a.data_mode === "live_ml";
  const alertSuffix = alert => alert.probability != null && alert.probability_kind === "h6_empirical_fixed_deadline"
    ? ` · ${formatPercentDisplay(alert.probability)} historical estimate`
    : alert.probability != null && alert.probability_kind === "demo_simulated"
      ? ` · ${alert.probability}% demo simulated`
      : "";
  return <>
    <div className="text-center">
      <h1>{a.train_number} <span>{a.boarding_station?.name || record.request.boarding_station} → {a.destination_station?.name || record.request.destination_station}</span></h1>
      <p className="meta">{a.train_name} · Boarding {a.boarding_date || record.request.boarding_date}
        {a.origin_date && a.origin_date !== a.boarding_date && ` · Train origin date ${a.origin_date}`}</p>
      <p className="meta">Updated {when(a.generated_at)} · {statusLabels[record.status]}</p>
    </div>
    {!a.supported ? <div className="risk-panel">{a.dateOutOfRange ? new JourneyError("date_out_of_range").message : a.uncovered ?
      "Arrival estimates are not supported for this destination." : "An assessment is not available for this journey."}
      {" "}No tracking session remains active. Check the selected date, train and stations.</div> : <>
      {a.stale && <p className="journey-notice" role="status">
        Railway information is stale. These are the last available results, not a fresh update.</p>}
      <div className="stats backend-stats">
        <section><h2>{a.destination?.actual_arrival ? "Actual arrival" : "Predicted arrival"}</h2>
          <strong>{a.destination?.actual_arrival ? when(a.destination.actual_arrival) :
            a.destination?.prediction_status === "overdue" ? "Overdue - arrival unconfirmed" :
            a.destination?.prediction_status === "available" ? when(a.destination.predicted_arrival) : "Unavailable"}</strong>
          {arrivalRange && <div className="arrival-interval">
            <p className="arrival-interval-label">Historical 80% arrival range</p>
            <p className="arrival-interval-range">{arrivalRange}</p>
            {intervalLowerInPast && <p className="commitment-help arrival-interval-note">Historical lower bound is in the past.</p>}
          </div>}
          <p className="late">{a.current ? `Last reported at ${stationName(a.current.last_station)}` : "No current railway observation"}</p>
          <p className="commitment-help">{a.current?.delay_minutes == null ? "Delay unavailable" :
            a.current.delay_minutes === 0 ? "On time" : `${a.current.delay_minutes} min delay`} · {when(a.current?.last_reported_at)}</p>
        </section>
        <section className="compare">
          <p>Scheduled <b>{when(a.destination?.scheduled_arrival)}</b></p>
          <p>At current delay <b>{when(a.destination?.carry_forward_arrival)}</b></p>
        </section>
        <section><h2>Weather ahead</h2>
          {a.weather.points.length ? a.weather.points.map((p, i) => <div className="weather" key={p.station?.code || i}>
            {p.station?.name}<span>{p.sky || "Unavailable"}</span><b>{p.temperature_c == null ? "Unavailable" : `${p.temperature_c}°C`}</b>
          </div>) : <p className="commitment-help">Weather information is unavailable. No sample weather is substituted.</p>}
        </section>
      </div>
      {c ? <div className="risk-panel">
        <div className="risk-top"><div><h2>{c.type === "connection" ? "Connection assessment" : "Personal commitment"}</h2>
          <p>{c.type === "connection" && `Train ${c.connection?.train_number || record.request.commitment.connecting_train} · `}
            Priority {c.type === "connection" ? 5 : c.priority}/5</p></div>
          <span className={"risk-level " + c.risk_level}>{riskLabels[c.risk_level]}</span></div>
        <div className="risk-grid">
          <div className="risk-probability">{showFixtureProb ?
            <><strong>{c.miss_probability_percent}%</strong><span>Demo simulated miss probability · not for travel planning</span></> :
            showH6Prob ? (
              c.type === "connection" ? <div className="empirical-risk">
                <p className="empirical-risk-headline">Estimated connection risk · {formatPercentDisplay(c.miss_probability_percent)}</p>
                <p className="commitment-help empirical-risk-copy">
                  {`Based on past arrival errors. Assumes the connecting train leaves at ${formatIstClockOrDate(departure?.used, a.destination?.predicted_arrival)} (${departure?.used_source === "live_estimate" ? "live railway estimate" : "passenger-entered time"}) and you need ${c.buffer_minutes} minutes to transfer. Estimates can be less reliable on long trips.`}
                </p>
              </div> : <div className="empirical-risk">
                <p className="empirical-risk-headline">Risk of arriving too late for your plans · {formatPercentDisplay(c.miss_probability_percent)}</p>
                <p className="commitment-help empirical-risk-copy">
                  {`Based on past arrival errors. Uses your entered commitment time and ${c.buffer_minutes}-minute travel allowance. Estimates can be less reliable on long trips.`}
                </p>
              </div>
            ) : <p>{c.available ? "Estimated timing; not a guarantee." : "An assessment is not currently available."}</p>}</div>
          <div><p>Entered commitment / departure <b>{when(c.commitment_time)}</b></p>
            <p>Latest safe station arrival <b>{when(c.latest_safe_station_arrival)}</b></p>
            <p>Total travel / transfer buffer <b>{c.buffer_minutes ?? "Unavailable"} min</b></p>
            {departure && <p>Departure used <b>{when(departure.used)}</b></p>}</div>
        </div>
        <p className="risk-advice">{riskAdvice[c.risk_level]}</p>
        {departure?.departure_state === "departed" && <p className="commitment-help">Connecting departure confirmed.</p>}
        {departure?.departure_state === "unconfirmed" && <p className="commitment-help">
          Connecting departure is unconfirmed. Check the railway's train status.</p>}
        {departure?.entered_time_suspect && <p className="form-error">Please check the departure time you entered.
          {departure.used_source === "live_estimate" && " The railway's time is being used."}</p>}
      </div> : <div className="risk-panel">No commitment alerts selected. Journey updates remain available.</div>}
      <div className="risk-panel risk-alerts">
        <h2><Bell size={18} /> In-app alerts</h2>
        <div aria-live="polite">{a.alerts.new.map((alert, i) =>
          <p key={i} className="new-alert">New: {riskAdvice[alert.level]} · {when(alert.at)}{alertSuffix(alert)}</p>)}</div>
        <h3>Recent history</h3>
        {a.alerts.recent.length ? a.alerts.recent.map((alert, i) =>
          <p key={i}><span className={"risk-level " + alert.level}>{riskLabels[alert.level]}</span> {when(alert.at)}{alertSuffix(alert)}</p>) : <p>No alerts recorded.</p>}
      </div>
      {a.predictions.length > 0 && <details className="risk-panel"><summary>Stops ahead</summary>
        {a.predictions.map((p, i) => <p key={i} className="stop-row"><span>{stationName(p.station)}</span>
          <span>{p.state === "overdue" ? "Overdue - arrival unconfirmed" : when(p.predicted_arrival)}</span></p>)}</details>}
    </>}
  </>;
}

export function BackendApp({ config }) {
  const [api] = useState(() => createBackendApi(config));
  const [tracker] = useState(() => createTracker({ api, config,
    storage: { getItem: key => localStorage.getItem(key), setItem: (key, value) => localStorage.setItem(key, value),
      removeItem: key => localStorage.removeItem(key) }, locks: navigator.locks }));
  const [record, setRecord] = useState(null);
  const [inventory, setInventory] = useState(null);
  const [search, setSearch] = useState(true);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [inventoryError, setInventoryError] = useState("");
  const [pending, setPending] = useState(null);
  const [flash, setFlash] = useState(false);
  const inFlight = useRef(false);
  const reduced = useReducedMotion();
  const run = useCallback(async action => {
    if (inFlight.current) return;
    inFlight.current = true;
    setBusy(true); setError("");
    try {
      const next = await action();
      setRecord(next);
      return next;
    } catch (issue) {
      setError(issue instanceof JourneyError ? issue.message : "Journey updates are unavailable. Your last result is kept.");
      try { setRecord(tracker.read()); } catch { /* The visible error keeps recovery blocked. */ }
    } finally { inFlight.current = false; setBusy(false); }
  }, [tracker]);
  const loadInventory = useCallback(async () => {
    try { setInventory(await api.inventory()); setInventoryError(""); }
    catch (issue) {
      setInventory(null);
      setInventoryError(issue instanceof JourneyError ? issue.message : "The train list is unavailable. Try reloading it.");
    }
  }, [api]);
  useEffect(() => {
    loadInventory();
    try {
      const saved = tracker.read();
      setRecord(saved); setSearch(!saved);
      if (activeRecord(saved)) run(() => tracker.refresh());
    } catch (issue) { setError(issue.message); }
    function sync(event) {
      if (event.key !== TRACKING_KEY) return;
      try { setRecord(tracker.read()); } catch (issue) { setError(issue.message); }
    }
    window.addEventListener("storage", sync);
    return () => window.removeEventListener("storage", sync);
  }, [loadInventory, run, tracker]);
  useEffect(() => {
    if (record?.status !== "active") return;
    function refresh() { if (document.visibilityState === "visible") run(() => tracker.refresh()); }
    const interval = (record.assessment?.refresh_after_seconds || 600) * 1000;
    const remaining = record.monitoring?.final_by ? Date.parse(record.monitoring.final_by) - Date.now() : interval;
    const timer = setInterval(refresh, Math.max(60000, Math.min(interval, remaining)));
    document.addEventListener("visibilitychange", refresh);
    return () => { clearInterval(timer); document.removeEventListener("visibilitychange", refresh); };
  }, [record, run, tracker]);
  useEffect(() => {
    if (!flash) return;
    const timer = setTimeout(() => setFlash(false), 380);
    return () => clearTimeout(timer);
  }, [flash]);
  async function start(request, replace = false) {
    const next = await run(() => tracker.start(request, replace));
    setPending(null);
    if (next) { setSearch(false); setFlash(!reduced); }
  }
  const result = record && !search;
  return <div className="app">
    <header className="flex items-center justify-between">
      <div className="brand flex items-center gap-3">
        <svg width="35" height="24" viewBox="0 0 36 24" fill="none" stroke="#84efdd" strokeWidth="2.4" aria-hidden="true">
          <path d="M1 9l8-5 6 5 7-5 6 5 7-5M1 19l8-5 6 5 7-5 6 5 7-5" />
        </svg>Fog Mode
      </div>
      {result ? <button onClick={() => setSearch(true)}>New search <ArrowUpRight /></button> :
        record && <button onClick={() => setSearch(false)}>Resume {record.request.train_number} <ArrowRight /></button>}
    </header>
    <p className="mode-label">{config.backendMode === "fixture" ? "Backend fixture · Demonstration data, not live" : "Backend live · No demo fallback"}</p>
    {error && <div className="journey-notice form-error" role="alert">{error}</div>}
    {inventoryError && search && <div className="journey-notice form-error" role="alert">{inventoryError}</div>}
    {activeRecord(record) && <div className="tracking-bar">
      <span>{statusLabels[record.status]}{search && " · New search does not cancel it"}</span>
      <button disabled={busy || record.status === "conflict" || (!record.sessionId && !record.idempotencyKey)}
        onClick={() => run(() => tracker.stop())}>Stop tracking</button>
      {(record.sessionId || record.idempotencyKey) && <button disabled={busy || record.status === "conflict"}
        onClick={async () => {
          const next = await run(() => tracker.refresh());
          if (!record.sessionId && next?.assessment) setSearch(false);
        }}>{record.sessionId ? "Refresh now" : "Retry tracking"}</button>}
      {record.monitoring?.reason === "connection_uncertain" && <span>Awaiting connection confirmation
        {record.monitoring.final_by && ` · Monitoring until ${when(record.monitoring.final_by)}`}</span>}
    </div>}
    {pending && <div className="replacement journey-notice" role="alert">
      <p>Stop the saved journey and replace it? If stopping fails, the current journey and result will be kept.</p>
      <button disabled={busy} onClick={() => start(pending, true)}>Stop and replace</button>
      <button disabled={busy} onClick={() => setPending(null)}>Keep current journey</button>
    </div>}
    <main className={result ? "results" : "home"}>
      {result ? <><BackendResults record={record} /><Film result /></> :
        <><h1 className="text-center">See through the fog.</h1><Film />
          <BackendForm api={api} inventory={inventory} busy={busy} reload={loadInventory} live={config.backendMode === "live"}
            addTrain={found => setInventory(current => ({ ...current,
              trains: current.trains.some(t => t.number === found.number) ?
                current.trains.map(t => t.number === found.number ? found : t) : [...current.trains, found] }))}
            submit={request => activeRecord(record) ? setPending(request) : start(request)} /></>}
    </main>
    <footer><span>{config.backendMode === "fixture" ? "Fixture demo" : "Live"}</span>
      One journey per browser profile and site <Credits /></footer>
    {flash && <motion.div aria-hidden="true" className="mist" initial={{ opacity: 0.35, x: "-25%" }}
      animate={{ opacity: 0, x: "25%" }} transition={{ duration: 0.36 }} />}
  </div>;
}
