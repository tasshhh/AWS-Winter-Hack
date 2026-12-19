import { useEffect, useState } from "react";
import { Bell, ShieldAlert, Clock } from "lucide-react";
import { demoRisk, formatIst, priorityLabels, shouldAlert, updateTransferStations } from "../services/commitment.js";

export function CommitmentFields({ value, change, date, destination, integrated = false, stations = [], stationError = "" }) {
  const c = value;
  const set = (key, val) => change(key === "station" ?
    updateTransferStations(c, destination, destination, val) : {...c,[key]:val});
  function choose(type) {
    change({type, date, time:"", buffer:type === "connection" ? "15" : "30",
      priority:type === "connection" ? 5 : 3, train:"", station:destination || ""});
  }
  return (
    <fieldset className="commitment">
      <legend>What comes after your journey?</legend>
      <div className="commitment-options">
        {[
          ["connection","Connecting train"],
          ["personal","Personal commitment"],
          ["none","No time-sensitive plans"],
        ].map(([type,label]) => (
          <label key={type} className={c.type === type ? "selected" : ""}>
            <input type="radio" name="commitment" value={type} checked={c.type === type}
              onChange={() => choose(type)} required /> {label}
          </label>
        ))}
      </div>
      {c.type !== "none" && c.type && <>
        <div className="commitment-fields">
          {c.type === "connection" && <>
            <label>Connecting train number<input inputMode="numeric" pattern="[0-9]{5}" maxLength={5} required value={c.train} onChange={e=>set("train",e.target.value)} placeholder="e.g. 12003" /></label>
            <label>{integrated ? "Connecting station code" : "Boarding station"}<input required value={c.station}
              list={integrated ? "connecting-stations" : undefined}
              pattern={integrated ? "[A-Za-z0-9]{1,8}" : undefined}
              onChange={e=>set("station",integrated ? e.target.value.toUpperCase() : e.target.value)}
              placeholder={integrated ? "e.g. CNB" : "Station name or code"} /></label>
            {integrated && <datalist id="connecting-stations">{stations.map(s=><option key={s.code} value={s.code}>{s.name}</option>)}</datalist>}
          </>}
          <label>{c.type === "connection" ? "Departure date" : "Commitment date"}<input type="date" min={date} required value={c.date} onChange={e=>set("date",e.target.value)} /></label>
          <label>{c.type === "connection" ? "Departure time (IST)" : "Commitment time (IST)"}<input type="time" required value={c.time} onChange={e=>set("time",e.target.value)} /></label>
          <label>{c.type === "connection" ? "Transfer buffer (minutes)" : "Travel buffer (minutes)"}<input type="number" min="0" max="1440" step="1" required value={c.buffer} onChange={e=>set("buffer",e.target.value)} /></label>
        </div>
        <p className="commitment-help">{c.type === "connection" ? "Allow time to change platforms or travel to another station. The default 15 minutes assumes a same-station transfer; increase it if needed." : "Allow time to get from the destination station to your commitment."}</p>
        {integrated && c.type === "connection" && stationError && <p className="commitment-help" role="status">
          Station suggestions are unavailable; enter the code manually.
        </p>}
        {c.type === "connection" ? <p className="priority-note"><ShieldAlert size={18}/> High priority automatically assigned (5/5)</p> :
          <div className="priority-select">
            <label htmlFor="priority">Priority: {c.priority}/5 · {priorityLabels[c.priority-1]}</label>
            <input id="priority" type="range" min="1" max="5" step="1" value={c.priority} onChange={e=>set("priority",+e.target.value)}/>
            <div><span>Flexible</span><span>Critical</span></div>
          </div>}
      </>}
    </fieldset>
  );
}

export function CommitmentRisk({trip,data,now}) {
  const risk = demoRisk(trip,data);
  const storageKey = "fog-mode.demo.alerts.v1";
  const [history,setHistory] = useState(() => {
    try {
      const saved = JSON.parse(localStorage.getItem(storageKey));
      if (saved?.start === trip.start && Array.isArray(saved.alerts)) return saved;
    } catch { /* Browser storage unavailable. */ }
    return {start:trip.start, previous:null, alerts:[]};
  });
  const { previous, alerts } = history;
  const probability = data.completed ? null : risk?.probability;
  const level = risk?.level;
  useEffect(() => {
    if (probability == null) return;
    const current = {probability,level};
    if (shouldAlert(previous,current)) {
      setHistory(h=>({...h,previous:current,alerts:[{...current,at:now},...h.alerts].slice(0,5)}));
    } else if (!previous) setHistory(h=>({...h,previous:current}));
  },[probability,level,now,previous]);
  useEffect(() => {
    try { localStorage.setItem(storageKey,JSON.stringify(history)); }
    catch { /* Keep the alerts in memory when storage is unavailable. */ }
  },[history]);
  if (!risk) return <div className="risk-panel"><Clock size={18}/> {data.completed ? "Final simulated arrival retained." :
    trip.stoppedAt ? "Demo tracking stopped." : "Journey updates every 10 minutes."} No commitment alerts selected.</div>;
  const c = trip.commitment;
  if (data.completed) return <div className="risk-panel">
    <h2>Final demo assessment</h2>
    <p>{istTimestampForArrival(trip, data) <= risk.deadline ? "The simulated arrival left the requested buffer." :
      "The simulated arrival did not leave the requested buffer."}</p>
    <p className="commitment-help">Simulation only. Connecting departures, boarding and attendance are not verified. Final journey result retained.</p>
  </div>;
  const message = level === "critical" ? "Consider a backup plan now." : level === "warning" ? "Keep an eye on the journey and prepare alternatives." : "Your commitment is currently below the warning threshold.";
  return <div className="risk-panel">
    <div className="risk-top">
      <div>
        <h2>{c.type === "connection" ? "Connection risk" : "Commitment risk"}</h2>
        <p>{c.type === "connection" ? "Train " + c.train + " · " + c.station : "Personal commitment"} · Priority {risk.priority}/5</p>
      </div>
      <span className={"risk-level "+level}>{level === "critical" ? "Critical alert" : level === "warning" ? "Early warning" : "Below alert threshold"}</span>
    </div>
    <div className="risk-grid">
      <div><strong>{Math.round(probability)}%</strong><span>Estimated probability of missing it</span><meter min="0" max="100" value={probability} aria-label="Simulated miss probability"/></div>
      <div><p>Commitment / departure <b>{formatIst(risk.deadline+c.buffer*60000)}</b></p><p>Latest safe station arrival <b>{formatIst(risk.deadline)}</b></p><p>Travel / transfer buffer <b>{c.buffer} min</b></p></div>
    </div>
    <p className="risk-advice">{message}</p>
    <p className="commitment-help">Demo estimate using synthetic arrival uncertainty; not calibrated or suitable for travel planning. {c.type === "connection" && "Connection departure is user-entered, not live."} Checked {formatIst(now)}. Reassessed every 10 minutes.</p>
    <div className="risk-alerts" aria-live="polite">
      <h3><Bell size={16}/> In-app alerts</h3>
      {alerts.length ? alerts.map(a=><p key={a.at+"-"+a.level}><span className={"risk-level "+a.level}>{a.level === "normal" ? "Risk improved" : a.level === "warning" ? "Early warning" : "Critical alert"}</span> {Math.round(a.probability)}% miss risk · {formatIst(a.at)}</p>) : <p>No new alerts.</p>}
    </div>
  </div>;
}

function istTimestampForArrival(trip, data) {
  return Date.parse(trip.date + "T00:00:00+05:30") + data.predicted * 60000;
}
