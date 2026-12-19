import { useEffect, useState } from "react";
import { createRoot } from "react-dom/client";
import {
  ArrowRight,
  ArrowUpRight,
  Search,
  MapPin,
  CloudFog,
  Haze,
  Sun,
  ChevronDown,
  Cloud,
} from "lucide-react";
import { motion, useReducedMotion } from "motion/react";
import {
  readJourney,
  restore,
  save,
  match,
  clock,
  today,
  dateLabel,
} from "./services/journey";
import { CommitmentFields, CommitmentRisk } from "./components/Commitment";
import { REFRESH_MS, validateCommitment, normalizeCommitment, updateTransferStations } from "./services/commitment";
import { Film, Credits } from "./components/Film";
import { BackendApp } from "./components/BackendJourney";
import { configuration } from "./services/backend.js";
import "./style.css";

const label = (t) => t.id + " · " + t.name;
function JourneyForm({ submit }) {
  const [query, Q] = useState(""),
    [train, T] = useState(null),
    [open, O] = useState(false),
    [pos, P] = useState(0);
  const [date, D] = useState(today),
    [from, F] = useState(""),
    [to, Z] = useState(""),
    [error, E] = useState("");
  const [commitment, C] = useState({type:""});
  const list = match(train && query === label(train) ? "" : query);
  const candidate = train || (query.trim() && list.length === 1 ? list[0] : null);
  const destination = train ? train.stops[to === "" ? -1 : +to]?.code : candidate?.stops.at(-1)?.code;
  useEffect(() => {
    if (open)
      document
        .getElementById("choice" + pos)
        ?.scrollIntoView({ block: "nearest" });
  }, [open, pos]);
  function choose(t) {
    T(t);
    Q(label(t));
    O(false);
    F("0");
    Z(String(t.stops.length - 1));
    C(c => updateTransferStations(c, destination, t.stops.at(-1)?.code));
    E("");
  }
  function keys(e) {
    if (e.key === "Escape") O(false);
    if (e.key === "ArrowDown" || e.key === "ArrowUp") {
      e.preventDefault();
      O(true);
      P(
        open
          ? Math.max(
              0,
              Math.min(list.length - 1, pos + (e.key === "ArrowDown" ? 1 : -1)),
            )
          : 0,
      );
    }
    if (e.key === "Enter" && open && list[pos]) {
      e.preventDefault();
      choose(list[pos]);
    }
  }
  function station(start) {
    const text = start ? "From" : "To";
    return (
      <label className="field">
        <MapPin />
        <select
          aria-label={text}
          disabled={!train}
          value={start ? from : to}
          onChange={(e) => {
            const nextTo = start ? (+to <= +e.target.value ? "" : to) : e.target.value;
            C(c => updateTransferStations(c, destination, train.stops[nextTo === "" ? -1 : +nextTo]?.code));
            if (start) {
              F(e.target.value);
              if (+to <= +e.target.value) Z("");
            } else Z(e.target.value);
          }}
          required
        >
          <option disabled value="">
            {text}
          </option>
          {train?.stops.map(
            (s, i) =>
              (start ? i < train.stops.length - 1 : i > +from) && (
                <option key={s.code} value={i}>
                  {s.name} ({s.code})
                </option>
              ),
          )}
        </select>
        <ChevronDown className="chev" />
      </label>
    );
  }
  return (
    <form
      onSubmit={(e) => {
        e.preventDefault();
        const selected = train || (query.trim() && list.length === 1 ? list[0] : null);
        if (!selected) {
          E(!query.trim() ? "Enter a train name or number, or try the sample journey." :
            list.length ? "Multiple matches. Select a specific train from the list." :
            "This demo has seven trains. Try 12004 or Lucknow Mail.");
          O(false);
          return;
        }
        const issue = validateCommitment(commitment,date);
        if (issue) { E(issue); return; }
        submit({ id:selected.id, date, from:train ? +from : 0,
          to:train ? +to : selected.stops.length-1, start:Date.now(),
          commitment:normalizeCommitment(commitment) });
      }}
    >
      <div className="fields">
        <div
          className="field lookup"
          onBlur={(e) => {
            if (!e.currentTarget.contains(e.relatedTarget)) O(false);
          }}
        >
          <Search />
          <input
            type="text"
            role="combobox"
            aria-autocomplete="list"
            aria-controls="choices"
            aria-expanded={open}
            aria-activedescendant={
              open && list[pos] ? "choice" + pos : undefined
            }
            aria-label="Train name or number"
            placeholder="Train name or number"
            autoComplete="off"
            value={query}
            onFocus={(e) => {
              e.target.select();
              O(true);
              P(0);
            }}
            onClick={() => O(true)}
            onChange={(e) => {
              Q(e.target.value);
              const q = e.target.value.trim().toLowerCase();
              const matches = match(q);
              const exact = matches.filter(
                (t) =>
                  t.id === q ||
                  t.name.toLowerCase() === q ||
                  label(t).toLowerCase() === q,
              );
              const selected = exact.length === 1 ? exact[0] : null;
              T(selected);
              const nextCandidate = selected || (q && matches.length === 1 ? matches[0] : null);
              C(c => updateTransferStations(c, destination, nextCandidate?.stops.at(-1)?.code));
              F(selected ? "0" : "");
              Z(selected ? String(selected.stops.length - 1) : "");
              P(0);
              O(!selected);
              E("");
            }}
            onKeyDown={keys}
          />
          {open && (
            <div className="menu" id="choices" role="listbox">
              <small>
                {list.length
                  ? "Demo trains"
                  : "No match. Try 12004 or Shatabdi."}
              </small>
              {list.map((t, i) => (
                <button
                  type="button"
                  role="option"
                  aria-selected={pos === i}
                  tabIndex={-1}
                  key={t.id}
                  id={"choice" + i}
                  onMouseDown={(e) => e.preventDefault()}
                  onClick={() => choose(t)}
                  onMouseEnter={() => P(i)}
                >
                  {label(t)}
                  <span>
                    {t.stops[0].name} → {t.stops.at(-1).name}
                  </span>
                </button>
              ))}
            </div>
          )}
        </div>
        <label className="field">
          <input
            type="date"
            aria-label="Boarding date"
            title="Boarding date"
            required
            value={date}
            onChange={(e) => { D(e.target.value); if (commitment.date === date) C({...commitment,date:e.target.value}); }}
          />
        </label>
        {station(true)}
        {station(false)}
      </div>
      <CommitmentFields value={commitment} change={C} date={date}
        destination={destination} />
      <button type="submit" className="primary journey-submit">
        Predict arrival <ArrowRight />
      </button>
      {error && (
        <p className="text-center mt-4 text-amber-300" role="alert">
          {error}
        </p>
      )}
      <button
        type="button"
        className="sample"
        onClick={() => {
          const sample = match("12004")[0];
          choose(sample);
          Z("3");
          C({type:""});
        }}
      >
        Try sample · 12004 · New Delhi → Kanpur Central
      </button>
    </form>
  );
}
function Results({ data, date }) {
  const {
    train,
    origin,
    dest,
    last,
    updated,
    scheduled,
    carry,
    predicted,
    delay,
    ahead,
  } = data;
  return (
    <>
      <div className="text-center">
        <h1>
          {train.id}{" "}
          <span>
            {origin.name} → {dest.name}
          </span>
        </h1>
        <p className="meta">
          {train.name} · {dateLabel(date)} · Updated {clock(updated)} IST
        </p>
      </div>
      <div className="stats">
        <section>
          <h2>{data.completed ? "Simulated arrival" : "Predicted arrival"}</h2>
          <strong>{clock(predicted)}</strong>
          <p className={delay ? "late" : "mint"}>
            Last reported at {last.name} ·{" "}
            {delay ? delay + " min late" : "On time"}
          </p>
        </section>
        <section className="compare">
          <p>
            Scheduled <b>{clock(scheduled)}</b>
          </p>
          <p>
            At current delay <b>{clock(carry)}</b>
          </p>
        </section>
        <section>
          <h2>Weather ahead</h2>
          {ahead.map(({ name, weather: [sky, temp] }) => {
            const Icon = { Fog: CloudFog, Haze: Haze, Clear: Sun, Mist: Cloud }[
              sky
            ];
            return (
              <div className="weather" key={name}>
                <Icon />
                {name}
                <span>{sky}</span>
                <b>{temp}°C</b>
              </div>
            );
          })}
        </section>
      </div>
    </>
  );
}
function App() {
  const [trip, set] = useState(restore),
    [search, S] = useState(!trip),
    [now, N] = useState(Date.now),
    [flash, A] = useState(false),
    [persist, V] = useState(true),
    [replacement, setReplacement] = useState(null);
  const reduced = useReducedMotion();
  const data = readJourney(trip, now);
  const result = !search && !!data;
  function begin(j) {
    V(save(j));
    N(Date.now());
    set(j);
    S(false);
    A(!reduced);
    setReplacement(null);
  }
  useEffect(() => {
    if (!trip || trip.stoppedAt || data?.completed) return;
    function refresh() {
      N(Date.now());
    }
    const timer = setInterval(refresh, REFRESH_MS);
    return () => {
      clearInterval(timer);
    };
  }, [trip, data?.completed]);
  useEffect(() => {
    if (!flash) return;
    const skip = () => A(false);
    const timer = setTimeout(skip, 380);
    window.addEventListener("pointerdown", skip);
    window.addEventListener("keydown", skip);
    return () => {
      clearTimeout(timer);
      window.removeEventListener("pointerdown", skip);
      window.removeEventListener("keydown", skip);
    };
  }, [flash]);
  return (
    <div className="app">
      <header className="flex items-center justify-between">
        <div className="brand flex items-center gap-3">
          <svg
            width="35"
            height="24"
            viewBox="0 0 36 24"
            fill="none"
            stroke="#84efdd"
            strokeWidth="2.4"
            aria-hidden="true"
          >
            <path d="M1 9l8-5 6 5 7-5 6 5 7-5M1 19l8-5 6 5 7-5 6 5 7-5" />
          </svg>
          Fog Mode
        </div>
        {result ? (
          <button onClick={() => S(true)}>
            New search <ArrowUpRight />
          </button>
        ) : (
          data && (
            <button onClick={() => S(false)}>
              Resume {trip.id} <ArrowRight />
            </button>
          )
        )}
      </header>
      {trip && data && <div className="tracking-bar">
        <span>{data.completed ? "Simulation complete · Final result retained" : trip.stoppedAt ? "Demo tracking stopped" : "Standalone demo · Simulated journey"}</span>
        {!data.completed && !trip.stoppedAt && <button onClick={() => {
          const stopped = { ...trip, stoppedAt: Date.now() };
          V(save(stopped)); set(stopped); N(stopped.stoppedAt);
        }}>Stop tracking</button>}
      </div>}
      {replacement && <div className="replacement journey-notice" role="alert">
        <p>Replace the current simulated journey?</p>
        <button onClick={() => begin(replacement)}>Replace demo journey</button>
        <button onClick={() => setReplacement(null)}>Keep current journey</button>
      </div>}
      <main className={result ? "results" : "home"}>
        {result ? (
          <>
            <Results data={data} date={trip.date} />
            <CommitmentRisk key={trip.start} trip={trip} data={data} now={now} />
            <Film result />
          </>
        ) : (
          <>
            <h1 className="text-center">See through the fog.</h1>
            <Film />
            <JourneyForm
              submit={(j) => {
                if (data && !data.completed && !trip.stoppedAt) setReplacement(j);
                else begin(j);
              }}
            />
          </>
        )}
      </main>
      <footer>
        <span>Demo</span>{" "}
        {result
          ? "Simulated journey · Sample prediction and weather"
          : "Sample trains and times"}
        {!persist && " · Browser storage unavailable"} <Credits />
      </footer>
      {flash && (
        <motion.div
          aria-hidden="true"
          className="mist"
          initial={{ opacity: 0.35, x: "-25%" }}
          animate={{ opacity: 0, x: "25%" }}
          transition={{ duration: 0.36 }}
        />
      )}
    </div>
  );
}
const config = configuration(import.meta.env);
createRoot(document.getElementById("root")).render(config.mode === "backend" ? <BackendApp config={config} /> :
  config.mode === "standalone" ? <App /> :
    <div className="risk-panel" role="alert">Journey configuration is invalid. Check the frontend configuration before continuing.</div>);

