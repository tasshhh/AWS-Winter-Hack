// Offline contract-shaped responses. Never call a railway provider or AWS.
export function inventory(dataMode = "fixture") {
  const stops = dataMode === "fixture" ?
    [["NDLS", "New Delhi"], ["GZB", "Ghaziabad"], ["ALJN", "Aligarh"], ["CNB", "Kanpur Central"], ["LKO", "Lucknow"]] :
    [["NDLS", "New Delhi"], ["GZB", "Ghaziabad"], ["ALJN", "Aligarh"], ["TDL", "Tundla"],
      ["ETW", "Etawah"], ["PHD", "Phaphund"], ["CNB", "Kanpur Central"], ["ON", "Unnao"], ["LJN", "Lucknow Junction"]];
  return { data_mode: dataMode, trains: [{ number: "12004", name: "Lucknow Shatabdi Express",
    verified_current_timetable: false }], stops: { "12004": stops.map(([code, name], index) => ({
    station: { code, name }, day_offset: 0, boarding_day_offset: 0,
    coverage: index === stops.length - 1 ? "terminal_carry_forward" : "ml",
    scheduled_time_ist: `${10 + index}:00`, scheduled_departure_ist: index === stops.length - 1 ? null : `${10 + index}:02`,
  })) } };
}

export const request = { train_number: "12004", boarding_date: "2026-12-19",
  boarding_station: "NDLS", destination_station: "CNB", commitment: { type: "none" } };

export function assessment(body = request, dataMode = "fixture") {
  const date = body.boarding_date;
  const station = code => ({ code, name: inventory(dataMode).stops["12004"].find(s => s.station.code === code)?.station.name || code });
  const c = body.commitment;
  const commitment = c.type === "none" ? null : {
    type: c.type, available: true, priority: c.type === "connection" ? 5 : c.priority,
    commitment_time: `${c.date}T${c.time}:00+05:30`, buffer_minutes: c.buffer_minutes,
    latest_safe_station_arrival: `${c.date}T15:15:00+05:30`, margin_minutes: 15,
    risk_level: "warning", miss_probability_percent: 27, probability_kind: "demo_simulated",
    risk_basis: "INTERNAL_MODEL_SENTINEL", advice: "INTERNAL_PROVIDER_SENTINEL",
    connection: c.type === "connection" ? { train_number: c.connecting_train,
      boarding_station: station(c.connecting_station), boarding_station_text: c.connecting_station,
      departure: { departure_state: "not_checked", scheduled_verified: false, entered_time_suspect: false,
        used: `${c.date}T${c.time}:00+05:30`, passenger_entered: `${c.date}T${c.time}:00+05:30`,
        used_source: "passenger_entered", model_support: { reason: "INTERNAL_MODEL_SENTINEL" } } } : null,
  };
  return {
    supported: true, train_number: body.train_number, train_name: "Lucknow Shatabdi Express",
    data_mode: dataMode, journey_status: "in_progress", boarding_date: date, origin_date: date,
    boarding_station: station(body.boarding_station), destination_station: station(body.destination_station),
    generated_at: `${date}T12:00:00+05:30`, prediction_as_of: `${date}T11:42:00+05:30`,
    current: { last_station: station("GZB"), last_reported_at: `${date}T11:42:00+05:30`, delay_minutes: 60 },
    destination: { scheduled_arrival: `${date}T14:00:00+05:30`, carry_forward_arrival: `${date}T15:00:00+05:30`,
      predicted_arrival: `${date}T15:00:00+05:30`, predicted_delay_minutes: 60, actual_arrival: null, prediction_status: "available" },
    predictions: [{ station: station("ALJN"), scheduled_arrival: `${date}T11:55:00+05:30`,
      predicted_arrival: `${date}T12:55:00+05:30`, state: "upcoming" }],
    weather: { points: dataMode === "fixture" ? [{ station: station("CNB"), sky: "Fog", temperature_c: 12 }] : [] },
    stale: false, refresh_after_seconds: 600, warnings: ["INTERNAL_PROVIDER_SENTINEL: raw quota stack trace"],
    debug: { prediction_method: "INTERNAL_MODEL_SENTINEL" }, commitment,
    alerts: { new: commitment ? [{ level: "warning", message: "INTERNAL_PROVIDER_SENTINEL",
      at: `${date}T12:00:00+05:30`, probability_percent: 27, probability_kind: "demo_simulated" }] : [],
    recent: commitment ? [{ level: "warning", message: "INTERNAL_PROVIDER_SENTINEL",
      at: `${date}T12:00:00+05:30`, probability_percent: 27, probability_kind: "demo_simulated" }] : [] },
  };
}

export const tracking = (body = request, dataMode = "fixture") => ({
  session_id: "trk_offline_test", expires_at: "2026-12-20T12:00:00+05:30", assessment: assessment(body, dataMode),
  monitoring: { state: "active", reason: "journey_in_progress", final_by: null, session_closed: false },
});
