import { JourneyError, modeFamily, passengerAssessment } from "./backend.js";

export const TRACKING_KEY = "fog-mode.backend.tracking.v1";
export const activeRecord = record => ["active", "paused", "creating", "uncertain"].includes(record?.status);

export function createTracker({ api, config, storage, locks, now = Date.now }) {
  function read() {
    let record;
    try { record = JSON.parse(storage.getItem(TRACKING_KEY)); }
    catch { throw new JourneyError("saved"); }
    if (!record) return null;
    if (!record.request || !["active", "paused", "creating", "uncertain", "stopped", "completed", "limit_reached"].includes(record.status)) {
      throw new JourneyError("saved");
    }
    return record;
  }
  function write(record) {
    // New notices are request-scoped; restored pages must not replay them.
    const saved = record?.assessment ? { ...record,
      assessment: { ...record.assessment, alerts: { ...record.assessment.alerts, new: [] } } } : record;
    try { storage.setItem(TRACKING_KEY, JSON.stringify(saved)); }
    catch { throw new JourneyError("storage"); }
    return record;
  }
  async function exclusive(action) {
    if (!locks) throw new JourneyError("browser");
    return locks.request("fog-mode.backend.tracking", { ifAvailable: true }, lock => {
      if (!lock) throw new JourneyError("busy");
      return action();
    });
  }
  function checkEndpoint(record) {
    if (record && record.apiBase !== config.apiBase) throw new JourneyError("endpoint");
  }
  async function cancel(record, status = "stopped") {
    checkEndpoint(record);
    if (!record.sessionId) throw new JourneyError("uncertain");
    try { await api.cancel(record.sessionId); }
    catch (error) {
      if (!(error.status === 404 && error.code === "tracking_session_not_found")) throw error;
    }
    return write({ ...record, status });
  }
  async function accept(response, record) {
    if (typeof response?.session_id !== "string" || !response.session_id) throw new JourneyError("unavailable");
    // Save a returned handle before interpreting the assessment, so even a mode
    // mismatch or malformed response can still be cancelled without duplication.
    record = write({ ...record, sessionId: response.session_id, status: "active", expiresAt: response.expires_at });
    const assessment = passengerAssessment(response.assessment);
    if (modeFamily(assessment.data_mode) !== config.backendMode ||
        (record.dataMode && modeFamily(record.dataMode) !== modeFamily(assessment.data_mode))) {
      write({ ...record, status: "paused" });
      throw new JourneyError("mode_mismatch");
    }
    if (!assessment.supported) {
      try { storage.removeItem(TRACKING_KEY); } catch { throw new JourneyError("storage"); }
      return { ...record, status: "unsupported", assessment };
    }
    const m = response.monitoring;
    if (!m || !["active", "final"].includes(m.state)) {
      write({ ...record, status: "paused" });
      throw new JourneyError("monitoring");
    }
    const monitoring = { state: m.state,
      reason: ["journey_in_progress", "connection_uncertain", "journey_completed", "commitment_assessed",
        "connection_outcome_established", "monitoring_window_ended", "unsupported"].includes(m.reason) ? m.reason : null,
      final_by: typeof m.final_by === "string" && Number.isFinite(Date.parse(m.final_by)) ? m.final_by : null,
      session_closed: m.session_closed === true };
    return write({ ...record, assessment, dataMode: assessment.data_mode, monitoring, updatedAt: now(),
      status: monitoring.state === "final" ?
        monitoring.reason === "monitoring_window_ended" ? "limit_reached" : "completed" : "active" });
  }
  async function create(request, previous = null) {
    const record = write({ apiBase: config.apiBase, request, status: "creating",
      sessionId: null, assessment: null, previous: previous ? { ...previous, previous: null } : null,
      startedAt: now() });
    let response;
    try { response = await api.create(request); }
    catch (error) {
      // cd7953e guarantees cleanup before a structured POST error is returned.
      // A timeout, lost response or proxy error is still ambiguous.
      if (error.confirmedRejection) {
        if (previous) write(previous);
        else storage.removeItem(TRACKING_KEY);
        throw error;
      }
      write({ ...record, status: "uncertain" });
      throw new JourneyError("uncertain");
    }
    return accept(response, record);
  }
  return {
    read,
    start: (request, replace = false) => exclusive(async () => {
      let record = read();
      checkEndpoint(record);
      if (activeRecord(record)) {
        if (!replace) throw new JourneyError("replacement_required");
        record = await cancel(record);
      }
      // A metadata-only handshake prevents creating sessions against the wrong mode.
      await api.inventory();
      return create(request, record);
    }),
    refresh: () => exclusive(async () => {
      const record = read();
      checkEndpoint(record);
      if (!record || !activeRecord(record)) return record;
      if (record.monitoring?.state === "final") return record;
      if (!record.sessionId) throw new JourneyError("uncertain");
      let response;
      try { response = await api.refresh(record.sessionId); }
      catch (error) {
        if (error.status === 404 && error.code === "tracking_session_not_found") {
          await api.inventory();
          return create(record.request, { ...record, status: "stopped" });
        }
        throw error;
      }
      return accept(response, record);
    }),
    stop: () => exclusive(async () => {
      const record = read();
      return activeRecord(record) ? cancel(record) : record;
    }),
  };
}
