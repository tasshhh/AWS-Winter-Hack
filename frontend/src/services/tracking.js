import { definitiveRejection, JourneyError, modeFamily, passengerAssessment } from "./backend.js";

export const TRACKING_KEY = "fog-mode.backend.tracking.v1";
export const activeRecord = record => ["active", "paused", "creating", "uncertain", "stopping", "conflict"].includes(record?.status);

export function createTracker({ api, config, storage, locks, now = Date.now,
  newKey = () => globalThis.crypto.randomUUID(), wait = ms => new Promise(resolve => setTimeout(resolve, ms)) }) {
  function read() {
    let record;
    try { record = JSON.parse(storage.getItem(TRACKING_KEY)); }
    catch { throw new JourneyError("saved"); }
    if (!record) return null;
    if (!record.request || !["active", "paused", "creating", "uncertain", "stopping", "conflict",
      "stopped", "completed", "limit_reached"].includes(record.status) ||
        (record.idempotencyKey != null && !/^[A-Za-z0-9_-]{16,128}$/.test(record.idempotencyKey))) {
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
    if (record.status === "conflict") throw new JourneyError("idempotency_key_conflict");
    record = write({ ...record, stopRequested: true });
    if (!record.sessionId) {
      record = await recover(record);
      if (!activeRecord(record)) return record;
    }
    // An interrupted DELETE must be retried as a stop, never as a missing-session restart.
    record = write({ ...record, status: "stopping" });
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
  async function recover(record, initialAttempt = false) {
    if (record.status === "conflict") throw new JourneyError("idempotency_key_conflict");
    // A legacy ambiguous POST cannot retroactively be made idempotent.
    if (!record.idempotencyKey) throw new JourneyError("uncertain");
    for (let attempt = 0; attempt < 3; attempt++) {
      let response;
      try { response = await api.create(record.request, record.idempotencyKey); }
      catch (error) {
        if (definitiveRejection(error)) {
          // A rejected first POST creates no session. A retry after a lost
          // response may instead be reassessing an existing unknown session.
          if (initialAttempt && attempt === 0 && !record.sessionId) {
            try { storage.removeItem(TRACKING_KEY); } catch { throw new JourneyError("storage"); }
          } else write({ ...record, status: record.sessionId ? "paused" : "uncertain" });
          throw error;
        }
        if (error.code === "tracking_stopped") return write({ ...record, status: "stopped" });
        if (error.code === "idempotency_key_conflict") {
          write({ ...record, status: "conflict" });
          throw error;
        }
        write({ ...record, status: "uncertain" });
        if (error.code === "request_in_progress" && attempt < 2) {
          await wait((attempt + 1) * 1000);
          continue;
        }
        throw error.code === "unavailable" ? new JourneyError("retry_tracking") : error;
      }
      return accept(response, record);
    }
  }
  async function create(request) {
    const record = write({ apiBase: config.apiBase, request: structuredClone(request), status: "creating",
      idempotencyKey: newKey(), sessionId: null, assessment: null, startedAt: now() });
    return recover(record, true);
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
      return create(request);
    }),
    refresh: () => exclusive(async () => {
      const record = read();
      checkEndpoint(record);
      if (!record || !activeRecord(record)) return record;
      if (record.monitoring?.state === "final") return record;
      if (record.status === "conflict") throw new JourneyError("idempotency_key_conflict");
      if (record.status === "stopping" || record.stopRequested) return cancel(record);
      if (!record.sessionId) return recover(record);
      let response;
      try { response = await api.refresh(record.sessionId); }
      catch (error) {
        if (definitiveRejection(error)) write({ ...record, status: "paused" });
        if (error.status === 404 && error.code === "tracking_session_not_found") {
          await api.inventory();
          // The same key can distinguish an externally stopped/final journey from expiry.
          return record.idempotencyKey ? recover(record) : create(record.request);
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
