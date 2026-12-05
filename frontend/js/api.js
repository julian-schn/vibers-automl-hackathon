// Thin wrapper around the backend API (same origin; see docs/api/README.md).

import { getLang } from "./i18n.js";

export class ApiError extends Error {
  constructor(status, detail) {
    super(typeof detail === "string" ? detail : JSON.stringify(detail));
    this.status = status;
  }
}

async function request(method, path, body, { raw = false } = {}) {
  const opts = { method, headers: {} };
  if (body instanceof FormData) opts.body = body;
  else if (body !== undefined) {
    opts.headers["Content-Type"] = "application/json";
    opts.body = JSON.stringify(body);
  }
  const res = await fetch(path, opts);
  if (!res.ok) {
    let detail = res.statusText;
    try { detail = (await res.json()).detail ?? detail; } catch { /* not json */ }
    throw new ApiError(res.status, detail);
  }
  if (raw) return res;
  return res.status === 204 ? null : res.json();
}

/** GET that returns null instead of throwing when an artifact is not produced yet (404/409). */
async function optional(path) {
  try { return await request("GET", path); }
  catch (e) { if (e.status === 404 || e.status === 409) return null; throw e; }
}

function upload(path, file) {
  const fd = new FormData();
  fd.append("file", file);
  return request("POST", path, fd);
}

export const api = {
  health: () => request("GET", "/health"),
  agents: () => request("GET", "/agents"),

  datasets: () => request("GET", "/datasets"),
  dataset: (id) => request("GET", `/datasets/${id}`),
  uploadDataset: (file) => upload("/datasets", file),

  runs: () => request("GET", "/runs"),
  run: (id) => request("GET", `/runs/${id}`),
  createRun: (body) => request("POST", "/runs", body),
  events: (id, after = 0) => request("GET", `/runs/${id}/events/log?after=${after}`),
  eventStreamUrl: (id, after = 0) => `/runs/${id}/events?after=${after}`,
  taskSpec: (id) => optional(`/runs/${id}/task-spec`),
  putTaskSpec: (id, spec) => request("PUT", `/runs/${id}/task-spec`, spec),
  decideGate: (id, gate, approved, comment) =>
    request("POST", `/runs/${id}/gates/${gate}/approve`, { approved, comment: comment || null }),
  profile: (id) => optional(`/runs/${id}/profile`),
  experiments: (id) => request("GET", `/runs/${id}/experiments`),
  evaluation: (id) => optional(`/runs/${id}/evaluation`),
  decision: (id) => optional(`/runs/${id}/decision`),
  runSummary: (id) => request("POST", `/runs/${id}/summary?lang=${getLang()}`),
  submissionPreview: (id) => optional(`/runs/${id}/submission/preview`),
  submissionUrl: (id) => `/runs/${id}/submission`,

  modelCardUrl: (id) => `/runs/${id}/model-card`,
  projectUrl: (id) => `/runs/${id}/project`,
  /** Model card text, or null while it is not produced yet. */
  modelCard: async (id) => {
    try { return await (await request("GET", `/runs/${id}/model-card`, undefined, { raw: true })).text(); }
    catch (e) { if (e.status === 404 || e.status === 409) return null; throw e; }
  },

  model: (id) => optional(`/models/${id}`),
  predict: (id, body) => request("POST", `/models/${id}/predict`, { ...body, lang: getLang() }),
  predictBatch: async (id, file) => {
    const fd = new FormData();
    fd.append("file", file);
    const res = await request("POST", `/models/${id}/predict/batch?lang=${getLang()}`, fd, { raw: true });
    return res.blob();
  },
};
