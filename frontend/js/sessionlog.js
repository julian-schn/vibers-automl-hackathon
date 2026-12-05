// Session log export: the run's events (+ run state) as JSON or XML.

import { downloadBlob } from "./dom.js";

export function exportJson(run, events) {
  const doc = { exported_at: new Date().toISOString(), run, events };
  downloadBlob(new Blob([JSON.stringify(doc, null, 2)], { type: "application/json" }), `${run.id}_session.json`);
}

export function exportXml(run, events) {
  const xml = document.implementation.createDocument(null, "session", null);
  const root = xml.documentElement;
  root.setAttribute("run_id", run.id);
  root.setAttribute("exported_at", new Date().toISOString());
  root.append(toXml(xml, "run", run));
  const evs = xml.createElement("events");
  for (const ev of events) {
    const el = xml.createElement("event");
    for (const k of ["id", "type", "phase", "ts"]) if (ev[k] != null) el.setAttribute(k, String(ev[k]));
    const msg = xml.createElement("message");
    msg.textContent = ev.message;
    el.append(msg);
    if (ev.data && Object.keys(ev.data).length) el.append(toXml(xml, "data", ev.data));
    evs.append(el);
  }
  root.append(evs);
  const text = `<?xml version="1.0" encoding="UTF-8"?>\n${new XMLSerializer().serializeToString(xml)}`;
  downloadBlob(new Blob([text], { type: "application/xml" }), `${run.id}_session.xml`);
}

/** Generic object -> XML element. Keys that are not valid XML names become <item key="...">. */
function toXml(doc, name, value) {
  const el = doc.createElement(validName(name) ? name : "item");
  if (!validName(name)) el.setAttribute("key", name);
  if (Array.isArray(value)) value.forEach((v) => el.append(toXml(doc, "item", v)));
  else if (value && typeof value === "object") {
    for (const [k, v] of Object.entries(value)) el.append(toXml(doc, k, v));
  } else if (value !== null && value !== undefined) el.textContent = String(value);
  return el;
}

function validName(n) {
  return /^[A-Za-z_][\w.-]*$/.test(n) && !/^xml/i.test(n);
}
