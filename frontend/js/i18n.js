// UI localization: t(key, vars) looks up the current language, falls back to English, then the key.
// Add a string: put the key in locales/en.js AND locales/de.js (tests/test_i18n.py checks parity).

import en from "./locales/en.js";
import de from "./locales/de.js";

const LOCALES = { en, de };
const listeners = [];

function initialLang() {
  const stored = localStorage.getItem("lang");
  if (Object.hasOwn(LOCALES, stored ?? "")) return stored;
  return (navigator.language || "").toLowerCase().startsWith("de") ? "de" : "en";
}

let lang = initialLang();

export function getLang() { return lang; }

/** Translate `key`; `{name}` placeholders are filled from `vars`. */
export function t(key, vars = {}) {
  const text = LOCALES[lang][key] ?? en[key] ?? key;
  return text.replace(/\{(\w+)\}/g, (m, name) => (name in vars ? String(vars[name]) : m));
}

/** Translate static markup: data-i18n -> textContent, data-i18n-aria -> aria-label. */
export function translateStatic(root = document) {
  document.documentElement.lang = lang;
  for (const el of root.querySelectorAll("[data-i18n]")) el.textContent = t(el.dataset.i18n);
  for (const el of root.querySelectorAll("[data-i18n-aria]")) el.setAttribute("aria-label", t(el.dataset.i18nAria));
}

/** Called after a language switch (app.js re-renders the current route). */
export function onLangChange(fn) { listeners.push(fn); }

export function setLang(next) {
  if (!Object.hasOwn(LOCALES, next) || next === lang) return;
  lang = next;
  localStorage.setItem("lang", next);
  translateStatic();
  for (const fn of listeners) fn(next);
}
