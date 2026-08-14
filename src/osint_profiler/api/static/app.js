/*
 * The browser adapter (§57).
 *
 * Same rule as `cli/` and `api/`: this file renders and calls. It decides
 * nothing about an investigation. The gate verdict, the seed normalisation,
 * the masking policy and the deletion guarantee are all computed server-side
 * and displayed here verbatim — if this file ever needs to work out whether
 * seeds are strong enough, the logic has leaked out of the core.
 *
 * Two rules about rendering, both about the same risk.
 *
 * Everything on screen originates from a page someone else wrote. Evidence
 * values, entity names, and error strings all trace back to fetched content,
 * which §39 treats as untrusted. So text reaches the DOM through textContent
 * and elements are built with createElement — never innerHTML, never a
 * template literal holding server data. A stored payload in a subject's bio
 * must render as characters, not execute.
 *
 * And a failed request is never allowed to look like an empty result. An
 * operator who reads "no seeds" when the truth is "the server did not answer"
 * is drawing a conclusion about a person from a network error.
 */

"use strict";

const state = {
  engagementId: null,
  investigationId: null,
};

/* ---------------------------------------------------------------- helpers */

const $ = (id) => document.getElementById(id);

function show(message, kind) {
  const banner = $("banner");
  banner.textContent = message;
  banner.className = "banner " + (kind || "");
  banner.hidden = false;
  if (kind === "ok") {
    setTimeout(() => { banner.hidden = true; }, 4000);
  }
}

function clear(node) {
  while (node.firstChild) node.removeChild(node.firstChild);
}

/**
 * Call the API, raising on anything that is not a success.
 *
 * The server's own `detail` is surfaced when it sends one: those messages are
 * written for an operator ("handle is too short to be distinctive"), and
 * replacing them with a generic failure would discard the useful half.
 */
async function api(path, options) {
  let response;
  try {
    response = await fetch(path, options);
  } catch (cause) {
    throw new Error("Could not reach the server. Is `osint-profiler serve` running?");
  }

  const body = response.status === 204 ? null : await response.json().catch(() => null);

  if (!response.ok) {
    const detail = body && typeof body.detail === "string"
      ? body.detail
      : `Request failed (${response.status})`;
    throw new Error(detail);
  }
  return body;
}

/* ------------------------------------------------------------ engagements */

async function loadEngagements() {
  const select = $("engagement-select");
  const engagements = await api("/engagements");

  clear(select);
  if (engagements.length === 0) {
    const option = document.createElement("option");
    option.textContent = "— none yet —";
    option.value = "";
    select.appendChild(option);
    return;
  }

  for (const engagement of engagements) {
    const option = document.createElement("option");
    option.value = engagement.id;
    // textContent, not innerHTML: the name came from an operator's keyboard
    // but travels through the same path as everything else.
    option.textContent = `${engagement.name} · ${engagement.engagement_type}`;
    select.appendChild(option);
  }

  if (!state.engagementId) state.engagementId = engagements[0].id;
  select.value = state.engagementId;
}

/* ---------------------------------------------------------- investigations */

async function loadInvestigations() {
  const select = $("investigation-select");
  const investigations = await api("/investigations");

  clear(select);

  const blank = document.createElement("option");
  blank.value = "";
  blank.textContent = investigations.length ? "— select —" : "— none yet —";
  select.appendChild(blank);

  for (const investigation of investigations) {
    const option = document.createElement("option");
    option.value = investigation.id;
    option.textContent =
      `${investigation.title} · ${investigation.status} · ${investigation.seed_count} seed(s)`;
    select.appendChild(option);
  }

  select.value = state.investigationId || "";
  $("case-panel").hidden = !state.investigationId;
}

async function openInvestigation(id) {
  state.investigationId = id || null;
  $("case-panel").hidden = !id;
  $("export-output").hidden = true;
  if (!id) return;
  await Promise.all([loadSeeds(), loadGate()]);
}

/* ------------------------------------------------------------------ seeds */

async function loadSeeds() {
  const list = $("seed-list");
  const seeds = await api(`/investigations/${state.investigationId}/seeds`);

  clear(list);

  if (seeds.length === 0) {
    const item = document.createElement("li");
    item.className = "empty";
    item.textContent = "No seeds yet.";
    list.appendChild(item);
    return;
  }

  for (const seed of seeds) {
    const item = document.createElement("li");

    const kind = document.createElement("span");
    kind.className = "kind";
    kind.textContent = seed.seed_type.replace(/_/g, " ");

    const value = document.createElement("span");
    value.textContent = seed.value;

    item.append(kind, value);
    list.appendChild(item);
  }
}

/* ------------------------------------------------------------------- gate */

async function loadGate() {
  const target = $("gate");
  const gate = await api(`/investigations/${state.investigationId}/gate`);

  clear(target);

  const box = document.createElement("div");
  box.className = "gate " + (gate.opens_intelligence_mode ? "open" : "closed");

  const verdict = document.createElement("div");
  verdict.className = "verdict";
  verdict.textContent = gate.opens_intelligence_mode
    ? `Open · ${gate.level} · score ${gate.score}`
    : `Closed · ${gate.level} · score ${gate.score}`;

  // The server's own explanation, shown as written. Paraphrasing it here
  // would put a second opinion on screen that nothing else in the platform
  // agrees with.
  const why = document.createElement("div");
  why.className = "why";
  why.textContent = gate.explanation || "No explanation was returned.";

  box.append(verdict, why);

  if (gate.would_help && gate.would_help.length) {
    const helps = document.createElement("div");
    helps.className = "why";
    helps.textContent =
      "Would help most: " + gate.would_help.join(", ").replace(/_/g, " ");
    box.appendChild(helps);
  }

  target.appendChild(box);
}

/* ----------------------------------------------------------------- export */

async function loadExport() {
  const output = $("export-output");
  const document_ = await api(`/investigations/${state.investigationId}/export`);

  output.textContent = JSON.stringify(document_, null, 2);
  output.hidden = false;
}

/* ---------------------------------------------------------------- privacy */

async function showDisclosures() {
  const body = $("disclosures-body");
  clear(body);

  const report = await api("/privacy/disclosures");

  const summary = document.createElement("p");
  summary.textContent = report.summary;
  body.appendChild(summary);

  if (report.disclosures.length) {
    const table = document.createElement("table");
    const head = document.createElement("tr");
    for (const heading of ["Destination", "Via", "Sees"]) {
      const cell = document.createElement("th");
      cell.textContent = heading;
      head.appendChild(cell);
    }
    table.appendChild(head);

    for (const item of report.disclosures) {
      const row = document.createElement("tr");
      for (const value of [
        item.destination.replace(/_/g, " "),
        item.via || "—",
        item.what,
      ]) {
        const cell = document.createElement("td");
        cell.textContent = value;
        row.appendChild(cell);
      }
      table.appendChild(row);
    }
    body.appendChild(table);
  }

  const caveat = document.createElement("p");
  caveat.className = "caveat";
  caveat.textContent = report.caveat;
  body.appendChild(caveat);

  $("disclosures-dialog").showModal();
}

async function refreshPrivacyBadge() {
  const badge = $("privacy-badge");
  try {
    const report = await api("/privacy/disclosures");
    badge.textContent = report.mode_is_contradicted
      ? `${report.privacy_mode} — not enforced`
      : report.privacy_mode;
    badge.className = "badge" + (report.mode_is_contradicted ? " warn" : "");
    badge.hidden = false;
  } catch (error) {
    // A badge that cannot be computed stays hidden. Showing a stale or
    // guessed privacy mode is worse than showing none.
    badge.hidden = true;
  }
}

/* ---------------------------------------------------------------- deleting */

async function confirmDelete() {
  const dialog = $("delete-dialog");
  const seeds = await api(`/investigations/${state.investigationId}/seeds`);

  $("delete-summary").textContent =
    `This removes the investigation and everything hanging off it, including ` +
    `${seeds.length} seed(s), its evidence, entities and relations.`;
  $("delete-purge").checked = false;

  dialog.returnValue = "cancel";
  dialog.showModal();

  dialog.addEventListener("close", async () => {
    if (dialog.returnValue !== "confirm") return;
    const purge = $("delete-purge").checked;
    try {
      const result = await api(
        `/investigations/${state.investigationId}?purge=${purge}`,
        { method: "DELETE" }
      );
      // The server reports which guarantee it actually provided; that
      // sentence is shown rather than a cheerful one of our own.
      show(result.detail, "ok");
      state.investigationId = null;
      await loadInvestigations();
      $("case-panel").hidden = true;
    } catch (error) {
      show(error.message, "error");
    }
  }, { once: true });
}

/* ------------------------------------------------------------------ wiring */

function guard(handler) {
  return async (event) => {
    if (event) event.preventDefault();
    try {
      await handler(event);
    } catch (error) {
      show(error.message, "error");
    }
  };
}

$("engagement-form").addEventListener("submit", guard(async () => {
  const created = await api("/engagements", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      name: $("engagement-name").value,
      engagement_type: $("engagement-type").value,
    }),
  });
  state.engagementId = created.id;
  $("engagement-name").value = "";
  await loadEngagements();
  show(`Created engagement ${created.name}`, "ok");
}));

$("engagement-select").addEventListener("change", (event) => {
  state.engagementId = event.target.value || null;
});

$("investigation-form").addEventListener("submit", guard(async () => {
  if (!state.engagementId) {
    throw new Error("Create or select an engagement first.");
  }
  const created = await api("/investigations", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      engagement_id: state.engagementId,
      title: $("investigation-title").value,
      depth: $("investigation-depth").value,
    }),
  });
  $("investigation-title").value = "";
  await loadInvestigations();
  await openInvestigation(created.id);
  $("investigation-select").value = created.id;
  show(`Created investigation ${created.title}`, "ok");
}));

$("investigation-select").addEventListener(
  "change",
  guard((event) => openInvestigation(event.target.value))
);

$("seed-form").addEventListener("submit", guard(async () => {
  const created = await api(`/investigations/${state.investigationId}/seeds`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      seed_type: $("seed-type").value,
      value: $("seed-value").value,
    }),
  });
  $("seed-value").value = "";
  await Promise.all([loadSeeds(), loadGate(), loadInvestigations()]);
  $("investigation-select").value = state.investigationId;

  // The core normalises as well as validates, so what was stored may differ
  // from what was typed. Saying so avoids an operator concluding their input
  // was ignored.
  show(`Added ${created.seed_type.replace(/_/g, " ")}: ${created.value}`, "ok");
}));

$("export-button").addEventListener("click", guard(loadExport));
$("delete-button").addEventListener("click", guard(confirmDelete));
$("disclosures-button").addEventListener("click", guard(showDisclosures));

guard(async () => {
  await refreshPrivacyBadge();
  await loadEngagements();
  await loadInvestigations();
})();
