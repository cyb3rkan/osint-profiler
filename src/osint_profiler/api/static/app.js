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
  clear($("agent-leads"));
  clear($("agent-runs"));
  if (!id) return;
  await Promise.all([loadSeeds(), loadGate(), loadAgent()]);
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

/* ------------------------------------------------------------------ agent */

/** An element holding text. The only way agent output reaches the page. */
function el(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}

const words = (value) => value.replace(/_/g, " ");
const dollars = (value) => `$${value.toFixed(4)}`;

function evidenceList(items) {
  const list = el("ul", "cites");
  for (const item of items) {
    const row = el("li");
    row.append(el("code", "", item.id), el("span", "", item.value || "no longer held"));
    list.appendChild(row);
  }
  return list;
}

async function loadAgent() {
  const id = state.investigationId;
  const session = await api(`/investigations/${id}/agent`);
  // The operator may have opened another case while this was in flight.
  if (id === state.investigationId) renderAgent(session);
}

function renderAgent(session) {
  const leads = $("agent-leads");
  const runs = $("agent-runs");
  clear(leads);
  clear(runs);
  if (!session) return;

  if (session.status === "paused") leads.appendChild(leadsForm(session));
  // Newest first: it is the one just asked for.
  session.runs.forEach((run, index) => {
    const box = el("details", "run");
    box.open = index === session.runs.length - 1;
    fillRun(box, run, index + 1);
    runs.prepend(box);
  });
}

function leadsForm(session) {
  const form = el("form", "leads");
  const pending = session.leads.filter((lead) => lead.status === "pending");

  form.appendChild(el("h3", "", `Paused · ${pending.length} lead(s) awaiting you`));
  if (pending.length) {
    form.appendChild(el("p", "note",
      "Nothing about these was fetched. Approving one allows that single lookup. " +
      "It does not make it a seed, or say it is the subject's."));
  }

  for (const lead of pending) {
    const row = el("div", "lead");
    const label = el("label", "checkbox");
    const box = el("input");
    box.type = "checkbox";
    box.name = "lead";
    box.value = lead.id;
    box.disabled = !lead.grants;
    const title = el("span");
    title.append(
      el("strong", "", `${words(lead.kind)} ${lead.target}`),
      el("br"),
      lead.grants
        ? `Approve: allows reading ${lead.grants}`
        : "Cannot be approved: no agent tool can look this up yet"
    );
    label.append(box, title);

    const reject = el("button", "danger", "Reject");
    reject.type = "button";
    reject.addEventListener("click", guard(() => agentCall(
      (path) => api(`${path}/leads/${encodeURIComponent(lead.id)}/reject`, { method: "POST" })
    )));

    row.append(label, reject, el("p", "why", lead.origin));
    row.append(lead.evidence.length
      ? evidenceList(lead.evidence)
      : el("p", "why", "Cited no evidence."));
    form.appendChild(row);
  }

  const resume = el("button", "", "Resume with approved leads");
  resume.type = "submit";
  const update = () => {
    const approved = form.querySelectorAll("input[name=lead]:checked").length;
    resume.textContent = approved
      ? `Approve ${approved} and resume`
      : "Resume without approving any";
  };
  update();
  form.addEventListener("change", update);
  form.addEventListener("submit", guard(async () => {
    const checked = form.querySelectorAll("input[name=lead]:checked");
    const approve = Array.from(checked, (input) => input.value);
    await agentCall((path) => api(`${path}/resume`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ approve }),
    }));
  }));
  form.appendChild(resume);
  return form;
}

function fillRun(box, run, number) {
  box.appendChild(el("summary", "",
    `Run ${number} · ${run.provider} · ${words(run.stop)} · ` +
    `ended in ${words(run.ended_in)} · ${dollars(run.cost)} of $${run.max_cost.toFixed(2)}`));
  if (run.error) box.appendChild(el("p", "problem", run.error));
  for (const note of run.notes) box.appendChild(el("p", "note", note));

  box.appendChild(el("h3", "", `Findings (${run.findings.length})`));
  for (const finding of run.findings) {
    box.appendChild(el("p", "claim", `${finding.claim} (${finding.confidence.toFixed(2)})`));
    box.appendChild(evidenceList(finding.evidence));
  }
  for (const reason of run.rejected) box.appendChild(el("p", "problem", `Refused: ${reason}`));
  if (run.critic) box.appendChild(el("p", "note", `Critic: ${run.critic}`));
  for (const critique of run.critiques) box.appendChild(el("p", "problem", critique));
  if (run.summary) box.appendChild(el("p", "note", `The model's summary: ${run.summary}`));

  box.appendChild(el("h3", "", "Trace"));
  for (const round of run.rounds) {
    box.appendChild(el("p", "round",
      `Round ${round.index} · ${round.evidence_added} new evidence · ` +
      `${round.fetches} fetch(es) · ${round.tokens} tokens · ${dollars(round.cost)}`));
    if (round.reasoning) box.appendChild(el("p", "why", round.reasoning));
    const list = el("ul", "cites");
    for (const action of round.actions) {
      const row = el("li");
      row.append(
        el("code", "", action.tool),
        // `conclude` carries the findings, which are shown above.
        el("span", "", action.tool === "conclude"
          ? words(action.outcome)
          : `${action.arguments} → ${words(action.outcome)} · why: ${action.why}`)
      );
      list.appendChild(row);
    }
    box.appendChild(list);
  }
}

/** Make one agent request with every agent control held until it answers. */
async function agentCall(request) {
  const id = state.investigationId;
  const controls = document.querySelectorAll(
    "#agent-form button, #agent-leads button, #agent-leads input");
  const before = Array.from(controls, (control) => control.disabled);
  controls.forEach((control) => { control.disabled = true; });
  $("agent-progress").hidden = false;
  try {
    const session = await request(`/investigations/${id}/agent`);
    if (id === state.investigationId) renderAgent(session);
    await loadInvestigations();
    // An earlier refusal would otherwise still be on screen above this answer.
    show("Agent mode answered.", "ok");
  } finally {
    controls.forEach((control, index) => { control.disabled = before[index]; });
    $("agent-progress").hidden = true;
  }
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

$("agent-form").addEventListener("submit", guard(async () => {
  const cost = $("agent-cost").value;
  await agentCall((path) => api(path, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      provider: $("agent-provider").value,
      max_rounds: Number($("agent-rounds").value),
      max_cost: cost ? Number(cost) : null,
    }),
  }));
}));

$("export-button").addEventListener("click", guard(loadExport));
$("delete-button").addEventListener("click", guard(confirmDelete));
$("disclosures-button").addEventListener("click", guard(showDisclosures));

guard(async () => {
  await refreshPrivacyBadge();
  await loadEngagements();
  await loadInvestigations();
})();
