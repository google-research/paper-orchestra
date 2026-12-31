// SPDX-License-Identifier: Apache-2.0
const el = (id) => document.getElementById(id);
const token = document.querySelector('meta[name="studio-token"]').content;
const state = { figures: [], run: null, timer: null, preview: null };
const stages = [
  "Planning",
  "Literature review",
  "Writing",
  "Refinement and compilation",
];
const names = {
  running: "Running",
  finished: "Finished",
  failed: "Failed",
  cancelled: "Cancelled",
  interrupted: "Interrupted",
};
const fmt = (n) => Number(n || 0).toLocaleString("en-US");

async function api(path, options = {}) {
  const r = await fetch(path, {
    ...options,
    headers: {
      "X-Studio-Token": token,
      ...(options.body ? { "Content-Type": "application/json" } : {}),
    },
  });
  const body = await r.json();
  if (!r.ok) throw new Error(body.error || "Operation failed.");
  return body;
}
function view(name) {
  for (const v of ["new", "runs", "detail"])
    el(v + "-view").hidden = v !== name;
  el("nav-new").classList.toggle("active", name === "new");
  el("nav-runs").classList.toggle("active", name !== "new");
  el("breadcrumb").textContent = {
    new: "New manuscript",
    runs: "My runs",
    detail: "Track manuscript",
  }[name];
  if (state.timer) {
    clearInterval(state.timer);
    state.timer = null;
  }
  window.scrollTo(0, 0);
}
function clearError() {
  el("form-error").classList.add("hidden");
}
function showError(err) {
  el("form-error").textContent = err.message || String(err);
  el("form-error").classList.remove("hidden");
}
for (const [input, count, file] of [
  ["idea", "idea-count", "idea-file"],
  ["experimental", "exp-count", "exp-file"],
]) {
  el(input).addEventListener(
    "input",
    () => (el(count).textContent = fmt(el(input).value.length) + " characters"),
  );
  el(file).addEventListener("change", async () => {
    const f = el(file).files[0];
    if (!f) return;
    if (f.size > 1000000) {
      showError(new Error("Text file is too large."));
      return;
    }
    el(input).value = await f.text();
    el(input).dispatchEvent(new Event("input"));
    el(file).value = "";
  });
}
function renderFigures() {
  el("figure-list").replaceChildren();
  state.figures.forEach((item, i) => {
    const row = document.createElement("div");
    row.className = "figure-row";
    const desc = document.createElement("div");
    const b = document.createElement("b");
    b.textContent = item.name;
    const small = document.createElement("small");
    small.textContent = (item.file.size / 1024).toFixed(1) + " KB";
    desc.append(b, small);
    const remove = document.createElement("button");
    remove.type = "button";
    remove.className = "remove";
    remove.textContent = "Remove";
    remove.onclick = () => {
      state.figures.splice(i, 1);
      renderFigures();
    };
    const cap = document.createElement("input");
    cap.placeholder = "Caption and relevant figure details";
    cap.value = item.caption;
    cap.required = true;
    cap.maxLength = 2000;
    cap.oninput = () => (item.caption = cap.value);
    row.append(desc, remove, cap);
    el("figure-list").append(row);
  });
}
el("figures").onchange = () => {
  clearError();
  for (const file of el("figures").files) {
    if (
      state.figures.length >= 10 ||
      file.size > 10 * 1024 * 1024 ||
      state.figures.reduce((s, x) => s + x.file.size, 0) + file.size >
        25 * 1024 * 1024
    ) {
      showError("File limit exceeded.");
      break;
    }
    let name = file.name
      .normalize("NFD")
      .replace(/[\u0300-\u036f]/g, "")
      .replace(/[^A-Za-z0-9_.-]/g, "_")
      .replace(/^[^A-Za-z0-9]+/, "figure_");
    if (
      state.figures.some((x) => x.name.toLowerCase() === name.toLowerCase())
    ) {
      showError("Duplicate figure: " + name);
      continue;
    }
    state.figures.push({ name, file, caption: "" });
  }
  el("figures").value = "";
  renderFigures();
};
async function asBase64(file) {
  return await new Promise((resolve, reject) => {
    const r = new FileReader();
    r.onload = () => resolve(r.result.split(",")[1]);
    r.onerror = reject;
    r.readAsDataURL(file);
  });
}
el("research-form").onsubmit = async (e) => {
  e.preventDefault();
  clearError();
  const btn = el("start");
  btn.disabled = true;
  btn.textContent = "Preparing run…";
  try {
    const figures = await Promise.all(
      state.figures.map(async (f) => ({
        name: f.name,
        caption: f.caption,
        data: await asBase64(f.file),
      })),
    );
    const data = {
      title: el("title").value,
      idea: el("idea").value,
      experimental: el("experimental").value,
      template: el("template").value,
      model: el("model").value,
      plotting: el("plotting").value === "true",
      consent: el("consent").checked,
      figures,
    };
    const run = await api("/api/runs", {
      method: "POST",
      body: JSON.stringify(data),
    });
    await openRun(run.id);
  } catch (e) {
    showError(e);
  } finally {
    btn.disabled = false;
    btn.textContent = "Start manuscript →";
  }
};
function goNew() {
  view("new");
}
async function showRuns() {
  view("runs");
  const list = el("run-list");
  list.replaceChildren();
  try {
    const runs = await api("/api/runs");
    el("run-count").textContent = runs.length;
    if (!runs.length) {
      let d = document.createElement("div");
      d.className = "empty";
      d.innerHTML =
        "<span>▤</span><h3>No manuscripts yet</h3><p>Start a run to track agents and results here.</p>";
      list.append(d);
      return;
    }
    for (const run of runs) {
      let row = document.createElement("div");
      row.className = "run-row";
      let left = document.createElement("div");
      let h = document.createElement("h3");
      h.textContent = run.title;
      let p = document.createElement("p");
      p.textContent =
        new Date(run.created).toLocaleString("en-US") +
        " · " +
        run.template.toUpperCase() +
        " · " +
        fmt(run.calls) +
        " calls";
      left.append(h, p);
      let actions = document.createElement("div");
      let badge = document.createElement("span");
      badge.className = "status-chip " + run.status;
      badge.textContent = names[run.status] || run.status;
      let b = document.createElement("button");
      b.className = "secondary";
      b.textContent = "Track →";
      b.onclick = () => openRun(run.id);
      actions.append(badge, b);
      row.append(left, actions);
      list.append(row);
    }
  } catch (e) {
    list.textContent = e.message;
  }
}
function artifactURL(run, kind) {
  return (
    "/api/runs/" +
    run.id +
    "/artifact/" +
    kind +
    "?token=" +
    encodeURIComponent(token)
  );
}
function link(label, href, download) {
  const a = document.createElement("a");
  a.textContent = label;
  a.href = href;
  a.className = "secondary";
  if (download) a.download = "";
  else {
    a.target = "_blank";
    a.rel = "noreferrer";
  }
  return a;
}
function renderRun(run) {
  if (state.run !== run.id) return;
  el("detail-title").textContent = run.title;
  el("detail-subtitle").textContent =
    run.template.toUpperCase() +
    " · " +
    run.model +
    " · " +
    (run.plotting ? "Plotting enabled" : "Provided figures");
  el("detail-status").textContent = names[run.status] || run.status;
  el("detail-status").className = "status-chip " + run.status;
  el("input-tokens").textContent = fmt(run.input_tokens);
  el("output-tokens").textContent = fmt(run.output_tokens);
  el("call-count").textContent = fmt(run.calls);
  el("references").textContent =
    run.references == null ? "—" : fmt(run.references);
  el("detail-steps").replaceChildren();
  stages.forEach((s, i) => {
    const li = document.createElement("li");
    const done = run.stages[i];
    const active = !done && run.active_step === i && run.status === "running";
    li.className = done ? "done" : active ? "active" : "";
    let n = document.createElement("span");
    n.className = "step-no";
    n.textContent = done ? "✓" : String(i + 1).padStart(2, "0");
    let box = document.createElement("div");
    const b = document.createElement("b");
    b.textContent = s;
    const small = document.createElement("small");
    small.textContent = done
      ? "Artifact produced"
      : active
        ? "In progress"
        : "Pending";
    box.append(b, small);
    li.append(n, box);
    el("detail-steps").append(li);
  });
  el("detail-note").textContent =
    run.references == null
      ? "References: waiting for literature search."
      : fmt(run.references) +
        " references identified. Verify relevance and citations before submitting.";
  const log = el("logs");
  let atBottom = log.scrollTop + log.clientHeight >= log.scrollHeight - 30;
  log.textContent = run.logs || "Pending registros do pipeline…";
  if (atBottom) log.scrollTop = log.scrollHeight;
  el("cancel").classList.toggle("hidden", run.status !== "running");
  const preview = run.pdf && run.id + ":" + run.pdf;
  if (preview !== state.preview) {
    state.preview = preview;
    el("preview-buttons").replaceChildren();
    el("pdf").hidden = !preview;
    el("pdf-empty").classList.toggle("hidden", !!preview);
    if (preview) {
      el("pdf").src = artifactURL(run, run.pdf);
      el("preview-buttons").append(
        link("Download PDF ↓", artifactURL(run, run.pdf), true),
      );
      if (run.has_tex && run.pdf === "final")
        el("preview-buttons").append(
          link("LaTeX (.zip) ↓", artifactURL(run, "zip"), true),
          link("main.tex ↓", artifactURL(run, "tex"), true),
        );
    } else el("pdf").removeAttribute("src");
  }
  if (run.status !== "running" && state.timer) {
    clearInterval(state.timer);
    state.timer = null;
  }
}
async function refresh() {
  const id = state.run;
  if (!id) return;
  try {
    const run = await api("/api/runs/" + id);
    renderRun(run);
  } catch (e) {
    el("detail-note").textContent = e.message;
  }
}
async function openRun(id) {
  view("detail");
  state.run = id;
  state.preview = null;
  el("pdf").hidden = true;
  el("pdf").removeAttribute("src");
  el("pdf-empty").classList.remove("hidden");
  el("preview-buttons").replaceChildren();
  await refresh();
  if (el("detail-status").classList.contains("running"))
    state.timer = setInterval(refresh, 2500);
}
el("cancel").onclick = async () => {
  if (!confirm("Cancel this run? Existing artifacts will be preserved."))
    return;
  try {
    await api("/api/runs/" + state.run + "/cancel", { method: "POST" });
    await refresh();
  } catch (e) {
    el("detail-note").textContent = e.message;
  }
};
el("nav-new").onclick = goNew;
el("nav-runs").onclick = showRuns;
el("back-to-runs").onclick = showRuns;
el("new-from-runs").onclick = goNew;
api("/api/runs")
  .then((r) => (el("run-count").textContent = r.length))
  .catch(() => {});
