// BiteSense web app. No build step and no libraries: the API in api/main.py serves these files.

const $ = id => document.getElementById(id);
const METHODS = {
  hybrid: { name: "Nutrition table", about: "The AI finds the dishes. The numbers come from Indian food tables." },
  vlm: { name: "AI only", about: "The AI finds the dishes and also guesses the numbers." },
  conventional: { name: "Our trained model", about: "A model trained on Indian plates finds the dishes. The numbers come from Indian food tables." },
};
const COLOURS = {
  rice: "#f3ebd3", bread: "#d9a866", dal: "#e9a400", vegetable: "#6fa65b", paneer: "#f3c98b", non_veg: "#a8452f",
  legume: "#8f4f2e", fruit: "#e4577c", side: "#c9d46a", snack: "#d98e32", south_indian: "#f1dda8", sweet: "#d58bb6", other: "#b8c2c8",
};
const DARK = new Set(["non_veg", "legume"]);
const NUTRIENTS = [["protein_g", "Protein", "g"], ["carbs_g", "Carbs", "g"], ["fat_g", "Fat", "g"], ["sodium_mg", "Sodium", "mg"]];

const store = {
  get(key, fallback) { try { return JSON.parse(localStorage.getItem(key)) ?? fallback; } catch { return fallback; } },
  set(key, value) { try { localStorage.setItem(key, JSON.stringify(value)); return true; } catch { return false; } },
};

let dishes = [];                 // [{id, name, aliases}]
let ready = { hybrid: true };    // which methods this server can run
let scan = null;                 // {file, url, thumb, method, results: {method: analysis}, advice, saved}
let day = dateKey(new Date());   // the day open in the log
let run = 0;                     // the latest request; answers to older ones are ignored

// ---------- helpers ----------

function h(tag, props = {}, ...children) {
  const el = document.createElement(tag);
  for (const [k, v] of Object.entries(props)) {
    if (k.startsWith("on")) el.addEventListener(k.slice(2), v);
    else if (k in el) el[k] = v;
    else el.setAttribute(k, v);
  }
  el.append(...children.filter(c => c !== null && c !== undefined && c !== false));
  return el;
}
const round = n => Math.round(n).toLocaleString("en-IN");
const range = ([low, high]) => `${round(low)} to ${round(high)}`;
function dateKey(d) { return `${d.getFullYear()}-${String(d.getMonth() + 1).padStart(2, "0")}-${String(d.getDate()).padStart(2, "0")}`; }

async function api(path, body) {
  const options = body instanceof FormData ? { method: "POST", body }
    : body ? { method: "POST", body: JSON.stringify(body), headers: { "Content-Type": "application/json" } } : {};
  let response;
  try { response = await fetch(`api/${path}`, options); }
  catch { throw new Error("BiteSense could not be reached. Check your internet connection and try again."); }
  const data = await response.json().catch(() => null);
  if (response.ok) return data;
  throw new Error(typeof data?.detail === "string" ? data.detail : "Something in this request was not accepted. Check what you entered.");
}

async function shrink(file, side, quality = 0.9) {
  const image = await createImageBitmap(file, { imageOrientation: "from-image" });
  const scale = Math.min(1, side / Math.max(image.width, image.height));
  const canvas = h("canvas", { width: Math.round(image.width * scale), height: Math.round(image.height * scale) });
  canvas.getContext("2d").drawImage(image, 0, 0, canvas.width, canvas.height);
  image.close();
  return { blob: await new Promise(done => canvas.toBlob(done, "image/jpeg", quality)), url: () => canvas.toDataURL("image/jpeg", 0.75) };
}

// ---------- scan ----------

async function start(file) {
  if (!file) return;
  if (scan) URL.revokeObjectURL(scan.url);
  const mine = scan = { file, url: "", thumb: "", method: "hybrid", results: {}, advice: null, saved: false };
  try {
    mine.file = (await shrink(file, 1600)).blob;
    mine.thumb = (await shrink(file, 200)).url();
  } catch { /* a type this browser cannot open: send it as it is, the server decides */ }
  if (scan !== mine) return;
  mine.url = URL.createObjectURL(mine.file);
  $("photo").src = mine.url;
  $("drop").hidden = true;
  $("under").hidden = false;
  $("privacy").hidden = true;
  document.querySelector(".scan").classList.add("has-photo");
  showPlate("photo");
  analyse("hybrid");
}

function reset() {
  run++;
  if (scan) URL.revokeObjectURL(scan.url);
  scan = null;
  $("file").value = "";
  $("drop").hidden = false;
  $("privacy").hidden = false;
  $("under").hidden = $("photo").hidden = true;
  $("bowls").toggleAttribute("hidden", true);
  $("plate").classList.remove("busy");
  document.querySelector(".scan").classList.remove("has-photo");
  $("findings").replaceChildren();
  $("file").focus();
}

function showPlate(what) {
  const bowls = what === "bowls";
  $("photo").hidden = bowls;
  $("bowls").toggleAttribute("hidden", !bowls); // SVG elements have no hidden property
  $("show-photo").setAttribute("aria-pressed", !bowls);
  $("show-bowls").setAttribute("aria-pressed", bowls);
}

async function analyse(method) {
  const mine = ++run;
  scan.method = method;
  scan.advice = null;
  if (scan.results[method]) return render();
  $("plate").classList.add("busy");
  $("show-bowls").disabled = true;
  showPlate("photo");
  const slow = h("p", { hidden: true }, "Still working. The free AI service is sometimes busy, so this can take a minute.");
  $("findings").replaceChildren(h("h1", {}, "Reading your plate"),
    h("p", { className: "lead" }, "Finding each dish and judging its weight. This usually takes 5 to 15 seconds."), slow);
  const timer = setTimeout(() => { slow.hidden = false; }, 18000);
  try {
    const form = new FormData();
    form.append("photo", scan.file, "meal.jpg");
    form.append("pipeline", method);
    const analysis = await api("analyze", form);
    if (mine !== run) return;
    scan.results[method] = analysis;
    render();
    if (analysis.result.items.length) showPlate("bowls");
  } catch (error) {
    if (mine !== run) return;
    const others = Object.keys(scan.results);
    $("findings").replaceChildren(h("div", { className: "error" }, h("h2", {}, "This photo was not analysed"), h("p", {}, error.message),
      h("button", { type: "button", className: "button", onclick: () => analyse(method) }, "Try again"),
      others.length > 0 && h("button", { type: "button", className: "quiet", onclick: () => analyse(others[0]) }, `Back to ${METHODS[others[0]].name}`)));
  } finally {
    clearTimeout(timer);
    if (mine === run) $("plate").classList.remove("busy");
  }
}

function render(message = "") {
  const analysis = scan.results[scan.method], { result, view } = analysis;
  $("show-bowls").disabled = !result.items.length;
  drawBowls(result.items, view);
  if (!result.items.length) {
    showPlate("photo");
    $("findings").replaceChildren(h("h1", {}, "No food found"),
      h("p", {}, "Try a photo taken from above in good light, with the whole plate in view. You can also add the dishes yourself."),
      h("div", { className: "dishes" }, addDish()));
    return;
  }
  const [low, high] = analysis.kcal_range;
  const advice = h("section", {});
  $("findings").replaceChildren(
    h("div", { className: "total" },
      h("p", { className: "lead" }, h("b", {}, `${round(result.totals.kcal)} kcal`),
        high > low ? `Likely between ${round(low)} and ${round(high)} kcal. A photo cannot show weight exactly.` : "From the weights you entered.")),
    methods(),
    macros(result.totals, scan.advice?.meal, "one meal"),
    h("section", {}, h("h2", {}, `${result.items.length} ${result.items.length === 1 ? "dish" : "dishes"} on this plate`),
      h("p", { className: "fine" }, "Check the names: about one in three was wrong on our test plates. Open a dish to correct its name or weight."),
      h("ul", { className: "dishes" }, ...result.items.map((item, i) => h("li", {}, dishRow(item, view[i], i))), h("li", {}, addDish()))),
    advice,
    h("div", { className: "actions" },
      h("button", { type: "button", className: "button", disabled: scan.saved, onclick: saveMeal }, scan.saved ? "Saved to daily log" : "Save to daily log"),
      h("p", { className: "message", role: "status" }, message)));
  renderAdvice(advice, result);
}

function methods() {
  const others = Object.entries(scan.results).filter(([m]) => m !== scan.method);
  return h("fieldset", { className: "methods" }, h("legend", {}, "Where the numbers come from"),
    h("div", {}, ...Object.entries(METHODS).map(([id, m]) => h("label", {},
      h("input", { type: "radio", name: "method", checked: id === scan.method, disabled: !ready[id], onchange: () => analyse(id) }),
      m.name, !ready[id] && " (not ready yet)"))),
    h("p", { className: "fine" }, METHODS[scan.method].about,
      ...others.map(([m, a]) => ` ${METHODS[m].name} gives ${round(a.result.totals.kcal)} kcal for this photo.`)));
}

function macros(totals, target, per) {
  return h("dl", { className: "macros" }, ...NUTRIENTS.filter(([k]) => totals[k] !== null && totals[k] !== undefined).map(([k, name, unit]) => {
    const goal = target?.[k], share = goal ? totals[k] / goal : 0;
    const fill = h("i", { className: share > 1.15 && k !== "protein_g" ? "over" : "" });
    fill.style.width = `${Math.min(100, share * 100)}%`;
    return h("div", {}, h("dt", {}, name), h("dd", {}, h("b", {}, `${round(totals[k])} ${unit}`),
      goal && h("div", { className: "bar" }, fill), goal && h("small", {}, `${round(goal)} ${unit} for ${per}`)));
  }));
}

function dishRow(item, view, index) {
  const dot = h("span", { className: "dot" });
  dot.style.background = COLOURS[view.category] ?? COLOURS.other;
  const [low, high] = item.grams_range ?? [item.grams, item.grams];
  const unsure = item.confidence !== null && item.confidence < 0.6;
  const n = item.nutrients;
  return h("details", { id: `dish-${index}`, ontoggle: e => $("bowls").querySelector(`[data-i="${index}"]`)?.classList.toggle("on", e.target.open) },
    h("summary", {}, dot, h("span", { className: "name" }, view.name), h("span", { className: "kcal" }, `${round(n.kcal)} kcal`),
      h("span", { className: "weight" }, `${round(item.grams)} g`, high > low ? `, likely ${range([low, high])} g` : ", your weight", unsure && ". The AI is not sure about this dish.")),
    h("div", { className: "more" },
      h("p", {}, `Protein ${n.protein_g} g, carbs ${n.carbs_g} g, fat ${n.fat_g} g`, n.sodium_mg !== null && `, sodium ${round(n.sodium_mg)} mg`),
      h("p", { className: "fine" }, `Source: ${item.source}`),
      dishForm(view.name, item.grams, "Save change", (dish, grams) =>
        change({ index, dish: dish === item.dish ? null : dish, grams: grams === Math.round(item.grams) ? null : grams }), view.name, item.dish),
      h("button", { type: "button", className: "quiet", style: "justify-self:start", onclick: () => change({ index, grams: 0 }) }, "Remove from plate")));
}

function addDish() {
  return h("details", {}, h("summary", {}, h("span", {}), h("span", { className: "name" }, "Add a dish it missed")),
    h("div", { className: "add" }, dishForm("", "", "Add dish", (dish, grams) => change({ dish, grams }))));
}

function dishForm(name, grams, label, save, knownName, knownId) {
  const dish = h("input", { name: "dish", value: name, required: true, autocomplete: "off" });
  dish.setAttribute("list", "dish-names");
  const problem = h("p", { className: "message", role: "status" });
  return h("form", {
    onsubmit: async e => {
      e.preventDefault();
      const typed = dish.value.trim().toLowerCase();
      const id = knownName && typed === knownName.toLowerCase() ? knownId
        : dishes.find(d => d.name.toLowerCase() === typed || d.aliases.toLowerCase().split(", ").includes(typed))?.id;
      if (!id) { problem.textContent = "Choose a dish from the list. We only have numbers for those."; return; }
      try { await save(id, Number(e.target.elements.grams.value)); } catch (error) { problem.textContent = error.message; }
    },
  }, h("label", {}, "Dish", dish),
  h("label", {}, "Weight in grams", h("input", { name: "grams", type: "number", min: 1, max: 3000, required: true, value: grams === "" ? "" : Math.round(grams), inputMode: "numeric" })),
  h("button", { className: "button small" }, label), problem);
}

async function change(edit) {
  const mine = scan, method = scan.method;
  if (edit.index !== undefined && !edit.dish && edit.grams === null) return;
  const analysis = await api("edit", { result: mine.results[method].result, ...edit });
  if (scan !== mine) return;
  mine.results[method] = analysis;
  mine.saved = false;
  mine.advice = null;
  if (scan.method === method) render("Plate updated.");
}

async function renderAdvice(box, result) {
  const profile = store.get("profile"), mine = scan;
  if (!profile) {
    box.replaceChildren(h("div", { className: "advice" }, h("h2", {}, "Is this the right amount for you?"),
      h("p", {}, "Add your age, weight and goal to compare this meal with what you need."), h("p", {}, h("a", { href: "#profile" }, "Add your profile"))));
    return;
  }
  try {
    const advice = await api("advice", { result, profile });
    if (scan !== mine || !box.isConnected) return;
    mine.advice = advice;
    const old = document.querySelector("#findings .macros");
    old?.replaceWith(macros(result.totals, advice.meal, "one meal"));
    const text = h("p", {}, advice.text), words = { low: "low", ok: "fine", high: "high" };
    const simpler = h("button", {
      type: "button", className: "quiet", style: "justify-self:start",
      onclick: async () => {
        simpler.disabled = true; simpler.textContent = "Rewriting";
        try { text.textContent = (await api("advice", { result, profile, simple_words: true })).text; simpler.remove(); }
        catch (error) { simpler.disabled = false; simpler.textContent = "Say it more simply"; text.after(h("p", { className: "message" }, error.message)); }
      },
    }, "Say it more simply");
    box.replaceChildren(h("div", { className: "advice" }, h("h2", {}, "For you"),
      h("ul", { className: "marks" }, ...advice.flags.map(f => h("li", { className: f.level === "ok" ? "ok" : "off" },
        `${f.nutrient[0].toUpperCase()}${f.nutrient.slice(1)} ${words[f.level]}`))),
      text, advice.flags.length > 0 && ready.vlm && simpler));
  } catch (error) { box.replaceChildren(h("p", { className: "message" }, `No advice this time. ${error.message}`)); }
}

// ---------- the calorie plate: one bowl per dish, its area is the dish's calories ----------

function pack(values) {
  const placed = [], order = values.map((v, i) => [Math.sqrt(Math.max(v, 0)), i]).sort((a, b) => b[0] - a[0]);
  for (const [r, i] of order) {
    const gap = 0.6;
    for (let t = 0; ; t += 0.15) { // walk outwards on a spiral to the first free spot
      const x = 0.12 * t * Math.cos(t), y = 0.12 * t * Math.sin(t);
      if (placed.every(p => Math.hypot(p.x - x, p.y - y) >= p.r + r + gap)) { placed.push({ x, y, r, i }); break; }
    }
  }
  let cx = 0, cy = 0; // centre of the smallest circle around them, by moving towards the furthest bowl
  const reach = p => Math.hypot(p.x - cx, p.y - cy) + p.r;
  for (let step = 0.1; step > 0.0005; step *= 0.98) {
    const far = placed.reduce((a, b) => reach(b) > reach(a) ? b : a);
    cx += (far.x - cx) * step; cy += (far.y - cy) * step;
  }
  const scale = 180 / Math.max(...placed.map(reach));
  return placed.map(p => ({ i: p.i, x: 200 + (p.x - cx) * scale, y: 200 + (p.y - cy) * scale, r: p.r * scale }));
}

function drawBowls(items, view) {
  const svg = $("bowls"), make = (tag, attrs, text) => {
    const el = document.createElementNS("http://www.w3.org/2000/svg", tag);
    for (const [k, v] of Object.entries(attrs)) el.setAttribute(k, v);
    if (text) el.textContent = text;
    return el;
  };
  svg.replaceChildren();
  if (!items.length) return;
  svg.setAttribute("aria-label", "Calories by dish: " + items.map((it, i) => `${view[i].name} ${round(it.nutrients.kcal)}`).join(", "));
  for (const { i, x, y, r } of pack(items.map(it => Math.max(it.nutrients.kcal, 1)))) {
    const g = make("g", { class: "bowl", "data-i": i }), category = view[i].category;
    g.append(make("title", {}, `${view[i].name}: ${round(items[i].nutrients.kcal)} kcal`),
      make("circle", { cx: x, cy: y, r, fill: COLOURS[category] ?? COLOURS.other }));
    const fill = DARK.has(category) ? "#fff" : "#2a1726", words = view[i].name.split(" (")[0].split(" ");
    const fits = lines => lines.every(line => line.length * 5.9 < r * 1.75) && lines.length * 14 + 18 < r * 1.75;
    const half = Math.ceil(words.length / 2);
    const lines = [[words.join(" ")], [words.slice(0, half).join(" "), words.slice(half).join(" ")]].find(fits) ?? [];
    if (r > 15) {
      lines.forEach((line, n) => g.append(make("text", { x, y: y - 3 - 13 * (lines.length - 1 - n) + 5 * (lines.length - 1), fill }, line)));
      g.append(make("text", { class: "n", x, y: lines.length ? y + 9 + 5 * lines.length : y + 6, fill }, round(items[i].nutrients.kcal)));
    }
    g.addEventListener("click", () => {
      const row = $(`dish-${i}`);
      row.open = !row.open;
      if (row.open) row.scrollIntoView({ block: "center", behavior: "smooth" });
    });
    svg.append(g);
  }
}

// ---------- daily log ----------

function saveMeal() {
  const { result, view } = scan.results[scan.method], now = new Date();
  const log = store.get("log", []);
  log.push({ id: now.getTime(), day: dateKey(now), thumb: scan.thumb, totals: result.totals, dishes: view.map(v => v.name) });
  if (!store.set("log", log)) return render("This browser has no space left for meals. Remove some from the daily log.");
  scan.saved = true;
  day = dateKey(now);
  render("Saved.");
}

async function renderLog() {
  const box = $("log"), profile = store.get("profile"), opened = day, today = dateKey(new Date());
  const meals = store.get("log", []).filter(m => m.day === opened).sort((a, b) => a.id - b.id);
  const totals = { kcal: 0 };
  for (const [k] of NUTRIENTS) totals[k] = meals.some(m => m.totals[k] === null) ? null : 0;
  for (const m of meals) for (const k in totals) if (totals[k] !== null) totals[k] += m.totals[k];
  let target = null;
  if (profile) try { target = await api("targets", profile); } catch { /* the log is still useful without targets */ }
  if (opened !== day) return; // the user moved on meanwhile
  const move = n => () => { const d = new Date(`${day}T12:00`); d.setDate(d.getDate() + n); day = dateKey(d); renderLog(); };
  const title = opened === today ? "Today" : new Date(`${opened}T12:00`).toLocaleDateString("en-IN", { weekday: "long", day: "numeric", month: "long" });
  box.replaceChildren(
    h("div", { className: "day" }, h("h1", {}, title), h("button", { type: "button", className: "quiet", onclick: move(-1) }, "Day before"),
      opened < today && h("button", { type: "button", className: "quiet", onclick: move(1) }, "Day after")),
    ...(meals.length ? [
      h("p", { className: "lead" }, h("b", {}, `${round(totals.kcal)} kcal`), target ? ` of about ${round(target.kcal)} for the day` : ""),
      macros(totals, target, "the day"),
      h("ul", { className: "meals" }, ...meals.map(m => h("li", {}, m.thumb ? h("img", { src: m.thumb, alt: "" }) : h("span", {}),
        h("div", {}, h("b", {}, `${new Date(m.id).toLocaleTimeString("en-IN", { hour: "numeric", minute: "2-digit" })}, ${round(m.totals.kcal)} kcal`),
          h("p", {}, m.dishes.join(", ")),
          h("button", { type: "button", className: "quiet", onclick: () => { store.set("log", store.get("log", []).filter(x => x.id !== m.id)); renderLog(); } }, "Remove meal")))))]
      : [h("p", {}, "No meals saved on this day."), h("p", {}, h("a", { href: "#scan" }, "Scan a meal"))]),
    ...(profile ? [] : [h("p", {}, h("a", { href: "#profile" }, "Add your profile"), " to see your daily targets here.")]));
}

// ---------- profile ----------

function fillProfile() {
  const profile = store.get("profile");
  $("profile-message").textContent = "";
  if (profile) for (const el of $("profile-form").elements) if (el.name) el.value = profile[el.name] ?? "";
}

$("profile-form").addEventListener("submit", async e => {
  e.preventDefault();
  const raw = Object.fromEntries(new FormData(e.target));
  const profile = { ...raw, age: Number(raw.age), weight_kg: Number(raw.weight_kg), height_cm: raw.height_cm ? Number(raw.height_cm) : null, meals_per_day: Number(raw.meals_per_day) };
  try {
    const target = await api("targets", profile);
    const kept = store.set("profile", profile);
    $("profile-message").textContent = kept ? `Profile saved. You need about ${round(target.kcal)} kcal and ${round(target.protein_g)} g of protein a day.`
      : "This browser does not allow saving, so the profile was not kept.";
    if (scan?.results[scan.method]) render();
  } catch (error) { $("profile-message").textContent = error.message; }
});

// ---------- start ----------

function route() {
  const page = ["log", "profile"].includes(location.hash.slice(1)) ? location.hash.slice(1) : "scan";
  for (const s of document.querySelectorAll(".screen")) s.hidden = s.id !== page;
  for (const a of document.querySelectorAll("nav a")) a.hash === `#${page}` ? a.setAttribute("aria-current", "page") : a.removeAttribute("aria-current");
  if (page === "log") { day = dateKey(new Date()); renderLog(); }
  if (page === "profile") fillProfile();
  scrollTo(0, 0);
}
addEventListener("hashchange", route);
route();

$("file").addEventListener("change", e => start(e.target.files[0]));
$("again").addEventListener("click", reset);
$("show-photo").addEventListener("click", () => showPlate("photo"));
$("show-bowls").addEventListener("click", () => showPlate("bowls"));
for (const type of ["dragenter", "dragover"]) $("plate").addEventListener(type, e => { e.preventDefault(); $("plate").classList.add("over"); });
for (const type of ["dragleave", "drop"]) $("plate").addEventListener(type, e => { e.preventDefault(); $("plate").classList.remove("over"); });
$("plate").addEventListener("drop", e => start(e.dataTransfer.files[0]));

api("health").then(d => { ready = d.pipelines; if (scan?.results[scan.method]) render(); }).catch(() => {});
api("dishes").then(list => { dishes = list; $("dish-names").replaceChildren(...list.map(d => h("option", { value: d.name }, d.aliases))); }).catch(() => {});
