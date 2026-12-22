// LaneVision page logic. All image processing happens in Python (app.py);
// this file only asks for the pictures and shows them.
const $ = (id) => document.getElementById(id);

function make(tag, props = {}, ...children) {
  const el = Object.assign(document.createElement(tag), props);
  el.append(...children);
  return el;
}

const STOPPED = "The program is not running. Start it in the terminal with: python app.py";
const RESTART = "Not found. If you just updated the files, stop the program with Ctrl+C and start it again: python app.py";

async function getJSON(url, options) {
  const res = await fetch(url, options).catch(() => { throw new Error(STOPPED); });
  const data = await res.json().catch(() => ({}));
  if (!res.ok) throw new Error(data.error || (res.status === 404 ? RESTART : "Something went wrong. The terminal shows the reason."));
  return data;
}

/* ---------------------------------------------------------------- pages
   Addresses: #home  #image  #image/filters  #video  #video/filters  #about */
const PAGES = ["home", "image", "video", "about"];
let page = "home";
let filtering = false;       // true: "Use filters", false: "Automatic detection"

function showPage() {
  const [name, mode] = location.hash.slice(1).split("/");
  const changed = page !== name;
  page = PAGES.includes(name) ? name : "home";
  filtering = mode === "filters" && (page === "image" || page === "video");
  for (const p of PAGES) $("page-" + p).hidden = p !== page;
  for (const a of document.querySelectorAll(".top nav a, .modes a")) {
    const here = a.closest(".modes") ? a.hash === location.hash : a.hash === "#" + page;
    if (here) a.setAttribute("aria-current", "page");
    else a.removeAttribute("aria-current");
  }
  stopSteps();
  if (page !== "video") $("video").pause();
  if (changed) scrollTo(0, 0);
  if (page === "image" || page === "video") {
    $(page + "-info").hidden = filtering;
    $(page + "-filters").hidden = !filtering;
    if (filtering) {
      $(page + "-filters").append($("filter-panel"));    // the same panel serves both pages
      $("filter-panel").hidden = false;
      $("filter-download").hidden = page === "video";
      markFilters();
    }
  }
  if (page === "image") loadImage();
  if (page === "video") loadVideo();
}

/* ------------------------------------------------------ image detection */
let chosen = "road4";    // id of a sample photo, or "own"
let own = null;          // uploaded photo: { file, id, results: {scene: answer} }
let steps = [];          // pictures under the viewer: { label, heading, text, src, thumb }
let step = 0;
let stepTimer = null;
let imageRequest = 0;    // only the newest request may change the page

const imageURL = (id, n, width) => `/api/image/${id}/${n}.jpg` + (width ? `?w=${width}` : "");

function imageStatus(message) {
  $("image-status").textContent = message;
  $("image-status").hidden = !message;
}

function upload(url, fields) {
  const body = new FormData();
  for (const [name, value] of Object.entries(fields)) body.append(name, value);
  return getJSON(url, { method: "POST", body });
}

async function loadImage() {
  for (const b of document.querySelectorAll(".scene")) b.setAttribute("aria-pressed", b.dataset.id === chosen);
  $("own-settings").hidden = chosen !== "own" || filtering;
  if (filtering) return refreshFilters();
  const mine = ++imageRequest, scene = $("like").value;
  const slow = setTimeout(() => mine === imageRequest && imageStatus("Finding the lines…"), 250);
  try {
    let data;
    if (chosen === "own") data = own.results[scene] ??= await upload("/api/detect", { photo: own.file, scene });
    else data = await getJSON("/api/detect/" + chosen);
    if (mine === imageRequest && !filtering) { imageStatus(""); showResult(data); }
  } catch (e) {
    if (mine === imageRequest) imageStatus(e.message);
  } finally {
    clearTimeout(slow);
  }
}

function showResult(data) {
  $("scene-name").textContent = data.name;
  $("found").textContent = data.found;
  $("problem").textContent = data.problem;
  $("solution").textContent = data.solution;
  $("why").hidden = data.uploaded;         // that text is about the sample photo
  $("download").href = `/api/image/${data.id}/${data.steps.length - 1}.png`;
  $("legend").replaceChildren(...data.legend.map(([color, text]) => {
    const swatch = make("span");
    swatch.style.background = color;
    return make("li", {}, swatch, text);
  }));
  setSteps(data, data.steps.map((s, n) => ({
    label: `${s.number} ${s.label}`, heading: s.heading, text: s.text,
    src: imageURL(data.id, n), thumb: imageURL(data.id, n, 200),
  })), data.steps.length - 1);
}

function setSteps(size, list, n) {
  steps = list;
  $("frame").style.aspectRatio = `${size.width} / ${size.height}`;
  $("original").src = list[0].src;
  $("steps").replaceChildren(...list.map((s, i) => {
    const b = make("button", { type: "button", className: "step" },
      make("img", { src: s.thumb, alt: "" }), make("i"), make("span", { textContent: s.label }));
    b.onclick = () => {
      stopSteps();
      watching = i === list.length - 1 ? null : s.method;
      showStep(i);
    };
    return b;
  }));
  $("play-steps").disabled = list.length < 2;
  showStep(n);
}

function showStep(n) {
  step = n;
  $("step-image").src = steps[n].src;
  $("step-image").alt = "Photo after: " + steps[n].heading;
  $("step-heading").textContent = steps[n].heading;
  $("step-text").textContent = steps[n].text || "";
  $("legend").hidden = n !== steps.length - 1;
  [...$("steps").children].forEach((b, i) => {
    b.setAttribute("aria-pressed", i === n);
    b.classList.toggle("done", i < n);
  });
}

function setCompare(value) {
  $("compare").value = value;
  $("original").style.clipPath = `inset(0 ${100 - value}% 0 0)`;
  $("split").style.left = value + "%";
  $("split").hidden = value <= 0 || value >= 100;
}

function stopSteps() {
  clearInterval(stepTimer);
  stepTimer = null;
  $("play-steps").textContent = "Play the steps";
}

$("compare").oninput = (e) => setCompare(+e.target.value);

$("play-steps").onclick = () => {
  if (stepTimer) return stopSteps();
  setCompare(0);
  watching = null;
  if (step === steps.length - 1) showStep(0);
  $("play-steps").textContent = "Pause";
  stepTimer = setInterval(() => {
    showStep(step + 1);
    if (step >= steps.length - 1) stopSteps();
  }, 1100);
};

function choosePhoto(id) {
  chosen = id;
  watching = null;
  stopSteps();
  setCompare(0);
  loadImage();
}

$("photo").onchange = (e) => {
  if (!e.target.files.length) return;
  own = { file: e.target.files[0], id: null, results: {} };
  e.target.value = "";
  choosePhoto("own");
};
$("like").onchange = loadImage;

/* ---------------------------------------------------------- use filters */
const METHODS = [
  { id: "gray", name: "Grayscale", help: "Drops the color and keeps only brightness." },
  { id: "clahe", name: "CLAHE", help: "Raises local contrast. Useful at night and in fog.",
    sliders: [{ id: "clip", label: "Strength", min: 1, max: 10, value: 3 }] },
  { id: "blur", name: "Gaussian blur", help: "Smooths away texture, noise and raindrops.",
    sliders: [{ id: "kernel", label: "Kernel size", min: 3, max: 31, step: 2, value: 5 }] },
  { id: "color", name: "Color mask", help: "Keeps only pixels with the color of lane paint.",
    choice: { id: "paint", label: "Paint color", value: "both", options: [["both", "White and yellow"], ["white", "White"], ["yellow", "Yellow"]] },
    sliders: [{ id: "white", label: "White from", min: 80, max: 250, value: 190 }] },
  { id: "tophat", name: "Top-hat", help: "Keeps thin bright shapes, removes wide bright areas.",
    sliders: [{ id: "width", label: "Widest line", min: 5, max: 81, step: 2, value: 31 }] },
  { id: "canny", name: "Canny edges", help: "Finds sudden changes in brightness.",
    sliders: [{ id: "low", label: "Low threshold", min: 0, max: 255, value: 50 },
              { id: "high", label: "High threshold", min: 0, max: 255, value: 150 }] },
  { id: "roi", name: "Region of interest", help: "Keeps only the road area.",
    sliders: [{ id: "height", label: "Height", min: 20, max: 80, value: 45, unit: "%" }] },
  { id: "hough", name: "Hough lines", help: "Finds straight line segments.",
    sliders: [{ id: "votes", label: "Votes needed", min: 10, max: 200, value: 50 },
              { id: "length", label: "Shortest line", min: 10, max: 200, value: 40 },
              { id: "gap", label: "Largest gap", min: 0, max: 100, value: 20 }] },
  { id: "lanes", name: "Lane lines", help: "Joins the segments into a left and a right line." },
];
const PRESETS = [
  ["All steps", ["gray", "blur", "canny", "roi", "hough", "lanes"]],
  ["Edges only", ["gray", "canny"]],
  ["Paint only", ["color"]],
  ["Night", ["gray", "clahe", "blur", "canny", "roi", "hough"]],
  ["All off", []],
];
const SETTINGS = METHODS.flatMap((m) => [...(m.sliders || []), ...(m.choice ? [m.choice] : [])]);
const methodName = (id) => (id === "photo" ? "Original" : METHODS.find((m) => m.id === id).name);
let watching = null;       // step chosen by the user; null = always the last one
let filterBusy = false;
let filterAgain = false;

function buildFilters() {
  $("methods").replaceChildren(...METHODS.map((m) => {
    const toggle = make("input", { type: "checkbox", id: "m-" + m.id, className: "switch" });
    toggle.onchange = () => { watching = null; filtersChanged(); };
    const settings = make("div", { className: "settings", id: "set-" + m.id });
    if (m.choice) {
      const select = make("select", { id: "f-" + m.choice.id },
        ...m.choice.options.map(([value, textContent]) => make("option", { value, textContent })));
      select.onchange = () => { watching = m.id; filtersChanged(); };
      settings.append(make("div", { className: "slider choice" }, make("label", { htmlFor: select.id, textContent: m.choice.label }), select));
    }
    for (const s of m.sliders || []) {
      const input = make("input", { id: "f-" + s.id, type: "range", min: s.min, max: s.max, step: s.step || 1, value: s.value });
      input.oninput = () => { watching = m.id; filtersChanged(); };
      settings.append(make("div", { className: "slider" },
        make("label", { htmlFor: input.id, textContent: s.label }), input, make("output", { id: "o-" + s.id })));
    }
    return make("section", { className: "method", id: "box-" + m.id },
      make("label", { className: "method-head", htmlFor: toggle.id },
        make("span", {}, make("b", { textContent: m.name }), make("small", { textContent: m.help })), toggle),
      settings);
  }));
  $("presets").replaceChildren(...PRESETS.map(([name, on]) => {
    const b = make("button", { type: "button", className: "chip", textContent: name });
    b.onclick = () => { usePreset(on); filtersChanged(); };
    return b;
  }));
  usePreset(PRESETS[0][1]);
}

function usePreset(on) {
  for (const m of METHODS) $("m-" + m.id).checked = on.includes(m.id);
  for (const s of SETTINGS) $("f-" + s.id).value = s.value;
  watching = null;
}

const methodsOn = () => METHODS.filter((m) => $("m-" + m.id).checked).map((m) => m.id);

function filterQuery() {
  const query = new URLSearchParams({ on: methodsOn().join(",") });
  for (const s of SETTINGS) query.set(s.id, $("f-" + s.id).value);
  return query;
}

// The look of the panel: which methods are on, and the numbers beside the sliders
function markFilters() {
  const on = methodsOn();
  for (const m of METHODS) {
    $("box-" + m.id).classList.toggle("on", on.includes(m.id));
    $("set-" + m.id).hidden = !on.includes(m.id) || !(m.sliders || m.choice);
    for (const s of m.sliders || []) $("o-" + s.id).textContent = $("f-" + s.id).value + (s.unit || "");
  }
  $("f-white").parentElement.hidden = $("f-paint").value === "yellow";
  [...$("presets").children].forEach((b, i) => b.setAttribute("aria-pressed", PRESETS[i][1].join() === on.join()));
}

function showFilterInfo(lines, notes) {
  $("filter-lines").hidden = lines === null;
  $("filter-lines").textContent = lines === null ? "" : `${lines} line segment${lines === 1 ? "" : "s"} found`;
  const text = notes.join("|");
  if ($("filter-notes").dataset.text === text) return;      // same notes: do not announce them again
  $("filter-notes").dataset.text = text;
  $("filter-notes").replaceChildren(...notes.map((textContent) => make("li", { textContent })));
}

function filtersChanged() {
  stopSteps();
  markFilters();
  if (page === "image") refreshFilters();
  else drawFiltered();
}

// One request at a time: while a slider moves, only its newest position is asked next.
async function refreshFilters() {
  if (filterBusy) { filterAgain = true; return; }
  filterBusy = true;
  imageRequest++;
  const photo = chosen, file = own;
  try {
    if (photo === "own") file.id ??= (await upload("/api/photo", { photo: file.file })).id;
    const url = `/api/filter/${photo === "own" ? file.id : photo}?${filterQuery()}`;
    const chain = await getJSON(url);
    if (filtering && page === "image" && photo === chosen && file === own) {
      imageStatus("");
      $("filter-download").href = url + "&download=1";
      showFilterInfo(chain.lines, chain.notes);
      const n = chain.steps.findIndex((s) => s.method === watching);
      setSteps(chain, chain.steps.map((s) => ({
        method: s.method, label: methodName(s.method), heading: methodName(s.method), src: s.image, thumb: s.image,
      })), n < 0 ? chain.steps.length - 1 : n);
    }
  } catch (e) {
    if (filtering && page === "image") imageStatus(e.message);
  }
  filterBusy = false;
  if (filterAgain) { filterAgain = false; if (filtering && page === "image") refreshFilters(); }
}

/* ------------------------------------------------------ video detection */
const video = $("video");
const SAMPLE = { id: "highway", url: "/video/highway.mp4", width: 960, height: 540, sample: true, lanes: null };
let clip = null;             // the video on the page: SAMPLE or an uploaded one
let misses = [];             // times (seconds) of frames where a line was missed
let frameBusy = false;
let frameAgain = false;

function videoStatus(message) {
  $("video-status").textContent = message;
  $("video-status").hidden = !message;
}

function videoError(message) {
  $("video-error").textContent = message;
  $("video-error").hidden = !message;
}

function useVideo(next) {
  clip = next;
  misses = [];
  video.src = clip.url;
  video.playbackRate = +$("video-speed").value;
  for (const id of ["overlay", "hough"]) $(id).setAttribute("viewBox", `0 0 ${clip.width} ${clip.height}`);
  $("player").style.aspectRatio = clip.width > clip.height ? `${clip.width} / ${clip.height}` : "4 / 3";
  $("hough").style.width = clip.width > clip.height ? "" : "13%";
  $("video-sample").setAttribute("aria-pressed", !!clip.sample);
  $("video-filtered").removeAttribute("src");
}

function loadVideo() {
  if (!clip) useVideo(SAMPLE);
  const lanes = !filtering && clip.lanes;
  $("overlay").style.display = filtering ? "none" : "";
  $("video-filtered").hidden = !filtering;
  $("hough").style.display = lanes && $("video-hough").checked ? "" : "none";
  $("hough-option").hidden = $("video-next").hidden = !lanes;
  for (const el of document.querySelectorAll("#page-video .lanes-only")) el.toggleAttribute("hidden", !lanes);
  $("area-form").hidden = !!clip.sample;
  $("video-results").hidden = !clip.lanes;
  $("own-note").hidden = !!clip.sample;
  showArea();
  videoStatus("");
  if (clip.lanes) showLanes();
  else if (clip.sample && !filtering) detectLanes();
  drawFrame(video.currentTime);
}

// Road area of an uploaded video, before the detection
function showArea() {
  const top = +$("area-top").value / 100, bottom = Math.max(top + 0.05, +$("area-bottom").value / 100);
  $("o-area-top").textContent = $("area-top").value + "%";
  $("o-area-bottom").textContent = Math.round(bottom * 100) + "%";
  const side = top + 0.8 * (bottom - top);
  const points = [[0, bottom], [0, side], [0.42, top], [0.58, top], [1, side], [1, bottom]];
  $("area").setAttribute("points", clip.sample || clip.lanes ? "" : points.map(([x, y]) => [x * clip.width, y * clip.height]).join(" "));
}

const pause = (ms) => new Promise((done) => setTimeout(done, ms));

async function detectLanes() {
  const mine = clip;
  if (mine.busy) return;
  mine.busy = true;
  $("area-run").disabled = true;
  videoError("");
  try {
    const url = `/api/video/${mine.id}/lanes?top=${$("area-top").value}&bottom=${$("area-bottom").value}`;
    for (;;) {
      const answer = await getJSON(url);
      if (answer.frames) { mine.lanes = answer; break; }
      if (mine === clip && !filtering) videoStatus(`Finding the lane in every frame… ${Math.round(answer.progress * 100)}%`);
      await pause(300);
    }
  } catch (e) {
    if (mine === clip) videoError(e.message);
  }
  mine.busy = false;
  $("area-run").disabled = false;
  if (mine === clip && page === "video") {
    videoStatus("");
    if (mine.lanes) loadVideo();
  }
}

function showLanes() {
  const { frames, clip: shape } = clip.lanes, n = frames.length, end = frames[n - 1].t || 1;
  $("hood-shape").setAttribute("points", shape[0].join(" "));
  const missed = (key) => frames.flatMap((f, i) => (f[key] ? [] : [i]));
  const left = missed("foundLeft"), right = missed("foundRight");
  const wide = (1000 / n + 2).toFixed(1);
  for (const [id, list] of [["track-left", left], ["track-right", right]]) {
    $(id).firstElementChild.setAttribute("d", list.map((i) => `M${(frames[i].t / end * 1000 - 1).toFixed(1)} 0h${wide}v10h-${wide}z`).join(""));
  }
  let long = 0;
  for (const list of [left, right]) {
    let run = 0;
    list.forEach((f, i) => { run = i && f === list[i - 1] + 1 ? run + 1 : 1; long = Math.max(long, run); });
  }
  const both = frames.filter((f) => f.foundLeft && f.foundRight).length;
  const count = (x) => `${x} frame${x === 1 ? "" : "s"}`;
  $("miss-left").textContent = count(left.length);
  $("miss-right").textContent = count(right.length);
  $("miss-long").textContent = count(long);
  $("video-summary").textContent = `Both lane lines were found directly in ${both} of ${n} frames, which is ${Math.round(100 * both / n)}%.`;
  misses = [...new Set([...left, ...right])].sort((a, b) => a - b).map((i) => frames[i].t);
  $("video-next").disabled = !misses.length;
}

// Last frame that starts at or before this time
function frameAt(time) {
  const { frames } = clip.lanes;
  let low = 0, high = frames.length - 1;
  while (low < high) {
    const mid = Math.ceil((low + high) / 2);
    if (frames[mid].t <= time + 0.002) low = mid; else high = mid - 1;
  }
  return frames[low];
}

function drawFrame(time) {
  if (!clip || page !== "video") return;
  const end = Number.isFinite(video.duration) ? video.duration : 0;
  $("video-seek").max = end || 1;
  $("video-seek").value = time;
  $("video-time").textContent = `${time.toFixed(1)} of ${end.toFixed(0)} s`;
  const f = clip.lanes ? frameAt(time) : { left: null, right: null, hough: [] };
  const path = (p) => (p ? `M${p[0]}L${p[1]}` : "");
  $("lane").setAttribute("points", f.left && f.right ? [f.left[0], f.left[1], f.right[1], f.right[0]].join(" ") : "");
  $("lane-lines").setAttribute("d", path(f.left) + path(f.right));
  $("hough").firstElementChild.setAttribute("d", f.hough.map(([a, b, c, d]) => `M${a} ${b}L${c} ${d}`).join(""));
  if (filtering) drawFiltered(time);
}

// Use filters: Python sends the current frame with the chosen methods, one after another
let filterTime = 0;
async function drawFiltered(time = filterTime) {
  filterTime = time;
  if (frameBusy) { frameAgain = true; return; }
  frameBusy = true;
  const mine = clip;
  try {
    const query = filterQuery();
    query.set("t", time);
    const res = await fetch(`/api/video/${mine.id}/frame?${query}`).catch(() => { throw new Error(STOPPED); });
    if (!res.ok) throw new Error(RESTART);
    const picture = URL.createObjectURL(await res.blob());
    if (mine === clip && filtering && page === "video") {
      const img = $("video-filtered"), old = img.src;
      img.src = picture;
      await img.decode().catch(() => {});
      if (old.startsWith("blob:")) URL.revokeObjectURL(old);
      const lines = res.headers.get("X-Lines");
      showFilterInfo(lines ? +lines : null, JSON.parse(decodeURIComponent(res.headers.get("X-Notes") || "[]")));
      videoStatus("");
    }
  } catch (e) {
    if (filtering && page === "video") { video.pause(); videoStatus(e.message); }
  }
  frameBusy = false;
  if (frameAgain) { frameAgain = false; if (filtering && page === "video") drawFiltered(); }
}

// Draw exactly the frame that is on screen
function watchFrames() {
  if ("requestVideoFrameCallback" in video) {
    const next = (_, info) => { drawFrame(info.mediaTime); video.requestVideoFrameCallback(next); };
    video.requestVideoFrameCallback(next);
  } else {
    video.ontimeupdate = video.onseeked = () => drawFrame(video.currentTime);
  }
}

$("video-play").onclick = () => (video.paused ? video.play().catch(() => {}) : video.pause());
video.onplay = () => { $("video-play").textContent = "Pause"; };
video.onpause = () => { $("video-play").textContent = "Play"; };
video.onloadedmetadata = () => drawFrame(video.currentTime);
video.onerror = () => {
  videoStatus(clip.sample ? "videos/highway.mp4 could not be played."
    : "Your browser cannot play this video format. Convert it to MP4 (H.264) and try again.");
};
$("video-speed").onchange = (e) => { video.playbackRate = +e.target.value; };
$("video-hough").onchange = loadVideo;
$("video-seek").oninput = (e) => { video.pause(); video.currentTime = +e.target.value; };
$("video-next").onclick = () => {
  const now = video.currentTime;
  video.pause();
  video.currentTime = (misses.find((t) => t > now + 0.001) ?? misses[0]) + 0.005;
};
$("video-sample").onclick = () => { videoError(""); useVideo(SAMPLE); loadVideo(); };
$("area-top").oninput = $("area-bottom").oninput = () => {
  if (clip.lanes) { clip.lanes = null; loadVideo(); }      // new area: the old lines are no longer valid
  showArea();
};
$("area-form").onsubmit = (e) => { e.preventDefault(); detectLanes(); };
$("video-upload").onchange = async (e) => {
  const file = e.target.files[0];
  e.target.value = "";
  if (!file) return;
  videoError("");
  video.pause();
  videoStatus("Opening your video…");
  try {
    const { id, width, height } = await upload("/api/video", { video: file });
    if (clip?.url.startsWith("blob:")) URL.revokeObjectURL(clip.url);
    useVideo({ id, width, height, url: URL.createObjectURL(file), lanes: null });
    loadVideo();
  } catch (err) {
    videoStatus("");
    videoError(err.message);
  }
};

/* ---------------------------------------------------------------- start */
async function buildHomeSteps() {
  const data = await getJSON("/api/detect/road3");
  const main = data.steps.map((s, n) => ({ ...s, n })).filter((s) => /^\d$/.test(s.number));
  $("home-steps").replaceChildren(...main.map((s) => make("li", { className: "step done" },
    make("img", { src: imageURL("road3", s.n, 320), alt: "" }), make("i"), make("b", { textContent: `${s.number} ${s.label}` }))));
}

async function start() {
  buildFilters();
  watchFrames();
  setCompare(0);
  try {
    const scenes = await getJSON("/api/scenes");
    const thumb = (id, w) => `/api/image/${id}/8.jpg?w=${w}`;       // picture 8 = the result
    for (const group of [...new Set(scenes.map((s) => s.group))]) {
      const list = make("div", { className: "scene-list" });
      for (const s of scenes.filter((x) => x.group === group)) {
        const b = make("button", { type: "button", className: "scene" }, make("img", { src: thumb(s.id, 200), alt: "" }), make("span", { textContent: s.name }));
        b.dataset.id = s.id;
        b.onclick = () => choosePhoto(s.id);
        list.append(b);
      }
      $("scene-list").append(make("div", {}, make("h2", { className: "scene-group", textContent: group }), list));
    }
    $("like").append(...scenes.map((s) => make("option", { value: s.id, textContent: s.name })));
    $("strip").append(...["road1", "road2", "road5", "runway1", "runway3"].map((id) => make("img", { src: thumb(id, 480), alt: "" })));
    buildHomeSteps();
  } catch (e) {
    imageStatus(e.message);
  }
  addEventListener("hashchange", showPage);
  showPage();
}
start();
