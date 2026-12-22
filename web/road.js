// The animated road at the top of the home page: a car keeps its lane,
// and the lane is marked the same way as in our results (green area, red lines).
(() => {
  const canvas = document.getElementById("road");
  const ctx = canvas.getContext("2d");
  const calm = matchMedia("(prefers-reduced-motion: reduce)");
  const showLane = document.getElementById("road-lane");
  const pauseButton = document.getElementById("road-pause");
  let width = 0, height = 0, distance = 0, seconds = 0, last = 0, timer = 0;
  let paused = calm.matches;
  let mark = 1;                       // how visible the detection is (0..1)

  const SPEED = 15, FAR = 2.2;        // FAR: distance of a row = FAR / p

  // p: 0 at the horizon, 1 at the bottom edge of the picture
  const horizon = () => height * (width < 700 ? 0.7 : 0.6);
  const half = () => Math.max(width * 0.36, 300);
  const curve = () => Math.sin(seconds * 0.22) * 0.75 + Math.sin(seconds * 0.09) * 0.25;
  const rowY = (p) => horizon() + p * (height - horizon());
  const center = (p) => width * (width < 700 ? 0.42 : 0.56) + curve() * (1 - p) ** 2 * width * 0.2;

  function resize() {
    const ratio = Math.min(devicePixelRatio || 1, 2);
    width = canvas.clientWidth;
    height = canvas.clientHeight;
    canvas.width = Math.round(width * ratio);
    canvas.height = Math.round(height * ratio);
    ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
    draw();
  }

  function hills(color, base, size, shift) {
    ctx.fillStyle = color;
    ctx.beginPath();
    ctx.moveTo(0, horizon() + 1);
    for (let x = 0; x <= width + 12; x += 12) {
      const u = (x + shift) / size;
      ctx.lineTo(x, horizon() - base * (0.55 + 0.3 * Math.sin(u) + 0.15 * Math.sin(u * 2.3 + 1)));
    }
    ctx.lineTo(width + 12, horizon() + 1);
    ctx.fill();
  }

  // Lane beside the dashed center line (0.06) and the right edge line (0.94)
  function lane() {
    const left = [], right = [];
    for (let p = 0.07; p <= 1.001; p += 0.03) {
      left.push([center(p) + half() * p * 0.06, rowY(p)]);
      right.push([center(p) + half() * p * 0.94, rowY(p)]);
    }
    const path = (points) => points.forEach(([x, y], i) => (i ? ctx.lineTo(x, y) : ctx.moveTo(x, y)));
    ctx.globalAlpha = 0.6 * mark;
    ctx.fillStyle = "#2FCB4A";
    ctx.beginPath();
    path(left);
    [...right].reverse().forEach(([x, y]) => ctx.lineTo(x, y));
    ctx.fill();
    ctx.globalAlpha = mark;
    ctx.strokeStyle = "#E5322D";
    ctx.lineWidth = 5;
    for (const side of [left, right]) { ctx.beginPath(); path(side); ctx.stroke(); }
    ctx.globalAlpha = 1;
  }

  function posts() {
    const gap = 9, first = gap - (distance % gap);
    for (let i = 9; i >= 0; i--) {
      const p = FAR / (first + i * gap);
      if (p > 1.15) continue;
      for (const side of [-1, 1]) {
        const x = center(p) + side * half() * p * 1.2, h = 74 * p, w = Math.max(1.5, 9 * p);
        ctx.fillStyle = "#FFFFFF";
        ctx.fillRect(x - w / 2, rowY(p) - h, w, h);
        ctx.fillStyle = "#2B3032";
        ctx.fillRect(x - w / 2, rowY(p) - h * 0.86, w, h * 0.24);
      }
    }
  }

  function box(x, y, w, h, r, color) {
    ctx.fillStyle = color;
    ctx.beginPath();
    ctx.roundRect(x, y, w, h, r);
    ctx.fill();
  }

  function car() {
    const p = 0.66, u = half() * p * 0.94 * 0.54 / 100;      // the car is 100 units wide
    const sway = Math.sin(seconds * 0.8) * half() * 0.012;
    ctx.save();
    ctx.translate(center(p) + half() * p * 0.47 + sway, rowY(p));
    ctx.scale(u, u);
    ctx.fillStyle = "rgba(20, 24, 25, .45)";
    ctx.beginPath();
    ctx.ellipse(0, 0, 56, 6, 0, 0, 7);
    ctx.fill();
    box(-46, -18, 17, 19, 4, "#15191A");
    box(29, -18, 17, 19, 4, "#15191A");
    ctx.translate(0, Math.sin(seconds * 9) * 0.35);
    ctx.rotate(curve() * 0.012);
    ctx.fillStyle = "#F4F6F5";                               // cabin
    ctx.beginPath();
    ctx.moveTo(-42, -42); ctx.quadraticCurveTo(-34, -70, -28, -73);
    ctx.quadraticCurveTo(0, -79, 28, -73); ctx.quadraticCurveTo(34, -70, 42, -42);
    ctx.fill();
    ctx.fillStyle = "#2B3032";                               // rear window
    ctx.beginPath();
    ctx.moveTo(-34, -45); ctx.quadraticCurveTo(-29, -65, -25, -67);
    ctx.quadraticCurveTo(0, -71, 25, -67); ctx.quadraticCurveTo(29, -65, 34, -45);
    ctx.fill();
    box(-58, -52, 10, 7, 3, "#DDE2E1");
    box(48, -52, 10, 7, 3, "#DDE2E1");
    box(-50, -46, 100, 36, 9, "#F4F6F5");                    // body
    box(-49, -19, 98, 11, 5, "#C9D0CF");
    box(-48, -40, 21, 10, 4, "#D5271F");
    box(27, -40, 21, 10, 4, "#D5271F");
    box(-15, -33, 30, 9, 2, "#FFFFFF");
    ctx.strokeStyle = "#2B3032"; ctx.lineWidth = 1;
    ctx.strokeRect(-14.5, -32.5, 29, 8);
    ctx.restore();
  }

  function draw() {
    if (!width) return;
    const shift = curve() * 60, top = horizon();
    ctx.fillStyle = "#D9E2E4";
    ctx.fillRect(0, 0, width, height);
    hills("#BECBCB", height * 0.13, 190, 300 + shift * 0.5);
    hills("#A5B5AC", height * 0.07, 120, 900 + shift);

    for (let y = Math.floor(top); y < height; y++) {
      const p = Math.max(0.004, (y + 1 - top) / (height - top));
      const z = FAR / p + distance, x = center(p), r = half() * p;
      const band = p > 0.05 && z % 8 < 4;
      const strip = (from, to, color) => { ctx.fillStyle = color; ctx.fillRect(x + from * r, y, (to - from) * r, 1); };
      ctx.fillStyle = band ? "#8FA083" : "#96A78A";
      ctx.fillRect(0, y, width, 1);
      strip(-1.1, 1.1, "#7F8686");
      strip(-1.03, 1.03, "#4B5255");
      strip(-0.955, -0.925, "#FFFFFF");
      strip(0.925, 0.955, "#FFFFFF");
      if (p < 0.04 || z % 4 < 2) strip(-0.017, 0.017, "#F6B900");
    }
    if (mark > 0) lane();
    posts();
    car();
  }

  function tick(now) {
    const step = Math.min(0.05, (now - last) / 1000 || 0);
    last = now;
    seconds += step;
    distance += step * SPEED;
    const target = showLane.checked ? 1 : 0;
    mark += Math.sign(target - mark) * Math.min(Math.abs(target - mark), step * 3);
    draw();
    timer = requestAnimationFrame(tick);
  }

  // Runs only while it can be seen
  function update() {
    const visible = canvas.clientWidth > 0 && !document.hidden;
    cancelAnimationFrame(timer);
    pauseButton.textContent = paused ? "Play animation" : "Pause animation";
    if (visible && !paused) { last = performance.now(); timer = requestAnimationFrame(tick); }
    else { mark = showLane.checked ? 1 : 0; draw(); }
  }

  new ResizeObserver(() => { resize(); update(); }).observe(canvas);
  document.addEventListener("visibilitychange", update);
  calm.addEventListener("change", () => { paused = calm.matches; update(); });
  pauseButton.onclick = () => { paused = !paused; update(); };
  showLane.onchange = () => { if (paused) update(); };
})();
