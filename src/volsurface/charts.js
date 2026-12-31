"use strict";

const { summary: s, slices } = report;
const el = (id) => document.getElementById(id);
const fmt = (n) => n.toLocaleString("en-US");
const pct = (v, precision = 1) => (100 * v).toFixed(precision) + "%";
const days = (r) => Math.round(r.t * 365);
const signed = (x) => (Math.abs(x) < 0.005 ? "0" : x.toFixed(2));
const ticks = (a, b, n) =>
  Array.from({ length: n + 1 }, (_, i) => a + (i * (b - a)) / n);
const grid = "#e1e8f1",
  blue = "#334fdd",
  teal = "#008477",
  navy = "#162741";
let selected = slices.reduce(
  (j, r, i) =>
    Math.abs(days(r) - 90) < Math.abs(days(slices[j]) - 90) ? i : j,
  0,
);
let heat = slices.length === 1;

function table(id, headings, rows) {
  const table = document.createElement("table");
  for (const values of [headings, ...rows]) {
    const row = table.insertRow();
    for (const value of values) {
      const cell = document.createElement(values === headings ? "th" : "td");
      cell.textContent = value;
      row.append(cell);
    }
  }
  el(id).append(table);
}
el("ticker").textContent = s.ticker;
el("timestamp").textContent =
  new Date(s.asof).toISOString().slice(0, 16).replace("T", " ") + " UTC";
el("context").textContent = [
  s.source,
  "Spot " + s.spot.toFixed(2),
  "Rate " + pct(s.rate),
  "Yield " + pct(s.dividend),
].join("   ·   ");
slices.forEach((r, i) =>
  el("expiry").add(new Option(r.expiry + "  ·  " + days(r) + "d", i)),
);
table(
  "scores",
  ["Model", "RMSE", "MAE"],
  [
    ["Raw SVI", s.svi_rmse.toFixed(3), s.svi_mae.toFixed(3)],
    ["Linear IV", s.linear_rmse.toFixed(3), s.linear_mae.toFixed(3)],
  ],
);
el("testnote").textContent =
  fmt(s.holdout_count) +
  " interior strikes across five folds. Errors in volatility points.";
table(
  "byExpiry",
  [
    "Expiry",
    "Test strikes",
    "SVI RMSE",
    "Linear RMSE",
    "Lower error",
    "Carry F",
    "Parity F",
    "Pairs",
  ],
  slices.map((r) => [
    r.expiry,
    r.count - 2,
    r.svi_rmse.toFixed(3),
    r.linear_rmse.toFixed(3),
    Math.abs(r.svi_rmse - r.linear_rmse) < 0.0005
      ? "Tie"
      : r.svi_rmse < r.linear_rmse
        ? "SVI"
        : "Linear",
    r.forward.toFixed(2),
    r.parity_forward?.toFixed(2) ?? "—",
    r.parity_pairs,
  ]),
);
table(
  "checks",
  ["Test", "Failed", "Sampled"],
  [
    ["Butterfly", fmt(s.butterfly_fails), fmt(s.butterfly_checks)],
    [
      "Calendar",
      s.calendar_checks ? fmt(s.calendar_fails) : "—",
      fmt(s.calendar_checks),
    ],
  ],
);
for (const row of el("checks").querySelectorAll("tr")) {
  if (+row.cells[1].textContent.replaceAll(",", "") > 0)
    row.cells[1].className = "bad";
}
table(
  "audit",
  ["Filter", "Contracts"],
  Object.entries(s.reasons).map(([key, n]) => [key, fmt(n)]),
);
el("skipped").textContent =
  "Spread cap " +
  pct(s.max_spread, 0) +
  " of mid. " +
  fmt(s.reasons.accepted - s.fitted_quotes) +
  " eligible contracts omitted at skipped expiries.";

const svg = (w, h, body, title) =>
  `<svg role="img" aria-label="${title}" viewBox="0 0 ${w} ${h}">${body}</svg>`;
const label = (x, y, text, anchor = "middle") =>
  `<text x="${x}" y="${y}" text-anchor="${anchor}">${text}</text>`;
const path = (points, color, width = 1, attrs = "") =>
  `<path d="M${points.join(" L")}" fill="none" stroke="${color}" stroke-width="${width}" ${attrs}/>`;
const dot = (x, y, r, color, attrs) =>
  `<circle cx="${x}" cy="${y}" r="${r}" fill="${color}" stroke="white" stroke-width="1" ${attrs}/>`;

function lineChart(smile) {
  const r = slices[selected];
  const points = smile ? r.points : slices;
  const xmin = smile ? r.left : 0,
    xmax = smile ? r.right : slices.at(-1).t * 365;
  const values = smile
    ? [
        ...points.flatMap((p) => [p.bid_iv, p.ask_iv]),
        ...r.curve.map((p) => p.iv),
      ]
    : slices.map((p) => p.atm);
  const lo = Math.min(...values) - 0.003,
    hi = Math.max(...values) + 0.003;
  const x = (v) => 49 + (362 * (v - xmin)) / (xmax - xmin);
  const y = (v) => 151 - (130 * (v - lo)) / (hi - lo);
  let body = "";
  for (const tick of ticks(lo, hi, 4)) {
    body +=
      path(
        [
          [49, y(tick)],
          [411, y(tick)],
        ],
        grid,
      ) + label(41, y(tick) + 4, pct(tick), "end");
  }
  for (const tick of ticks(xmin, xmax, 4)) {
    body += label(
      x(tick),
      171,
      smile ? signed(tick) : +tick.toFixed(xmax < 5 ? 2 : 0),
    );
  }
  body += label(230, 192, smile ? "Log-moneyness  ln(K/F)" : "Days to expiry");
  const ref = x(smile ? 0 : r.t * 365);
  body += path(
    [
      [ref, 19],
      [ref, 151],
    ],
    "#8595ae",
    1,
    'stroke-dasharray="4 4"',
  );
  if (smile) {
    body += path(
      r.curve.map((p) => [x(p.k), y(p.iv)]),
      blue,
      2.6,
    );
    for (const p of points) {
      const cx = x(p.k);
      body += path(
        [
          [cx, y(p.bid_iv)],
          [cx, y(p.ask_iv)],
        ],
        teal,
        1.2,
      );
      body += dot(
        cx,
        y(p.iv),
        3.6,
        teal,
        `data-tip="Strike ${p.strike} · Mid ${pct(p.iv, 2)}&#10;Bid ${pct(p.bid_iv, 2)} · Ask ${pct(p.ask_iv, 2)}&#10;SVI ${pct(p.fitted, 2)}"`,
      );
    }
  } else {
    body += path(
      slices.map((p) => [x(p.t * 365), y(p.atm)]),
      blue,
      2.6,
    );
    slices.forEach((p, i) => {
      body += dot(
        x(p.t * 365),
        y(p.atm),
        i === selected ? 6 : 4,
        i === selected ? teal : blue,
        `data-index="${i}" data-tip="${p.expiry} · ATM ${pct(p.atm, 2)}"`,
      );
    });
  }
  return svg(
    440,
    200,
    body,
    smile
      ? "SVI fit against bid, mid and ask IV"
      : "Forward ATM volatility by days to expiry",
  );
}

const kMin = Math.min(...slices.map((r) => r.left)),
  kMax = Math.max(...slices.map((r) => r.right));
const low = Math.min(
  ...slices.map((r) => Math.min(...r.curve.map((p) => p.iv))),
);
const high = Math.max(
  low + 0.0001,
  ...slices.map((r) => Math.max(...r.curve.map((p) => p.iv))),
);
const horizon = slices.at(-1).t * 365;
const norm = (k) => (k - kMin) / (kMax - kMin);
const level = (v) => (v - low) / (high - low);
const colors = [
  [49, 59, 179],
  [33, 127, 223],
  [18, 190, 172],
  [186, 221, 104],
  [255, 173, 71],
];
function ramp(v) {
  const u = Math.max(0, Math.min(4, 4 * level(v))),
    i = Math.min(3, Math.floor(u));
  const rgb = colors[i].map((v, j) =>
    Math.round(v + (colors[i + 1][j] - v) * (u - i)),
  );
  return "rgb(" + rgb.join(",") + ")";
}
function info(i, p) {
  return `data-index="${i}" data-tip="${slices[i].expiry} · ${days(slices[i])}d&#10;ln(K/F) ${p.k.toFixed(3)} · IV ${pct(p.iv, 2)}"`;
}

function surface() {
  // Oblique projection. Depth is proportional to sqrt(time) to separate nearby expiries.
  const project = (u, d, z) => [
    65 + 426 * u + 183 * d,
    302 + 62 * u - 145 * d - 141 * z,
  ];
  const point = (r, p) =>
    project(norm(p.k), Math.sqrt((r.t * 365) / horizon), level(p.iv));
  let body = "";
  for (const z of ticks(0, 1, 4)) {
    const a = project(0, 0, z);
    body += path([a, project(0, 1, z), project(1, 1, z)], grid);
    body += label(a[0] - 9, a[1] + 4, pct(low + z * (high - low)), "end");
  }
  for (const u of ticks(0, 1, 5)) {
    const a = project(u, 0, 0);
    body += path([a, project(u, 1, 0), project(u, 1, 1)], grid);
    body += label(a[0], a[1] + 21, signed(kMin + u * (kMax - kMin)));
  }
  for (const d of ticks(0, 1, 4)) {
    const a = project(1, d, 0);
    body += path([project(0, d, 1), project(0, d, 0), a], grid);
    body += label(
      a[0] + 10,
      a[1] + 5,
      +(horizon * d * d).toFixed(horizon < 16 ? 2 : 0) + "d",
      "start",
    );
  }
  body +=
    label(259, 395, "Log-moneyness  ln(K/F)") +
    label(654, 332, "Expiry (√days)");
  body += label(45, 136, "IV");
  for (let i = slices.length - 1; i >= 0; i--) {
    const r = slices[i],
      next = slices[i + 1];
    if (next) {
      for (let j = 0; j < r.curve.length - 1; j += 2) {
        const p = r.curve[j],
          q = r.curve[j + 2],
          t = next.curve[j],
          v = next.curve[j + 2];
        const coords = [
          point(r, p),
          point(r, q),
          point(next, v),
          point(next, t),
        ];
        const color = ramp((p.iv + q.iv + t.iv + v.iv) / 4);
        body += `<polygon points="${coords.join(" ")}" fill="${color}" stroke="${color}" stroke-width=".85" ${info(i, p)}/>`;
        if (j % 6 === 0)
          body += path(
            [coords[0], coords[3]],
            "#15295045",
            0.8,
            'pointer-events="none"',
          );
      }
    }
    const edge = r.curve.map((p) => point(r, p));
    body += path(edge, "#162e6377", 1, 'pointer-events="none"');
    if (!next) {
      for (let j = 0; j < edge.length - 1; j += 2)
        body += path(
          edge.slice(j, j + 3),
          "transparent",
          8,
          info(i, r.curve[j]),
        );
    }
  }
  const r = slices[selected],
    line = r.curve.map((p) => point(r, p));
  body +=
    path(line, "white", 5, 'pointer-events="none"') +
    path(line, navy, 2.7, 'pointer-events="none"');
  return svg(
    738,
    412,
    body,
    "Fitted IV by log-moneyness and square root of days to expiry",
  );
}

function heatmap() {
  const x = (k) => 71 + 632 * norm(k),
    height = 342 / slices.length;
  let body = "";
  slices.forEach((r, i) => {
    const y = 358 - (i + 1) * height;
    if (i % Math.ceil(slices.length / 12) === 0 || selected === i)
      body += label(60, y + height / 2 + 4, days(r) + "d", "end");
    const width = (x(r.right) - x(r.left)) / (r.curve.length - 1);
    r.curve.slice(0, -1).forEach((p) => {
      body += `<rect shape-rendering="crispEdges" x="${x(p.k)}" y="${y}" width="${width}" height="${height}" fill="${ramp(p.iv)}" ${info(i, p)}/>`;
    });
    if (i === selected)
      body += `<rect x="${x(r.left)}" y="${y}" width="${x(r.right) - x(r.left)}" height="${height}" fill="none" stroke="${navy}" stroke-width="2"/>`;
  });
  for (const k of ticks(kMin, kMax, 6)) body += label(x(k), 378, signed(k));
  body += path(
    [
      [x(0), 16],
      [x(0), 358],
    ],
    "#fff",
    1.5,
    'stroke-dasharray="4 4" pointer-events="none"',
  );
  return svg(
    738,
    412,
    body + label(384, 403, "Log-moneyness  ln(K/F)"),
    "IV by expiry, categorical rows",
  );
}

function render() {
  const r = slices[selected];
  el("expiry").value = selected;
  el("metrics").innerHTML = [
    ["ATM volatility", pct(r.atm, 2), "Forward " + r.forward.toFixed(2)],
    [
      "Fitted quotes",
      fmt(s.fitted_quotes),
      fmt(s.input_rows) + " contracts scanned",
    ],
    ["Inside bid–ask", pct(s.in_spread), "Full-sample fit"],
    ["Holdout RMSE", s.svi_rmse.toFixed(3), "Vol points · SVI"],
  ]
    .map(
      ([name, v, h]) =>
        `<div><span>${name}</span><strong>${v}</strong><small>${h}</small></div>`,
    )
    .join("");
  el("slice").textContent = r.count + " strikes · " + days(r) + "d";
  el("low").textContent = pct(low);
  el("high").textContent = pct(high);
  el("mesh").setAttribute("aria-pressed", !heat);
  el("heat").setAttribute("aria-pressed", heat);
  el("mesh").hidden = slices.length === 1;
  el("surface").innerHTML = heat ? heatmap() : surface();
  el("hint").textContent =
    s.expiries +
    " expiries · " +
    (heat
      ? "One row per expiry, ordered by maturity."
      : "Depth uses √days. Mesh connects adjacent fitted smiles.") +
    " Select a slice to inspect it.";
  el("smile").innerHTML = lineChart(true);
  el("term").innerHTML = lineChart(false);
  el("tip").hidden = true;
}
el("expiry").onchange = (e) => {
  selected = +e.target.value;
  render();
};
el("mesh").onclick = () => {
  heat = false;
  render();
};
el("heat").onclick = () => {
  heat = true;
  render();
};
document.addEventListener("click", (e) => {
  if (e.target.dataset.index != null) {
    selected = +e.target.dataset.index;
    render();
  }
});
document.addEventListener("pointermove", (e) => {
  const tip = el("tip");
  tip.hidden = !e.target.dataset.tip;
  if (tip.hidden) return;
  tip.textContent = e.target.dataset.tip;
  tip.style.left =
    Math.min(e.clientX + 12, innerWidth - tip.offsetWidth - 8) + "px";
  tip.style.top =
    Math.min(e.clientY + 14, innerHeight - tip.offsetHeight - 8) + "px";
});
render();
