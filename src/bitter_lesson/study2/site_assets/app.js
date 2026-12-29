/* BioSegBench data browser. No dependencies; every number comes from data/bench.js (window.BENCH), built by
   bitter_lesson.study2.site from the analysis outputs. Text from the data goes into the DOM as text nodes. */
(function () {
  "use strict";
  const B = window.BENCH;
  const app = document.getElementById("app");
  const tipEl = document.getElementById("tip");
  if (!B) { app.textContent = "data/bench.js is missing: build the site with `make site`."; return; }

  // ------------------------------------------------------------------ helpers
  function h(tag, attrs, ...kids) {
    const el = document.createElement(tag);
    for (const [k, v] of Object.entries(attrs || {})) {
      if (v == null || v === false) continue;
      if (k === "class") el.className = v;
      else if (k === "style" && typeof v === "object") Object.assign(el.style, v);
      else if (k.startsWith("on")) el.addEventListener(k.slice(2), v);
      else if (k === "html") el.innerHTML = v;            // only for fixed strings written in this file
      else el.setAttribute(k, v === true ? "" : v);
    }
    // links to other sites open in a new tab
    if (tag === "a" && /^https?:/.test(attrs?.href || "") && !/^https:\/\/(www\.)?phenotyper\.com\//.test(attrs.href)) { el.target = "_blank"; el.rel = "noopener"; }
    add(el, kids);
    return el;
  }
  function add(el, kids) {
    for (const c of kids.flat(Infinity)) {
      if (c == null || c === false) continue;
      el.appendChild(c instanceof Node ? c : document.createTextNode(String(c)));
    }
    return el;
  }
  const NS = "http://www.w3.org/2000/svg";
  function s(tag, attrs, ...kids) {
    const el = document.createElementNS(NS, tag);
    for (const [k, v] of Object.entries(attrs || {})) {
      if (v == null || v === false) continue;
      if (k.startsWith("on")) el.addEventListener(k.slice(2), v);
      else el.setAttribute(k, v);
    }
    for (const c of kids.flat(Infinity)) {
      if (c == null || c === false) continue;
      el.appendChild(c instanceof Node ? c : document.createTextNode(String(c)));
    }
    return el;
  }
  const f2 = (x) => (x == null || isNaN(x) ? "–" : Number(x).toFixed(2));
  const f3 = (x) => (x == null || isNaN(x) ? "–" : Number(x).toFixed(3));
  const pct = (x) => (x == null ? "–" : Math.round(100 * x) + "%");
  const money = (x) => (x == null ? "–" : "$" + (x < 0.1 ? x.toFixed(3) : x.toFixed(2)));
  const clamp = (x, a, b) => Math.max(a, Math.min(b, x));
  const css = (v) => getComputedStyle(document.documentElement).getPropertyValue(v).trim();

  // ------------------------------------------------------------------ data
  const M = B.models;
  const name = (t) => (M[t] ? M[t].name : t);
  const card = [...B.scorecard].sort((a, b) => a.rank - b.rank);
  const CARD = Object.fromEntries(card.map((r) => [r.model, r]));
  const LABS = Object.keys(B.pairs);                         // lab order fixes the categorical colour
  const LAB_COLOR = Object.fromEntries(LABS.map((l, i) => [l, `var(--s${i + 1})`]));
  const T1 = card.filter((r) => M[r.model] && M[r.model].gen === "T1").map((r) => r.model);
  const REFS = card.filter((r) => M[r.model] && M[r.model].gen === "R").map((r) => r.model);
  const T0 = LABS.map((l) => B.pairs[l][0]).filter((t) => M[t]);
  const ORDER = [...T1, ...REFS, ...T0];
  const STUDY = Object.fromEntries(B.studies.map((x) => [x.key, x]));
  const ITEMS = B.items;
  const ITEM = Object.fromEntries(ITEMS.map((i) => [i.uid, i]));
  const byStudy = (k) => ITEMS.filter((i) => i.study === k).sort((a, b) => a.pos - b.pos);
  const BS = {};
  for (const r of B.by_study) (BS[r.model] = BS[r.model] || {})[r.study] = r;
  const asset = (path) => (B.asset_base || "") + path;
  const img = (uid, f) => asset(`img/${encodeURIComponent(uid)}/${f}.webp`);
  const METRIC = { miou: "mIoU", iou: "IoU", sbd: "SBD", f1_050: "F1", det_f1: "F1" };
  const metricOf = (k) => METRIC[STUDY[k].metric] || STUDY[k].metric;
  const genLabel = { T1: "current", T0: "earliest", R: "open-weight" };
  const nOutputs = ITEMS.reduce((n, i) => n + Object.values(i.out).filter((o) => o.img).length, 0);

  function scoreBg(v) {
    if (v == null) return { background: "var(--surface-2)", color: "var(--ink-3)" };
    const k = clamp(Math.floor(v * 8), 0, 7);
    const dark = document.documentElement.dataset.theme === "dark";
    const light = dark ? k <= 4 : k <= 3;
    return { background: `var(--seq-${k})`, color: light ? "var(--ink)" : dark ? "#0b0b0b" : "#ffffff" };
  }

  // ------------------------------------------------------------------ tooltip
  function tip(e, ...nodes) {
    tipEl.replaceChildren();
    add(tipEl, nodes);
    tipEl.hidden = false;
    const r = tipEl.getBoundingClientRect();
    let x = e.clientX + 14, y = e.clientY + 14;
    if (x + r.width > innerWidth - 8) x = e.clientX - r.width - 14;
    if (y + r.height > innerHeight - 8) y = e.clientY - r.height - 14;
    tipEl.style.left = x + "px";
    tipEl.style.top = y + "px";
  }
  const untip = () => { tipEl.hidden = true; };
  function tipOn(el, fn) {
    el.addEventListener("pointermove", (e) => tip(e, ...fn()));
    el.addEventListener("pointerleave", untip);
    el.addEventListener("focus", (e) => { const r = el.getBoundingClientRect(); tip({ clientX: r.right, clientY: r.top }, ...fn()); });
    el.addEventListener("blur", untip);
    return el;
  }
  const tv = (v) => h("div", { class: "tv" }, v);
  const tl = (v) => h("div", { class: "tl" }, v);

  // ------------------------------------------------------------------ chart frame
  function chart(draw, minH) {
    const box = h("div", { class: "chart", style: { minHeight: (minH || 120) + "px" } });
    let last = 0;
    const ro = new ResizeObserver((es) => {
      const w = Math.round(es[0].contentRect.width);
      if (w && Math.abs(w - last) > 4) { last = w; box.replaceChildren(draw(w)); }
    });
    ro.observe(box);
    return box;
  }

  /* Ranked dot plot with 95% intervals. rows: {label, v, lo, hi, hollow, old, band, tip(), click} */
  function dotPlot(rows, o = {}) {
    const rowH = o.rowH || 32, top = 30, labelW = o.labelW || 210, right = 54;
    return chart((W) => {
      const H = top + rows.length * rowH + (o.refX != null ? 24 : 6);
      const xmax = o.xmax || 1;
      const x = (v) => labelW + (clamp(v, 0, xmax) / xmax) * (W - labelW - right);
      const svg = s("svg", { viewBox: `0 0 ${W} ${H}`, height: H, role: "img", "aria-label": o.aria || "dot plot" });
      const grid = s("g", { class: "grid" });
      for (let t = 0; t <= xmax + 1e-9; t += o.step || 0.2) {
        grid.append(s("line", { x1: x(t), x2: x(t), y1: top - 6, y2: H - 4 }));
        svg.append(s("text", { x: x(t), y: 14, "text-anchor": "middle", class: "t3" }, t.toFixed(1)));
      }
      svg.append(grid);
      rows.forEach((r, i) => {
        const y = top + i * rowH + rowH / 2;
        const g = s("g", { class: "row" + (r.dim ? " dim" : ""), tabindex: 0 });
        if (r.band) g.append(s("rect", { class: "band", x: 0, y: y - rowH / 2, width: W, height: rowH, rx: 6 }));
        const hit = s("rect", { class: "hit", x: 0, y: y - rowH / 2, width: W, height: rowH, rx: 6 });
        g.append(hit);
        g.append(s("text", { x: labelW - 14, y: y + 4, "text-anchor": "end" }, r.label));
        if (r.lo != null && r.hi != null) g.append(s("line", { class: "ci", x1: x(r.lo), x2: x(r.hi), y1: y, y2: y }));
        if (r.v != null) {
          g.append(s("circle", { class: "mark" + (r.hollow ? " hollow" : "") + (r.old ? " old" : ""), cx: x(r.v), cy: y, r: 6.5 }));
          g.append(s("text", { x: W - right + 10, y: y + 4, class: "t2 num" }, f2(r.v)));
        }
        if (r.tip) tipOn(g, r.tip);
        if (r.click) { g.style.cursor = "pointer"; g.addEventListener("click", r.click); }
        svg.append(g);
      });
      if (o.refX != null) {
        svg.append(s("line", { class: "refline", x1: x(o.refX), x2: x(o.refX), y1: top - 8, y2: H - 20 }));
        svg.append(s("text", { x: x(o.refX), y: H - 4, "text-anchor": "middle", class: "t3" }, o.refLabel || ""));
      }
      return svg;
    }, 30 + rows.length * (o.rowH || 32));
  }

  function dodge(ys, gap, lo, hi) {
    const idx = ys.map((y, i) => [y, i]).sort((a, b) => a[0] - b[0]);
    const pos = idx.map((p) => p[0]);
    for (let k = 0; k < 60; k++) {
      for (let i = 1; i < pos.length; i++) if (pos[i] - pos[i - 1] < gap) { const m = (gap - (pos[i] - pos[i - 1])) / 2; pos[i] += m; pos[i - 1] -= m; }
      for (let i = 0; i < pos.length; i++) pos[i] = clamp(pos[i], lo, hi);
    }
    const out = []; idx.forEach((p, k) => { out[p[1]] = pos[k]; }); return out;
  }

  // ------------------------------------------------------------------ shared bits
  function modelPill(t) {
    return h("span", { class: "tag gen-" + M[t].gen }, genLabel[M[t].gen]);
  }
  function legend(items) {
    return h("div", { class: "legend" }, items.map(([c, l, cls]) => h("span", {}, h("i", { class: cls || "", style: { background: c } }), l)));
  }
  function seg(options, value, onpick) {
    return h("div", { class: "seg", role: "tablist" }, options.map(([v, l]) =>
      h("button", { class: v === value ? "on" : "", role: "tab", "aria-selected": v === value ? "true" : "false", onclick: () => onpick(v) }, l)));
  }
  function section(title, sub, ...body) {
    return h("div", { class: "card" }, h("div", { class: "card-head" }, h("div", {}, h("h2", {}, title), sub ? h("div", { class: "sub" }, sub) : null)), body);
  }

  // ------------------------------------------------------------------ overview
  function overview() {
    const top = card[0], second = card.find((r) => r.model !== top.model && M[r.model].gen === "T1");
    const t1Means = B.studies.map((st) => {
      const v = T1.map((t) => BS[t] && BS[t][st.key] && BS[t][st.key].mean).filter((x) => x != null);
      return [st.key, v.reduce((a, b) => a + b, 0) / v.length];
    }).sort((a, b) => b[1] - a[1]);
    const overallGens = B.generations.filter((g) => g.score === "overall");
    const allUp = overallGens.length && overallGens.every((g) => g.diff > 0);
    const value = card.filter((r) => r.per_dollar != null && M[r.model].gen === "T1").sort((a, b) => b.per_dollar - a.per_dollar)[0];

    // Use the fifth highest scoring image of the leading model, as in Figure 1.
    const showcase = ["rosettes", "anatomy", "colonies"].map((key) =>
      byStudy(key).filter((it) => it.out[top.model]?.score != null)
        .sort((a, b) => b.out[top.model].score - a.out[top.model].score || b.id.localeCompare(a.id))[4])
      .filter((it) => it?.out[top.model].img);
    const examples = showcase.length ? h("div", { class: "hero-examples" },
      h("div", { class: "example-labels" }, ["Input", "Reference", name(top.model)].map((label) => h("span", {}, label))),
      showcase.map((it) => h("a", { class: "example-row", href: `#/compare?i=${it.uid}&m=${top.model}`,
        "aria-label": `Compare ${STUDY[it.study].title}, image ${it.pos}` },
        [["input", "Input"], ["ref", "Reference"], [top.model, name(top.model)]].map(([file, label]) =>
          h("img", { src: img(it.uid, file), alt: `${STUDY[it.study].title} · ${label}` })),
        h("span", {}, STUDY[it.study].title, h("b", {}, `${f2(it.out[top.model].score)} ${metricOf(it.study)}`))))) : null;

    return [
      h("section", { class: "hero" + (examples ? "" : " no-examples") },
        h("div", {},
          h("h1", {}, "Can image generators segment plants and microbes?"),
          h("p", { class: "lead" }, "We asked general-purpose image generators to turn research images into colour-coded label maps using a written prompt. Explore how their answers compare with expert annotations."),
          h("p", { class: "sub" }, "Each task is scored from 0 to 1 with its usual measure, where 1 is perfect agreement with the annotation."),
          h("div", { class: "btns" },
            h("a", { class: "btn primary", href: "#/compare" }, "Compare model outputs"),
            h("a", { class: "btn", href: "#/leaderboard" }, "See the leaderboard"))),
        examples),

      h("div", { class: "grid g4" },
        [[Object.keys(M).length, "models from " + new Set(Object.values(M).map((m) => m.lab)).size + " labs"], [B.studies.length, "studies, from field to microscope"],
         [ITEMS.length, "benchmark images"], [nOutputs.toLocaleString(), "model outputs, all viewable"]]
          .map(([v, l]) => h("div", { class: "card stat" }, h("div", { class: "v" }, v), h("div", { class: "l" }, l)))),

      h("div", { class: "grid g4 section" },
        h("div", { class: "card finding" }, h("div", { class: "k" }, "Leader"), h("div", { class: "big" }, name(top.model)),
          h("p", {}, `Overall skill ${f2(top.overall[0])} (0 = the best constant answer, 1 = perfect), ahead of ${name(second.model)} at ${f2(second.overall[0])}. It is the only model in the top tier.`)),
        h("div", { class: "card finding" }, h("div", { class: "k" }, "New beats old"), h("div", { class: "big" }, B.h2.from != null ? `${f2(B.h2.from)} → ${f2(B.h2.to)}` : (B.h2.est > 0 ? "+" : "") + f2(B.h2.est)),
          h("p", {}, `Mean score of ${LABS.length} labs' earliest and current models on the same images, a gain of ${f2(B.h2.est)}. ${allUp ? "Every lab improved. " : ""}Old models often handed back the photo instead of a map.`)),
        h("div", { class: "card finding" }, h("div", { class: "k" }, "Scores vary by task"), h("div", { class: "big" }, `${f2(t1Means[0][1])} vs ${f2(t1Means[t1Means.length - 1][1])}`),
          h("p", {}, `Average current-model score on ${STUDY[t1Means[0][0]].title} against ${STUDY[t1Means[t1Means.length - 1][0]].title}. Within a study, images whose target blends into the background tend to score lower.`)),
        value ? h("div", { class: "card finding" }, h("div", { class: "k" }, "Best value"), h("div", { class: "big" }, name(value.model)),
          h("p", {}, `Skill ${f2(value.overall[0])} for about ${money(value.cost)} per image: the most skill per dollar among current models. `, h("a", { href: "#/models" }, "Costs and estimator →"))) : null),

      h("div", { class: "section" }, section("Overall skill", "0 = the best constant answer, 1 = a perfect answer. Bars are 95% intervals. Click a model to compare it head to head.",
        legend([["var(--s1)", "current model"], ["var(--s1)", "open-weight reference", "ring"]]),
        dotPlot(card.map((r) => ({ label: name(r.model), v: r.overall[0], lo: r.overall[1], hi: r.overall[2], hollow: M[r.model].gen === "R", band: r.tier % 2 === 1,
          tip: () => [tv(f2(r.overall[0])), tl(`${name(r.model)} · ${M[r.model].lab}`), tl(`95% interval ${f2(r.overall[1])}–${f2(r.overall[2])} · tier ${r.tier}`)],
          click: () => go(`#/h2h?a=${r.model}&b=${r.model === top.model ? second.model : top.model}`) })), { aria: "Overall skill by model" }),
        h("div", { class: "small muted" }, "Shaded bands group models the benchmark cannot separate (tiers)."))),

      h("div", { class: "section btns" },
        h("a", { class: "btn", href: "#/generations" }, "Earliest vs current models"),
        h("a", { class: "btn", href: "#/beyond" }, "Examples with finer labels")),
      h("div", { class: "section" }, h("div", { class: "card-head" }, h("h2", {}, "The ten studies"), h("a", { href: "#/studies" }, "All studies →")), studyCards()),
    ];
  }

  function studyCards() {
    const best = T1[0];
    return h("div", { class: "studycards" }, B.studies.map((st) => {
      const it = byStudy(st.key)[0];
      const v = T1.map((t) => [t, BS[t] && BS[t][st.key] ? BS[t][st.key].mean : null]).filter((p) => p[1] != null).sort((a, b) => b[1] - a[1])[0];
      return h("a", { class: "studycard", href: `#/studies/${st.key}` },
        it ? h("div", { class: "pair" }, h("img", { src: img(it.uid, "thumb"), alt: "", loading: "lazy" }), h("img", { src: img(it.uid, "ref"), alt: "", loading: "lazy" })) : null,
        h("div", { class: "body" }, h("b", {}, st.title), h("span", {}, v ? `Best: ${name(v[0])} ${f2(v[1])} ${metricOf(st.key)}` : st.task)));
    }));
  }

  // ------------------------------------------------------------------ leaderboard
  const lb = { metric: "overall", refs: true };
  function leaderboard() {
    const def = B.score_defs.find((d) => d.key === lb.metric);
    const rows = card.filter((r) => lb.refs || M[r.model].gen !== "R").filter((r) => r[lb.metric] && r[lb.metric][0] != null)
      .sort((a, b) => (lb.metric === "overall" ? a.rank - b.rank : b[lb.metric][0] - a[lb.metric][0]));
    const plot = dotPlot(rows.map((r) => ({ label: name(r.model), v: r[lb.metric][0], lo: r[lb.metric][1], hi: r[lb.metric][2], hollow: M[r.model].gen === "R",
      band: lb.metric === "overall" && r.tier % 2 === 1,
      tip: () => [tv(f2(r[lb.metric][0])), tl(`${name(r.model)} · ${M[r.model].lab}`), tl(`95% interval ${f2(r[lb.metric][1])}–${f2(r[lb.metric][2])}`),
        lb.metric === "alignment" ? tl(`judged on ${r.alignment_n} label maps`) : null] })), { aria: def.label + " by model" });

    return [
      h("h1", {}, "Leaderboard"),
      h("p", { class: "lead" }, "Pick a score to rank by. Overall skill is the headline; the other six show how each model succeeds or fails."),
      h("div", { class: "toolbar" },
        seg(B.score_defs.map((d) => [d.key, d.label]), lb.metric, (v) => { lb.metric = v; render(); }),
        h("label", { class: "check" }, h("input", { type: "checkbox", checked: lb.refs, onchange: (e) => { lb.refs = e.target.checked; render(); } }), "Open-weight references")),
      section(def.label, def.desc, legend([["var(--s1)", "current model"], ["var(--s1)", "open-weight reference", "ring"]]), plot),
      h("div", { class: "section" }, section("All scores", "Click a column to sort. Numbers are means over studies; the tier groups models whose ranks overlap.", scoreTable())),
      h("div", { class: "section grid g2" },
        section("Skill against cost", "Each dot is a model. Up is better, left is cheaper. The line joins models no other model beats on both.", costScatter()),
        section("What the scores mean", null, h("dl", { class: "defs" }, B.score_defs.map((d) => [h("dt", {}, d.label), h("dd", {}, d.desc)])))),
    ];
  }

  function scoreTable() {
    const short = { overall: "Overall", format: "Format", coded: "Coded", pure: "Pure", foreground: "Foreground", alignment: "Aligned", counting: "Counting" };
    const cols = [["tier", "Tier"], ["rank", "Rank"], ["model", "Model"], ["lab", "Lab"], ...B.score_defs.map((d) => [d.key, short[d.key] || d.label]), ["cost", "$ / image"]];
    let key = "rank", asc = true;
    const body = h("tbody");
    const val = (r, k) => (k === "model" ? name(r.model) : k === "lab" ? M[r.model].lab : Array.isArray(r[k]) ? r[k][0] : r[k]);
    function fill() {
      const rows = card.filter((r) => lb.refs || M[r.model].gen !== "R").slice().sort((a, b) => {
        const x = val(a, key), y = val(b, key);
        if (x == null) return 1; if (y == null) return -1;
        return (typeof x === "string" ? x.localeCompare(y) : x - y) * (asc ? 1 : -1);
      });
      body.replaceChildren(...rows.map((r, i) => h("tr", { class: key === "rank" && i > 0 && rows[i - 1].tier !== r.tier ? "tierbreak" : "" },
        h("td", {}, h("span", { class: "tier" }, r.tier)),
        h("td", { class: "n" }, r.rank, h("span", { class: "muted small" }, ` (${r.rank_lo}–${r.rank_hi})`)),
        h("td", {}, h("a", { href: `#/h2h?a=${r.model}` }, name(r.model)), " ", M[r.model].gen === "R" ? modelPill(r.model) : null),
        h("td", { class: "sub" }, M[r.model].lab),
        B.score_defs.map((d) => h("td", { class: "n" }, f2(r[d.key][0]), h("span", { class: "bar" }, h("i", { style: { width: pct(clamp(r[d.key][0] || 0, 0, 1)) } })))),
        h("td", { class: "n" }, money(r.cost)))));
    }
    const head = h("tr", {}, cols.map(([k, l]) => h("th", { class: k === key ? "sorted" + (asc ? " asc" : "") : "", onclick: (e) => {
      if (key === k) asc = !asc; else { key = k; asc = ["rank", "tier", "model", "lab", "cost"].includes(k); }
      [...head.children].forEach((th) => (th.className = "")); e.target.className = "sorted" + (asc ? " asc" : ""); fill();
    } }, l)));
    fill();
    return h("div", { class: "tablewrap" }, h("table", { class: "data" }, h("thead", {}, head), body));
  }

  function costScatter() {
    const pts = card.filter((r) => r.cost != null && (lb.refs || M[r.model].gen !== "R"));
    return chart((W) => {
      const H = 340, L = 44, R = 20, T = 14, Bm = 40;
      const lx = (c) => Math.log10(c);
      const xs = pts.map((p) => lx(p.cost)), x0 = Math.floor(Math.min(...xs) * 2) / 2 - 0.1, x1 = Math.ceil(Math.max(...xs) * 2) / 2 + 0.1;
      const X = (c) => L + ((lx(c) - x0) / (x1 - x0)) * (W - L - R);
      const Y = (v) => T + (1 - v / 0.8) * (H - T - Bm);
      const svg = s("svg", { viewBox: `0 0 ${W} ${H}`, height: H, role: "img", "aria-label": "Overall skill against cost per image" });
      const g = s("g", { class: "grid" });
      for (let v = 0; v <= 0.8 + 1e-9; v += 0.2) { g.append(s("line", { x1: L, x2: W - R, y1: Y(v), y2: Y(v) })); svg.append(s("text", { x: L - 8, y: Y(v) + 4, "text-anchor": "end", class: "t3" }, v.toFixed(1))); }
      for (const c of [0.003, 0.01, 0.03, 0.1, 0.3]) if (lx(c) >= x0 && lx(c) <= x1) { g.append(s("line", { x1: X(c), x2: X(c), y1: T, y2: H - Bm })); svg.append(s("text", { x: X(c), y: H - Bm + 18, "text-anchor": "middle", class: "t3" }, "$" + c)); }
      svg.prepend(g);
      svg.append(s("text", { x: (L + W - R) / 2, y: H - 4, "text-anchor": "middle", class: "t2" }, "cost per image (log scale)"));
      const fr = pts.filter((p) => p.frontier).sort((a, b) => a.cost - b.cost);
      if (fr.length > 1) svg.append(s("polyline", { points: fr.map((p) => `${X(p.cost)},${Y(p.overall[0])}`).join(" "), fill: "none", stroke: "var(--ink-3)", "stroke-width": 1.5, "stroke-dasharray": "4 4" }));
      const labelled = new Set([...fr.map((p) => p.model), card[0].model]);
      for (const p of pts) {
        const cx = X(p.cost), cy = Y(p.overall[0]);
        const gg = s("g", { class: "row", tabindex: 0 });
        gg.append(s("circle", { class: "hit", cx, cy, r: 13 }));
        gg.append(s("circle", { class: "mark" + (M[p.model].gen === "R" ? " hollow" : ""), cx, cy, r: 6.5 }));
        if (labelled.has(p.model)) gg.append(s("text", { x: cx + 10, y: cy - 8, class: "t2" }, name(p.model)));
        tipOn(gg, () => [tv(f2(p.overall[0]) + " skill"), tl(name(p.model)), tl(money(p.cost) + " per image" + (p.frontier ? " · on the frontier" : ""))]);
        svg.append(gg);
      }
      return svg;
    }, 340);
  }

  // ------------------------------------------------------------------ comparator
  const cmp = { uid: null, models: null, sort: "score", size: 260 };
  const PRESETS = () => [["current", "All current", T1], ["top4", "Top 4", T1.slice(0, 4)], ["pairs", "Earliest vs current", LABS.flatMap((l) => B.pairs[l])],
    ["refs", "Open-weight", REFS], ["all", "Everything", ORDER]];

  function compare(q) {
    if (q.get("i") && ITEM[q.get("i")]) cmp.uid = q.get("i");
    if (!cmp.uid) cmp.uid = (byStudy(B.studies[0].key)[0] || ITEMS[0]).uid;
    if (q.get("m")) cmp.models = q.get("m").split(",").filter((t) => M[t]);
    if (!cmp.models) cmp.models = T1.slice(0, 2);
    if (q.get("p")) { const p = PRESETS().find((x) => x[0] === q.get("p")); if (p) cmp.models = [...p[2]]; }
    const it = ITEM[cmp.uid], st = STUDY[it.study];
    const sel = new Set(cmp.models);
    const update = (patch) => { Object.assign(cmp, patch); const u = `#/compare?i=${cmp.uid}&m=${cmp.models.join(",")}`; history.replaceState(null, "", u); render(); };

    // side panel
    const side = h("div", { class: "side" },
      h("div", {}, h("h4", {}, "Study"),
        h("select", { style: { width: "100%" }, onchange: (e) => update({ uid: byStudy(e.target.value)[0].uid }) },
          B.studies.map((x) => h("option", { value: x.key, selected: x.key === it.study }, x.title)))),
      h("div", {}, h("h4", {}, `Image (${byStudy(it.study).length})`),
        h("div", { class: "imgs" }, byStudy(it.study).map((x) => h("button", { class: "thumb" + (x.uid === it.uid ? " on" : ""), title: `Image ${x.pos}`, onclick: () => update({ uid: x.uid }) },
          h("img", { src: img(x.uid, "thumb"), alt: `image ${x.pos}`, loading: "lazy" }), h("span", { class: "badge" }, x.pos))))),
      h("div", {}, h("h4", {}, "Quick picks"), h("div", { class: "chips" }, PRESETS().map(([k, l, ms]) =>
        h("button", { class: "chip" + (ms.length === sel.size && ms.every((t) => sel.has(t)) ? " on" : ""), onclick: () => update({ models: [...ms] }) }, l)))),
      [["Current models", T1], ["Open-weight references", REFS], ["Earliest models (images 1–5)", T0]].map(([title, list]) => list.length ? h("div", {}, h("h4", {}, title),
        h("div", { class: "mgroup" }, list.map((t) => h("label", { class: "mrow" },
          h("input", { type: "checkbox", checked: sel.has(t), onchange: (e) => { const ms = ORDER.filter((x) => (x === t ? e.target.checked : sel.has(x))); update({ models: ms }); } }),
          h("span", {}, name(t)), h("span", { class: "sc" }, it.out[t] ? f2(it.out[t].score) : "not run"))))) : null));

    // tiles
    const ar = it.w && it.h ? `${it.w} / ${it.h}` : "1";
    let ms = cmp.models.filter((t) => M[t]);
    if (cmp.sort === "score") ms = ms.slice().sort((a, b) => ((it.out[b] || {}).score ?? -1) - ((it.out[a] || {}).score ?? -1));
    const ranked = ms.filter((t) => it.out[t] && it.out[t].score != null);
    const views = [{ kind: "input", label: "Input", src: img(it.uid, "input") }, { kind: "ref", label: "Reference (expert annotation)", src: img(it.uid, "ref") },
      ...ms.map((t) => ({ kind: "model", t, label: name(t), src: it.out[t] && it.out[t].img ? img(it.uid, t) : null, o: it.out[t] }))];
    const tiles = h("div", { class: "tiles", style: { "--tile": cmp.size + "px" } }, views.map((v, i) => {
      const o = v.o;
      const sc = o && o.score != null ? o.score : null;
      return h("div", { class: "tile" + (v.kind !== "model" ? " fixed" : ""), tabindex: 0, onclick: () => viewer(views, i, it), onkeydown: (e) => { if (e.key === "Enter") viewer(views, i, it); } },
        h("div", { class: "im", style: { aspectRatio: ar } },
          v.src ? h("img", { src: v.src, alt: v.label, loading: "lazy" }) : h("div", { class: "none" }, o ? (o.type === "refusal" ? "No image: the provider refused this request (scored 0)" : "No image returned (scored 0)") : "Not run on this image"),
          v.kind === "model" && sc != null && cmp.sort === "score" ? h("span", { class: "rankpill" }, "#" + (ranked.indexOf(v.t) + 1)) : null,
          o && o.type && o.type !== "map" ? h("span", { class: "typepill" }, B.type_label[o.type] || o.type) : null,
          o && o.retry ? h("span", { class: "typepill retry", title: "The first call failed; this is the logged retry (CHANGELOG 61)" }, "retry") : null),
        v.kind === "model" ? h("div", { class: "meter" }, h("i", { style: { width: pct(clamp(sc || 0, 0, 1)) } })) : null,
        h("div", { class: "cap" },
          h("div", {}, h("div", { class: "nm" }, v.label), h("div", { class: "lab" }, v.kind === "model" ? `${M[v.t].lab} · ${genLabel[M[v.t].gen]}` : v.kind === "ref" ? (it.study === "veins" ? "Grey shows the unscored area" : "what a perfect answer looks like") : `${st.title}, image ${it.pos}`)),
          v.kind === "model" ? h("div", { class: "score" }, h("b", {}, f2(sc)), h("small", {}, metricOf(it.study))) : null));
    }));

    const idx = byStudy(it.study).findIndex((x) => x.uid === it.uid), list = byStudy(it.study);
    return h("div", { class: "cmp" }, side, h("div", {},
      h("div", { class: "card-head" },
        h("div", {}, h("h1", { style: { fontSize: "26px" } }, `${st.title} · image ${it.pos}`), h("div", { class: "sub" }, st.blurb, " Score: ", metricOf(it.study), it.ceiling != null && it.ceiling < 0.995 ? ` (a perfect answer scores ${f2(it.ceiling)} here)` : "")),
        h("div", { class: "btns" },
          h("a", { class: "btn sm", href: "#/h2h" }, "Head to head"),
          h("button", { class: "btn sm", disabled: idx <= 0, onclick: () => update({ uid: list[idx - 1].uid }) }, "← Previous image"),
          h("button", { class: "btn sm", disabled: idx >= list.length - 1, onclick: () => update({ uid: list[idx + 1].uid }) }, "Next image →"))),
      h("div", { class: "toolbar" },
        h("span", { class: "sub small" }, "Order"), seg([["score", "Best first"], ["board", "Leaderboard order"]], cmp.sort, (v) => update({ sort: v })),
        h("span", { class: "sub small" }, "Size"), h("input", { type: "range", min: 180, max: 520, step: 20, value: cmp.size, oninput: (e) => { cmp.size = +e.target.value; tiles.style.setProperty("--tile", cmp.size + "px"); } }),
        h("span", { class: "sub small" }, "Click any image to inspect it with a slider against the reference or input.")),
      tiles));
  }

  // full-screen viewer with a drag slider
  function viewer(views, i, it) {
    let mode = views[i].kind === "model" ? "ref" : "single", split = 50, opacity = 0.6;
    const root = h("div", { class: "viewer", role: "dialog", "aria-modal": "true" });
    const close = () => { root.remove(); document.removeEventListener("keydown", key); };
    function key(e) { if (e.key === "Escape") close(); else if (e.key === "ArrowRight") step(1); else if (e.key === "ArrowLeft") step(-1); }
    const step = (d) => { i = (i + d + views.length) % views.length; if (views[i].kind !== "model") mode = "single"; else if (mode === "single") mode = "ref"; draw(); };
    function draw() {
      const v = views[i];
      const other = mode === "ref" ? { src: img(it.uid, "ref"), label: "Reference" } : { src: img(it.uid, "input"), label: "Input" };
      const frame = h("div", { class: "frame" });
      if (!v.src) frame.append(h("div", { style: { padding: "60px", color: "#bbb" } }, v.o ? B.type_label[v.o.type] || "no image" : "not run on this image"));
      else if (mode === "single") frame.append(h("img", { src: v.src, alt: v.label }));
      else if (mode === "overlay") {
        frame.append(h("img", { src: img(it.uid, "input"), alt: "input" }), h("img", { class: "ov", src: v.src, alt: v.label, style: { opacity } }));
      } else {
        const topImg = h("img", { class: "ov", src: v.src, alt: v.label, style: { clipPath: `inset(0 ${100 - split}% 0 0)` } });
        const div = h("div", { class: "divider", style: { left: split + "%" } });
        frame.append(h("img", { src: other.src, alt: other.label }), topImg, div,
          h("span", { class: "lbl", style: { left: "10px" } }, v.label), h("span", { class: "lbl", style: { right: "10px" } }, other.label));
        const move = (e) => { const r = frame.getBoundingClientRect(); split = clamp(((e.clientX - r.left) / r.width) * 100, 0, 100); topImg.style.clipPath = `inset(0 ${100 - split}% 0 0)`; div.style.left = split + "%"; };
        frame.addEventListener("pointerdown", (e) => { frame.setPointerCapture(e.pointerId); move(e); frame.onpointermove = move; });
        frame.addEventListener("pointerup", () => { frame.onpointermove = null; });
      }
      const modes = v.kind === "model" && v.src ? [["ref", "Slide vs reference"], ["input", "Slide vs input"], ["overlay", "Overlay on input"], ["single", "Output only"]] : [];
      root.replaceChildren(
        h("div", { class: "vh" }, h("span", { class: "title" }, v.label), v.kind === "model" ? h("span", {}, `${M[v.t].lab} · ${f2(v.o && v.o.score)} ${metricOf(it.study)}`) : null,
          modes.length ? seg(modes, mode, (m) => { mode = m; draw(); }) : null,
          mode === "overlay" ? h("label", { class: "check", style: { color: "#bbb" } }, "Opacity", h("input", { type: "range", min: 0, max: 1, step: 0.05, value: opacity, oninput: (e) => { opacity = +e.target.value; frame.querySelector(".ov").style.opacity = opacity; } })) : null,
          h("button", { class: "close", onclick: close }, "Close ✕")),
        h("div", { class: "stage", onclick: (e) => { if (e.target.classList.contains("stage")) close(); } },
          h("button", { class: "nav-arrow", style: { left: "14px" }, onclick: () => step(-1), "aria-label": "previous" }, "‹"), frame,
          h("button", { class: "nav-arrow", style: { right: "14px" }, onclick: () => step(1), "aria-label": "next" }, "›")),
        h("div", { class: "vf" }, h("span", {}, `${STUDY[it.study].title}, image ${it.pos}`), h("span", {}, `${i + 1} of ${views.length}`),
          h("span", {}, "← → to move between models · drag to compare · Esc to close")));
    }
    document.body.append(root);
    document.addEventListener("keydown", key);
    draw();
  }

  // ------------------------------------------------------------------ head to head
  const hh = { a: null, b: null, study: "all", diff: false };
  function h2h(q) {
    hh.a = q.get("a") && M[q.get("a")] ? q.get("a") : hh.a || T1[0];
    hh.b = q.get("b") && M[q.get("b")] ? q.get("b") : hh.b || (T1[1] === hh.a ? T1[0] : T1[1]);
    const A = hh.a, Bm = hh.b;
    const set = (patch) => { Object.assign(hh, patch); history.replaceState(null, "", `#/h2h?a=${hh.a}&b=${hh.b}`); render(); };
    const both = ITEMS.filter((i) => i.out[A] && i.out[Bm] && i.out[A].score != null && i.out[Bm].score != null);
    let wa = 0, wb = 0, tie = 0;
    for (const i of both) { const d = i.out[A].score - i.out[Bm].score; if (Math.abs(d) < 0.01) tie++; else if (d > 0) wa++; else wb++; }
    const pick = (v, other, k) => h("select", { onchange: (e) => set({ [k]: e.target.value }) },
      [["Current", T1], ["Open-weight", REFS], ["Earliest", T0]].map(([g, l]) => h("optgroup", { label: g }, l.map((t) => h("option", { value: t, selected: t === v, disabled: t === other }, name(t))))));
    const ca = CARD[A], cb = CARD[Bm];
    const studies = B.studies.filter((st) => BS[A] && BS[Bm] && BS[A][st.key] && BS[Bm][st.key]);

    const dumb = chart((W) => {
      const rowH = 34, top = 28, L = 170, R = 20;
      const H = top + studies.length * rowH + 6;
      const x = (v) => L + clamp(v, 0, 1) * (W - L - R);
      const svg = s("svg", { viewBox: `0 0 ${W} ${H}`, height: H, role: "img", "aria-label": "Score per study for both models" });
      const g = s("g", { class: "grid" });
      for (let t = 0; t <= 1.0001; t += 0.2) { g.append(s("line", { x1: x(t), x2: x(t), y1: top - 6, y2: H - 4 })); svg.append(s("text", { x: x(t), y: 14, "text-anchor": "middle", class: "t3" }, t.toFixed(1))); }
      svg.append(g);
      studies.forEach((st, k) => {
        const y = top + k * rowH + rowH / 2, a = BS[A][st.key].mean, b = BS[Bm][st.key].mean;
        const row = s("g", { class: "row", tabindex: 0 });
        row.append(s("rect", { class: "hit", x: 0, y: y - rowH / 2, width: W, height: rowH, rx: 6 }));
        row.append(s("text", { x: L - 14, y: y + 4, "text-anchor": "end" }, st.title));
        row.append(s("line", { x1: x(Math.min(a, b)), x2: x(Math.max(a, b)), y1: y, y2: y, stroke: "var(--axis)", "stroke-width": 3, "stroke-linecap": "round" }));
        row.append(s("circle", { cx: x(b), cy: y, r: 7, fill: "var(--s2)", stroke: "var(--surface)", "stroke-width": 2 }));
        row.append(s("circle", { cx: x(a), cy: y, r: 7, fill: "var(--s1)", stroke: "var(--surface)", "stroke-width": 2 }));
        tipOn(row, () => [tl(st.title + " · " + metricOf(st.key)), h("div", { class: "row" }, h("i", { class: "key", style: { background: "var(--s1)" } }), h("b", {}, f2(a)), " ", name(A)),
          h("div", { class: "row" }, h("i", { class: "key", style: { background: "var(--s2)" } }), h("b", {}, f2(b)), " ", name(Bm))]);
        row.style.cursor = "pointer";
        row.addEventListener("click", () => set({ study: st.key }));
        svg.append(row);
      });
      return svg;
    }, 28 + studies.length * 34);

    let rows = both.filter((i) => hh.study === "all" || i.study === hh.study);
    if (hh.diff) rows = rows.filter((i) => Math.abs(i.out[A].score - i.out[Bm].score) >= 0.1);
    rows.sort((x, y) => Math.abs(y.out[A].score - y.out[Bm].score) - Math.abs(x.out[A].score - x.out[Bm].score));
    const fig = (it, t, label, sc, win) => h("figure", { class: win ? "win" : "", onclick: () => go(`#/compare?i=${it.uid}&m=${A},${Bm}`) },
      t && !(it.out[t] && it.out[t].img)
        ? h("div", { class: "noimg" }, h("b", {}, "No image"), h("span", {}, (it.out[t] && it.out[t].type === "refusal" ? "The provider refused this request" : "The call returned no image") + "; scored 0."))
        : h("img", { src: t ? img(it.uid, t) : img(it.uid, label === "Input" ? "input" : "ref"), alt: label, loading: "lazy" }),
      h("figcaption", {}, h("span", {}, label), sc != null ? h("b", {}, f2(sc)) : null));

    return [
      h("h1", {}, "Head to head"),
      h("p", { class: "lead" }, "Pick two models to see where each one wins, study by study and image by image."),
      h("div", { class: "card" }, h("div", { class: "vs" },
        h("div", { class: "side-a" }, legend([["var(--s1)", "Model A"]]), pick(A, Bm, "a"), h("div", { class: "big" }, ca ? f2(ca.overall[0]) : "–"), h("div", { class: "sub small" }, ca ? `overall skill · rank ${ca.rank}` : genLabel[M[A].gen] + " model")),
        h("div", { class: "mid" }, h("div", { style: { fontSize: "28px", fontWeight: 700, color: "var(--ink-3)" } }, "vs"), h("button", { class: "btn sm", onclick: () => set({ a: Bm, b: A }) }, "⇄ swap")),
        h("div", { class: "side-b" }, legend([["var(--s2)", "Model B"]]), pick(Bm, A, "b"), h("div", { class: "big" }, cb ? f2(cb.overall[0]) : "–"), h("div", { class: "sub small" }, cb ? `overall skill · rank ${cb.rank}` : genLabel[M[Bm].gen] + " model"))),
        both.length ? h("div", { style: { marginTop: "18px" } },
          h("div", { class: "winbar" }, h("i", { style: { width: pct(wa / both.length), background: "var(--s1)" } }), h("i", { style: { width: pct(tie / both.length), background: "var(--other)" } }), h("i", { style: { width: pct(wb / both.length), background: "var(--s2)" } })),
          h("div", { class: "toolbar small", style: { justifyContent: "space-between", marginTop: "6px", marginBottom: 0 } },
            h("span", {}, h("b", {}, wa), ` images where ${name(A)} scores higher`), h("span", { class: "muted" }, `${tie} ties (within 0.01)`), h("span", {}, h("b", {}, wb), ` where ${name(Bm)} scores higher`))) : h("p", { class: "sub" }, "These two models were not run on the same images.")),
      h("div", { class: "section" }, section("By study", "Mean primary score per study. Click a study to list its images below.", legend([["var(--s1)", name(A)], ["var(--s2)", name(Bm)]]), dumb)),
      h("div", { class: "section" },
        h("div", { class: "toolbar" }, h("h2", { style: { margin: 0 } }, "Image by image"),
          h("select", { onchange: (e) => set({ study: e.target.value }) }, h("option", { value: "all" }, "All studies"), B.studies.map((x) => h("option", { value: x.key, selected: hh.study === x.key }, x.title))),
          h("label", { class: "check" }, h("input", { type: "checkbox", checked: hh.diff, onchange: (e) => set({ diff: e.target.checked }) }), "Only where they differ by 0.1 or more"),
          h("span", { class: "sub small" }, `${rows.length} images, biggest differences first. The winner is outlined.`)),
        h("div", { class: "pairs" }, rows.map((it) => {
          const a = it.out[A].score, b = it.out[Bm].score;
          return h("div", { class: "pairrow" },
            h("div", { class: "meta" }, h("b", {}, STUDY[it.study].title), `image ${it.pos} · ${metricOf(it.study)}`, h("div", { style: { marginTop: "6px" } }, h("a", { href: `#/compare?i=${it.uid}` }, "all models →"))),
            fig(it, null, "Input"), fig(it, A, name(A), a, a - b >= 0.01), fig(it, null, "Reference"), fig(it, Bm, name(Bm), b, b - a >= 0.01));
        }))),
    ];
  }

  // ------------------------------------------------------------------ studies
  function publishedTable() {
    const P = B.published || [];
    if (!P.length) return null;
    const val = (r, v) => (r.metric.startsWith("count") ? `${(100 * v).toFixed(1)}%` : v === 0.945 ? "0.945" : f2(v));
    const pub = (r) => (r.lo == null ? "–" : val(r, r.lo) === val(r, r.hi) ? val(r, r.lo) : `${val(r, r.lo)}–${val(r, r.hi)}`);
    return h("div", { class: "section" }, section("Against models built for each dataset",
      "Nano Banana 3 beside the score published for each dataset's own model. Those models still lead in most studies. Most published scores come from other test images, so small differences mean little. The published colony counts left out the dataset's \"vague\" photos, which are three of our ten plates. The better score is bold.",
      h("div", { class: "tablewrap" }, h("table", { class: "data" },
        h("thead", {}, h("tr", {}, ["Study", "Measure", "Nano Banana 3", "Published", "Model", "Note"].map((x) => h("th", {}, x)))),
        h("tbody", {}, P.map((r) => h("tr", {}, h("td", {}, h("a", { href: `#/studies/${r.study}` }, STUDY[r.study].title)),
          h("td", {}, r.metric.startsWith("count") ? "count error (lower is better)" : r.metric),
          h("td", {}, h(r.better === "ours" ? "b" : "span", {}, val(r, r.ours))), h("td", {}, h(r.better === "published" ? "b" : "span", {}, pub(r))),
          h("td", {}, r.model), h("td", { style: { whiteSpace: "normal" } }, r.note))))))));
  }
  function studies(key, q) {
    if (!key || !STUDY[key]) {
      return [h("h1", {}, "Studies"), h("p", { class: "lead" }, "Ten imaging setups, from drone images of a field to microscope sections of a root. Each has ten benchmark images and an expert reference."), studyCards(), publishedTable()];
    }
    const st = STUDY[key], list = byStudy(key);
    const withOld = q.get("old") === "1";
    const models = [...T1, ...REFS, ...(withOld ? T0 : [])].filter((t) => BS[t] && BS[t][key]);
    const rows = models.map((t) => ({ t, r: BS[t][key] })).sort((a, b) => b.r.mean - a.r.mean);
    const heat = h("div", { class: "heat", style: { gridTemplateColumns: `190px repeat(${list.length}, minmax(34px, 1fr))` } },
      h("div", {}), list.map((it) => h("a", { class: "hh", href: `#/compare?i=${it.uid}`, title: `Image ${it.pos}` }, h("img", { src: img(it.uid, "thumb"), alt: `image ${it.pos}`, loading: "lazy" }))),
      rows.map(({ t }) => [h("div", { class: "hl" }, name(t)), list.map((it) => {
        const o = it.out[t], v = o ? o.score : null;
        return tipOn(h("div", { class: "hc", style: scoreBg(v), tabindex: 0, onclick: () => go(`#/compare?i=${it.uid}`) }, v == null ? "" : f2(v)),
          () => [tv(v == null ? "not run" : f2(v)), tl(`${name(t)} · image ${it.pos}`), o && o.type !== "map" ? tl(B.type_label[o.type]) : null]);
      })]));
    return [
      h("div", { class: "toolbar" }, h("a", { href: "#/studies" }, "← All studies"), h("div", { class: "chips" }, B.studies.map((x) => h("a", { class: "chip" + (x.key === key ? " on" : ""), href: `#/studies/${x.key}` }, x.title)))),
      h("h1", {}, st.title), h("p", { class: "lead" }, st.blurb, ` Task: ${st.task}. Score: ${metricOf(key)}.`),
      h("p", {}, "Source dataset ", st.source_url ? h("a", { href: st.source_url }, st.source) : st.source),
      key === "veins" ? h("p", {}, "Grey on the reference marks the unannotated area. Scoring is limited to the traced region. The paper also reports an exploratory F1 that allows offsets of up to three pixels on the 1024-pixel grid.") : null,
      h("div", { class: "card" }, h("div", { class: "card-head" }, h("h2", {}, "The ten images"), h("span", { class: "sub" }, "Click one to compare every model on it.")),
        h("div", { class: "strip" }, list.map((it) => h("a", { class: "thumb", href: `#/compare?i=${it.uid}`, title: `Image ${it.pos}` }, h("img", { src: img(it.uid, "thumb"), alt: `image ${it.pos}`, loading: "lazy" }), h("span", { class: "badge" }, it.pos))))),
      h("div", { class: "section grid g2" },
        section("Mean score by model", `Mean ${metricOf(key)} over the images with a 95% interval. The dashed line is what a perfect answer scores after the same processing.`,
          h("div", { class: "toolbar", style: { marginBottom: "4px" } }, h("label", { class: "check" }, h("input", { type: "checkbox", checked: withOld, onchange: (e) => go(`#/studies/${key}${e.target.checked ? "?old=1" : ""}`) }), "Include earliest models (images 1–5)")),
          legend([["var(--s1)", "current"], ["var(--s1)", "open-weight", "ring"], ...(withOld ? [["var(--other)", "earliest"]] : [])]),
          dotPlot(rows.map(({ t, r }) => ({ label: name(t), v: r.mean, lo: r.lo, hi: r.hi, hollow: M[t].gen === "R", old: M[t].gen === "T0",
            tip: () => [tv(f2(r.mean)), tl(name(t)), tl(`95% interval ${f2(r.lo)}–${f2(r.hi)} · ${r.n} images`)], click: () => go(`#/h2h?a=${t}`) })),
            { refX: st.ceiling, refLabel: "perfect answer", labelW: 180, aria: "Mean score by model" })),
        section("Score on every image", "Darker is better. Hover for details, click to open the image.", heat)),
    ];
  }

  // ------------------------------------------------------------------ generations
  function generations() {
    const ov = B.generations.filter((g) => g.score === "overall");
    const slope = chart((W) => {
      const H = 360, T = 20, Bt = 34, xL = 100, xR = W - 215;
      const Y = (v) => T + (1 - v / 0.8) * (H - T - Bt);
      const svg = s("svg", { viewBox: `0 0 ${W} ${H}`, height: H, role: "img", "aria-label": "Earliest against current model per lab" });
      const g = s("g", { class: "grid" });
      for (let v = 0; v <= 0.8001; v += 0.2) { g.append(s("line", { x1: 44, x2: xR + 40, y1: Y(v), y2: Y(v) })); svg.append(s("text", { x: 34, y: Y(v) + 4, "text-anchor": "end", class: "t3" }, v.toFixed(1))); }
      svg.append(g);
      svg.append(s("text", { x: xL, y: H - 8, "text-anchor": "middle", class: "t2" }, "earliest model"), s("text", { x: xR, y: H - 8, "text-anchor": "middle", class: "t2" }, "current model"));
      const ly = dodge(ov.map((r) => Y(r.t1_mean)), 20, T, H - Bt);
      const lyL = dodge(ov.map((r) => Y(r.t0_mean)), 18, T, H - Bt);
      ov.forEach((r, k) => {
        const c = LAB_COLOR[r.lab] || "var(--other)";
        const gg = s("g", { class: "row", tabindex: 0 });
        gg.append(s("line", { x1: xL, x2: xR, y1: Y(r.t0_mean), y2: Y(r.t1_mean), stroke: c, "stroke-width": 2.5 }));
        gg.append(s("line", { x1: xL, x2: xR, y1: Y(r.t0_mean), y2: Y(r.t1_mean), stroke: "transparent", "stroke-width": 16, class: "hitline" }));
        gg.append(s("circle", { cx: xL, cy: Y(r.t0_mean), r: 6, fill: c, stroke: "var(--surface)", "stroke-width": 2 }));
        gg.append(s("circle", { cx: xR, cy: Y(r.t1_mean), r: 6, fill: c, stroke: "var(--surface)", "stroke-width": 2 }));
        gg.append(s("text", { x: xL - 12, y: lyL[k] + 4, "text-anchor": "end", class: "t2 num" }, f2(r.t0_mean)));
        gg.append(s("text", { x: xR + 12, y: ly[k] + 4 }, `${r.lab} `, s("tspan", { class: "t2" }, `${f2(r.t1_mean)}  (+${f2(r.diff)})`)));
        tipOn(gg, () => [tv("+" + f2(r.diff)), tl(r.lab), tl(`${name(r.t0)} ${f2(r.t0_mean)} → ${name(r.t1)} ${f2(r.t1_mean)}`), tl(`95% interval of the gain ${f2(r.lo)}–${f2(r.hi)}`)]);
        svg.append(gg);
      });
      return svg;
    }, 360);

    // what each model returned, on the shared images (positions 1-5)
    const kinds = [["map", "label map", "var(--s1)"], ["photo", "photo returned", "var(--s2)"], ["invented", "invented scene", "var(--s3)"], ["other", "empty, refused or error", "var(--other)"]];
    const share = (t) => {
      const outs = ITEMS.filter((i) => i.pos <= 5 && i.out[t]).map((i) => i.out[t].type);
      const c = { map: 0, photo: 0, invented: 0, other: 0 };
      outs.forEach((x) => { c[c[x] != null ? x : "other"]++; });
      return { n: outs.length, c };
    };
    const typeRows = LABS.flatMap((l) => B.pairs[l].filter((t) => M[t]).map((t) => ({ t, lab: l, ...share(t) })));
    const stack = chart((W) => {
      const rowH = 30, gapLab = 12, top = 6, L = 200, R = 10;
      let y = top;
      const svg = s("svg", { role: "img", "aria-label": "What each model returned" });
      typeRows.forEach((r, k) => {
        if (k && typeRows[k - 1].lab !== r.lab) y += gapLab;
        let x = L;
        const g = s("g");
        g.append(s("text", { x: L - 12, y: y + rowH / 2 + 4, "text-anchor": "end" }, name(r.t), s("tspan", { class: "t3" }, M[r.t].gen === "T0" ? "  earliest" : "  current")));
        for (const [k2, lab, col] of kinds) {
          const w = r.n ? (r.c[k2] / r.n) * (W - L - R) : 0;
          if (w <= 0) continue;
          const rect = s("rect", { x: x + 1, y: y + 4, width: Math.max(0, w - 2), height: rowH - 8, rx: 4, fill: col, tabindex: 0 });
          tipOn(rect, () => [tv(pct(r.c[k2] / r.n)), tl(`${name(r.t)}: ${lab}`), tl(`${r.c[k2]} of ${r.n} images`)]);
          g.append(rect);
          if (w > 44) g.append(s("text", { x: x + 8, y: y + rowH / 2 + 4, style: "pointer-events:none;fill:" + (k2 === "other" || k2 === "invented" ? "#0b0b0b" : "#ffffff") }, pct(r.c[k2] / r.n)));
          x += w;
        }
        svg.append(g);
        y += rowH;
      });
      svg.setAttribute("viewBox", `0 0 ${W} ${y + 6}`);
      svg.setAttribute("height", y + 6);
      return svg;
    }, typeRows.length * 30 + 60);

    return [
      h("h1", {}, "Earliest vs current models"),
      h("p", { class: "lead" }, `Five labs have both an early image-editing model and a current one. On the same images, ${B.h2.from != null ? `the mean score rose from ${f2(B.h2.from)} to ${f2(B.h2.to)}, a gain of ${f2(B.h2.est)}` : `current models score ${f2(B.h2.est)} higher on average`} (95% interval ${f2(B.h2.ci[0])}–${f2(B.h2.ci[1])}). Scores run from 0 to 1, where 1 is perfect agreement with the annotation. The chart below uses the skill scale, where 0 is the best constant answer, so its values differ.`),
      B.h2.reg == null ? null : h("p", { class: "sub" }, `These figures use the corrected root anatomy prompt. With the registered prompt the gain was ${f2(B.h2.reg)}.`),
      h("div", { class: "grid g2" },
        section("Overall skill, earliest → current", "Same five images per study for both models. Hover a line for the models and the interval.", slope),
        section("What each model returned", `On the same images (positions 1–5 of each study). Old models often returned something other than a map. Where both models returned a valid one (${B.h2.valid_pairs} of ${B.h2.pairs} pairs), current models still scored ${f2(B.h2.valid)} higher.`,
          legend(kinds.map(([, l, c]) => [c, l, "sq"])), stack)),
      h("div", { class: "section card" }, h("div", { class: "card-head" }, h("div", {}, h("h2", {}, "See it on the images"), h("div", { class: "sub" }, "Open the comparator with each lab's earliest and current model side by side.")),
        h("a", { class: "btn primary", href: `#/compare?i=${(byStudy("rosettes")[0] || ITEMS[0]).uid}&p=pairs` }, "Compare earliest and current →"))),
    ];
  }

  // ------------------------------------------------------------------ beyond the dataset labels
  const WHY = {
    wheat_awns: "The dataset labels the whole head. Splitting off the awns gives awn traits from ordinary canopy photos.",
    prmi_root_orders: "The dataset labels all roots alike. Splitting main roots from laterals gives branching from existing minirhizotron images.",
    lesion_tissue: "The dataset labels lesions only. Adding healthy tissue gives disease severity as a share of the plant.",
    organ_lesions: "The dataset labels lesions only. Separating fruit from leaves gives disease severity for each organ.",
    fungal_zones: "The dataset labels the colony as one area. Splitting it into zones shows how far the thin growing margin extends.",
    colony_types: "Two microbes share the plate. The model separates them by appearance, so a mixed culture can be counted by type.",
    colony_types_oneshot: "The same plates, with one worked example in the prompt. It did not help here.",
  };
  function beyond() {
    const groups = [];
    for (const r of B.beyond || []) { const g = groups.find((x) => x[0].variant === r.variant && x[0].set === r.set); if (g) g.push(r); else groups.push([r]); }
    const tile = (src, cap) => h("figure", {}, src ? h("img", { src: asset(src), alt: cap, loading: "lazy" }) : h("div", { class: "none" }, "No image"), h("figcaption", {}, cap));
    return [
      h("h1", {}, "Asking new questions of the same images"),
      h("p", { class: "lead" }, "A trained model only finds the classes it was trained on. Here one changed sentence in the prompt asked Nano Banana 3 for finer classes than the datasets ever labelled."),
      h("p", { class: "sub" }, "Examples, not results. The finer boundaries have no expert reference, so check them on your own images before measuring with them."),
      ["chosen", "fixed"].map((set) => [
        h("h2", { class: "set-head" }, set === "chosen" ? "Clear examples, picked by hand" : "The set fixed in advance"),
        h("p", { class: "sub" }, set === "chosen" ? "We chose these photos because they show the finer classes well. Each shows the first image the model returned; the tomato needed a second request after an error."
          : "Two images per question, drawn by rule before any model was run. Every output is shown."),
        groups.filter((g) => g[0].set === set).map((g) => h("div", { class: "section" }, section(g[0].title, WHY[g[0].variant], legend(g[0].classes.map(([n, c]) => [c, n, "sq"])),
        h("div", { class: "beyond" }, g.map((r) => h("div", {}, h("div", { class: "trio" }, tile(r.input, "Photo"), tile(r.standard, "Standard labels"), tile(r.finer, "Finer labels")),
          h("p", { class: "small" }, r.measures.length ? h("b", {}, r.measures.map((x) => `${x.name}: ${pct(x.value)}`).join(" · ")) : r.type_agreement != null ? h("b", {}, `colonies given the right type: ${pct(r.type_agreement)}`) : null))))))),
      ]),
    ];
  }

  // ------------------------------------------------------------------ models and costs
  const est = { images: 100, parts: 1, tries: 1, study: "all" };
  const usd = (x) => "$" + (x < 1 ? x.toFixed(x < 0.1 ? 3 : 2) : x.toLocaleString("en-US", { minimumFractionDigits: 2, maximumFractionDigits: 2 }));
  const hours = (sec) => (sec < 90 ? `${Math.round(sec)} s` : sec < 5400 ? `${Math.round(sec / 60)} min` : `${(sec / 3600).toFixed(sec < 36000 ? 1 : 0)} h`);
  const each$ = (x) => "$" + x.toFixed(4).replace(/0$/, "");
  function modelsPage() {
    const tags = ORDER.filter((t) => M[t].cost);
    if (!tags.length) return [h("h1", {}, "Models and costs"), h("p", { class: "lead" }, "Shown for recorded results only.")];
    const month = (r) => (/^\d{4}-\d{2}$/.test(r || "") ? new Date(r + "-15T12:00:00Z").toLocaleDateString("en-GB", { month: "short", year: "numeric" }) : r || "–");
    const range = (c) => (c.hi - c.lo < 0.0005 ? "same for every image" : `${each$(c.lo)} to ${each$(c.hi)}`);

    const body = h("tbody"), said = h("p", { class: "sub", "aria-live": "polite" });
    function fill() {
      const calls = est.images * est.parts * est.tries;
      said.textContent = `${calls.toLocaleString("en-US")} calls per model.`;
      const rows = tags.map((t) => ({ t, each: est.study === "all" ? M[t].cost.mean : M[t].cost.by_study[est.study] }))
        .filter((r) => r.each != null).sort((a, b) => a.each - b.each);
      body.replaceChildren(...rows.map(({ t, each }) => h("tr", {},
        h("td", {}, name(t), " ", M[t].gen === "T1" ? null : modelPill(t)), h("td", { class: "n" }, each$(each)),
        h("td", { class: "n" }, h("b", {}, usd(each * calls))), h("td", { class: "n" }, hours(M[t].secs * calls)),
        h("td", { class: "n" }, CARD[t] ? f2(CARD[t].overall[0]) : "–"))));
    }
    const field = (label, key, max) => h("label", { class: "field" }, label,
      h("input", { type: "number", min: 1, max, step: 1, value: est[key], oninput: (e) => { est[key] = clamp(Math.floor(+e.target.value) || 1, 1, max); fill(); }, onblur: (e) => { e.target.value = est[key]; } }));
    fill();

    return [
      h("h1", {}, "Models and costs"),
      h("p", { class: "lead" }, "Where we ran each model, the options we set, and what one image cost. Use the estimator to plan your own images."),
      section("Estimate a cost for your images", "Based on the average we paid per image. One call sends one image and returns one label map of about 1 megapixel.",
        h("div", { class: "toolbar est" },
          field("Images", "images", 10000000), field("Tiles per image", "parts", 10000), field("Prompts or repeats per image", "tries", 1000),
          h("label", { class: "field" }, "Priced like", h("select", { onchange: (e) => { est.study = e.target.value; fill(); } },
            h("option", { value: "all", selected: est.study === "all" }, "all ten studies"), B.studies.map((x) => h("option", { value: x.key, selected: est.study === x.key }, x.title))))),
        said,
        h("div", { class: "tablewrap" }, h("table", { class: "data" }, h("thead", {}, h("tr", {}, ["Model", "Per image", "Estimated cost", "Time, one at a time", "Overall skill"].map((x) => h("th", {}, x)))), body)),
        h("ul", { class: "small muted" },
          h("li", {}, "Use tiles if you cut large photos into pieces to keep small structures visible. Each tile is one call."),
          h("li", {}, "Allow extra for testing prompts and for repeating failed calls. Larger outputs may cost more."),
          h("li", {}, "Calls can run in parallel, within the provider's limits, so real runs can be much faster."),
          h("li", {}, "Overall skill covers all 100 images, so the earliest models, which ran on 50, have none here."))),
      h("div", { class: "section" }, section("How we used each model", "Every model received the same prompt and the same PNG for each image, padded and resized to a 1024-pixel long side. Options are those we set; a model may offer others.",
        h("div", { class: "tablewrap" }, h("table", { class: "data models" },
          h("thead", {}, h("tr", {}, ["Model", "Released", "Where we ran it", "Options we set", "Average per image", "Typical time", "Notes"].map((x) => h("th", {}, x)))),
          h("tbody", {}, tags.map((t) => { const m = M[t]; return h("tr", {},
            h("td", {}, h("b", {}, m.name), " ", m.gen === "T1" ? null : modelPill(t), h("div", { class: "small muted" }, `${m.lab} · ${m.n} images`)),
            h("td", {}, month(m.released)),
            h("td", {}, h("a", { href: m.url }, m.provider), h("div", { class: "small muted wrap" }, m.endpoint), m.weights ? h("a", { class: "small", href: "https://huggingface.co/" + m.weights }, "open weights") : null),
            h("td", { class: "wrap" }, m.options.join(", ")),
            h("td", {}, h("b", {}, each$(m.cost.mean)), h("div", { class: "small muted" }, range(m.cost)), h("div", { class: "small muted" }, m.cost.billed ? "as billed" : "list price")),
            h("td", {}, `${m.secs} s`), h("td", { class: "wrap" }, m.note || "–")); })))),
        h("p", { class: "small muted" }, "Prices are in US dollars from December 2026: the amount the provider reported for each call, or its list price where it reported none. They change often, so check the linked page before a large run. Typical time is the median per call."))),
    ];
  }

  // ------------------------------------------------------------------ about
  function about() {
    return h("div", { class: "prose" },
      h("h1", {}, "Method and data"),
      h("p", { class: "lead" }, "A short version of how the benchmark works. The paper has the details."),
      h("h2", {}, "What each model was asked"),
      h("p", {}, "Every model received the same lossless image, padded to a standard shape, and one written instruction for the task: paint a label map in a fixed set of colours (for example, head yellow, stem blue, leaf green, background black for wheat). No examples, no fine-tuning. Settings were matched where the provider allowed it; a few models return only JPEG or take no seed."),
      h("h2", {}, "How answers are scored"),
      h("p", {}, "Each output is mapped back onto the original image, its colours are decoded to labels, and the labels are compared with the expert annotation using the study's usual measure (IoU, mIoU, F1 or Dice). Every output counts: a model that returns the photo, or refuses, is scored too. Refusals and errors score 0; a returned photo is decoded like any other answer and scores whatever it earns."),
      h("p", {}, "Raw scores are not comparable across studies, so each image also gets a floor (the best constant answer, such as \"all background\") and a ceiling (a perfect answer passed through the same processing). Skill = (score − floor) / (ceiling − floor), so 0 means no better than one flat answer and 1 means perfect."),
      h("p", {}, `The "label map", "photo returned" and "invented scene" tags come from an automatic rule${B.eye_agreement ? ` that agreed with the author's blind judgement on ${Math.round(100 * B.eye_agreement)}% of held-out pilot outputs` : ""}. They describe the output and do not change its score, so a tagged output can still score well.`),
      B.tests && B.tests.length ? h("h2", {}, "What the registered tests found") : null,
      B.tests && B.tests.length ? h("ul", {}, B.tests.map((t) => h("li", {}, t.q + " ", h("b", {}, t.ok ? "Yes" : "Not shown"), t.est != null ? ` (${f2(t.est)}, 95% interval ${f2(t.ci[0])} to ${f2(t.ci[1])}).` : "."))) : null,
      B.tests && B.tests.length ? h("p", {}, "The zoom and noise effects are small averages over these models and studies, and were not shown to generalise beyond them.") : null,
      h("h2", {}, "Tiers and intervals"),
      h("p", {}, "With ten images per study, small differences are uncertain. Every score has a 95% interval from resampling the images, and models whose rank intervals overlap share a tier."),
      h("h2", {}, "Pre-registration"),
      h("p", {}, "The images, prompts, scoring code and analysis were frozen and registered before any benchmark call", B.osf ? [" (", h("a", { href: B.osf }, "OSF registration"), ")"] : null, ". Every later change is logged with its reason. Calls that returned an error were retried once; their outputs carry a \"retry\" tag. Root anatomy was run again after we found that the registered prompt did not tell the models that cell walls count as background; only the corrected results are shown here, and the paper's supplement gives both."),
      h("h2", {}, "Caveats"),
      h("ul", {}, h("li", {}, "Images come from public datasets, so models may have seen them in training."), h("li", {}, "Hosted models bundle the model, the provider and the image codec; results describe the system as called."),
        h("li", {}, "Prices are as billed, or the list price where the provider reported none, and change often."), h("li", {}, "The prompts were developed with Nano Banana 3, which may favour it."), h("li", {}, "The same model can score quite differently on a second try, so do not read much into one image.")),
      h("h2", {}, "Paper and citation"),
      h("p", {}, "York, L. M. (2026). ", h("cite", {}, "The Bitter Lesson Is Pretty Sweet: General-purpose AI image generators for zero-shot plant and microbe image segmentation"), ". Preprint, in submission to bioRxiv; the link will be added here when it is posted."),
      h("h2", {}, "Downloads"),
      h("p", {}, "The image and output archives are shared for non-commercial, academic purposes. Images keep their source licences, including CC BY-NC 4.0 for PlantSeg lesions and CC BY-NC 2.0 for AGAR colonies."),
      h("ul", {},
        !B.simulated ? h("li", {}, h("a", { href: asset("data/outputs.csv") }, "outputs.csv"), " · one row per model output, with scores and output type") : null,
        h("li", {}, ["scorecard", "model_by_study", "generations", "pairwise", "ranks"].flatMap((name, i) =>
          [i ? ", " : null, h("a", { href: asset(`data/${name}.csv`) }, `${name}.csv`)])),
        h("li", {}, h("a", { href: "https://doi.org/10.5281/zenodo.25576531" }, "Benchmark images and references on Zenodo")),
        h("li", {}, h("a", { href: "https://doi.org/10.5281/zenodo.25576541" }, "Raw model outputs on Zenodo")),
        h("li", {}, h("a", { href: "https://doi.org/10.5281/zenodo.25764602" }, "Code and result tables on Zenodo"), " · also on ", h("a", { href: "https://github.com/lmyork/bitter-lesson-bioseg" }, "GitHub"))),
      h("h2", {}, "Acknowledgements"),
      h("p", {}, "The author used coding agents from Anthropic, OpenAI and Google to develop and test code, run analyses, review the design and results, and edit the paper. OpenAI and Google also make image models tested here. The author directed the work and is responsible for its content."));
  }

  // ------------------------------------------------------------------ router
  function go(hash) { location.hash = hash; }
  function render() {
    untip();
    const raw = location.hash.replace(/^#\/?/, "");
    const [path, qs] = raw.split("?");
    const parts = path.split("/").filter(Boolean);
    const q = new URLSearchParams(qs || "");
    const r = parts[0] || "";
    const navRoute = { h2h: "compare", generations: "", beyond: "" }[r] ?? r;
    document.querySelectorAll("#nav a").forEach((a) => {
      const active = a.dataset.r === navRoute;
      a.classList.toggle("on", active);
      if (active) a.setAttribute("aria-current", "location");
      else a.removeAttribute("aria-current");
    });
    app.className = r === "compare" ? "wide" : "";
    let view;
    if (r === "leaderboard") view = leaderboard();
    else if (r === "compare") view = compare(q);
    else if (r === "h2h") view = h2h(q);
    else if (r === "studies") view = studies(parts[1], q);
    else if (r === "generations") view = generations();
    else if (r === "beyond") view = beyond();
    else if (r === "models") view = modelsPage();
    else if (r === "about") view = about();
    else view = overview();
    app.replaceChildren();
    add(app, [view]);
  }
  let lastRoute = "";
  addEventListener("hashchange", () => {
    const r = location.hash.split("?")[0];
    render();
    if (r !== lastRoute) scrollTo(0, 0);
    lastRoute = r;
  });
  document.getElementById("theme").addEventListener("click", () => {
    const t = document.documentElement.dataset.theme === "dark" ? "light" : "dark";
    document.documentElement.dataset.theme = t; localStorage.setItem("theme", t); render();
  });
  if (B.simulated) document.getElementById("banner").append(h("div", { class: "banner" }, "SIMULATED OUTPUTS: these numbers test the pipeline and are not results"));
  add(document.getElementById("foot"), [`BioSegBench ${B.version} · ${Object.keys(M).length} models · ${ITEMS.length} images · `,
    B.osf ? h("a", { href: B.osf }, "pre-registered on OSF") : "pre-registered", " · ", h("a", { href: "#/about" }, "method & downloads"),
    " · part of ", h("a", { href: "https://phenotyper.com/" }, "phenotyper")]);
  lastRoute = location.hash.split("?")[0];
  render();
})();
