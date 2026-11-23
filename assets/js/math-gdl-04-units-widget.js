// Interactive version of Fig. 1 in blog/math-gdl-04-calculus.html.
// Gradient descent (best fixed step) on a two-input least-squares problem, with the second input
// recorded in metres, decimetres, centimetres or millimetres. The path is drawn in metre coordinates,
// so every unit shares one loss surface; only the route and the step count change. "Rescale each
// coordinate" divides the gradient by the diagonal of the Hessian (a diagonal inner product).
// Same data and stopping rule as scripts/run_math_gdl_04_demos.py, demo 1.
(function () {
    'use strict';

    const SVGNS = 'http://www.w3.org/2000/svg';
    const UNITS = [['metres', 1, 'm'], ['decimetres', 10, 'dm'], ['centimetres', 100, 'cm'], ['millimetres', 1000, 'mm']];
    const MAX_STEPS = 12_000_000;
    const EARLY = 40;                 // steps drawn one by one; later steps are summarised by the wedge

    function el(name, attrs, parent) {
        const node = document.createElementNS(SVGNS, name);
        for (const [k, v] of Object.entries(attrs || {})) node.setAttribute(k, v);
        if (parent) parent.append(node);
        return node;
    }
    function html(tag, className, parent, text) {
        const node = document.createElement(tag);
        if (className) node.className = className;
        if (text !== undefined) node.textContent = text;
        if (parent) parent.append(node);
        return node;
    }

    // 2x2 helpers
    const mv = (M, v) => [M[0][0] * v[0] + M[0][1] * v[1], M[1][0] * v[0] + M[1][1] * v[1]];
    const inv2 = M => { const d = M[0][0] * M[1][1] - M[0][1] * M[1][0]; return [[M[1][1] / d, -M[0][1] / d], [-M[1][0] / d, M[0][0] / d]]; };
    const mm = (A, B) => [[A[0][0] * B[0][0] + A[0][1] * B[1][0], A[0][0] * B[0][1] + A[0][1] * B[1][1]],
                          [A[1][0] * B[0][0] + A[1][1] * B[1][0], A[1][0] * B[0][1] + A[1][1] * B[1][1]]];
    function eig2(M) {                       // eigenvalues of a 2x2 matrix with real spectrum
        const tr = M[0][0] + M[1][1], det = M[0][0] * M[1][1] - M[0][1] * M[1][0];
        const disc = Math.sqrt(Math.max(tr * tr / 4 - det, 0));
        return [tr / 2 - disc, tr / 2 + disc];
    }

    // Runs gradient descent and records, in metre coordinates: every iterate of the first EARLY steps,
    // log-spaced pairs of consecutive iterates after that (the two sides of the bounce), the iterate at
    // each power of ten, and log-spaced (step, excess loss) samples.
    function run(Hm, bm, s, rescale) {
        const H = [[Hm[0][0], Hm[0][1] * s], [Hm[1][0] * s, Hm[1][1] * s * s]];
        const b = [bm[0], bm[1] * s];
        const wStar = mv(inv2(H), b);
        const P = rescale ? [[1 / H[0][0], 0], [0, 1 / H[1][1]]] : [[1, 0], [0, 1]];
        const [lo, hi] = eig2(mm(P, H));
        const eta = 2 / (lo + hi);
        const excess = w => { const d = [w[0] - wStar[0], w[1] - wStar[1]]; const Hd = mv(H, d); return 0.5 * (d[0] * Hd[0] + d[1] * Hd[1]); };
        const target = Math.sqrt(2 * (0.5 * (wStar[0] * mv(H, wStar)[0] + wStar[1] * mv(H, wStar)[1])));
        const toM = w => [w[0], w[1] * s];
        let w = [0, 0], prev = w;
        const early = [[0, 0]], pairs = [], marks = [], losses = [];
        let nextLog = EARLY, nextLoss = 1, nextMark = 10, done = null;
        for (let t = 1; t <= MAX_STEPS; t++) {
            const g = mv(H, w);
            const step = mv(P, [g[0] - b[0], g[1] - b[1]]);
            prev = w;
            w = [w[0] - eta * step[0], w[1] - eta * step[1]];
            const e = excess(w);
            const finished = Math.sqrt(2 * e) / target < 1e-6;
            if (t <= EARLY) early.push(toM(w));
            else if (t >= nextLog || finished) { pairs.push([toM(prev), toM(w)]); nextLog = Math.ceil(nextLog * 1.15); }
            if (t === nextMark) { marks.push([t, toM(w)]); nextMark *= 10; }
            if (t <= 60 || t >= nextLoss || finished) {
                losses.push([t, e]);
                if (t >= nextLoss) nextLoss = Math.ceil(nextLoss * 1.08);
            }
            if (finished) { done = t; break; }
        }
        return { steps: done, kappa: hi / lo, early, pairs, marks, losses, wStar: toM(wStar) };
    }

    function init(root) {
        const data = window.GDL_UNITS;
        if (!data) return;
        const figure = root.closest('figure');
        const Hm = data.H, bm = data.b;
        const state = { unit: 2, rescale: false };
        const cache = new Map();
        const get = (u, r) => { const k = `${u}-${r}`; if (!cache.has(k)) cache.set(k, run(Hm, bm, UNITS[u][1], r)); return cache.get(k); };
        const fmt = v => Math.round(v).toLocaleString('en-US');
        const short = n => n >= 1e6 ? `${(n / 1e6).toFixed(1)}M` : fmt(n);

        root.innerHTML = '';
        const panels = html('div', 'units-panels', root);

        // ---- left: the path on the loss surface, in metre coordinates (equal scales on both axes)
        const W = 340, Hh = 320, P = { l: 40, r: 12, t: 10, b: 36 };
        const X0 = -0.3, X1 = 2.8, Y0 = -2.6, Y1 = 0.5;
        const sx = x => P.l + ((x - X0) / (X1 - X0)) * (W - P.l - P.r);
        const sy = y => P.t + ((Y1 - y) / (Y1 - Y0)) * (Hh - P.t - P.b);
        const leftBox = html('div', 'units-panel', panels);
        html('p', 'units-panel-title', leftBox, 'Where gradient descent goes');
        const left = el('svg', { viewBox: `0 0 ${W} ${Hh}`, role: 'img', class: 'units-svg' });
        const leftTitle = el('title', {}, left);
        leftBox.append(left);
        const clipId = 'units-clip-' + Math.random().toString(36).slice(2, 8);
        el('rect', { x: P.l, y: P.t, width: W - P.l - P.r, height: Hh - P.t - P.b }, el('clipPath', { id: clipId }, el('defs', {}, left)));
        el('rect', { x: P.l, y: P.t, width: W - P.l - P.r, height: Hh - P.t - P.b, class: 'units-frame' }, left);
        const plot = el('g', { 'clip-path': `url(#${clipId})` }, left);
        // contours: ellipses (w - w*)^T H (w - w*) = 2c, axes along the eigenvectors of H
        const wStarM = mv(inv2(Hm), bm);
        const [l1, l2] = eig2(Hm);
        const ang = Math.atan2(l1 - Hm[0][0], Hm[0][1]);
        const v1 = [Math.cos(ang), Math.sin(ang)], v2 = [-Math.sin(ang), Math.cos(ang)];
        for (const r of [0.35, 0.8, 1.35, 2, 2.75]) {
            const c = 0.5 * r * r;
            const pts = [];
            for (let k = 0; k <= 120; k++) {
                const th = (2 * Math.PI * k) / 120;
                const a = Math.sqrt(2 * c / l1) * Math.cos(th), bb = Math.sqrt(2 * c / l2) * Math.sin(th);
                pts.push(`${sx(wStarM[0] + a * v1[0] + bb * v2[0]).toFixed(1)},${sy(wStarM[1] + a * v1[1] + bb * v2[1]).toFixed(1)}`);
            }
            el('path', { d: 'M' + pts.join('L') + 'Z', class: 'units-contour' }, plot);
        }
        const pathG = el('g', {}, plot);
        const labelG = el('g', {}, left);
        el('circle', { cx: sx(wStarM[0]), cy: sy(wStarM[1]), r: 4.5, class: 'units-min' }, left);
        el('text', { x: sx(wStarM[0]) + 9, y: sy(wStarM[1]) + 18, class: 'units-note', 'text-anchor': 'start' }, left).textContent = 'minimum';
        el('circle', { cx: sx(0), cy: sy(0), r: 4, class: 'units-start' }, left);
        el('text', { x: sx(0) - 8, y: sy(0) - 8, class: 'units-note', 'text-anchor': 'start' }, left).textContent = 'start';
        for (const xv of [0, 1, 2]) el('text', { x: sx(xv), y: Hh - 18, class: 'units-tick', 'text-anchor': 'middle' }, left).textContent = xv;
        for (const yv of [-2, -1, 0]) el('text', { x: P.l - 7, y: sy(yv) + 4, class: 'units-tick', 'text-anchor': 'end' }, left).textContent = yv;
        el('text', { x: (P.l + W - P.r) / 2, y: Hh - 2, class: 'units-tick', 'text-anchor': 'middle' }, left).textContent = 'weight 1';
        el('text', { x: 11, y: (P.t + Hh - P.b) / 2, class: 'units-tick', 'text-anchor': 'middle', transform: `rotate(-90 11 ${(P.t + Hh - P.b) / 2})` }, left).textContent = 'weight 2, per metre';

        // ---- right: excess loss against step, log-log
        const rightBox = html('div', 'units-panel', panels);
        html('p', 'units-panel-title', rightBox, 'Loss above its minimum, per step');
        const right = el('svg', { viewBox: `0 0 ${W} ${Hh}`, role: 'img', class: 'units-svg' });
        const rightTitle = el('title', {}, right);
        rightBox.append(right);
        const LX0 = 0, LX1 = 7, LY0 = -15, LY1 = 1;          // log10 ranges: steps 1..1e7, loss 1e-15..10
        const R = { l: 46, r: 14, t: 10, b: 36 };
        const rx = t => R.l + ((Math.log10(t) - LX0) / (LX1 - LX0)) * (W - R.l - R.r);
        const ry = v => R.t + ((LY1 - Math.log10(Math.max(v, 1e-15))) / (LY1 - LY0)) * (Hh - R.t - R.b);
        el('rect', { x: R.l, y: R.t, width: W - R.l - R.r, height: Hh - R.t - R.b, class: 'units-frame' }, right);
        for (const e of [0, 2, 4, 6]) {
            el('line', { x1: rx(10 ** e), x2: rx(10 ** e), y1: R.t, y2: Hh - R.b, class: 'units-grid' }, right);
            el('text', { x: rx(10 ** e), y: Hh - 18, class: 'units-tick', 'text-anchor': 'middle' }, right).textContent = ['1', '100', '10⁴', '10⁶'][e / 2];
        }
        for (const e of [0, -4, -8, -12]) {
            el('line', { x1: R.l, x2: W - R.r, y1: ry(10 ** e), y2: ry(10 ** e), class: 'units-grid' }, right);
            el('text', { x: R.l - 7, y: ry(10 ** e) + 4, class: 'units-tick', 'text-anchor': 'end' }, right).textContent = e === 0 ? '1' : `10${['⁻⁴', '⁻⁸', '⁻¹²'][-e / 4 - 1]}`;
        }
        el('text', { x: (R.l + W - R.r) / 2, y: Hh - 2, class: 'units-tick', 'text-anchor': 'middle' }, right).textContent = 'step (log scale)';
        const curvesG = el('g', {}, right);

        // ---- controls
        const controls = html('div', 'units-controls', root);
        const groupLabel = html('span', 'control-label', controls, 'Second input in');
        groupLabel.id = 'units-label-' + clipId;
        const unitGroup = html('div', 'units-seg', controls);
        unitGroup.setAttribute('role', 'group');
        unitGroup.setAttribute('aria-labelledby', groupLabel.id);
        const unitButtons = UNITS.map(([name], i) => {
            const bt = html('button', 'control-button', unitGroup, name);
            bt.type = 'button';
            bt.addEventListener('click', () => { state.unit = i; update(); });
            return bt;
        });
        const toggle = html('label', 'units-toggle', controls);
        const box = html('input', '', toggle);
        box.type = 'checkbox';
        toggle.append(' Rescale each coordinate');
        box.addEventListener('change', () => { state.rescale = box.checked; update(); });

        const status = html('p', 'units-status', root);
        status.setAttribute('aria-live', 'polite');

        function drawPath(res) {
            pathG.replaceChildren();
            labelG.replaceChildren();
            const line = pts => 'M' + pts.map(p => `${sx(p[0]).toFixed(1)},${sy(p[1]).toFixed(1)}`).join('L');
            if (res.pairs.length) {
                // the wedge: iterates alternate above and below the minimum; join each side, start to minimum
                const above = [], below = [];
                for (const p of res.early.slice(1).concat(res.pairs.flat())) (p[1] > res.wStar[1] ? above : below).push(p);
                const wedge = [[0, 0], ...above, res.wStar, ...below.slice().reverse()];
                el('path', { d: line(wedge) + 'Z', class: 'units-wedge' }, pathG);
                el('path', { d: line([[0, 0], ...above, res.wStar]), class: 'units-rail' }, pathG);
                el('path', { d: line([...below, res.wStar]), class: 'units-rail' }, pathG);
            }
            el('path', { d: line(res.early), class: 'units-path' }, pathG);
            res.early.slice(1, 12).forEach(p => el('circle', { cx: sx(p[0]), cy: sy(p[1]), r: 2.2, class: 'units-dot' }, pathG));
            // label the iterate at each power of ten, largest first, skipping labels that would collide
            const placed = [];
            for (const [t, p] of res.marks.slice().reverse()) {
                if (t < 100 || t >= res.steps) continue;
                const x = sx(p[0]), y = sy(p[1]);
                if (placed.some(q => Math.abs(q - x) < 44)) continue;
                placed.push(x);
                el('circle', { cx: x, cy: y, r: 3.2, class: 'units-mark' }, labelG);
                const above = p[1] > res.wStar[1];
                el('text', { x: x + 2, y: above ? y - 9 : y + 17, class: 'units-note units-note--mark', 'text-anchor': 'start' }, labelG)
                    .textContent = `step ${fmt(t)}`;
            }
        }

        function drawCurves() {
            curvesG.replaceChildren();
            const d = r => 'M' + r.losses.map(([t, e]) => `${rx(t).toFixed(1)},${ry(e).toFixed(1)}`).join('L');
            for (let u = 0; u < UNITS.length; u++) {
                const r = get(u, false);
                const current = !state.rescale && u === state.unit;
                el('path', { d: d(r), class: 'units-curve' + (current ? ' is-current' : '') }, curvesG);
                const [t, e] = r.losses[r.losses.length - 1];
                const x = Math.min(rx(t), W - R.r - 2);
                const label = el('text', { x, y: ry(e) + 16, class: 'units-end' + (current ? ' is-current' : ''), 'text-anchor': u === 3 ? 'end' : 'middle' }, curvesG);
                el('tspan', { x, dy: 0 }, label).textContent = UNITS[u][2];
                el('tspan', { x, dy: 14 }, label).textContent = short(t);
            }
            if (state.rescale) {
                const r = get(state.unit, true);
                el('path', { d: d(r), class: 'units-curve is-rescaled' }, curvesG);
                const [t, e] = r.losses[Math.min(1, r.losses.length - 1)];
                el('text', { x: rx(t) + 8, y: ry(e) - 6, class: 'units-end is-rescaled', 'text-anchor': 'start' }, curvesG)
                    .textContent = `rescaled, any unit: ${r.steps}`;
            }
        }

        function update() {
            unitButtons.forEach((bt, i) => bt.setAttribute('aria-pressed', String(i === state.unit)));
            box.checked = state.rescale;
            root.classList.toggle('is-rescaled', state.rescale);
            const res = get(state.unit, state.rescale);
            const unit = UNITS[state.unit][0];
            drawPath(res);
            drawCurves();
            leftTitle.textContent = `Loss contours, drawn in metre coordinates, and the gradient descent path for the second input in ${unit}` +
                (state.rescale ? ', with rescaled coordinates.' : '.');
            rightTitle.textContent = 'Loss above its minimum against step, on log scales, for all four units' +
                (state.rescale ? ', plus the rescaled run.' : '; the current unit is highlighted.');

            const steps = res.steps === null ? `more than ${fmt(MAX_STEPS)}` : fmt(res.steps);
            const plural = res.steps === 1 ? 'step' : 'steps';
            status.replaceChildren();
            html('strong', 'units-count', status, `${steps} ${plural}`);
            let why;
            if (state.rescale) {
                why = ` in ${unit}, with each partial derivative divided by its own curvature. That undoes the change of units, so every unit needs the same ${res.steps} steps.`;
            } else if (res.kappa < 10) {
                why = ` in metres. The bowl is almost round (curvature ratio κ = ${res.kappa.toFixed(2)}), so the first step lands next to the minimum.`;
            } else {
                why = ` in ${unit}. The curvature ratio is κ ≈ ${fmt(res.kappa)}, and (κ / 2) × ln 10⁶ ≈ ${fmt(res.kappa / 2 * Math.log(1e6))}. ` +
                      `The step size has to suit weight 2, the steep direction in ${unit}, so each step barely moves weight 1. The path bounces across the shaded wedge while it creeps towards the minimum.`;
            }
            status.append(why);
        }

        if (figure) {
            const img = figure.querySelector('img');
            if (img) img.hidden = true;
            figure.querySelectorAll('[data-static-only]').forEach(e => { e.hidden = true; });
            figure.querySelectorAll('[data-js-only]').forEach(e => { e.hidden = false; });
        }
        root.hidden = false;
        update();
    }

    function start() { document.querySelectorAll('[data-units-widget]').forEach(init); }
    if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', start);
    else start();
})();
