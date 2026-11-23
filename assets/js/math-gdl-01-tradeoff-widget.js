// Interactive version of Fig. 3 in blog/math-gdl-01-sets-maps.html: the size trade-off.
// Polynomials of a chosen degree are fitted by least squares to n noisy samples of the same quadratic.
// Bias^2 and variance are computed EXACTLY (least squares is linear in the data, so no sampling is
// needed); the 20 blue curves are random datasets, drawn only to show the scatter.
// Setup as in scripts/run_math_gdl_01_demos.py, demo 4.
(function () {
    'use strict';

    const SVGNS = 'http://www.w3.org/2000/svg';
    const trueF = t => 1.4 * t * t - 0.3 * t - 0.4;
    const GRID = Array.from({ length: 200 }, (_, i) => -1.15 + (2.3 * i) / 199);
    const INSIDE = GRID.map(x => Math.abs(x) <= 1);
    const NOISES = [0.05, 0.1, 0.25, 0.5, 1];

    const linspace = (a, b, n) => Array.from({ length: n }, (_, i) => (n === 1 ? a : a + ((b - a) * i) / (n - 1)));
    const powers = (x, m) => Array.from({ length: m }, (_, k) => x ** k);

    // Thin QR of the n x m design matrix by modified Gram-Schmidt, run twice for stability.
    function qr(A) {
        const n = A.length, m = A[0].length;
        const Q = A.map(r => r.slice());
        const R = Array.from({ length: m }, () => new Array(m).fill(0));
        for (let j = 0; j < m; j++) {
            for (let pass = 0; pass < 2; pass++) {
                for (let i = 0; i < j; i++) {
                    let d = 0;
                    for (let r = 0; r < n; r++) d += Q[r][i] * Q[r][j];
                    R[i][j] += d;
                    for (let r = 0; r < n; r++) Q[r][j] -= d * Q[r][i];
                }
            }
            let norm = 0;
            for (let r = 0; r < n; r++) norm += Q[r][j] * Q[r][j];
            norm = Math.sqrt(norm);
            R[j][j] = norm;
            for (let r = 0; r < n; r++) Q[r][j] /= norm;
        }
        return { Q, R };
    }
    function backSolve(R, b) {              // R c = b, R upper triangular
        const m = b.length, c = new Array(m).fill(0);
        for (let i = m - 1; i >= 0; i--) {
            let s = b[i];
            for (let k = i + 1; k < m; k++) s -= R[i][k] * c[k];
            c[i] = s / R[i][i];
        }
        return c;
    }
    function forwardSolveT(R, v) {          // R^T w = v
        const m = v.length, w = new Array(m).fill(0);
        for (let i = 0; i < m; i++) {
            let s = v[i];
            for (let k = 0; k < i; k++) s -= R[k][i] * w[k];
            w[i] = s / R[i][i];
        }
        return w;
    }

    function model(n, deg) {
        const xs = linspace(-1, 1, n);
        const m = deg + 1;
        const { Q, R } = qr(xs.map(x => powers(x, m)));
        const fit = ys => backSolve(R, Array.from({ length: m }, (_, j) => xs.reduce((s, _, r) => s + Q[r][j] * ys[r], 0)));
        const evalAt = (c, x) => c.reduce((s, ck, k) => s + ck * x ** k, 0);
        return { xs, fit, evalAt, leverage: x => forwardSolveT(R, powers(x, m)).reduce((s, w) => s + w * w, 0) };
    }

    // bias^2 and variance, averaged over the grid points inside [-1, 1], exactly.
    function exactStats(n, deg, noise) {
        const M = model(n, deg);
        const c = M.fit(M.xs.map(trueF));
        let b = 0, v = 0, count = 0;
        GRID.forEach((x, i) => {
            if (!INSIDE[i]) return;
            const e = M.evalAt(c, x) - trueF(x);
            b += e * e;
            v += noise * noise * M.leverage(x);
            count++;
        });
        return { bias2: b / count, variance: v / count, total: (b + v) / count };
    }

    function rng(seed) {                    // mulberry32 + Box-Muller: repeatable standard normals
        let a = seed >>> 0;
        const u = () => {
            a = (a + 0x6D2B79F5) >>> 0;
            let t = a;
            t = Math.imul(t ^ (t >>> 15), t | 1);
            t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
            return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
        };
        return () => Math.sqrt(-2 * Math.log(1 - u())) * Math.cos(2 * Math.PI * u());
    }

    function el(name, attrs, parent) {
        const node = document.createElementNS(SVGNS, name);
        for (const [k, v] of Object.entries(attrs || {})) node.setAttribute(k, v);
        if (parent) parent.append(node);
        return node;
    }

    function init(root) {
        const figure = root.closest('figure');
        const state = { n: 5, noiseIdx: 2, deg: 3 };

        root.innerHTML = '';
        const panels = document.createElement('div');
        panels.className = 'tradeoff-panels';
        root.append(panels);

        // left: fits
        const W = 300, H = 230, P = { l: 40, r: 8, t: 14, b: 30 };
        const fitSvg = el('svg', { viewBox: `0 0 ${W} ${H}`, role: 'img', class: 'tradeoff-svg' });
        const fitTitle = el('title', {}, fitSvg);
        panels.append(fitSvg);
        const sx = x => P.l + ((x + 1.15) / 2.3) * (W - P.l - P.r);
        const sy = y => P.t + ((2.4 - y) / 4.0) * (H - P.t - P.b);
        const clipId = 'tradeoff-clip-' + Math.random().toString(36).slice(2, 8);
        const defs = el('defs', {}, fitSvg);
        const cp = el('clipPath', { id: clipId }, defs);
        el('rect', { x: P.l, y: P.t, width: W - P.l - P.r, height: H - P.t - P.b }, cp);
        el('rect', { x: P.l, y: P.t, width: W - P.l - P.r, height: H - P.t - P.b, class: 'tradeoff-frame' }, fitSvg);
        for (const yv of [-1, 0, 1, 2]) {
            el('line', { x1: P.l, x2: W - P.r, y1: sy(yv), y2: sy(yv), class: 'tradeoff-gridline' }, fitSvg);
            el('text', { x: P.l - 6, y: sy(yv) + 4, class: 'tradeoff-tick', 'text-anchor': 'end' }, fitSvg).textContent = yv;
        }
        for (const xv of [-1, 0, 1]) {
            el('text', { x: sx(xv), y: H - 8, class: 'tradeoff-tick', 'text-anchor': 'middle' }, fitSvg).textContent = xv;
        }
        const fitsG = el('g', { 'clip-path': `url(#${clipId})` }, fitSvg);
        const truthPath = el('path', { class: 'tradeoff-truth' }, fitSvg);
        truthPath.setAttribute('d', 'M' + GRID.map(x => `${sx(x).toFixed(1)},${sy(trueF(x)).toFixed(1)}`).join('L'));
        const ticksG = el('g', {}, fitSvg);

        // right: bias^2, variance, total against degree (log scale)
        const curveSvg = el('svg', { viewBox: `0 0 ${W} ${H}`, role: 'img', class: 'tradeoff-svg' });
        const curveTitle = el('title', {}, curveSvg);
        panels.append(curveSvg);
        const LO = 1e-4, HI = 10;
        const cy = v => P.t + ((Math.log10(HI) - Math.log10(Math.min(Math.max(v, LO), HI))) / (Math.log10(HI) - Math.log10(LO))) * (H - P.t - P.b);
        el('rect', { x: P.l, y: P.t, width: W - P.l - P.r, height: H - P.t - P.b, class: 'tradeoff-frame' }, curveSvg);
        for (const e of [-4, -3, -2, -1, 0, 1]) {
            el('line', { x1: P.l, x2: W - P.r, y1: cy(10 ** e), y2: cy(10 ** e), class: 'tradeoff-gridline' }, curveSvg);
            el('text', { x: P.l - 6, y: cy(10 ** e) + 4, class: 'tradeoff-tick', 'text-anchor': 'end' }, curveSvg).textContent = e === 0 ? '1' : e === 1 ? '10' : `1e${e}`;
        }
        const curveG = el('g', {}, curveSvg);

        const legend = document.createElement('div');
        legend.className = 'tradeoff-legend';
        legend.innerHTML = '<span class="is-truth">true function</span><span class="is-fit">fits to 20 random datasets</span>' +
            '<span class="is-bias">bias²</span><span class="is-var">variance</span><span class="is-total">total</span>';
        root.append(legend);

        // controls
        const controls = document.createElement('div');
        controls.className = 'tradeoff-controls';
        function slider(id, text) {
            const wrap = document.createElement('div');
            const label = document.createElement('label');
            label.className = 'control-label';
            label.htmlFor = id;
            const out = document.createElement('span');
            out.className = 'control-value';
            label.append(text, out);
            const input = document.createElement('input');
            input.type = 'range'; input.id = id; input.step = 1;
            wrap.append(label, input);
            controls.append(wrap);
            return { input, out };
        }
        const sDeg = slider('tradeoff-degree', 'Degree');
        const sN = slider('tradeoff-points', 'Data points');
        const sNoise = slider('tradeoff-noise', 'Noise σ');
        sNoise.input.min = 0; sNoise.input.max = NOISES.length - 1;
        sN.input.min = 3; sN.input.max = 12;
        root.append(controls);

        const status = document.createElement('p');
        status.className = 'tradeoff-status';
        status.setAttribute('aria-live', 'polite');
        root.append(status);

        function update() {
            const { n, deg } = state;
            const noise = NOISES[state.noiseIdx];
            sDeg.input.min = 0; sDeg.input.max = n - 1;
            sDeg.input.value = deg; sN.input.value = n; sNoise.input.value = state.noiseIdx;
            sDeg.out.textContent = `${deg} (${deg + 1} params)`;
            sN.out.textContent = String(n);
            sNoise.out.textContent = String(noise);

            // left panel: 20 random datasets; the draws depend only on n, so moving the degree
            // shows the same datasets fitted by a different class.
            const M = model(n, deg);
            const draw = rng(1000 + n);
            fitsG.replaceChildren();
            for (let k = 0; k < 20; k++) {
                const ys = M.xs.map(x => trueF(x) + noise * draw());
                const c = M.fit(ys);
                el('path', { class: 'tradeoff-fit', d: 'M' + GRID.map(x => `${sx(x).toFixed(1)},${sy(M.evalAt(c, x)).toFixed(1)}`).join('L') }, fitsG);
            }
            ticksG.replaceChildren();
            for (const x of M.xs) el('line', { x1: sx(x), x2: sx(x), y1: sy(-1.25), y2: sy(-1.45), class: 'tradeoff-data' }, ticksG);
            fitTitle.textContent = `Twenty least-squares fits of degree ${deg} to ${n} noisy samples of a quadratic.`;

            // right panel
            const all = Array.from({ length: n }, (_, d) => exactStats(n, d, noise));
            const best = all.reduce((bi, s, i) => (s.total < all[bi].total ? i : bi), 0);
            const cx = d => P.l + 14 + (n === 1 ? 0 : (d / (n - 1)) * (W - P.l - P.r - 28));
            curveG.replaceChildren();
            for (let d = 0; d < n; d++) {
                el('text', { x: cx(d), y: H - 8, class: 'tradeoff-tick', 'text-anchor': 'middle' }, curveG).textContent = d;
            }
            el('line', { x1: cx(deg), x2: cx(deg), y1: P.t, y2: H - P.b, class: 'tradeoff-cursor' }, curveG);
            for (const [key, cls] of [['bias2', 'is-bias'], ['variance', 'is-var'], ['total', 'is-total']]) {
                el('path', { class: `tradeoff-line ${cls}`, d: 'M' + all.map((s, d) => `${cx(d).toFixed(1)},${cy(s[key]).toFixed(1)}`).join('L') }, curveG);
                all.forEach((s, d) => el('circle', { cx: cx(d), cy: cy(s[key]), r: d === deg ? 4.5 : 2.5, class: `tradeoff-dot ${cls}` }, curveG));
            }
            el('text', { x: cx(best), y: cy(all[best].total) - 11, class: 'tradeoff-best', 'text-anchor': 'middle' }, curveG).textContent = 'best';
            curveTitle.textContent = `Bias squared, variance and total error for every degree from 0 to ${n - 1}; degree ${best} has the smallest total.`;

            const s = all[deg];
            const f3 = v => (v < 0.0005 ? '0.000' : v.toFixed(3));
            const tail = deg === best
                ? `That is the best degree for ${n} points at this noise level.`
                : `The best degree for ${n} points at this noise level is ${best} (total ${f3(all[best].total)}).`;
            status.textContent = `Degree ${deg}: bias² ${f3(s.bias2)}, variance ${f3(s.variance)}, total ${f3(s.total)}. ${tail}`;
        }

        sDeg.input.addEventListener('input', () => { state.deg = Number(sDeg.input.value); update(); });
        sN.input.addEventListener('input', () => { state.n = Number(sN.input.value); state.deg = Math.min(state.deg, state.n - 1); update(); });
        sNoise.input.addEventListener('input', () => { state.noiseIdx = Number(sNoise.input.value); update(); });

        if (figure) {
            const img = figure.querySelector('img');
            if (img) img.hidden = true;
            figure.querySelectorAll('[data-static-only]').forEach(e => { e.hidden = true; });
            figure.querySelectorAll('[data-js-only]').forEach(e => { e.hidden = false; });
        }
        root.hidden = false;
        update();
    }

    function start() { document.querySelectorAll('[data-tradeoff-widget]').forEach(init); }
    if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', start);
    else start();
})();
