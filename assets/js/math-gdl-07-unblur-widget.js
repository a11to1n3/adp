// Interactive version of Fig. 1 in blog/math-gdl-07-spectral.html.
// A signal on a circle (256 samples: a step plus a slow wave) is blurred by heat flow for time t, which
// multiplies Fourier coefficient n by exp(-n^2 t). Noise of size sigma is added (the notebook's fixed
// pattern, from assets/data/math-gdl-07-noise.js). Un-blurring divides by the same factors, keeping only
// frequencies up to the cutoff K. Same signal, noise and formulas as scripts/run_math_gdl_07_demos.py, demo 1.
(function () {
    'use strict';

    const SVGNS = 'http://www.w3.org/2000/svg';
    const N = 256;
    const T_STEPS = [0.0005, 0.001, 0.0015, 0.002, 0.003, 0.004, 0.005, 0.0075, 0.01];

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

    // In-place radix-2 FFT of (re, im); inverse = true computes the unnormalised inverse.
    function fft(re, im, inverse) {
        const n = re.length;
        for (let i = 1, j = 0; i < n; i++) {
            let bit = n >> 1;
            for (; j & bit; bit >>= 1) j ^= bit;
            j ^= bit;
            if (i < j) { [re[i], re[j]] = [re[j], re[i]]; [im[i], im[j]] = [im[j], im[i]]; }
        }
        for (let len = 2; len <= n; len <<= 1) {
            const ang = 2 * Math.PI / len * (inverse ? 1 : -1);
            for (let i = 0; i < n; i += len) {
                for (let k = 0; k < len / 2; k++) {
                    const wr = Math.cos(ang * k), wi = Math.sin(ang * k);
                    const a = i + k, b = i + k + len / 2;
                    const xr = re[b] * wr - im[b] * wi, xi = re[b] * wi + im[b] * wr;
                    re[b] = re[a] - xr; im[b] = im[a] - xi;
                    re[a] += xr; im[a] += xi;
                }
            }
        }
    }
    const freq = k => (k < N / 2 ? k : k - N);
    const sup = v => String(v).replace('-', '⁻').replace(/\d/g, d => '⁰¹²³⁴⁵⁶⁷⁸⁹'[d]);

    const X = Array.from({ length: N }, (_, j) => 2 * Math.PI * j / N - Math.PI);
    const SIGNAL = X.map(x => (Math.abs(x) < 1 ? 1 : 0) + 0.5 * Math.cos(3 * x));
    const norm = v => Math.sqrt(v.reduce((a, x) => a + x * x, 0));
    const relError = f => norm(f.map((v, i) => v - SIGNAL[i])) / norm(SIGNAL);

    function transform(f, factor) {                    // multiply coefficient n by factor(n), return real part
        const re = f.slice(), im = new Array(N).fill(0);
        fft(re, im, false);
        for (let k = 0; k < N; k++) { const c = factor(freq(k)); re[k] *= c; im[k] *= c; }
        fft(re, im, true);
        return re.map(v => v / N);
    }
    function spectrum(f) {
        const re = f.slice(), im = new Array(N).fill(0);
        fft(re, im, false);
        return Array.from({ length: N / 2 }, (_, k) => Math.hypot(re[k], im[k]) / N);
    }

    function init(root) {
        const NOISE = window.GDL_NOISE;
        if (!NOISE) return;
        const figure = root.closest('figure');
        const state = { t: 0.002, sigma: 1e-4, K: 58 };
        root.innerHTML = '';
        const panels = html('div', 'unblur-panels', root);

        // left: the signals
        const W = 320, H = 230, P = { l: 34, r: 8, t: 10, b: 30 };
        const Y0 = -1, Y1 = 2.1;
        const sx = x => P.l + (x + Math.PI) / (2 * Math.PI) * (W - P.l - P.r);
        const sy = y => P.t + (Y1 - Math.max(Y0 - 0.2, Math.min(Y1 + 0.2, y))) / (Y1 - Y0) * (H - P.t - P.b);
        const leftBox = html('div', '', panels);
        html('p', 'unblur-title', leftBox, 'Signal on the circle');
        const left = el('svg', { viewBox: `0 0 ${W} ${H}`, role: 'img', class: 'unblur-svg' });
        const leftTitle = el('title', {}, left);
        leftBox.append(left);
        const clip = 'unblur-clip-' + Math.random().toString(36).slice(2, 8);
        el('rect', { x: P.l, y: P.t, width: W - P.l - P.r, height: H - P.t - P.b }, el('clipPath', { id: clip }, el('defs', {}, left)));
        el('rect', { x: P.l, y: P.t, width: W - P.l - P.r, height: H - P.t - P.b, class: 'unblur-frame' }, left);
        for (const v of [-0.5, 0, 0.5, 1, 1.5]) {
            el('line', { x1: P.l, x2: W - P.r, y1: sy(v), y2: sy(v), class: 'unblur-grid' }, left);
            el('text', { x: P.l - 5, y: sy(v) + 4, class: 'unblur-tick', 'text-anchor': 'end' }, left).textContent = v;
        }
        [['−π', -Math.PI], ['0', 0], ['π', Math.PI]].forEach(([s, v]) => {
            el('text', { x: sx(v), y: H - 10, class: 'unblur-tick', 'text-anchor': 'middle' }, left).textContent = s;
        });
        const lines = el('g', { 'clip-path': `url(#${clip})` }, left);
        const offChart = el('text', { x: (P.l + W - P.r) / 2, y: P.t + 22, class: 'unblur-warn', 'text-anchor': 'middle' }, left);

        // right: the spectra
        const S0 = -14, S1 = 12;
        const kx = k => P.l + 6 + k / 127 * (W - P.l - P.r - 6);
        const ky = v => P.t + (S1 - Math.max(S0, Math.min(S1, Math.log10(Math.max(v, 1e-30))))) / (S1 - S0) * (H - P.t - P.b);
        const rightBox = html('div', '', panels);
        html('p', 'unblur-title', rightBox, 'Size of each Fourier coefficient');
        const right = el('svg', { viewBox: `0 0 ${W} ${H}`, role: 'img', class: 'unblur-svg' });
        const rightTitle = el('title', {}, right);
        rightBox.append(right);
        el('rect', { x: P.l, y: P.t, width: W - P.l - P.r, height: H - P.t - P.b, class: 'unblur-frame' }, right);
        for (const e of [-12, -6, 0, 6, 12]) {
            el('line', { x1: P.l, x2: W - P.r, y1: ky(10 ** e), y2: ky(10 ** e), class: 'unblur-grid' }, right);
            el('text', { x: P.l - 5, y: ky(10 ** e) + 4, class: 'unblur-tick', 'text-anchor': 'end' }, right).textContent = e === 0 ? '1' : `1e${e}`;
        }
        for (const k of [0, 32, 64, 96, 127]) el('text', { x: kx(k), y: H - 10, class: 'unblur-tick', 'text-anchor': 'middle' }, right).textContent = k;
        const specLines = el('g', {}, right);

        const legend = html('div', 'unblur-legend', root);
        for (const [cls, label] of [['is-original', 'original'], ['is-measured', 'blurred + noise'], ['is-naive', 'exact inverse'], ['is-cut', 'inverse up to the cutoff']]) {
            const item = html('span', 'unblur-key ' + cls, legend);
            html('i', '', item);
            item.append(label);
        }

        // controls
        const controls = html('div', 'unblur-controls', root);
        const mk = (label, min, max, step, get, set, fmt) => {
            const row = html('label', 'unblur-slider', controls);
            html('span', 'control-label', row, label);
            const input = html('input', '', row);
            input.type = 'range'; input.min = min; input.max = max; input.step = step;
            const out = html('span', 'unblur-value', row);
            input.addEventListener('input', () => { set(Number(input.value)); update(); });
            return { input, out, get, fmt };
        };
        const sliders = [
            mk('Blur time t', 0, T_STEPS.length - 1, 1, () => T_STEPS.indexOf(state.t), v => { state.t = T_STEPS[v]; }, () => String(state.t)),
            mk('Noise σ', -8, -1, 0.5, () => Math.log10(state.sigma), v => { state.sigma = 10 ** v; }, () => { const e = Math.log10(state.sigma); return Math.abs(e - Math.round(e)) < 1e-9 ? `10${sup(Math.round(e))}` : state.sigma.toExponential(1); }),
            mk('Cutoff K', 1, 128, 1, () => state.K, v => { state.K = v; }, () => state.K === 128 ? '128 (none)' : String(state.K)),
        ];
        const best = html('button', 'control-button unblur-best', root, 'Jump to the best cutoff');
        best.type = 'button';
        best.addEventListener('click', () => { state.K = bestK; update(); });
        const status = html('p', 'unblur-status', root);
        status.setAttribute('aria-live', 'polite');

        let bestK = 58;
        const path = (xs, ys) => 'M' + xs.map((x, i) => `${x.toFixed(1)},${ys[i].toFixed(1)}`).join('L');
        const sci = v => {
            if (v < 1000) return v.toFixed(v < 1 ? 3 : 1);
            const e = Math.floor(Math.log10(v)), m = v / 10 ** e;
            return `${m.toFixed(1)} × 10${sup(e)}`;
        };

        function update() {
            sliders.forEach(s => { s.input.value = String(s.get()); s.out.textContent = s.fmt(); });
            const blurred = transform(SIGNAL, n => Math.exp(-n * n * state.t));
            const measured = blurred.map((v, i) => v + state.sigma * NOISE[i]);
            const naive = transform(measured, n => Math.exp(n * n * state.t));
            const cutAt = K => transform(measured, n => (Math.abs(n) <= K ? Math.exp(n * n * state.t) : 0));
            let bestErr = Infinity;
            for (let K = 1; K <= 128; K++) { const e = relError(cutAt(K)); if (e < bestErr) { bestErr = e; bestK = K; } }
            const recovered = cutAt(state.K);

            lines.replaceChildren();
            const xs = X.map(sx);
            el('path', { d: path(xs, SIGNAL.map(sy)), class: 'unblur-line is-original' }, lines);
            el('path', { d: path(xs, measured.map(sy)), class: 'unblur-line is-measured' }, lines);
            el('path', { d: path(xs, recovered.map(sy)), class: 'unblur-line is-cut' }, lines);
            const maxAbs = Math.max(...recovered.map(Math.abs));
            offChart.textContent = maxAbs > 3 ? `inverse runs off the chart: values up to ${sci(maxAbs)}` : '';

            specLines.replaceChildren();
            const ks = Array.from({ length: N / 2 }, (_, k) => kx(k));
            for (const [f, cls] of [[SIGNAL, 'is-original'], [measured, 'is-measured'], [naive, 'is-naive']]) {
                el('path', { d: path(ks, spectrum(f).map(ky)), class: 'unblur-line thin ' + cls }, specLines);
            }
            if (state.K < 128) el('line', { x1: kx(state.K), x2: kx(state.K), y1: P.t, y2: H - P.b, class: 'unblur-cutline' }, specLines);

            const eBlur = relError(measured), eNaive = relError(naive), eCut = relError(recovered);
            status.replaceChildren();
            status.append('Blurred and noisy: ');
            html('strong', '', status, `${(100 * eBlur).toFixed(1)}% off`);
            status.append('. Exact inverse: ');
            html('strong', 'is-bad', status, eNaive < 1 ? `${(100 * eNaive).toFixed(1)}% off` : `error ${sci(eNaive)} times the signal's size`);
            status.append(`. Inverse up to frequency ${state.K}: `);
            html('strong', '', status, eCut < 1 ? `${(100 * eCut).toFixed(1)}% off` : `error ${sci(eCut)} times the signal's size`);
            status.append(`. Best cutoff here: ${bestK} (${(100 * bestErr).toFixed(1)}% off).`);
            leftTitle.textContent = `Original signal, blurred and noisy signal, and the inverse with cutoff ${state.K}.`;
            rightTitle.textContent = 'Fourier coefficient sizes on a log scale for the original, the blurred and noisy signal, and the exact inverse.';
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

    function start() { document.querySelectorAll('[data-unblur-widget]').forEach(init); }
    if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', start);
    else start();
})();
