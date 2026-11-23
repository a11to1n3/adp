// Interactive version of Fig. 1 in blog/math-gdl-06-manifolds.html.
// A wind field on the sphere mixed from three smooth tangent fields: a uniform flow, a stretching flow
// (the gradient of a quadratic) and a spin. The widget finds every calm point (zero of the field) and
// its index, the number of turns the wind makes around it, with the method of
// scripts/run_math_gdl_06_demos.py, demo 1 (same field, frame, Newton step, starting points and winding
// count; 8,000 samples instead of 12,000 and approximate neighbour lists, which agree on the presets and on
// random fields). Drag the globe to turn it.
(function () {
    'use strict';

    const SVGNS = 'http://www.w3.org/2000/svg';
    const FLOW = [0.3, -0.5, 0.8];
    const STRETCH = [1.0, 0.2, -0.9];                         // diagonal of the quadratic's matrix
    const SPIN = (() => { const v = [0.2, 0.9, 0.4], n = Math.hypot(...v); return v.map(x => x / n); })();
    const PRESETS = [['Flow only', [1, 0, 0]], ['Spin only', [0, 0, 1]], ['Stretch only', [0, 1, 0]], ['Fig. 1 weather', [0.35, 1, 0.3]]];
    const N = 8000, K = 12, WINDOW = 260;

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
    const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
    const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
    const add = (a, b, k = 1) => [a[0] + k * b[0], a[1] + k * b[1], a[2] + k * b[2]];
    const scale = (a, k) => [a[0] * k, a[1] * k, a[2] * k];
    const unit = a => scale(a, 1 / Math.hypot(a[0], a[1], a[2]));

    function wind(p, t, s, r) {
        const w = [t * FLOW[0] + s * STRETCH[0] * p[0], t * FLOW[1] + s * STRETCH[1] * p[1], t * FLOW[2] + s * STRETCH[2] * p[2]];
        return add(add(w, p, -dot(w, p)), cross(SPIN, p), r);
    }
    function frame(p) {
        const h = Math.abs(p[0]) < 0.9 ? [1, 0, 0] : [0, 1, 0];
        const e1 = unit(add(h, p, -dot(h, p)));
        return [e1, cross(p, e1)];
    }
    function fibonacci(n) {
        const out = [];
        for (let i = 0; i < n; i++) {
            const z = 1 - 2 * (i + 0.5) / n, th = Math.PI * (1 + Math.sqrt(5)) * (i + 0.5), rr = Math.sqrt(1 - z * z);
            out.push([rr * Math.cos(th), rr * Math.sin(th), z]);
        }
        return out;
    }

    // Sample points and approximate neighbour lists (the 12 nearest within a window of indices), computed once.
    const P = fibonacci(N);
    const NB = P.map((p, i) => {
        const cand = [];
        for (let j = Math.max(0, i - WINDOW); j < Math.min(N, i + WINDOW + 1); j++) if (j !== i) cand.push([dot(p, P[j]), j]);
        cand.sort((a, b) => b[0] - a[0]);
        return cand.slice(0, K).map(c => c[1]);
    });

    function calmPoints(t, s, r) {
        const speed = P.map(p => { const v = wind(p, t, s, r); return Math.hypot(v[0], v[1], v[2]); });
        const cutoff = speed.slice().sort((a, b) => a - b)[Math.floor(0.02 * N)];   // the slowest 2% also start Newton
        const found = [];
        for (let i = 0; i < N; i++) {
            if (speed[i] > cutoff && !NB[i].every(j => speed[i] <= speed[j])) continue;
            let p = P[i];
            for (let it = 0; it < 40; it++) {
                const [e1, e2] = frame(p);
                const F = (a, b) => { const v = wind(unit(add(add(p, e1, a), e2, b)), t, s, r); return [dot(v, e1), dot(v, e2)]; };
                const F0 = F(0, 0), h = 1e-7, Fa = F(h, 0), Fb = F(0, h);
                const J = [[(Fa[0] - F0[0]) / h, (Fb[0] - F0[0]) / h], [(Fa[1] - F0[1]) / h, (Fb[1] - F0[1]) / h]];
                const det = J[0][0] * J[1][1] - J[0][1] * J[1][0];
                if (Math.abs(det) < 1e-300) break;
                const du = [-(J[1][1] * F0[0] - J[0][1] * F0[1]) / det, -(-J[1][0] * F0[0] + J[0][0] * F0[1]) / det];
                p = unit(add(add(p, e1, du[0]), e2, du[1]));
                if (Math.hypot(du[0], du[1]) < 1e-14) break;
            }
            const v = wind(p, t, s, r);
            if (Math.hypot(v[0], v[1], v[2]) > 1e-9 || found.some(q => Math.hypot(p[0] - q.p[0], p[1] - q.p[1], p[2] - q.p[2]) < 1e-6)) continue;
            const [e1, e2] = frame(p);
            let total = 0, prev = null;
            for (let k = 0; k <= 360; k++) {
                const phi = 2 * Math.PI * k / 360;
                const q = add(scale(p, Math.cos(1e-3)), add(scale(e1, Math.cos(phi)), e2, Math.sin(phi)), Math.sin(1e-3));
                const w = wind(q, t, s, r), a = Math.atan2(dot(w, e2), dot(w, e1));
                if (prev !== null) { let d = a - prev; while (d > Math.PI) d -= 2 * Math.PI; while (d < -Math.PI) d += 2 * Math.PI; total += d; }
                prev = a;
            }
            found.push({ p, index: Math.round(total / (2 * Math.PI)) });
        }
        return found;
    }

    function init(root) {
        const figure = root.closest('figure');
        const state = { t: 0.35, s: 1, r: 0.3, yaw: 0, pitch: -0.35 };
        root.innerHTML = '';

        const S = 360, C = S / 2, RAD = 160;
        const svg = el('svg', { viewBox: `0 0 ${S} ${S}`, role: 'img', class: 'wind-svg' });
        const title = el('title', {}, svg);
        root.append(svg);
        el('circle', { cx: C, cy: C, r: RAD, class: 'wind-globe' }, svg);
        const gridG = el('g', {}, svg), arrowG = el('g', {}, svg), calmG = el('g', {}, svg);
        const arrowPts = fibonacci(700);

        const controls = html('div', 'wind-controls', root);
        const sliders = {};
        for (const [key, label] of [['t', 'Uniform flow'], ['s', 'Stretch'], ['r', 'Spin']]) {
            const row = html('label', 'wind-slider', controls);
            html('span', 'control-label', row, label);
            const input = html('input', '', row);
            input.type = 'range'; input.min = -1; input.max = 1; input.step = 0.01;
            const out = html('span', 'wind-value', row);
            input.addEventListener('input', () => { state[key] = Number(input.value); update(true); });
            sliders[key] = { input, out };
        }
        const presets = html('div', 'control-row wind-presets', root);
        presets.setAttribute('role', 'group');
        presets.setAttribute('aria-label', 'Preset winds');
        for (const [name, [t, s, r]] of PRESETS) {
            const bt = html('button', 'control-button', presets, name);
            bt.type = 'button';
            bt.addEventListener('click', () => { Object.assign(state, { t, s, r }); update(true); });
        }
        const status = html('p', 'wind-status', root);
        status.setAttribute('aria-live', 'polite');

        let calm = [];
        function rotation() {
            const cy = Math.cos(state.yaw), sy = Math.sin(state.yaw), cp = Math.cos(state.pitch), sp = Math.sin(state.pitch);
            // turn about z by yaw, then tilt about x by pitch; the camera looks along +y
            return v => { const x = cy * v[0] - sy * v[1], y = sy * v[0] + cy * v[1]; return [x, cp * y - sp * v[2], sp * y + cp * v[2]]; };
        }
        const toScreen = q => [C + RAD * q[0], C - RAD * q[2]];

        function draw() {
            const R = rotation();
            gridG.replaceChildren(); arrowG.replaceChildren(); calmG.replaceChildren();
            for (let lat = -60; lat <= 60; lat += 30) {
                const pts = [];
                for (let k = 0; k <= 120; k++) {
                    const lo = 2 * Math.PI * k / 120, z = Math.sin(lat * Math.PI / 180), c = Math.cos(lat * Math.PI / 180);
                    const q = R([c * Math.cos(lo), c * Math.sin(lo), z]);
                    pts.push(q[1] < 0 ? toScreen(q) : null);
                }
                let d = '';
                pts.forEach((pt, k) => { if (pt) d += (k && pts[k - 1] ? 'L' : 'M') + pt[0].toFixed(1) + ',' + pt[1].toFixed(1); });
                if (d) el('path', { d, class: 'wind-grid' }, gridG);
            }
            const W = arrowPts.map(p => wind(p, state.t, state.s, state.r));
            const maxSpeed = Math.max(1e-9, ...W.map(v => Math.hypot(v[0], v[1], v[2])));
            arrowPts.forEach((p, i) => {
                const q = R(p);
                if (q[1] > -0.05) return;
                const w = R(W[i]), [x, y] = toScreen(q);
                const len = 15 * Math.hypot(w[0], w[1], w[2]) / maxSpeed;
                const dx = RAD * w[0], dy = -RAD * w[2], n = Math.hypot(dx, dy);
                if (n < 1e-9 || len < 0.6) return;
                const ux = dx / n * len, uy = dy / n * len;
                const tipX = x + ux / 2, tipY = y + uy / 2, tailX = x - ux / 2, tailY = y - uy / 2;
                const hx = -uy * 0.28, hy = ux * 0.28;
                el('path', { d: `M${tailX.toFixed(1)},${tailY.toFixed(1)}L${tipX.toFixed(1)},${tipY.toFixed(1)}` +
                    `M${(tipX - ux * 0.35 + hx).toFixed(1)},${(tipY - uy * 0.35 + hy).toFixed(1)}L${tipX.toFixed(1)},${tipY.toFixed(1)}` +
                    `L${(tipX - ux * 0.35 - hx).toFixed(1)},${(tipY - uy * 0.35 - hy).toFixed(1)}`, class: 'wind-arrow' }, arrowG);
            });
            for (const { p, index } of calm) {
                const q = R(p);
                const [x, y] = toScreen(q);
                const hidden = q[1] > 0;
                const kind = index > 0 ? 'is-plus' : index < 0 ? 'is-minus' : 'is-zero';
                el('circle', { cx: x, cy: y, r: 8, class: `wind-calm ${kind} ${hidden ? 'is-hidden' : ''}` }, calmG);
                const right = x > C;                                  // put the label on the side facing the centre
                el('text', { x: right ? x - 11 : x + 11, y: y - 8, 'text-anchor': right ? 'end' : 'start',
                    class: `wind-index ${kind} ${hidden ? 'is-hidden' : ''}` }, calmG)
                    .textContent = (index > 0 ? '+' : index < 0 ? '−' : '') + Math.abs(index);
            }
        }

        function update(recompute) {
            for (const key of ['t', 's', 'r']) {
                sliders[key].input.value = String(state[key]);
                sliders[key].out.textContent = (state[key] < 0 ? '−' : '') + Math.abs(state[key]).toFixed(2);
            }
            if (recompute) calm = calmPoints(state.t, state.s, state.r);
            draw();
            const plus = calm.filter(c => c.index === 1).length, minus = calm.filter(c => c.index === -1).length;
            const other = calm.length - plus - minus;
            const total = calm.reduce((a, c) => a + c.index, 0);
            status.replaceChildren();
            if (!calm.length) {
                status.append('No wind at all: every point is calm. Move a slider.');
            } else {
                html('strong', '', status, `${calm.length} calm point${calm.length === 1 ? '' : 's'}`);
                status.append(`: ${plus} where the wind turns once around (index +1)` +
                    (minus ? ` and ${minus} saddle${minus === 1 ? '' : 's'} where it turns once the other way (index −1)` : '') +
                    (other ? ` and ${other} with another index` : '') +
                    `. Total ${total >= 0 ? total : '−' + Math.abs(total)}` +
                    (total === 2 ? ', the Euler characteristic of the sphere.' : '; two calm points may be too close together to tell apart here.') +
                    ' Faded points are on the far side; drag the globe to see them.');
            }
            title.textContent = `A wind field on a globe with ${calm.length} calm points whose indices add up to ${total}.`;
        }

        // drag to turn the globe
        let drag = null;
        svg.addEventListener('pointerdown', ev => { drag = [ev.clientX, ev.clientY, state.yaw, state.pitch]; svg.setPointerCapture(ev.pointerId); });
        svg.addEventListener('pointermove', ev => {
            if (!drag) return;
            const box = svg.getBoundingClientRect(), k = 3 / box.width;
            state.yaw = drag[2] + (ev.clientX - drag[0]) * k;
            state.pitch = Math.max(-1.5, Math.min(1.5, drag[3] + (ev.clientY - drag[1]) * k));
            update(false);
        });
        const stop = () => { drag = null; };
        svg.addEventListener('pointerup', stop);
        svg.addEventListener('pointercancel', stop);

        if (figure) {
            const img = figure.querySelector('img');
            if (img) img.hidden = true;
            figure.querySelectorAll('[data-static-only]').forEach(e => { e.hidden = true; });
            figure.querySelectorAll('[data-js-only]').forEach(e => { e.hidden = false; });
        }
        root.hidden = false;
        update(true);
        root._calmPoints = calmPoints;                        // exposed for checking against the notebook
    }

    function start() { document.querySelectorAll('[data-wind-widget]').forEach(init); }
    if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', start);
    else start();
})();
