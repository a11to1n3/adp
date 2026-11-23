// Interactive version of Fig. 1 in blog/math-gdl-05-topology.html.
// 720 rotations of a soft-edged F (one every half degree), encoded by their first two principal
// components. Left: the two-number code, a loop. Right: the one-number code against the angle, with
// every other rotation that gets the same one-number code. Codes come from
// scripts/make_math_gdl_05_widget_data.py; the thumbnails redraw the same F with the same formula.
(function () {
    'use strict';

    const SVGNS = 'http://www.w3.org/2000/svg';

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
    const sigmoid = z => 1 / (1 + Math.exp(-z));

    function drawF(canvas, data, thetaDeg) {
        const n = data.n, ctx = canvas.getContext('2d');
        const img = ctx.createImageData(n, n);
        const t = thetaDeg * Math.PI / 180, c = Math.cos(t), s = Math.sin(t);
        for (let r = 0; r < n; r++) {
            for (let k = 0; k < n; k++) {
                const gx = (k + 0.5) / n * 2 - 1, gy = -((r + 0.5) / n * 2 - 1);
                const x = c * gx + s * gy, y = -s * gx + c * gy;
                let blank = 1;
                for (const [x0, x1, y0, y1] of data.strokes) {
                    const ink = sigmoid((x - x0) / data.edge) * sigmoid((x1 - x) / data.edge) *
                                sigmoid((y - y0) / data.edge) * sigmoid((y1 - y) / data.edge);
                    blank *= 1 - ink;
                }
                const v = Math.round(255 * blank), i = 4 * (r * n + k);
                img.data[i] = img.data[i + 1] = img.data[i + 2] = v; img.data[i + 3] = 255;
            }
        }
        ctx.putImageData(img, 0, 0);
    }

    function init(root) {
        const data = window.GDL_LOOP;
        if (!data) return;
        const figure = root.closest('figure');
        const codes = data.codes, M = codes.length;           // 720 codes, index i is i / 2 degrees
        const deg = i => i * 360 / M;
        const state = { i: 120 };                             // start at 60 degrees
        const fmt = v => (v < 0 ? '−' : '') + Math.abs(v).toFixed(2);
        const fmtDeg = d => `${Math.round(((d % 360) + 360) % 360 * 2) / 2}°`.replace('.5°', '½°');

        root.innerHTML = '';
        const panels = html('div', 'loop-panels', root);

        // ---- left: the two-number code
        const L = 300, pad = 30, R = 6.4;
        const lx = v => pad + (v + R) / (2 * R) * (L - 2 * pad);
        const ly = v => pad + (R - v) / (2 * R) * (L - 2 * pad);
        const leftBox = html('div', '', panels);
        html('p', 'loop-panel-title', leftBox, 'Two numbers per image');
        const left = el('svg', { viewBox: `0 0 ${L} ${L}`, role: 'img', class: 'loop-svg' });
        const leftTitle = el('title', {}, left);
        leftBox.append(left);
        el('rect', { x: pad, y: pad, width: L - 2 * pad, height: L - 2 * pad, class: 'loop-frame' }, left);
        el('line', { x1: lx(0), x2: lx(0), y1: pad, y2: L - pad, class: 'loop-grid' }, left);
        el('line', { x1: pad, x2: L - pad, y1: ly(0), y2: ly(0), class: 'loop-grid' }, left);
        el('path', { d: 'M' + codes.map(([a, b]) => `${lx(a).toFixed(1)},${ly(b).toFixed(1)}`).join('L') + 'Z', class: 'loop-curve' }, left);
        el('text', { x: L / 2, y: L - 8, class: 'loop-tick', 'text-anchor': 'middle' }, left).textContent = 'code 1';
        el('text', { x: 12, y: L / 2, class: 'loop-tick', 'text-anchor': 'middle', transform: `rotate(-90 12 ${L / 2})` }, left).textContent = 'code 2';
        const leftMarks = el('g', {}, left);

        // ---- right: the one-number code against the angle
        const W = 400, H = 300, P = { l: 40, r: 12, t: 12, b: 36 };
        const rx = d => P.l + d / 360 * (W - P.l - P.r);
        const ry = v => P.t + (R - v) / (2 * R) * (H - P.t - P.b);
        const rightBox = html('div', '', panels);
        html('p', 'loop-panel-title', rightBox, 'One number per image');
        const right = el('svg', { viewBox: `0 0 ${W} ${H}`, role: 'img', class: 'loop-svg' });
        const rightTitle = el('title', {}, right);
        rightBox.append(right);
        el('rect', { x: P.l, y: P.t, width: W - P.l - P.r, height: H - P.t - P.b, class: 'loop-frame' }, right);
        for (const d of [0, 90, 180, 270, 360]) {
            el('line', { x1: rx(d), x2: rx(d), y1: P.t, y2: H - P.b, class: 'loop-grid' }, right);
            el('text', { x: rx(d), y: H - P.b + 16, class: 'loop-tick', 'text-anchor': 'middle' }, right).textContent = `${d}°`;
        }
        for (const v of [-5, 0, 5]) {
            el('text', { x: P.l - 6, y: ry(v) + 4, class: 'loop-tick', 'text-anchor': 'end' }, right).textContent = v === 0 ? '0' : fmt(v).replace('.00', '');
        }
        el('text', { x: (P.l + W - P.r) / 2, y: H - 3, class: 'loop-tick', 'text-anchor': 'middle' }, right).textContent = 'rotation angle';
        const pts = codes.map(([a], i) => `${rx(deg(i)).toFixed(1)},${ry(a).toFixed(1)}`);
        pts.push(`${rx(360).toFixed(1)},${ry(codes[0][0]).toFixed(1)}`);
        el('path', { d: 'M' + pts.join('L'), class: 'loop-curve' }, right);
        const rightMarks = el('g', {}, right);

        // ---- thumbnails, slider, status
        const thumbs = html('div', 'loop-thumbs', root);
        const mkThumb = cls => {
            const box = html('div', 'loop-thumb ' + cls, thumbs);
            const cv = html('canvas', '', box); cv.width = cv.height = data.n;
            const label = html('span', '', box);
            return { box, cv, label };
        };
        const tCur = mkThumb('loop-thumb--current'), tTwin = mkThumb('loop-thumb--twin');
        const controls = html('div', 'loop-controls', root);
        const sliderLabel = html('label', 'control-label', controls, 'Rotation');
        const slider = html('input', '', controls);
        slider.type = 'range'; slider.min = 0; slider.max = M - 1; slider.step = 1;
        slider.id = 'loop-angle-' + Math.random().toString(36).slice(2, 8);
        sliderLabel.htmlFor = slider.id;
        slider.addEventListener('input', () => { state.i = Number(slider.value); update(); });
        const status = html('p', 'loop-status', root);
        status.setAttribute('aria-live', 'polite');

        // other rotations with the same one-number code: crossings of the curve, away from the current angle
        function twinsOf(i) {
            const c = codes[i][0], out = [];
            for (let j = 0; j < M; j++) {
                const a = codes[j][0] - c, b = codes[(j + 1) % M][0] - c;
                if (a === 0 || a * b < 0) {
                    const f = a === 0 ? 0 : a / (a - b);
                    const d = deg(j) + f * 360 / M;
                    const gap = Math.min(Math.abs(d - deg(i)), 360 - Math.abs(d - deg(i)));
                    if (gap > 2) {
                        const j2 = (j + 1) % M;
                        out.push({ d: ((d % 360) + 360) % 360, c2: codes[j][1] + f * (codes[j2][1] - codes[j][1]) });
                    }
                }
            }
            return out;
        }

        function update() {
            const i = state.i, d = deg(i), [c1, c2] = codes[i];
            slider.value = String(i);
            slider.setAttribute('aria-valuetext', `${d} degrees`);
            const twins = twinsOf(i);

            leftMarks.replaceChildren();
            rightMarks.replaceChildren();
            el('line', { x1: P.l, x2: W - P.r, y1: ry(c1), y2: ry(c1), class: 'loop-line' }, rightMarks);
            for (const t of twins) {
                el('circle', { cx: rx(t.d), cy: ry(c1), r: 6, class: 'loop-twin' }, rightMarks);
                el('circle', { cx: lx(c1), cy: ly(t.c2), r: 6, class: 'loop-twin' }, leftMarks);
                el('text', { x: lx(c1) + 10, y: ly(t.c2) + 4, class: 'loop-label loop-label--twin' }, leftMarks).textContent = fmtDeg(t.d);
            }
            el('circle', { cx: rx(d), cy: ry(c1), r: 6, class: 'loop-current' }, rightMarks);
            el('circle', { cx: lx(c1), cy: ly(c2), r: 6, class: 'loop-current' }, leftMarks);
            el('text', { x: lx(c1) + 10, y: ly(c2) + 4, class: 'loop-label loop-label--current' }, leftMarks).textContent = fmtDeg(d);
            if (twins.length) {
                el('line', { x1: lx(c1), x2: lx(c1), y1: ly(c2), y2: ly(twins[0].c2), class: 'loop-line' }, leftMarks);
            }

            drawF(tCur.cv, data, d);
            tCur.label.textContent = `${fmtDeg(d)}: code 1 = ${fmt(c1)}`;
            tTwin.box.hidden = !twins.length;
            status.replaceChildren();
            if (twins.length) {
                const t = twins[0];
                drawF(tTwin.cv, data, t.d);
                tTwin.label.textContent = `${fmtDeg(t.d)}: code 1 = ${fmt(c1)}`;
                html('strong', '', status, `${fmtDeg(d)} and ${fmtDeg(t.d)}`);
                status.append(` get the same one-number code, ${fmt(c1)}. With two numbers they differ: ` +
                    `(${fmt(c1)}, ${fmt(c2)}) and (${fmt(c1)}, ${fmt(t.c2)}).`);
            } else {
                html('strong', '', status, fmtDeg(d));
                status.append(` is the only rotation with code ${fmt(c1)}, the ${c1 > 0 ? 'largest' : 'smallest'} value. ` +
                    'Every code strictly between the smallest and the largest is shared by at least two rotations.');
            }
            leftTitle.textContent = `The two-number codes of all 720 rotations form a loop. Marked: ${fmtDeg(d)}` +
                (twins.length ? ` and ${fmtDeg(twins[0].d)}, which share code 1.` : '.');
            rightTitle.textContent = `Code 1 against the rotation angle, with a dashed line at the code of ${fmtDeg(d)}.`;
        }

        // pointer input: right panel picks by angle, left panel by the nearest point of the loop
        function pick(svg, ev, fromRight) {
            const box = svg.getBoundingClientRect();
            const vb = svg.viewBox.baseVal;
            const x = (ev.clientX - box.left) / box.width * vb.width, y = (ev.clientY - box.top) / box.height * vb.height;
            if (fromRight) {
                const d = Math.min(Math.max((x - P.l) / (W - P.l - P.r) * 360, 0), 359.5);
                state.i = Math.round(d * M / 360) % M;
            } else {
                let best = 0, bd = Infinity;
                codes.forEach(([a, b], j) => { const q = (lx(a) - x) ** 2 + (ly(b) - y) ** 2; if (q < bd) { bd = q; best = j; } });
                state.i = best;
            }
            update();
        }
        for (const [svg, fromRight] of [[left, false], [right, true]]) {
            let down = false;
            svg.addEventListener('pointerdown', ev => { down = true; svg.setPointerCapture(ev.pointerId); pick(svg, ev, fromRight); });
            svg.addEventListener('pointermove', ev => { if (down) pick(svg, ev, fromRight); });
            svg.addEventListener('pointerup', () => { down = false; });
            svg.addEventListener('pointercancel', () => { down = false; });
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

    function start() { document.querySelectorAll('[data-loop-widget]').forEach(init); }
    if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', start);
    else start();
})();
