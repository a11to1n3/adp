// Interactive version of Fig. 1 in blog/math-gdl-02-groups.html.
// An F and its three quarter-turns (its orbit under C4), each passed through one layer:
// a circular 3x3 convolution with kernel K, then ReLU. Edit K and see, column by column, whether the
// feature map is still the first one turned by the same angle (equivariance), and whether the sums
// still agree (invariance). Same image, kernel and layer as scripts/run_math_gdl_02_demos.py, demo 8.
(function () {
    'use strict';

    const N = 9;
    const F = (() => {                       // F[1:8, 2] = 1; F[1, 2:7] = 1; F[4, 2:6] = 1
        const a = Array.from({ length: N }, () => new Array(N).fill(0));
        for (let r = 1; r < 8; r++) a[r][2] = 1;
        for (let c = 2; c < 7; c++) a[1][c] = 1;
        for (let c = 2; c < 6; c++) a[4][c] = 1;
        return a;
    })();
    const PRESETS = {
        fig1: { label: 'Fig. 1 kernel', k: [[0, 1, 0], [1, -4, 1], [0, 1, 0]] },
        edge: { label: 'Edge detector', k: [[0, 1, 0], [0, -2, 1], [0, 0, 0]] },
        blur: { label: 'Blur', k: [[1, 1, 1], [1, 1, 1], [1, 1, 1]] },
    };

    const rot90 = a => a.map((row, i) => row.map((_, j) => a[j][a.length - 1 - i]));   // np.rot90: counter-clockwise
    const rotK = (a, k) => { let b = a; for (let t = 0; t < ((k % 4) + 4) % 4; t++) b = rot90(b); return b; };
    function layer(img, K) {                // out[r][c] = sum_ij K[i+1][j+1] img[r+i][c+j], circular, then ReLU
        return img.map((row, r) => row.map((_, c) => {
            let s = 0;
            for (let i = -1; i <= 1; i++) for (let j = -1; j <= 1; j++) {
                s += K[i + 1][j + 1] * img[(r + i + N) % N][(c + j + N) % N];
            }
            return Math.max(s, 0);
        }));
    }
    const sum = a => a.reduce((s, row) => s + row.reduce((t, v) => t + v, 0), 0);
    const close = (x, y) => Math.abs(x - y) < 1e-9;
    const fmt = v => (Math.abs(v - Math.round(v)) < 1e-9 ? String(Math.round(v)) : v.toFixed(2));

    function init(root) {
        const figure = root.closest('figure');
        const state = { K: PRESETS.fig1.k.map(r => r.slice()), preset: 'fig1' };
        const css = () => getComputedStyle(document.documentElement);

        root.innerHTML = '';
        const grid = document.createElement('div');
        grid.className = 'orbit-grid';
        root.append(grid);
        const cols = [];
        for (let k = 0; k < 4; k++) {
            const col = document.createElement('div');
            col.className = 'orbit-col';
            const head = document.createElement('span');
            head.className = 'orbit-head';
            head.textContent = `rotate ${90 * k}°`;
            const inCanvas = document.createElement('canvas');
            const outCanvas = document.createElement('canvas');
            for (const cv of [inCanvas, outCanvas]) { cv.width = cv.height = N * 20; cv.setAttribute('role', 'img'); }
            inCanvas.setAttribute('aria-label', `The F rotated by ${90 * k} degrees`);
            const foot = document.createElement('span');
            foot.className = 'orbit-sum';
            col.append(head, inCanvas, outCanvas, foot);
            grid.append(col);
            cols.push({ inCanvas, outCanvas, foot, col });
        }

        // kernel editor
        const editor = document.createElement('div');
        editor.className = 'orbit-editor';
        const kWrap = document.createElement('div');
        kWrap.className = 'orbit-kernel';
        kWrap.setAttribute('role', 'group');
        kWrap.setAttribute('aria-label', 'Kernel K, 3 by 3');
        const inputs = [];
        for (let i = 0; i < 3; i++) for (let j = 0; j < 3; j++) {
            const inp = document.createElement('input');
            inp.type = 'number'; inp.min = -9; inp.max = 9; inp.step = 1;
            inp.setAttribute('aria-label', `Kernel entry, row ${i + 1}, column ${j + 1}`);
            inp.addEventListener('input', () => {
                const v = Number(inp.value);
                if (!Number.isFinite(v)) return;
                state.K[i][j] = Math.max(-9, Math.min(9, v));
                state.preset = null;
                update(false);
            });
            inputs.push({ inp, i, j });
            kWrap.append(inp);
        }
        const kLabel = document.createElement('div');
        kLabel.className = 'orbit-kernel-label control-label';
        kLabel.textContent = 'Kernel K (edit any entry)';
        const presetRow = document.createElement('div');
        presetRow.className = 'control-row';
        presetRow.setAttribute('role', 'group');
        presetRow.setAttribute('aria-label', 'Kernel presets');
        const presetButtons = {};
        for (const [key, p] of Object.entries(PRESETS)) {
            const b = document.createElement('button');
            b.type = 'button'; b.className = 'control-button'; b.textContent = p.label;
            b.addEventListener('click', () => { state.K = p.k.map(r => r.slice()); state.preset = key; update(true); });
            presetButtons[key] = b;
            presetRow.append(b);
        }
        const kSide = document.createElement('div');
        kSide.append(kLabel, kWrap);
        const pSide = document.createElement('div');
        const hint = document.createElement('p');
        hint.className = 'orbit-hint';
        pSide.append(presetRow, hint);
        editor.append(kSide, pSide);
        root.append(editor);

        const status = document.createElement('p');
        status.className = 'orbit-status';
        status.setAttribute('aria-live', 'polite');
        root.append(status);

        function hexToRgb(h) {
            const m = /^#?([0-9a-f]{6})$/i.exec(h.trim());
            if (!m) return [185, 28, 28];
            const n = parseInt(m[1], 16);
            return [(n >> 16) & 255, (n >> 8) & 255, n & 255];
        }
        function draw(canvas, img, kind, vmax, mismatch) {
            const ctx = canvas.getContext('2d');
            const s = canvas.width / N;
            ctx.clearRect(0, 0, canvas.width, canvas.height);
            for (let r = 0; r < N; r++) for (let c = 0; c < N; c++) {
                const v = img[r][c];
                let rgb;
                if (kind === 'input') { const g = Math.round(255 * (1 - v)); rgb = [g, g, g]; }
                else {                                  // white to dark blue, like matplotlib's Blues
                    const t = vmax > 0 ? Math.min(v / vmax, 1) : 0;
                    rgb = [Math.round(247 - t * (247 - 8)), Math.round(251 - t * (251 - 48)), Math.round(255 - t * (255 - 107))];
                }
                ctx.fillStyle = `rgb(${rgb[0]},${rgb[1]},${rgb[2]})`;
                ctx.fillRect(c * s, r * s, s, s);
            }
            if (mismatch) {
                const [R, G, B] = hexToRgb(css().getPropertyValue('--color-error') || '#b91c1c');
                ctx.strokeStyle = `rgb(${R},${G},${B})`;
                ctx.lineWidth = 3;
                for (let r = 0; r < N; r++) for (let c = 0; c < N; c++) {
                    if (mismatch[r][c]) ctx.strokeRect(c * s + 1.5, r * s + 1.5, s - 3, s - 3);
                }
            }
        }

        function update(syncInputs) {
            if (syncInputs) for (const { inp, i, j } of inputs) inp.value = state.K[i][j];
            for (const [key, b] of Object.entries(presetButtons)) b.setAttribute('aria-pressed', String(key === state.preset));

            const K = state.K;
            const symmetric = rotK(K, 1).every((row, i) => row.every((v, j) => close(v, K[i][j])));
            hint.textContent = symmetric
                ? 'This kernel looks the same after a 90° turn.'
                : 'This kernel changes under a 90° turn.';

            const feats = [], expected = [], diffs = [];
            const base = layer(F, K);
            for (let k = 0; k < 4; k++) {
                feats.push(layer(rotK(F, k), K));
                expected.push(rotK(base, k));
            }
            const vmax = Math.max(1e-9, ...feats.flat(2));
            let broken = [];
            for (let k = 0; k < 4; k++) {
                const mism = feats[k].map((row, r) => row.map((v, c) => !close(v, expected[k][r][c])));
                const count = mism.flat().filter(Boolean).length;
                diffs.push(count);
                if (count) broken.push(`${90 * k}°`);
                draw(cols[k].inCanvas, rotK(F, k), 'input');
                draw(cols[k].outCanvas, feats[k], 'feature', vmax, count ? mism : null);
                cols[k].foot.textContent = `sum = ${fmt(sum(feats[k]))}`;
                cols[k].outCanvas.setAttribute('aria-label',
                    `Feature map for the ${90 * k} degree input, sum ${fmt(sum(feats[k]))}` +
                    (count ? `, ${count} pixels differ from the turned first map` : ''));
                cols[k].col.classList.toggle('is-broken', count > 0);
            }
            const sums = feats.map(sum);
            const invariant = sums.every(s => close(s, sums[0]));
            const equivariant = broken.length === 0;
            let text;
            if (equivariant && invariant) {
                text = `Equivariant: every feature map is the first one turned by the same angle. ` +
                       `Invariant readout: the sum is ${fmt(sums[0])} in every column.`;
            } else if (!equivariant && invariant) {
                text = `Not equivariant: the ${broken.join(', ')} ${broken.length > 1 ? 'columns differ' : 'column differs'} ` +
                       `from the turned first map (red pixels). Yet the sum is still ${fmt(sums[0])} everywhere, ` +
                       `so an invariant readout alone cannot tell you the layer broke.`;
            } else if (!equivariant) {
                text = `Not equivariant: the ${broken.join(', ')} ${broken.length > 1 ? 'columns differ' : 'column differs'} ` +
                       `from the turned first map (red pixels), and the sums disagree (${sums.map(fmt).join(', ')}).`;
            } else {
                text = `Equivariant, but the sums differ (${sums.map(fmt).join(', ')}).`;
            }
            status.textContent = text;
        }

        // Redraw when the site theme changes, so the red outline follows the theme's error colour.
        new MutationObserver(() => update(false)).observe(document.documentElement, { attributes: true, attributeFilter: ['class'] });

        if (figure) {
            const img = figure.querySelector('img');
            if (img) img.hidden = true;
            figure.querySelectorAll('[data-static-only]').forEach(el => { el.hidden = true; });
            figure.querySelectorAll('[data-js-only]').forEach(el => { el.hidden = false; });
        }
        root.hidden = false;
        update(true);
    }

    function start() { document.querySelectorAll('[data-orbit-widget]').forEach(init); }
    if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', start);
    else start();
})();
