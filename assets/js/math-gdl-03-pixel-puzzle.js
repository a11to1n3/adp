// Interactive version of Fig. 1 in blog/math-gdl-03-spaces.html.
// Move the F and watch its pixel distance to the original grow past an E, a P, an L and a blank image;
// switch to "best match over shifts" (the orbit distance of Proposition 3) and the moved F drops to 0.
// Glyph data: assets/data/math-gdl-03-glyphs.js (generated, identical to the notebook's images).
(function () {
    'use strict';

    const N = 32;
    const LIMIT = 8;

    function init(root) {
        const data = window.GDL_GLYPHS;
        if (!data || !data.F) return;
        const figure = root.closest('figure');

        const F = Float64Array.from(data.F);
        const others = [
            { key: 'E', label: 'E', img: Float64Array.from(data.E) },
            { key: 'P', label: 'P', img: Float64Array.from(data.P) },
            { key: 'L', label: 'L', img: Float64Array.from(data.L) },
            { key: 'blank', label: 'blank', img: new Float64Array(N * N) },
        ];
        const state = { dx: 3, dy: 0, mode: 'pixel' };

        // ---------- math ----------
        function roll(a, dy, dx) {             // same convention as np.roll(a, (dy, dx), axis=(0, 1))
            const out = new Float64Array(N * N);
            for (let r = 0; r < N; r++) {
                const sr = ((r - dy) % N + N) % N;
                for (let c = 0; c < N; c++) out[r * N + c] = a[sr * N + (((c - dx) % N + N) % N)];
            }
            return out;
        }
        function l2(a, b) {
            let s = 0;
            for (let i = 0; i < a.length; i++) { const d = a[i] - b[i]; s += d * d; }
            return Math.sqrt(s);
        }
        const normSq = a => a.reduce((s, v) => s + v * v, 0);
        const F2 = normSq(F);
        function orbitDistance(y) {             // min over all 1,024 cyclic shifts g of ||F - g.y||
            let best = -Infinity;
            for (let sy = 0; sy < N; sy++) {
                for (let sx = 0; sx < N; sx++) {
                    let corr = 0;
                    for (let r = 0; r < N; r++) {
                        const yr = ((r - sy) % N + N) % N;
                        for (let c = 0; c < N; c++) {
                            const f = F[r * N + c];
                            if (f !== 0) corr += f * y[yr * N + (((c - sx) % N + N) % N)];
                        }
                    }
                    if (corr > best) best = corr;
                }
            }
            return Math.sqrt(Math.max(F2 + normSq(y) - 2 * best, 0));
        }
        const orbitCache = new Map();
        function distance(item) {
            if (state.mode === 'pixel') return l2(F, item.img);
            if (item.key === 'moved') return 0;   // a shifted copy is in the orbit: the best shift undoes it
            if (!orbitCache.has(item.key)) orbitCache.set(item.key, orbitDistance(item.img));
            return orbitCache.get(item.key);
        }

        // ---------- DOM ----------
        root.innerHTML = '';
        const strip = document.createElement('div');
        strip.className = 'pixel-puzzle-strip';
        root.append(strip);

        function makeTile(label, extraClass) {
            const tile = document.createElement('div');
            tile.className = 'pixel-tile' + (extraClass ? ' ' + extraClass : '');
            const name = document.createElement('span');
            name.className = 'pixel-name';
            name.textContent = label;
            const canvas = document.createElement('canvas');
            canvas.width = N; canvas.height = N;
            canvas.setAttribute('role', 'img');
            const dist = document.createElement('span');
            dist.className = 'pixel-dist';
            tile.append(name, canvas, dist);
            strip.append(tile);
            return { tile, canvas, dist, name };
        }
        function paint(canvas, img) {
            const ctx = canvas.getContext('2d');
            const im = ctx.createImageData(N, N);
            for (let i = 0; i < N * N; i++) {
                const g = Math.round(255 * (1 - Math.min(Math.max(img[i], 0), 1)));
                im.data[4 * i] = im.data[4 * i + 1] = im.data[4 * i + 2] = g;
                im.data[4 * i + 3] = 255;
            }
            ctx.putImageData(im, 0, 0);
        }

        const original = makeTile('original', 'is-original');
        paint(original.canvas, F);
        original.canvas.setAttribute('aria-label', 'The original letter F');
        original.dist.textContent = ' ';
        for (const o of others) {
            o.view = makeTile(o.label);
            paint(o.view.canvas, o.img);
        }
        const moved = { key: 'moved', label: 'moved F', img: roll(F, state.dy, state.dx) };
        moved.view = makeTile('moved F', 'is-moved');
        moved.view.canvas.tabIndex = -1;
        const items = [...others, moved];

        // controls
        const controls = document.createElement('div');
        controls.className = 'pixel-puzzle-controls';
        function slider(id, text, value) {
            const wrap = document.createElement('div');
            const label = document.createElement('label');
            label.className = 'control-label';
            label.htmlFor = id;
            const out = document.createElement('span');
            out.className = 'control-value';
            label.append(text, out);
            const input = document.createElement('input');
            input.type = 'range'; input.id = id; input.min = -LIMIT; input.max = LIMIT; input.step = 1;
            input.value = value;
            wrap.append(label, input);
            controls.append(wrap);
            return { input, out };
        }
        const sx = slider('pixel-puzzle-dx', 'Move the F right by', state.dx);
        const sy = slider('pixel-puzzle-dy', 'Move the F down by', state.dy);

        const modes = document.createElement('div');
        modes.className = 'control-row pixel-puzzle-modes';
        modes.setAttribute('role', 'group');
        modes.setAttribute('aria-label', 'Distance');
        const modeButtons = {};
        for (const [mode, text] of [['pixel', 'Pixel distance'], ['orbit', 'Best match over shifts']]) {
            const b = document.createElement('button');
            b.type = 'button';
            b.className = 'control-button';
            b.textContent = text;
            b.addEventListener('click', () => { state.mode = mode; update(); });
            modeButtons[mode] = b;
            modes.append(b);
        }
        root.append(controls, modes);

        const status = document.createElement('p');
        status.className = 'pixel-puzzle-status';
        status.setAttribute('aria-live', 'polite');
        root.append(status);

        // ---------- update ----------
        function px(n) { return n === 1 || n === -1 ? `${n} pixel` : `${n} pixels`; }
        const ordinal = n => n + (n === 1 ? 'st' : n === 2 ? 'nd' : n === 3 ? 'rd' : 'th');

        function update() {
            moved.img = roll(F, state.dy, state.dx);
            paint(moved.view.canvas, moved.img);
            sx.input.value = state.dx; sy.input.value = state.dy;
            sx.out.textContent = px(state.dx);
            sy.out.textContent = px(state.dy);
            for (const [m, b] of Object.entries(modeButtons)) b.setAttribute('aria-pressed', String(m === state.mode));

            // FLIP: remember where tiles were, reorder, then animate from the old spot.
            const before = new Map(items.map(it => [it, it.view.tile.getBoundingClientRect()]));
            for (const it of items) it.d = distance(it);
            const sorted = [...items].sort((a, b) => a.d - b.d || (a === moved) - (b === moved));
            for (const it of sorted) {
                strip.append(it.view.tile);
                it.view.dist.textContent = it.d.toFixed(2);
                it.view.canvas.setAttribute('aria-label', `${it.label}, distance ${it.d.toFixed(2)}`);
            }
            const reduce = window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches;
            if (!reduce) {
                for (const it of sorted) {
                    const a = before.get(it), b = it.view.tile.getBoundingClientRect();
                    const ddx = a.left - b.left, ddy = a.top - b.top;
                    if (ddx || ddy) {
                        it.view.tile.animate([{ transform: `translate(${ddx}px, ${ddy}px)` }, { transform: 'none' }],
                                             { duration: 260, easing: 'ease-out' });
                    }
                }
            }

            const rank = sorted.indexOf(moved) + 1;
            const total = sorted.length;
            const d = moved.d.toFixed(2);
            if (state.dx === 0 && state.dy === 0) {
                status.textContent = 'Unmoved, the F is at distance 0 from itself. Drag it, or use the sliders.';
            } else if (state.mode === 'pixel') {
                status.textContent = rank === total
                    ? `Pixel distance: the moved F is ${d} from the original, farther than every other image, including a blank one.`
                    : `Pixel distance: the moved F is ${d} from the original, ${ordinal(rank)} closest of ${total}.`;
            } else {
                status.textContent = 'Best match over shifts: the moved F is at distance 0, because some shift undoes the move. ' +
                    `The E is still ${others[0].d.toFixed(2)} away, since no shift turns an E into an F.`;
            }
        }

        sx.input.addEventListener('input', () => { state.dx = Number(sx.input.value); update(); });
        sy.input.addEventListener('input', () => { state.dy = Number(sy.input.value); update(); });

        // Drag the moved F directly.
        let drag = null;
        const c = moved.view.canvas;
        c.addEventListener('pointerdown', e => {
            drag = { x: e.clientX, y: e.clientY, dx: state.dx, dy: state.dy, cell: c.getBoundingClientRect().width / N };
            c.setPointerCapture(e.pointerId);
            moved.view.tile.classList.add('is-dragging');
        });
        c.addEventListener('pointermove', e => {
            if (!drag) return;
            const clamp = v => Math.max(-LIMIT, Math.min(LIMIT, v));
            const ndx = clamp(drag.dx + Math.round((e.clientX - drag.x) / drag.cell));
            const ndy = clamp(drag.dy + Math.round((e.clientY - drag.y) / drag.cell));
            if (ndx !== state.dx || ndy !== state.dy) { state.dx = ndx; state.dy = ndy; update(); }
        });
        const end = () => { drag = null; moved.view.tile.classList.remove('is-dragging'); };
        c.addEventListener('pointerup', end);
        c.addEventListener('pointercancel', end);

        // Swap the static image for the widget only once everything is built.
        if (figure) {
            const img = figure.querySelector('img');
            if (img) img.hidden = true;
            figure.querySelectorAll('[data-static-only]').forEach(el => { el.hidden = true; });
            figure.querySelectorAll('[data-js-only]').forEach(el => { el.hidden = false; });
        }
        root.hidden = false;
        update();
    }

    function start() { document.querySelectorAll('[data-pixel-puzzle]').forEach(init); }
    if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', start);
    else start();
})();
