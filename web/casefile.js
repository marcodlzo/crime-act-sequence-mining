"use strict";

/**
 * The case file: a tray with one card for each step of the decision, the first step in front.
 * The card that is chosen stands up, and its neighbours lean away from it.
 *
 * Adapted from the "Riffle" figure of Hairline by Lucas Marques (MIT, see vendor/hairline-LICENSE.txt),
 * which also provides the drawing engine in vendor/hairline.js.
 */
const CaseFile = (() => {
  const { Cam, clamp, facing, fillet, fit, hull, open, poly, proj, rad, ringAt, rrect, run, seg,
          tdone, tset, tval, tween, disposer, mk, pointer, reflect, register } = HL;

  const MAX_CARDS = 26;
  const W = 84, H = 54, TAB_W = 22, TAB_H = 7, TABS = [6, 31, 56], THICK = 1.4;
  const REST = -12, BACK = -24, FORWARD = 20, STAGGER = 30;
  const X0 = -5, X1 = W + 5, WALL = 20, CORNER = 6, RIM = 2.4;

  const leftToRight = (points) => (points[0][0] <= points[points.length - 1][0] ? points : points.slice().reverse());

  /** The tray never moves: `far` is painted before the cards and `near` after them. */
  function tray(P, front, outer, inner, y1) {
    const far = [
      [poly(hull(ringAt(P, outer, 0).concat(ringAt(P, outer, WALL)))), "sil"],
      [poly(ringAt(P, inner, WALL)), "nf"],
      [open(ringAt(P, run(inner, (q) => !front(q)), 2.5)), "nf lo"],
    ];
    const rim = leftToRight(ringAt(P, run(inner, front), WALL));
    const top = leftToRight(ringAt(P, run(outer, front), WALL)), foot = leftToRight(ringAt(P, run(outer, front), 0));
    const middle = (X0 + X1) / 2, onFront = (ring) => ring.map((q) => P(q.u, y1, q.v));
    const near = [
      [poly([...rim, top[top.length - 1], ...foot.slice().reverse(), top[0]]), "fo"],
      [open(top), "nf lo"],
      [open(rim), "nf"],
      [open([top[0], ...foot, top[top.length - 1]]), "nf sil"],
      [poly(onFront(rrect(middle - 11, 6.5, middle + 11, 12.5, 3, 5))), "nf"],
    ];
    return { far, near };
  }

  /** `steps` is how many steps the decision has. `onPick(step)` is called with -1 when the pointer leaves.
      `choose(step)` opens the tray at one card, and `raise(steps)` lifts several, one after another. */
  function mount(stage, steps, onPick) {
    const N = Math.min(steps, MAX_CARDS);
    const gap = N > 1 ? clamp(92 / (N - 1), 3.4, 20) : 0;
    const lift = N > 12 ? 24 : 16;
    const Y0 = -9, Y1 = (N - 1) * gap + 9;
    const bag = disposer();

    HL.inject(document);
    stage.setAttribute("data-hairline", "casefile");
    const svg = mk("svg", { viewBox: "0 0 400 320", "aria-hidden": "true" }, stage);

    // As large as the frame allows with a card lifted, whatever the number of cards.
    const corners = [[X0, Y0, 0], [X1, Y1, -8], [X1, Y0, 0], [X0, Y1, 0], [X0, Y0, H + TAB_H], [X1, Y0, H + TAB_H + lift], [X0, Y0, H + TAB_H + lift]];
    const flat = corners.map((point) => proj(Cam(45, 0.5, 1))(...point));
    const span = (axis) => Math.max(...flat.map((p) => p[axis])) - Math.min(...flat.map((p) => p[axis]));
    const C = Cam(45, 0.5, Math.min(340 / span(0), 290 / span(1)));
    fit(C, corners, 200, 160);
    const P = proj(C), front = facing(C);
    const outer = rrect(X0, Y0, X1, Y1, CORNER, 6), inner = rrect(X0 + RIM, Y0 + RIM, X1 - RIM, Y1 - RIM, CORNER - RIM, 6);
    const paths = tray(P, front, outer, inner, Y1);

    const g = mk("g", {}, svg);
    reflect(svg, g, P, front, outer, 0, 14);
    for (const [d, cls] of paths.far) mk("path", { d, class: cls }, g);
    const cards = Array.from({ length: N }, (_, i) => {
      const tab = TABS[(N - 1 - i) % 3];
      const shape = fillet(
        [[0, 0], [W, 0], [W, H], [tab + TAB_W, H], [tab + TAB_W, H + TAB_H], [tab, H + TAB_H], [tab, H], [0, H]],
        [1, 1, 3.2, 1.8, 2.4, 2.4, 1.8, 3.2]);
      const group = mk("g", {}, g);
      return { shape, back: mk("path", { class: "lo" }, group), face: mk("path", { class: "sil" }, group),
               lines: mk("path", { class: "nf lo" }, group), angle: tween(REST), z: tween(0), drawn: "" };
    });
    for (const [d, cls] of paths.near) mk("path", { d, class: cls }, g);

    function draw(card, i, angle, z) {
      const key = `${angle.toFixed(2)} ${z.toFixed(2)}`;
      if (key === card.drawn) return;
      card.drawn = key;
      const s = Math.sin(rad(angle)), c = Math.cos(rad(angle)), y = i * gap;
      const on = (u, v) => P(u, y + v * s, v * c + z);
      const behind = (u, v) => P(u, y + v * s - THICK * c, v * c + THICK * s + z);
      card.back.setAttribute("d", poly(card.shape.map((p) => behind(p[0], p[1]))));
      card.face.setAttribute("d", poly(card.shape.map((p) => on(p[0], p[1]))));
      card.lines.setAttribute("d", [H - 11, H - 18, H - 25, H - 32].map((v, k) => seg(on(6, v), on(k === 3 ? W - 34 : W - 6, v))).join(""));
    }

    const loop = register(stage, (_dt, now) => {
      let moving = false;
      cards.forEach((card, i) => {
        draw(card, i, tval(card.angle, now), tval(card.z, now));
        if (!tdone(card.angle, now) || !tdone(card.z, now)) moving = true;
      });
      return moving;
    });
    bag.add(loop.unregister);

    // Hit areas are strips along the resting top edges, so a card that moves away cannot drop the choice.
    const restTop = (i) => P(W / 2, i * gap + H * Math.sin(rad(REST)), H * Math.cos(rad(REST)));
    const first = restTop(0), step = N > 1 ? [restTop(1)[0] - first[0], restTop(1)[1] - first[1]] : [-1, 1];
    const origin = P(0, 0, 0), unit = P(1, 0, 0), along = [unit[0] - origin[0], unit[1] - origin[1]];
    const det = step[0] * along[1] - step[1] * along[0];
    function hit([x, y]) {
      const qx = x - first[0], qy = y - first[1];
      const s = (qx * along[1] - qy * along[0]) / det, r = (step[0] * qy - step[1] * qx) / det;
      const slack = 14 / (gap || 14);
      if (Math.abs(r) > W / 2 + 6 || s < -slack || s > N - 1 + slack * 2) return -1;
      return clamp(Math.round(s), 0, N - 1);
    }

    const cardOf = (stepIndex) => N - 1 - Math.floor((stepIndex * N) / steps);
    const stepOf = (card) => Math.ceil(((N - 1 - card) * steps) / N);
    const resting = N - 1; // With nothing chosen, the first step is the bright one.
    let chosen = null;
    function choose(card) {
      if (card === chosen) return;
      const now = performance.now(), from = card >= 0 ? card : Math.max(chosen ?? 0, 0);
      chosen = card;
      cards.forEach((c, i) => {
        const delay = Math.min(Math.abs(i - from), 8) * STAGGER;
        tset(c.angle, card < 0 ? REST : i < card ? BACK : i > card ? FORWARD : 0, now, delay);
        tset(c.z, card === i ? lift : 0, now, delay);
        c.face.classList.toggle("hi", i === (card < 0 ? resting : card));
      });
      loop.wake();
    }
    function raise(stepIndexes) {
      const now = performance.now(), raised = stepIndexes.map(cardOf);
      chosen = null;
      cards.forEach((c, i) => {
        const turn = raised.indexOf(i);
        tset(c.angle, REST, now, 0);
        tset(c.z, turn < 0 ? 0 : lift, now, Math.max(turn, 0) * 200);
        c.face.classList.toggle("hi", turn >= 0);
      });
      loop.wake();
    }
    choose(-1);

    bag.add(pointer(stage, {
      move: (point) => { const card = hit(point); choose(card); onPick(card < 0 ? -1 : stepOf(card), false); },
      down: (point) => { const card = hit(point); choose(card); onPick(card < 0 ? -1 : stepOf(card), true); },
      leave: () => { choose(-1); onPick(-1, false); },
    }));
    bag.add(() => svg.remove());
    return { choose: (stepIndex) => choose(stepIndex < 0 ? -1 : cardOf(stepIndex)), raise, destroy: bag.dispose };
  }

  return { mount };
})();
