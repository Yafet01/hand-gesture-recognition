// Small animated drawings of each sign for the Signs list. Each one loops from an open hand into the sign.
// The poses are CSS animations in style.css (.hand-*); with reduced motion the hand just shows the sign.

const KINDS = { Open: "open", Close: "close", OK: "ok", Point: "point", Rest: "rest", "Thumbs up": "up", "Thumbs down": "down", Victory: "victory", "I love you": "love" };

// one finger: a capsule whose base sits behind the palm, so shrinking it from the base reads as curling
const finger = (cls, x, y, h) => `<rect class="f ${cls}" x="${x}" y="${y}" width="5" height="${h}" rx="2.5"/>`;

/** SVG markup for a sign. "Point:Clockwise" and other motions add a moving fingertip; signs you made get a plain hand. */
export function handIcon(sign) {
  if (sign.includes("+")) return `<span class="hands">${sign.split("+").map(handIcon).join("")}</span>`;
  const [base, motion] = sign.split(":");
  const kind = KINDS[base] ?? "custom";
  const orbit = kind === "point" && motion && motion !== "Stop"
    ? `<g class="orbit orbit-${motion.toLowerCase().replace(/\s+/g, "-")}"><circle class="tip" cx="14" cy="4" r="2"/></g>`
    : "";
  return `<svg class="hand hand-${kind}" viewBox="0 0 48 48" width="40" height="40" aria-hidden="true" focusable="false">
  <g class="h">
    ${finger("index", 11.5, 9, 18)}${finger("middle", 17.5, 6, 21)}${finger("ring", 23.5, 8, 19)}${finger("pinky", 29.5, 13, 14)}
    <rect class="palm" x="11" y="23" width="24" height="19" rx="7"/>
    <g transform="rotate(-40 12 36)">${finger("thumb", 9.5, 22, 14)}</g>
    ${kind === "ok" ? '<circle class="loop" cx="14" cy="20" r="4.5"/>' : ""}${orbit}
  </g>
</svg>`;
}
