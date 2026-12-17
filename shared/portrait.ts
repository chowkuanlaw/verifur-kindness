// Simple illustrated portraits for the fictional demo pets (no real photos are used).
export function portraitSvg(species: string, colour: string, size = 160): string {
  const dark = "#3a2e2a";
  const ear = species === "cat"
    ? `<path d="M38 52 L50 18 L70 44 Z" fill="${colour}" stroke="${dark}" stroke-width="3"/><path d="M122 52 L110 18 L90 44 Z" fill="${colour}" stroke="${dark}" stroke-width="3"/>`
    : `<ellipse cx="40" cy="62" rx="16" ry="30" fill="${colour}" stroke="${dark}" stroke-width="3" transform="rotate(18 40 62)"/><ellipse cx="120" cy="62" rx="16" ry="30" fill="${colour}" stroke="${dark}" stroke-width="3" transform="rotate(-18 120 62)"/>`;
  const muzzle = species === "cat"
    ? `<path d="M74 98 L86 98 L80 105 Z" fill="#e58a9a"/><path d="M80 105 Q72 114 66 110 M80 105 Q88 114 94 110" stroke="${dark}" stroke-width="2.5" fill="none"/>
       <path d="M58 100 L36 96 M58 105 L36 108 M102 100 L124 96 M102 105 L124 108" stroke="${dark}" stroke-width="2"/>`
    : `<ellipse cx="80" cy="106" rx="24" ry="17" fill="#f7efe4" stroke="${dark}" stroke-width="2.5"/><ellipse cx="80" cy="99" rx="9" ry="6" fill="${dark}"/>
       <path d="M80 105 Q72 116 66 112 M80 105 Q88 116 94 112" stroke="${dark}" stroke-width="2.5" fill="none"/>`;
  return `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 160 160" width="${size}" height="${size}" role="img" aria-label="${species} illustration">
  <circle cx="80" cy="80" r="78" fill="#fdf3e4"/>${ear}
  <ellipse cx="80" cy="86" rx="48" ry="44" fill="${colour}" stroke="${dark}" stroke-width="3"/>
  <circle cx="62" cy="78" r="6" fill="${dark}"/><circle cx="98" cy="78" r="6" fill="${dark}"/>
  <circle cx="64" cy="76" r="2" fill="#fff"/><circle cx="100" cy="76" r="2" fill="#fff"/>${muzzle}</svg>`;
}
