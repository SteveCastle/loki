import type { VttCue } from 'main/parse-vtt';

// Match the speech indexer's WebVTT and SubRip clocks, including short
// MM:SS clocks, optional hours and comma or dot fractional seconds.
const clock = /^(?:(\d{1,3}):)?([0-5]?\d):([0-5]\d)(?:[.,](\d{1,3}))?(?=\s|$)/;

export function convertVTTTimestampToSeconds(timestamp: string) {
  const match = clock.exec(timestamp.trim());
  if (!match) return NaN;
  const [, hours = '0', minutes, seconds, fraction = ''] = match;
  return (
    Number(hours) * 3600 +
    Number(minutes) * 60 +
    Number(seconds) +
    Number(fraction.padEnd(3, '0')) / 1000
  );
}

export function hasTiming(cue: VttCue) {
  return (
    convertVTTTimestampToSeconds(cue.endTime) >
    convertVTTTimestampToSeconds(cue.startTime)
  );
}

const entities: Record<string, string> = {
  amp: '&',
  lt: '<',
  gt: '>',
  quot: '"',
  apos: "'",
  nbsp: ' ',
  lrm: '\u200e',
  rlm: '\u200f',
};

function plainText(text: string) {
  return text
    .replace(
      /<\/?(?:b|i|u|c|v|lang|ruby|rt|font)(?:[.\s][^>]*)?>|<[\d:.,]+>/gi,
      ''
    )
    .replace(
      /&(amp|lt|gt|quot|apos|nbsp|lrm|rlm|#\d+|#x[\da-fA-F]+);/g,
      (raw, name: string) => {
        if (name[0] !== '#') return entities[name];
        const n = Number(name[1] === 'x' ? '0' + name.slice(1) : name.slice(1));
        return n > 0 && n <= 0x10ffff ? String.fromCodePoint(n) : raw;
      }
    )
    .replace(/\s+/g, ' ')
    .trim();
}

// Only parse text for read-only display. The VTT editor keeps the original
// file's cue order and indices, including empty cues it has just inserted.
export function parseTimedTranscript(text: string): VttCue[] {
  const cues: VttCue[] = [];
  let cue: VttCue | undefined;
  let skip = false;
  for (const raw of text.split(/\r\n?|\n/)) {
    const line = raw.trim();
    if (!line) {
      skip = false;
      cue = undefined;
      continue;
    }
    if (skip) continue;
    if (!cue && /^(?:NOTE(?:\s|$)|STYLE$|REGION$)/.test(line)) {
      skip = true;
      continue;
    }
    if (line.includes('-->')) {
      const [start, end] = line.split('-->');
      const startTime = start.trim();
      const endTime = end.trim().split(/\s+/)[0];
      cue = { startTime, endTime, text: '' };
      if (!/\s/.test(startTime) && hasTiming(cue)) cues.push(cue);
      else cue = undefined;
    } else if (cue) {
      cue.text += ' ' + line;
    }
  }
  for (const c of cues) c.text = plainText(c.text);
  return cues
    .filter((c) => c.text)
    .sort(
      (a, b) =>
        convertVTTTimestampToSeconds(a.startTime) -
        convertVTTTimestampToSeconds(b.startTime)
    );
}
