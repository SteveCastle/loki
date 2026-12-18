/**
 * A key press the way shortcuts are stored: the key, then +alt, +control and
 * +shift in that order ("c+control"). Null for a modifier on its own.
 */
export function keyCombo(e: KeyboardEvent): string | null {
  // e.code for digits: Shift and other keyboard layouts change e.key.
  const main = e.code.startsWith('Digit')
    ? e.code.slice(5)
    : e.key.toLowerCase();
  if (['shift', 'control', 'alt', 'meta'].includes(main)) return null;
  const keys = [main === 'space' ? ' ' : main];
  if (e.altKey) keys.push('alt');
  if (e.ctrlKey || e.metaKey) keys.push('control'); // Ctrl and Cmd
  if (e.shiftKey) keys.push('shift');
  return keys.join('+');
}
