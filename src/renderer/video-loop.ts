/**
 * Whether a video went from its end back to its start between two time
 * updates, which is how a loop shows: the element fires no event for one.
 * A second of slack on each side covers the gap between updates.
 */
export function loopedBack(
  prevTime: number,
  currentTime: number,
  duration: number
): boolean {
  // In a video under two seconds both windows overlap, so the time also has
  // to have gone backwards: every update would count otherwise.
  return (
    duration > 0 &&
    currentTime < prevTime &&
    prevTime > duration - 1 &&
    currentTime < 1
  );
}
