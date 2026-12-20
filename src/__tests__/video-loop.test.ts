import { loopedBack } from '../renderer/video-loop';

// Autoplay counts a video's loops from its time updates, about four a second.

// The times a video reports while it plays `passes` times through.
function updates(duration: number, passes: number, step = 0.25): number[] {
  const times: number[] = [];
  for (let t = 0; t < duration * passes; t += step) times.push(t % duration);
  return times;
}

function loopsCounted(duration: number, passes: number): number {
  let prev = 0;
  let count = 0;
  updates(duration, passes).forEach((time) => {
    if (loopedBack(prev, time, duration)) count += 1;
    prev = time;
  });
  return count;
}

it('counts each return to the start of a long video', () => {
  expect(loopsCounted(30, 4)).toBe(3);
});

it('counts a video under two seconds once for each loop', () => {
  expect(loopsCounted(1.6, 5)).toBe(4);
});

it('counts a video under a second once for each loop', () => {
  expect(loopsCounted(0.6, 10)).toBe(9);
});

it('does not count the first update of a short video', () => {
  expect(loopedBack(0, 0.25, 0.8)).toBe(false);
});

it('does not count a video whose length is not known', () => {
  expect(loopedBack(9.9, 0.1, NaN)).toBe(false);
});
