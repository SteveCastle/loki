import {
  allTracks,
  generationRequest,
  planGeneration,
  videoJobs,
} from '../renderer/components/controls/index-plan';
import { SIGLIP } from '../renderer/query/moments';

const options = { model: SIGLIP, fps: 1, window: 4 };
const targets = {
  visual: 'a.jpg\nb.mp4',
  images: 'a.jpg',
  videos: 'b.mp4',
  metadata: 'a.jpg\nb.mp4',
};

it.each(Array.from({ length: 15 }, (_, i) => i + 1))(
  'indexes the photo and exactly the requested video tracks for combination %i',
  (bits) => {
    const video = {
      midpoint: !!(bits & 1),
      frames: !!(bits & 2),
      motion: !!(bits & 4),
      speech: !!(bits & 8),
    };
    const jobs = planGeneration({
      index: true,
      video,
      options,
      ops: [],
      language: '',
      generate: true,
      overwrite: false,
      target: (kind) => targets[kind],
    });
    const seen: string[] = [];
    for (const job of jobs) {
      const mode = job.arguments
        .find((arg) => arg.startsWith('--mode='))
        ?.slice(7);
      if (job.command === 'embed' || mode === 'everything') {
        expect(job.input).toContain('a.jpg');
        seen.push('photo');
        if (job.input.includes('b.mp4')) seen.push('midpoint');
      } else expect(job.input).toBe('b.mp4');
      if (mode) {
        const speech = ['everything', 'all', 'transcript'].includes(mode);
        if (speech) seen.push('speech');
        if (mode !== 'motion' && mode !== 'transcript') seen.push('frames');
        if (mode !== 'frames' && mode !== 'transcript') seen.push('motion');
        expect(job.arguments.includes('--generate-missing')).toBe(speech);
      }
    }
    const expected = [
      'photo',
      ...Object.entries(video)
        .filter(([, on]) => on)
        .map(([key]) => key),
    ];
    expect(seen.sort()).toEqual(expected.sort());
  }
);

it('only clears time-based tracks, never photos or midpoint embeddings', () => {
  const jobs = videoJobs(allTracks, targets.videos, options, { clear: true });
  expect(jobs).toHaveLength(1);
  expect(jobs[0].arguments).toContain('--mode=all');
  expect(jobs[0].arguments).toContain('--clear');
  expect(jobs[0].arguments).not.toContain('--generate-missing');
  expect(
    videoJobs(
      { ...allTracks, frames: false, motion: false, speech: false },
      targets.videos,
      options,
      { clear: true }
    )
  ).toEqual([]);
  expect(() => generationRequest([])).toThrow('No matching files');
});
