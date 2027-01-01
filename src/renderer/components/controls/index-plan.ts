import {
  readIndexOptions,
  SIGLIP,
  type IndexOptions,
  type MomentScope,
} from '../../query/moments';

export type VideoTracks = {
  midpoint: boolean;
  frames: boolean;
  motion: boolean;
  speech: boolean;
};

export const allTracks: VideoTracks = {
  midpoint: true,
  frames: true,
  motion: true,
  speech: true,
};

export const TRACKS_KEY = 'loki.contextPalette.videoTracks';

export function savedTracks(): VideoTracks {
  try {
    const saved = JSON.parse(localStorage.getItem(TRACKS_KEY) ?? 'null');
    if (
      saved &&
      Object.keys(allTracks).every((key) => typeof saved[key] === 'boolean') &&
      Object.keys(allTracks).some((key) => saved[key])
    )
      return saved;
  } catch {
    // Preferences are optional.
  }
  return allTracks;
}

export type TargetKind = 'metadata' | 'visual' | 'images' | 'videos';

export type GenerationJob = {
  command: string;
  arguments: string[];
  input: string;
  fields?: Record<string, string>;
  id?: string;
  dependencies?: string[];
  final?: 'keep';
};

type Plan = {
  ops: string[];
  index: boolean;
  video?: VideoTracks;
  options?: IndexOptions;
  generate: boolean;
  overwrite: boolean;
  language: string;
  // Resolve only requested targets. A filtered view can be a large path list.
  target: (kind: TargetKind) => string;
};

function videoModes({ frames, motion, speech }: VideoTracks): MomentScope[] {
  if (frames && motion) return [speech ? 'all' : 'both'];
  const modes: MomentScope[] = [];
  if (frames) modes.push('frames');
  if (motion) modes.push('motion');
  if (speech) modes.push('transcript');
  return modes;
}

export function videoJobs(
  tracks: VideoTracks,
  input: string,
  options: IndexOptions,
  {
    clear = false,
    overwrite = false,
    generate = false,
    everything = false,
    afterTranscription = '',
  } = {}
): GenerationJob[] {
  if (!input) return [];
  const modes = everything && !clear ? ['everything'] : videoModes(tracks);
  return modes.map((mode) => {
    const frames = mode !== 'transcript' && mode !== 'motion';
    const motion = mode !== 'transcript' && mode !== 'frames';
    const speech =
      mode === 'transcript' || mode === 'all' || mode === 'everything';
    return {
      command: 'video-embed',
      // Explicit graph routing prevents the queue from appending the
      // parent job's logs or outputs to the selected paths.
      ...(speech && afterTranscription
        ? { dependencies: [afterTranscription], final: 'keep' as const }
        : {}),
      arguments: [
        '--mode=' + mode,
        ...(frames ? ['--model=' + options.model, '--fps=' + options.fps] : []),
        ...(motion ? ['--window=' + options.window] : []),
        ...(speech && generate && !clear ? ['--generate-missing'] : []),
        ...(clear ? ['--clear'] : overwrite ? ['--overwrite'] : []),
      ],
      input,
    };
  });
}

// Item ops share one pass when their targets agree. The video task has its
// own checkpoints and can also index the photos and midpoints in that pass.
export function planGeneration(plan: Plan): GenerationJob[] {
  const { ops, index, video, target, overwrite, generate, language } = plan;
  const jobs: GenerationJob[] = [];
  const afterTranscription =
    index && video?.speech && ops.includes('transcribe')
      ? Array.from(crypto.getRandomValues(new Uint32Array(4)), (n) =>
          n.toString(16).padStart(8, '0')
        ).join('')
      : '';
  const items = (operations: string[], input: string) => {
    if (!input || !operations.length) return;
    const combined = operations.length > 1;
    const args = combined ? ['--ops=' + operations.join(',')] : [];
    if (overwrite) args.push('--overwrite');
    const fields: Record<string, string> = {};
    if (operations.includes('capture-text') && language) {
      fields[combined ? 'capture-text-language' : 'language'] = language;
    }
    jobs.push({
      ...(afterTranscription && operations.includes('transcribe')
        ? { id: afterTranscription }
        : {}),
      fields,
      command: combined ? 'process' : operations[0],
      arguments: args,
      input,
    });
  };
  const metadata = ops.length ? target('metadata') : '';
  const options = plan.options ?? readIndexOptions();
  const everything = !!(
    index &&
    video?.midpoint &&
    video.frames &&
    video.motion &&
    video.speech &&
    options.model === SIGLIP
  );
  const photo =
    index && !everything
      ? target(video && !video.midpoint ? 'images' : 'visual')
      : '';
  if (metadata && photo === metadata) {
    items([...ops, 'embed'], metadata);
  } else {
    items(ops, metadata);
    if (photo) items(['embed'], photo);
  }
  if (index && video && (video.frames || video.motion || video.speech)) {
    jobs.push(
      ...videoJobs(video, target(everything ? 'visual' : 'videos'), options, {
        everything,
        overwrite,
        generate: generate && !afterTranscription,
        afterTranscription,
      })
    );
  }
  return jobs;
}

// Single tasks use the normal creation API. Keep free text out of ParseCommand.
export function generationRequest(jobs: GenerationJob[]) {
  if (jobs.length === 0)
    throw new Error('No matching files in this selection.');
  if (jobs.length > 1) {
    const tasks = jobs.map(({ fields, ...job }) => ({
      ...job,
      arguments: [
        ...job.arguments,
        ...Object.entries(fields ?? {}).flatMap(([key, value]) => [
          '--' + key,
          value,
        ]),
      ],
    }));
    return { endpoint: '/workflow', body: { tasks } };
  }
  const [job] = jobs;
  const tail = job.input.startsWith('--query64=')
    ? job.input
    : '"' + job.input + '"';
  return {
    endpoint: '/create',
    body: {
      input: [job.command, ...job.arguments, tail].join(' '),
      fields: job.fields,
    },
  };
}
