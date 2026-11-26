import {
  availability,
  buildJobs,
  cameraViewLabel,
  cameraViewPreset,
  runSummary,
  snapAzimuth,
  classify,
  dreamSize,
  estimateSeconds,
  formatDuration,
  mediaKind,
  nativeCanvas,
  parseSize,
  planFor,
  referenceTokens,
  remapTokens,
  reshootChunks,
  composeChunkPrompt,
  chunkedPrompts,
  reshootFrames,
  retouchPreset,
  settingsFor,
  snapDreamSize,
  stepsFor,
  stepsForSettings,
  FAST_STEPS,
  H3_IMAGE_STEPS,
  tokenIssues,
  usesReferences,
} from '../renderer/components/transform/intents';
import { withChunks } from '../renderer/components/transform/enhance-prompt';

const IMG = 'C:/media/photo.jpg';
const IMG2 = 'C:/media/other.png';
const VID = 'C:/media/clip.mp4';
const AUD = 'C:/media/song.mp3';

describe('classification', () => {
  it('sorts paths by media kind', () => {
    expect(mediaKind('a.JPG')).toBe('image');
    expect(mediaKind('a.mkv')).toBe('video');
    expect(mediaKind('a.flac')).toBe('audio');
    expect(mediaKind('a.txt')).toBe('other');
    const c = classify([IMG, VID, AUD, 'x.txt', IMG2, '']);
    expect(c.images).toEqual([IMG, IMG2]);
    expect(c.videos).toEqual([VID]);
    expect(c.audios).toEqual([AUD]);
    expect(c.other).toEqual(['x.txt']);
  });
});

describe('availability', () => {
  it('gates intents on the selection', () => {
    const one = classify([IMG]);
    expect(availability('restore', one).ok).toBe(true);
    expect(usesReferences('edit', one)).toBe(false);
    expect(usesReferences('edit', classify([IMG, IMG2]))).toBe(true);
    expect(usesReferences('restore', classify([IMG, IMG2]))).toBe(false);
    expect(availability('alive', classify([VID])).ok).toBe(false);
    expect(availability('direct', classify([AUD])).ok).toBe(true);
    // retouch takes a single video (a frame is sampled), not several
    expect(availability('restore', classify([VID])).ok).toBe(true);
    expect(availability('restore', classify([VID, 'C:/media/b.mp4'])).ok).toBe(false);
  });
});

describe('buildJobs: retouch', () => {
  const fixed = { random: () => 0.5 };

  it('restore uses the preset and no prompt', () => {
    const r = buildJobs('restore', settingsFor('restore'), [IMG], fixed);
    expect(r.error).toBeUndefined();
    expect(r.jobs).toHaveLength(1);
    expect(r.jobs[0].input).toBe('retouch "C:/media/photo.jpg"');
    expect(r.jobs[0].fields.preset).toBe('restore');
    expect(r.jobs[0].fields.prompt).toBeUndefined();
    expect(r.jobs[0].fields.steps).toBe('25');
    expect(r.jobs[0].fields.scale).toBeUndefined();
  });

  it('upscale passes the factor; 1x passes nothing', () => {
    const s = settingsFor('upscale', { scale: 3 });
    expect(buildJobs('upscale', s, [IMG], fixed).jobs[0].fields.scale).toBe('3');
    expect(buildJobs('upscale', { ...s, scale: 1 }, [IMG], fixed).jobs[0].fields.scale).toBeUndefined();
  });

  it('wallpaper picks the preset from the target', () => {
    expect(retouchPreset('wallpaper', settingsFor('wallpaper'))).toBe('4kify');
    const phone = settingsFor('wallpaper', { wallpaperTarget: 'phone' });
    expect(buildJobs('wallpaper', phone, [IMG], fixed).jobs[0].fields.preset).toBe('4kify-phone');
  });

  it('edit needs a prompt and sends it verbatim', () => {
    expect(buildJobs('edit', settingsFor('edit'), [IMG]).error).toMatch(/Describe/);
    const s = { ...settingsFor('edit'), prompt: 'make it "night"\nwith rain' };
    const j = buildJobs('edit', s, [IMG], fixed).jobs[0];
    expect(j.fields.prompt).toBe('make it "night"\nwith rain');
    expect(j.fields.preset).toBeUndefined();
  });

  it('edit can resize in the same pass (scale and custom size)', () => {
    const base = { ...settingsFor('edit'), prompt: 'x' };
    expect(buildJobs('edit', { ...base, sizeMode: 'scale', scale: 2 }, [IMG], fixed).jobs[0].fields.scale).toBe('2');
    const c = buildJobs('edit', { ...base, sizeMode: 'custom', customSize: '1920 × 1080' }, [IMG], fixed).jobs[0].fields;
    expect(c.size).toBe('1920x1080');
    expect(c.scale).toBeUndefined();
  });

  it('edit with several images makes ONE run that shows the model all of them as references', () => {
    const s = { ...settingsFor('edit'), prompt: 'put <image2> into <image1>' };
    const r = buildJobs('edit', s, [IMG, IMG2], fixed);
    expect(r.jobs).toHaveLength(1);
    expect(r.jobs[0].input).toBe('retouch "C:/media/photo.jpg\nC:/media/other.png"');
    expect(r.jobs[0].fields.combine).toBe('1');
    expect(r.jobs[0].fields.prompt).toBe('put <image2> into <image1>');
    expect(r.jobs[0].label).toMatch(/2 images as references/);
    // one image: a plain edit
    expect(buildJobs('edit', s, [IMG], fixed).jobs[0].fields.combine).toBeUndefined();
    // presets stay per-image batches
    expect(buildJobs('restore', settingsFor('restore'), [IMG, IMG2], fixed).jobs[0].fields.combine).toBeUndefined();
  });

  it('a manual prompt replaces a preset\'s built-in text but keeps the preset (size, references)', () => {
    const s = { ...settingsFor('wallpaper'), append: 'keep grain', manualPrompt: 'Outpaint <image1> to 16:9' };
    const f = buildJobs('wallpaper', s, [IMG], fixed).jobs[0].fields;
    expect(f.preset).toBe('4kify');
    expect(f.prompt).toBe('Outpaint <image1> to 16:9');
    expect(f.append).toBeUndefined();
    expect(buildJobs('wallpaper', { ...s, manualPrompt: '  ' }, [IMG], fixed).error).toMatch(/Write the prompt/);
  });

  it('a single video carries the sampled frame time', () => {
    const r = buildJobs('restore', settingsFor('restore'), [VID], { ...fixed, videoTime: 12.3456 });
    expect(r.jobs[0].fields.time).toBe('12.346');
    expect(buildJobs('restore', settingsFor('restore'), [IMG], { ...fixed, videoTime: 4 }).jobs[0].fields.time).toBeUndefined();
  });

  it('variations queue distinct seeds; fixed seeds are reproducible', () => {
    const s = { ...settingsFor('restore'), variations: 3, seedMode: 'fixed' as const, seed: 100 };
    const seeds = buildJobs('restore', s, [IMG]).jobs.map((j) => j.fields.seed);
    expect(new Set(seeds).size).toBe(3);
    expect(seeds[0]).toBe('100');
    expect(buildJobs('restore', s, [IMG]).jobs.map((j) => j.fields.seed)).toEqual(seeds);
    expect(buildJobs('restore', { ...s, variations: 99 }, [IMG]).jobs).toHaveLength(4);
  });

  it('quality maps to steps per engine', () => {
    expect(stepsFor('retouch', 'draft')).toBe(12);
    expect(stepsFor('reshoot', 'fine')).toBe(32);
    expect(buildJobs('restore', { ...settingsFor('restore'), quality: 'fine' }, [IMG], fixed).jobs[0].fields.steps).toBe('40');
  });
});

describe('buildJobs: reshoot', () => {
  const fixed = { random: () => 0.5 };

  it('alive makes one job per image with animate + describe + shake', () => {
    const s = { ...settingsFor('alive'), describe: 'a woman in a sunlit room', shake: 'handheld' as const };
    const r = buildJobs('alive', s, [IMG, IMG2], fixed);
    expect(r.jobs).toHaveLength(2);
    expect(r.jobs[0].input).toBe('reshoot "C:/media/photo.jpg"');
    expect(r.jobs[0].fields).toMatchObject({ animate: '1', describe: 'a woman in a sunlit room', shake: 'handheld', duration: '5', steps: '20' });
    expect(r.jobs[0].fields.noaudio).toBeUndefined();
    expect(r.jobs[0].fields.loop).toBeUndefined();
  });

  it('alive sends loop only when the toggle is on (and not with a hand-written prompt)', () => {
    const s = { ...settingsFor('alive'), describe: 'a cat on a sill', loop: true };
    expect(buildJobs('alive', s, [IMG], fixed).jobs[0].fields).toMatchObject({ animate: '1', loop: '1' });
    const manual = { ...s, manualPrompt: 'my own prompt' };
    expect(buildJobs('alive', manual, [IMG], fixed).jobs[0].fields.loop).toBeUndefined();
  });

  it('direct needs a prompt and sends all references in one job', () => {
    expect(buildJobs('direct', settingsFor('direct'), [IMG]).error).toMatch(/Describe/);
    const s = { ...settingsFor('direct'), prompt: 'She dances to <Audio 1>', refSize: 'max' as const, keepSoundtrack: false };
    const r = buildJobs('direct', s, [IMG, VID, AUD], fixed);
    expect(r.jobs).toHaveLength(1);
    expect(r.jobs[0].input).toBe('reshoot "C:/media/photo.jpg\nC:/media/clip.mp4\nC:/media/song.mp3"');
    expect(r.jobs[0].fields).toMatchObject({ prompt: 'She dances to <Audio 1>', refsize: 'max', novideoaudio: '1' });
  });

  it('clamps the duration', () => {
    const s = { ...settingsFor('alive'), describe: 'x', duration: 99 };
    expect(buildJobs('alive', s, [IMG], fixed).jobs[0].fields.duration).toBe('60');
  });

  it('a long video runs each chunk with the shared part and its own', () => {
    const s = { ...settingsFor('direct'), prompt: 'a red tram on a coastal street', chunkParts: ['it sets off', '', 'it turns the corner'] };
    // a plain run: the prompt alone
    const plain = buildJobs('direct', { ...s, duration: 15 }, [IMG], fixed).jobs[0].fields;
    expect(plain.prompt).toBe('a red tram on a coastal street');
    expect(plain.chunkprompts).toBeUndefined();
    // 30 s = 4 chunks: an empty part is the shared part alone, a missing one too
    const long = buildJobs('direct', { ...s, duration: 30 }, [IMG], fixed).jobs[0].fields;
    expect(long.prompt).toBe('a red tram on a coastal street\n\nit sets off');
    expect(long.chunkprompts).toBe(
      'a red tram on a coastal street\n---\na red tram on a coastal street\n\nit turns the corner\n---\na red tram on a coastal street'
    );
    // written in the chunk parts alone
    expect(buildJobs('direct', { ...s, prompt: '', duration: 30 }, [IMG], fixed).jobs[0].fields.prompt).toBe('it sets off');
    expect(buildJobs('direct', { ...s, prompt: '', chunkParts: [], duration: 30 }, [IMG]).error).toMatch(/Describe/);
  });

  it('puts a chunk part in the {chunk} line', () => {
    expect(composeChunkPrompt('defs\n{chunk}\nsound', 'action')).toBe('defs\naction\nsound');
    expect(composeChunkPrompt('defs\n  {chunk}\nsound', '  ')).toBe('defs\nsound');
    expect(composeChunkPrompt('a tram', 'it stops')).toBe('a tram\n\nit stops');
    expect(composeChunkPrompt('', 'it stops')).toBe('it stops');
    // nothing at all: the chunk before's prompt (as the engine would repeat it)
    expect(chunkedPrompts('', ['a', ''], 3)).toEqual(['a', 'a', 'a']);
  });

  // the same cases as media-server/tasks/prompt_chunks_test.go
  const wholeStoryShared = [
    'subject_definitions:',
    '<Subject 1> is the woman in <Picture 1>, with short grey hair and a green raincoat.',
    '<Picture 1> is the first frame of [Shot 1].',
    '',
    'summary:',
    '[keyframe completion + audio reference] The video begins from <Picture 1> and shows <Subject 1> crossing the harbour and calling out to a boat.',
    '',
    'retention_analysis:',
    '<Subject 1> (appears in [Shot 1]): fully_preserved - her face, hair and raincoat are retained.',
    '<Picture 1> ([Shot 1] first frame): fully_preserved - the composition is retained at the opening.',
    '',
    'detailed_description:',
    'The target video is a live-action, naturalistic film in soft overcast light.',
    '[Shot 1] The shot begins from <Picture 1>. <Subject 1> (S1) walks along the quay and says, <d>[English] Wait for me!</d> She waves.',
    '',
    'overall_soundscape:',
    'Gulls, lapping water and her footsteps on wet stone.',
    '',
    'non_diegetic_music:',
    'N/A',
  ].join('\n');

  it('gives a structured shared part’s story sections to each chunk', () => {
    const parts = [
      '[Shot 1] The shot begins from <Picture 1>. <Subject 1> (S1) walks along the quay. She says, <d>[English] Wait for me!</d>',
      '<Subject 1> reaches the end of the quay, still waving, and the boat slows.',
    ];
    const [first, later] = chunkedPrompts(wholeStoryShared, parts, 2);
    [first, later].forEach((p, i) => {
      expect(p).not.toContain('crossing the harbour');
      expect(p.split('Wait for me!').length - 1).toBe(1 - i);
      expect(p.trim().endsWith('N/A')).toBe(true);
      expect(p.split('detailed_description:').length - 1).toBe(1);
      expect(p.split('summary:').length - 1).toBe(1);
      expect(p).toContain('detailed_description:\nThe target video is a live-action, naturalistic film in soft overcast light.\n');
      expect(p).toContain('short grey hair');
      expect(p).toContain('Gulls, lapping water');
      expect(p.match(/^[a-z_]+(?=:)/gm)).toEqual([
        'subject_definitions',
        'summary',
        'retention_analysis',
        'detailed_description',
        'overall_soundscape',
        'non_diegetic_music',
      ]);
    });
    expect(first).toContain('summary:\n[keyframe completion + audio reference] The shot begins from <Picture 1>.');
    expect(first).toContain('is the first frame of [Shot 1]');
    expect(later).not.toMatch(/keyframe completion|first frame|opening/);
    expect(later).toContain('summary:\n[audio reference] <Subject 1> reaches the end of the quay, still waving, and the boat slows.');
    expect(later).toContain('<Subject 1> (appears in [Shot 1]): fully_preserved');
    expect(composeChunkPrompt(wholeStoryShared, '', 0)).toBe(wholeStoryShared);
    // a compliant slot keeps headed parts; a bare part there becomes the description
    const good = 'subject_definitions:\nS1.\n\n{chunk}\n\noverall_soundscape:\nRain.';
    expect(composeChunkPrompt(good, 'She walks.')).toBe('subject_definitions:\nS1.\n\ndetailed_description:\nShe walks.\n\noverall_soundscape:\nRain.');
  });

  // the server's TestComposeChunkPromptFillsHeaderSlots: enhanced templates with the slot under the headers themselves
  it('fills slots that sit under the summary and description headers', () => {
    const part = 'summary:\nShe sways to the beat.\n\ndetailed_description:\n[Shot 1] She rolls her hips on every kick.';
    const twoSlots =
      'subject_definitions:\n<Subject 1> is the dancer.\n\nsummary:\n{chunk}\n\nretention_analysis:\n<Subject 1>: fully_preserved.\n\ndetailed_description:\n{chunk}\n\noverall_soundscape:\nThe track.\n\nnon_diegetic_music:\nN/A';
    const descSlot =
      "subject_definitions:\n<Subject 1> is the dancer.\n\nsummary:\n[audio reference] The whole video's story.\n\nretention_analysis:\n<Subject 1>: fully_preserved.\n\ndetailed_description:\n{chunk}\n\noverall_soundscape:\nThe track.\n\nnon_diegetic_music:\nN/A";
    const want =
      'subject_definitions:\n<Subject 1> is the dancer.\n\nsummary:\nShe sways to the beat.\n\nretention_analysis:\n<Subject 1>: fully_preserved.\n\ndetailed_description:\n[Shot 1] She rolls her hips on every kick.\n\noverall_soundscape:\nThe track.\n\nnon_diegetic_music:\nN/A';
    expect(composeChunkPrompt(twoSlots, part, 1)).toBe(want);
    expect(composeChunkPrompt(descSlot, part, 1)).toBe(want);
    const bare = composeChunkPrompt(twoSlots, 'She spins. Her hair flies out.', 0);
    expect(bare).toContain('summary:\nShe spins.\n\n');
    expect(bare).toContain('detailed_description:\nShe spins. Her hair flies out.\n\n');
    expect(bare).not.toContain('{chunk}');
    expect(composeChunkPrompt(twoSlots, '', 0)).not.toMatch(/summary:|detailed_description:|\{chunk\}/);
  });

  it('asks the enhancer for a chunked rewrite of a long video', () => {
    const s = { ...settingsFor('direct'), prompt: 'the whole story', chunkParts: ['first', '', 'third'], duration: 30 };
    const body = withChunks({ prompt: 'x', model: 'h3-video', task: 'video', references: [] }, 'direct', s);
    expect(body).toMatchObject({ prompt: 'the whole story', chunks: [209, 209, 192, 192], segments: ['first', '', 'third', ''] });
    const plain = withChunks({ prompt: 'x', model: 'h3-video', task: 'video', references: [] }, 'direct', { ...s, duration: 10 });
    // a plain run: its length alone (the server sizes its dialogue to it), no segments
    expect(plain.chunks).toEqual([243]);
    expect(plain.segments).toBeUndefined();
  });
});

describe('long videos', () => {
  it('plans the chunks as loki-reshoot does', () => {
    // a plain run is one chunk up to the model's ~15 s
    expect(reshootChunks(reshootFrames(15))).toEqual([362]);
    // values from the engine's extend::plan tests
    expect(reshootChunks(736)).toEqual([209, 209, 192, 192]);
    for (const seconds of [16, 20, 30, 45, 60]) {
      const chunks = reshootChunks(reshootFrames(seconds));
      expect(chunks[0] + chunks.slice(1).reduce((a, c) => a + c - 22, 0)).toBe(reshootFrames(seconds));
      expect(Math.max(...chunks)).toBeLessThanOrEqual(243);
    }
  });

  it('plans chunks of the Chunk length setting', () => {
    // 0 = the engine's default: 15 s is one run
    expect(reshootChunks(reshootFrames(15), 0)).toEqual([362]);
    // set, a video longer than one chunk is chained even under 15 s
    expect(reshootChunks(reshootFrames(12), 6)).toHaveLength(2);
    expect(reshootChunks(reshootFrames(5), 6)).toEqual([reshootFrames(5)]);
    for (const [seconds, cs] of [[30, 6], [30, 15], [60, 12]]) {
      const chunks = reshootChunks(reshootFrames(seconds), cs);
      expect(chunks[0] + chunks.slice(1).reduce((a, c) => a + c - 22, 0)).toBe(reshootFrames(seconds));
      expect(Math.max(...chunks)).toBeLessThanOrEqual(reshootFrames(cs));
    }
    // longer chunks, fewer of them
    expect(reshootChunks(reshootFrames(30), 15).length).toBeLessThan(reshootChunks(reshootFrames(30), 6).length);
  });

  it('a set chunk length goes to the job and shapes its chunk prompts', () => {
    const fixed = { random: () => 0.5 };
    const s = { ...settingsFor('direct'), prompt: 'a tram', chunkParts: ['a', 'b', 'c'], duration: 12 };
    const plain = buildJobs('direct', s, [IMG], fixed).jobs[0].fields;
    expect(plain.chunkseconds).toBeUndefined();
    expect(plain.chunkprompts).toBeUndefined();
    const set = buildJobs('direct', { ...s, chunkSeconds: 6 }, [IMG], fixed).jobs[0].fields;
    expect(set.chunkseconds).toBe('6');
    expect(set.chunkprompts).toBe('a tram\n\nb');
  });

  it('estimates a long video by its chunks', () => {
    const s = { ...settingsFor('direct'), prompt: 'x' };
    const at = (duration: number) => estimateSeconds(planFor('direct', { ...s, duration }, [IMG]));
    expect(at(30)).toBeGreaterThan(at(15));
    expect(at(60)).toBeGreaterThan(at(30) * 1.7);
  });
});

describe('the fast video model (FastH3 Omni)', () => {
  const fixed = { random: () => 0.5 };

  it('H3 is the default and sends no model field (old engines keep working)', () => {
    expect(settingsFor('alive').reshootModel).toBe('h3');
    const alive = buildJobs('alive', { ...settingsFor('alive'), describe: 'x' }, [IMG], fixed).jobs[0].fields;
    expect(alive.model).toBeUndefined();
    expect(alive.steps).toBe('20');
    const direct = buildJobs('direct', { ...settingsFor('direct'), prompt: 'x', quality: 'fine' }, [IMG], fixed).jobs[0].fields;
    expect(direct.model).toBeUndefined();
    expect(direct.steps).toBe('32');
  });

  it('fast sends model=fast and always 8 steps, whatever the quality', () => {
    for (const quality of ['draft', 'balanced', 'fine'] as const) {
      const s = { ...settingsFor('direct'), prompt: 'x', quality, reshootModel: 'fast' as const };
      expect(buildJobs('direct', s, [IMG, AUD], fixed).jobs[0].fields).toMatchObject({ model: 'fast', steps: String(FAST_STEPS) });
    }
    const alive = buildJobs('alive', { ...settingsFor('alive'), describe: 'x', reshootModel: 'fast' }, [IMG, IMG2], fixed);
    expect(alive.jobs.map((j) => [j.fields.model, j.fields.steps])).toEqual([['fast', '8'], ['fast', '8']]);
    expect(FAST_STEPS).toBe(8);
  });

  it("an extra model sends its file as dit, with its recipe's model and steps", () => {
    const turbo = { ...settingsFor('direct'), prompt: 'x', reshootModel: 'fast' as const, reshootFile: 'turbo.safetensors' };
    expect(buildJobs('direct', turbo, [IMG], fixed).jobs[0].fields).toMatchObject({ model: 'fast', dit: 'turbo.safetensors', steps: '8' });
    const base = { ...settingsFor('direct'), prompt: 'x', quality: 'fine' as const, reshootFile: 'base.safetensors' };
    const f = buildJobs('direct', base, [IMG], fixed).jobs[0].fields;
    expect(f).toMatchObject({ dit: 'base.safetensors', steps: '32' });
    expect(f.model).toBeUndefined();
    expect(buildJobs('direct', { ...settingsFor('direct'), prompt: 'x' }, [IMG], fixed).jobs[0].fields.dit).toBeUndefined();
  });

  it('video runs are two-pass by default; Fast sends passes=1; image runs never get passes', () => {
    expect(settingsFor('direct').reshootPasses).toBe(2);
    expect(buildJobs('direct', { ...settingsFor('direct'), prompt: 'x' }, [IMG], fixed).jobs[0].fields.passes).toBe('2');
    const one = buildJobs('alive', { ...settingsFor('alive'), describe: 'x', reshootPasses: 1 }, [IMG, IMG2], fixed);
    expect(one.jobs.map((j) => j.fields.passes)).toEqual(['1', '1']);
    expect(buildJobs('restore', settingsFor('restore'), [IMG], fixed).jobs[0].fields.passes).toBeUndefined();
    expect(runSummary('alive', { ...settingsFor('alive'), describe: 'a dog' })).toContain('two-pass');
    expect(runSummary('alive', { ...settingsFor('alive'), describe: 'a dog', reshootPasses: 1 })).toContain('one pass');
  });

  it('Upscale to 4K asks the server for a second job after each video; image runs never do', () => {
    expect(settingsFor('direct').upscale4k).toBe(false);
    expect(buildJobs('direct', { ...settingsFor('direct'), prompt: 'x' }, [IMG], fixed).jobs[0].fields.upscale).toBeUndefined();
    const up = buildJobs('alive', { ...settingsFor('alive'), describe: 'x', upscale4k: true }, [IMG, IMG2], fixed);
    expect(up.jobs.map((j) => j.fields.upscale)).toEqual(['4k', '4k']);
    expect(buildJobs('restore', { ...settingsFor('restore'), upscale4k: true }, [IMG], fixed).jobs[0].fields.upscale).toBeUndefined();
    expect(runSummary('alive', { ...settingsFor('alive'), describe: 'a dog', upscale4k: true })).toContain('then 4K');
    expect(runSummary('alive', { ...settingsFor('alive'), describe: 'a dog' })).not.toContain('4K');
  });

  it('Fix faces asks the server for a face pass after each video, alone or with the upscale', () => {
    expect(settingsFor('direct').fixFaces).toBe(false);
    expect(buildJobs('direct', { ...settingsFor('direct'), prompt: 'x' }, [IMG], fixed).jobs[0].fields.fixfaces).toBeUndefined();
    const faces = buildJobs('direct', { ...settingsFor('direct'), prompt: 'x', fixFaces: true }, [IMG], fixed).jobs[0].fields;
    expect(faces.fixfaces).toBe('1');
    expect(faces.upscale).toBeUndefined();
    const both = buildJobs('alive', { ...settingsFor('alive'), describe: 'x', fixFaces: true, upscale4k: true }, [IMG], fixed).jobs[0].fields;
    expect([both.fixfaces, both.upscale]).toEqual(['1', '4k']);
    expect(buildJobs('restore', { ...settingsFor('restore'), fixFaces: true }, [IMG], fixed).jobs[0].fields.fixfaces).toBeUndefined();
    expect(runSummary('alive', { ...settingsFor('alive'), describe: 'a dog', fixFaces: true, upscale4k: true })).toMatch(/then 4K.*then faces/);
  });

  it('the model never touches image runs', () => {
    expect(stepsForSettings('retouch', { quality: 'balanced', reshootModel: 'fast' })).toBe(25);
    const f = buildJobs('restore', { ...settingsFor('restore'), reshootModel: 'fast' }, [IMG], fixed).jobs[0].fields;
    expect(f.model).toBeUndefined();
    expect(f.steps).toBe('25');
  });

  it('the plan and the time estimate follow the fast step count', () => {
    const src = { width: 973, height: 1646 };
    const h3 = planFor('alive', settingsFor('alive', { duration: 5 }), [IMG], src);
    const fast = planFor('alive', settingsFor('alive', { duration: 5, reshootModel: 'fast', quality: 'fine' }), [IMG], src);
    expect(h3.steps).toBe(20);
    expect(fast.steps).toBe(8);
    expect(estimateSeconds(fast)).toBeLessThan(estimateSeconds(h3) * 0.6);
  });

  it('the last-run summary names the model instead of a quality', () => {
    expect(runSummary('alive', { ...settingsFor('alive'), describe: 'a dog', reshootModel: 'fast' })).toContain('fast model');
    expect(runSummary('alive', { ...settingsFor('alive'), describe: 'a dog' })).toContain('balanced');
  });
});

describe('image-edit model (retouch)', () => {
  const fixed = { random: () => 0.5 };
  it('Qwen Image is the default and is not named in the job', () => {
    expect(settingsFor('edit').retouchModel).toBe('qwen');
    const f = buildJobs('restore', settingsFor('restore'), [IMG], fixed).jobs[0].fields;
    expect(f.model).toBeUndefined();
    expect(f.steps).toBe('25');
  });

  it('MiniMax H3 is named and runs its own fixed steps, whatever the quality', () => {
    const s = { ...settingsFor('edit'), prompt: 'make <image1> snowy', retouchModel: 'h3' as const, quality: 'fine' as const };
    const f = buildJobs('edit', s, [IMG, IMG2], fixed).jobs[0].fields;
    expect(f.model).toBe('h3');
    expect(f.steps).toBe(String(H3_IMAGE_STEPS));
    expect(stepsForSettings('retouch', s)).toBe(H3_IMAGE_STEPS);
    expect(runSummary('edit', s)).toContain('MiniMax H3');
    const plan = planFor('edit', s, [IMG], { width: 1024, height: 1024 });
    expect(plan.retouchModel).toBe('h3');
    expect(estimateSeconds(plan)).toBeGreaterThan(30);
  });
});

describe('geometry helpers', () => {
  it('parses sizes', () => {
    expect(parseSize('1920x1080')).toEqual([1920, 1080]);
    expect(parseSize(' 640 × 480 ')).toEqual([640, 480]);
    expect(parseSize('wide')).toBeNull();
    expect(parseSize('0x0')).toBeNull();
  });

  it('snaps to the native canvases like loki-reshoot', () => {
    expect(nativeCanvas(973, 1646)).toMatchObject({ label: '9:16', width: 768, height: 1344 });
    expect(nativeCanvas(1920, 1080)).toMatchObject({ label: '16:9', width: 1344, height: 768 });
    expect(nativeCanvas(1000, 1000)).toMatchObject({ label: '1:1', width: 768, height: 768 });
    expect(nativeCanvas(1080, 1350)).toMatchObject({ label: '3:4', width: 768, height: 1024 });
  });

  it('snaps frame counts up to 17k+5', () => {
    expect(reshootFrames(5)).toBe(124);
    expect(reshootFrames(1)).toBe(39);
    expect(reshootFrames(15)).toBe(362);
  });
});

describe('plan and estimate', () => {
  it('names the output like the server does', () => {
    expect(planFor('restore', settingsFor('restore'), [IMG]).outputName).toBe('photo_restored.png');
    expect(planFor('upscale', settingsFor('upscale'), [IMG], { width: 1000, height: 500 })).toMatchObject({ outputName: 'photo_up.png', outWidth: 2000, outHeight: 1000 });
    expect(planFor('wallpaper', settingsFor('wallpaper'), [IMG])).toMatchObject({ outputName: 'photo_4k.png', outWidth: 3840, outHeight: 2160 });
    expect(planFor('edit', { ...settingsFor('edit'), prompt: 'x' }, [IMG]).outputName).toBe('photo_edit.png');
    expect(planFor('alive', settingsFor('alive'), [IMG], { width: 973, height: 1646 })).toMatchObject({ outputName: 'photo_reshoot.mp4', outWidth: 768, outHeight: 1344, frames: 124 });
  });

  it('counts the results, not just the jobs', () => {
    const three = [IMG, IMG2, 'C:/media/c.png'];
    expect(planFor('restore', settingsFor('restore'), three)).toMatchObject({ jobCount: 1, outputs: 3 });
    expect(planFor('restore', settingsFor('restore', { variations: 2 }), three)).toMatchObject({ jobCount: 2, outputs: 6 });
    expect(planFor('edit', { ...settingsFor('edit'), prompt: 'x' }, three)).toMatchObject({ jobCount: 1, outputs: 1 });
    expect(planFor('edit', { ...settingsFor('edit'), prompt: 'x', variations: 2 }, three)).toMatchObject({ jobCount: 2, outputs: 2 });
    expect(planFor('alive', settingsFor('alive'), three)).toMatchObject({ jobCount: 3, outputs: 3 });
  });

  it('estimates grow with size and length', () => {
    const small = estimateSeconds(planFor('upscale', settingsFor('upscale', { scale: 1.5 }), [IMG], { width: 500, height: 500 }));
    const big = estimateSeconds(planFor('upscale', settingsFor('upscale', { scale: 4 }), [IMG], { width: 2000, height: 2000 }));
    expect(big).toBeGreaterThan(small * 5);
    const short = estimateSeconds(planFor('alive', settingsFor('alive', { duration: 2 }), [IMG], { width: 973, height: 1646 }));
    const long = estimateSeconds(planFor('alive', settingsFor('alive', { duration: 12 }), [IMG], { width: 973, height: 1646 }));
    expect(long).toBeGreaterThan(short * 2);
    // measured: 5 s at 768x1344, 20 steps ≈ 4.5 min end to end
    const five = estimateSeconds(planFor('alive', settingsFor('alive', { duration: 5 }), [IMG], { width: 973, height: 1646 }));
    expect(five).toBeGreaterThan(200);
    expect(five).toBeLessThan(400);
  });

  it('formats durations', () => {
    expect(formatDuration(12)).toBe('10 s');
    expect(formatDuration(100)).toBe('2 min');
    expect(formatDuration(4000)).toBe('1 h 7 min');
  });
});

describe('reference tokens', () => {
  const C = 'C:/media/c.png';

  it('names every image of a multi-image edit, and only <image1> for a per-image run', () => {
    expect(referenceTokens('edit', [IMG, IMG2, C])).toEqual({ [IMG]: '<image1>', [IMG2]: '<image2>', [C]: '<image3>' });
    expect(referenceTokens('edit', [IMG])).toEqual({ [IMG]: '<image1>' });
    expect(referenceTokens('restore', [IMG, IMG2])).toEqual({ [IMG]: '', [IMG2]: '' });
    expect(referenceTokens('restore', [IMG, IMG2], true)).toEqual({ [IMG]: '<image1>', [IMG2]: '<image1>' });
    expect(referenceTokens('direct', [IMG, VID, AUD])).toEqual({ [IMG]: '<Picture 1>', [VID]: '<Video 1>', [AUD]: '<Audio 1>' });
    expect(referenceTokens('alive', [IMG], true)).toEqual({ [IMG]: '<Picture 1>' });
  });

  it('tokens follow their files when the inputs are reordered or one is removed', () => {
    const prompt = 'put the jacket of <image2> on <image1>, lit like <image3>';
    expect(remapTokens(prompt, 'edit', [IMG, IMG2, C], [IMG2, IMG, C])).toBe('put the jacket of <image1> on <image2>, lit like <image3>');
    // IMG2 removed: <image3> becomes <image2>; the removed file's token is left for validation to flag
    expect(remapTokens(prompt, 'edit', [IMG, IMG2, C], [IMG, C])).toBe('put the jacket of <image2> on <image1>, lit like <image2>');
  });

  it('reports unknown and unused tokens', () => {
    expect(tokenIssues('use <image3> with <image1>', ['<image1>', '<image2>'])).toEqual({ unknown: ['<image3>'], unused: ['<image2>'] });
    expect(tokenIssues('no tokens', ['', 'photo'])).toEqual({ unknown: [], unused: [] });
  });
});

describe('buildJobs: manual prompt on reshoot', () => {
  it('bring to life with a hand-written prompt drops the living-photo expansion', () => {
    const s = { ...settingsFor('alive'), describe: 'a dog', manualPrompt: '<Picture 1> wags its tail' };
    const f = buildJobs('alive', s, [IMG], { random: () => 0.5 }).jobs[0].fields;
    expect(f.animate).toBeUndefined();
    expect(f.describe).toBeUndefined();
    expect(f.prompt).toBe('<Picture 1> wags its tail');
  });

  it('direct uses the manual prompt over the shape prompt', () => {
    const s = { ...settingsFor('direct'), prompt: 'a', manualPrompt: 'b' };
    expect(buildJobs('direct', s, [IMG], { random: () => 0.5 }).jobs[0].fields.prompt).toBe('b');
  });
});

describe('New angle (camera-angle presets)', () => {
  const fixed = { random: () => 0.5 };
  it('maps orbit + height to the server preset ids', () => {
    expect(cameraViewPreset(180, 'eye')).toBe('reverse');
    expect(cameraViewPreset(90, 'eye')).toBe('right-90');
    expect(cameraViewPreset(315, 'high')).toBe('left-45-high');
    expect(cameraViewPreset(225, 'low')).toBe('left-135-low');
    expect(cameraViewPreset(0, 'high')).toBe('front-high');
    expect(cameraViewPreset(0, 'eye')).toBe('');
    expect(snapAzimuth(-40)).toBe(315);
    expect(snapAzimuth(200)).toBe(180);
    expect(cameraViewLabel(180, 'high')).toBe('Reverse, high angle');
  });
  it('queues a retouch job with the view preset and names the output after it', () => {
    const s = settingsFor('angle', { cameraAzimuth: 90, cameraElevation: 'low', append: 'keep the scarf' });
    const f = buildJobs('angle', s, [IMG], fixed).jobs[0].fields;
    expect(f.preset).toBe('right-90-low');
    expect(f.append).toBe('keep the scarf');
    expect(f.prompt).toBeUndefined();
    expect(planFor('angle', s, [IMG]).outputName).toBe('photo_right-90-low.png');
    expect(runSummary('angle', s)).toMatch(/^90° right, low angle/);
  });
  it('defaults to reverse and refuses the original view', () => {
    expect(retouchPreset('angle', settingsFor('angle'))).toBe('reverse');
    const same = settingsFor('angle', { cameraAzimuth: 0, cameraElevation: 'eye' });
    expect(buildJobs('angle', same, [IMG], fixed).error).toMatch(/Move the camera/);
  });
  it('runs once per image, each as its own <image1>', () => {
    expect(buildJobs('angle', settingsFor('angle'), [IMG, IMG2], fixed).jobs[0].fields.combine).toBeUndefined();
    expect(usesReferences('angle', classify([IMG, IMG2]))).toBe(false);
  });
});

describe('loki-dream: Generate and Reimagine', () => {
  const fixed = { random: () => 0.5 };
  const gen = (over: Partial<ReturnType<typeof settingsFor>> = {}) => ({ ...settingsFor('generate'), prompt: 'a red fox in the snow', ...over });

  it('Generate needs no selection, and leaves one alone', () => {
    expect(availability('generate', classify([])).ok).toBe(true);
    expect(availability('generate', classify([AUD])).ok).toBe(true);
    const none = buildJobs('generate', gen(), [], fixed);
    const withSel = buildJobs('generate', gen(), [IMG, VID], fixed);
    expect(none.error).toBeUndefined();
    expect(none.jobs).toHaveLength(1);
    // no input at all: the server writes to the library's Generated folder
    expect(none.jobs[0].input).toBe('dream');
    expect(withSel.jobs).toEqual(none.jobs);
    expect(referenceTokens('generate', [IMG], true)).toEqual({});
  });

  it('Generate sends prompt, size, steps, seed and the negative prompt; variations are ONE run (count)', () => {
    const f = buildJobs('generate', gen({ quality: 'balanced', negative: 'blurry', aspect: 'landscape', variations: 3, seedMode: 'fixed', seed: 42 }), [], fixed).jobs;
    expect(f).toHaveLength(1);
    expect(f[0].fields).toEqual({ prompt: 'a red fox in the snow', steps: '30', negative: 'blurry', seed: '42', size: '1344x768', count: '3' });
    expect(buildJobs('generate', gen({ quality: 'fine', aspect: 'portrait' }), [], fixed).jobs[0].fields).toMatchObject({ steps: '50', size: '768x1344' });
    // one image: no count field (the engine's default)
    expect(buildJobs('generate', gen(), [], fixed).jobs[0].fields.count).toBeUndefined();
    expect(buildJobs('generate', gen(), [], fixed).jobs[0].fields.size).toBe('1024x1024');
    // up to 8 in one run
    expect(buildJobs('generate', gen({ variations: 20 }), [], fixed).jobs[0].fields.count).toBe('8');
  });

  it('Turbo sends turbo and neither steps nor the negative prompt', () => {
    const f = buildJobs('generate', gen({ quality: 'draft', negative: 'blurry' }), [], fixed).jobs[0].fields;
    expect(f.turbo).toBe('1');
    expect(f.steps).toBeUndefined();
    expect(f.negative).toBeUndefined();
    expect(stepsFor('dream', 'draft')).toBe(8);
  });

  it('Generate needs a prompt and a size', () => {
    expect(buildJobs('generate', gen({ prompt: '  ' }), [], fixed).error).toBe('Describe the picture');
    expect(buildJobs('generate', gen({ aspect: 'custom', customSize: '1x' }), [], fixed).error).toBe('Enter a width and height');
  });

  it('custom sizes snap to the model grid within about a megapixel', () => {
    expect(snapDreamSize(1024, 1024)).toEqual([1024, 1024]);
    expect(snapDreamSize(1000, 700)).toEqual([1008, 704]);
    const [w, h] = snapDreamSize(3840, 2160);
    expect(w % 16).toBe(0);
    expect(h % 16).toBe(0);
    expect(w * h).toBeLessThanOrEqual(1024 * 1024);
    expect(Math.abs(w / h - 16 / 9)).toBeLessThan(0.05);
    expect(dreamSize({ aspect: 'custom', customSize: '3840x2160' })).toEqual([w, h]);
    expect(buildJobs('generate', gen({ aspect: 'custom', customSize: '1000x700' }), [], fixed).jobs[0].fields.size).toBe('1008x704');
  });

  it('Reimagine runs once per image and variation, with the image as the start and the strength', () => {
    expect(availability('reimagine', classify([])).ok).toBe(false);
    expect(availability('reimagine', classify([VID])).ok).toBe(false);
    const s = { ...settingsFor('reimagine'), prompt: 'as an oil painting', variations: 2 };
    const { jobs } = buildJobs('reimagine', s, [IMG, IMG2, VID], fixed);
    expect(jobs).toHaveLength(4);
    expect(jobs[0].input).toBe('dream "C:/media/photo.jpg"');
    expect(jobs[2].input).toBe('dream "C:/media/other.png"');
    expect(jobs[0].fields).toMatchObject({ prompt: 'as an oil painting', strength: '0.8', steps: '30' });
    expect(jobs[0].fields.size).toBeUndefined();
    expect(jobs[0].fields.count).toBeUndefined();
    expect(jobs[0].fields.seed).not.toBe(jobs[1].fields.seed);
    expect(buildJobs('reimagine', { ...s, strength: 0.35 }, [IMG], fixed).jobs[0].fields.strength).toBe('0.35');
    expect(buildJobs('reimagine', { ...s, strength: 7 }, [IMG], fixed).jobs[0].fields.strength).toBe('1');
    expect(buildJobs('reimagine', { ...s, prompt: '' }, [IMG], fixed).error).toBe('Describe the result');
  });

  it('plans, estimates and summarises', () => {
    expect(planFor('generate', gen({ variations: 4, aspect: 'portrait' }), [])).toMatchObject({ jobCount: 1, outputs: 4, outWidth: 768, outHeight: 1344, engine: 'dream', steps: 30 });
    expect(planFor('reimagine', { ...settingsFor('reimagine'), prompt: 'x' }, [IMG], { width: 1000, height: 700 })).toMatchObject({ outputName: 'photo_dream.png', outWidth: 1008, outHeight: 704 });
    const turbo = estimateSeconds(planFor('generate', gen({ quality: 'draft' }), []));
    const fine = estimateSeconds(planFor('generate', gen({ quality: 'fine' }), []));
    expect(fine).toBeGreaterThan(turbo * 2);
    expect(runSummary('generate', gen({ quality: 'draft', aspect: 'landscape', variations: 4 }))).toBe('“a red fox in the snow” · 1344×768 · turbo · 4 variations');
    expect(runSummary('reimagine', { ...settingsFor('reimagine'), prompt: 'oil', strength: 0.85 })).toBe('“oil” · strength 0.85 · balanced');
  });
});
