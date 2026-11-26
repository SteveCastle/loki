import React from 'react';
import { render, screen, fireEvent, within } from '@testing-library/react';
import '@testing-library/jest-dom';
import { TransformFlowView } from '../renderer/components/transform/flow-view';
import {
  buildJobs,
  motionStart,
  referenceTokens,
  remapTokens,
  settingsFor,
  TRACK_SOUND_KEY,
  type TransformSettings,
} from '../renderer/components/transform/intents';
import { taskFromRecord } from '../renderer/components/transform/recipe';
import { withChunks } from '../renderer/components/transform/enhance-prompt';

const IMG = 'C:/media/me.jpg';
const DANCE = 'C:/media/dance.mp4';
const CLIP = 'C:/media/other.mp4';
const SONG = 'C:/media/song.mp3';
const fixed = { random: () => 0.5 };

describe('motion track: tokens and jobs', () => {
  it('the track is <Video 1>, the other clips follow it', () => {
    const paths = [IMG, CLIP, DANCE];
    expect(referenceTokens('direct', paths, true, [], { sound: null, motion: DANCE })).toEqual({ [IMG]: '<Picture 1>', [DANCE]: '<Video 1>', [CLIP]: '<Video 2>' });
    // a track that is not among the inputs changes nothing
    expect(referenceTokens('direct', [IMG, CLIP], true, [], { sound: null, motion: DANCE })).toEqual({ [IMG]: '<Picture 1>', [CLIP]: '<Video 1>' });
  });

  it('one clip can be both tracks: its moves are <Video 1>, its sound <Audio 1>', () => {
    const t = referenceTokens('direct', [IMG, DANCE, SONG], true, [], { sound: DANCE, motion: DANCE });
    expect(t).toEqual({ [IMG]: '<Picture 1>', [DANCE]: '<Video 1>', [DANCE + TRACK_SOUND_KEY]: '<Audio 1>', [SONG]: '<Audio 2>' });
  });

  it('choosing a track renumbers the prompt so every token keeps its file', () => {
    const paths = [IMG, CLIP, DANCE];
    const text = '<Picture 1> moves like <Video 2>, beside <Video 1>.';
    expect(remapTokens(text, 'direct', paths, paths, [], [], [null, { sound: null, motion: DANCE }])).toBe('<Picture 1> moves like <Video 1>, beside <Video 2>.');
  });

  it('a Direct job sends the track; the same clip as the sound track shares its window', () => {
    const s: TransformSettings = { ...settingsFor('direct'), prompt: '<Picture 1> dances like <Video 1>.', motionTrack: { path: DANCE, start: 3.01, fit: 'pad', camera: true } };
    const f = buildJobs('direct', s, [IMG, DANCE], fixed).jobs[0].fields;
    expect(f).toMatchObject({ motiontrack: DANCE, motionstart: String(72 / 24), motionfit: 'pad', motioncamera: '1' });
    const both = { ...s, soundTrack: { path: DANCE, use: 'soundtrack' as const, start: 10 } };
    expect(buildJobs('direct', both, [IMG, DANCE], fixed).jobs[0].fields.motionstart).toBe('10');
    expect(motionStart(s.motionTrack!, { path: SONG, use: 'music', start: 10 })).toBeCloseTo(3);
    // not Direct: no track
    expect(buildJobs('alive', { ...settingsFor('alive'), motionTrack: s.motionTrack }, [IMG], fixed).jobs[0].fields.motiontrack).toBeUndefined();
  });

  it('the enhancer gets the track as motion, never a frame of it', () => {
    const s = { ...settingsFor('direct'), motionTrack: { path: DANCE, start: 2, fit: 'crop' as const }, soundTrack: { path: DANCE, use: 'soundtrack' as const, start: 5 } };
    const body = withChunks(
      { prompt: 'x', model: 'h3-video', task: 'video', references: [{ token: '<Video 1>', kind: 'video', path: DANCE }, { token: '<Audio 1>', kind: 'other', path: DANCE + TRACK_SOUND_KEY }] },
      'direct',
      s
    );
    expect(body.references).toEqual([
      { token: '<Video 1>', kind: 'video', path: DANCE, use: 'motion', start: 5, camera: false },
      { token: '<Audio 1>', kind: 'audio', path: DANCE, use: 'soundtrack', start: 5 },
    ]);
  });

  it('a saved recipe keeps its motion track; an older record names it as a track input', () => {
    const recipe = { kind: 'loki-transform', v: 1, intent: 'direct', settings: { prompt: 'x', motionTrack: { path: DANCE, start: 4, fit: 'nope', camera: true } }, paths: [IMG, DANCE] };
    expect(taskFromRecord({ meta: recipe })?.settings.motionTrack).toEqual({ path: DANCE, start: 4, fit: 'crop', camera: true });
    const rec = {
      tool: 'loki-reshoot',
      args: ['--motion-track', `${DANCE}@6`],
      prompt: '<Picture 1> dances like <Video 1>.',
      inputs: [{ tag: '<Picture 1>', path: IMG }, { tag: '<Video 1>', path: DANCE, start: 6, track: true }, { tag: '<Audio 1>', path: SONG, start: 1, track: true }],
    };
    const s = taskFromRecord(rec)?.settings;
    expect(s?.motionTrack).toEqual({ path: DANCE, start: 6, fit: 'crop' });
    expect(s?.soundTrack).toMatchObject({ path: SONG, start: 1 });
  });
});

describe('motion track: the Direct step', () => {
  const noop = jest.fn();
  function Harness({ paths, initial }: { paths: string[]; initial: Partial<TransformSettings> }) {
    const [settings, setSettings] = React.useState({ ...settingsFor('direct'), ...initial });
    return (
      <>
        <TransformFlowView
          paths={paths}
          intent="direct"
          phase="shape"
          settings={settings}
          source={{ width: 1000, height: 500 }}
          queueAhead={0}
          status="idle"
          thumbUrl={(p: string) => p}
          onSettings={(patch: Partial<TransformSettings>) => setSettings((cur) => ({ ...cur, ...patch }))}
          onIntent={noop}
          onPhase={noop}
          onRun={noop}
          onClose={noop}
          onRemovePath={noop}
          onAgain={noop}
        />
        <output data-testid="settings">{JSON.stringify({ motionTrack: settings.motionTrack, soundTrack: settings.soundTrack, prompt: settings.prompt, chunkParts: settings.chunkParts })}</output>
      </>
    );
  }
  const state = () => JSON.parse(screen.getByTestId('settings').textContent as string);

  it('offers the clips, and picking one makes it <Video 1> with its framing', () => {
    render(<Harness paths={[IMG, CLIP, DANCE]} initial={{ prompt: '<Picture 1> dances like <Video 2>.', duration: 10 }} />);
    const sources = screen.getByRole('radiogroup', { name: 'Motion track source' });
    expect(sources).not.toHaveTextContent('song');
    fireEvent.click(within(sources).getByRole('radio', { name: /dance\.mp4/ }));
    expect(state().motionTrack).toEqual({ path: DANCE, start: 0, fit: 'crop', camera: false });
    expect(state().prompt).toBe('<Picture 1> dances like <Video 1>.');
    fireEvent.click(screen.getByRole('radio', { name: /^Fit/ }));
    expect(state().motionTrack.fit).toBe('pad');
    fireEvent.click(screen.getByRole('checkbox', { name: /camera move/ }));
    expect(state().motionTrack.camera).toBe(true);
    expect(screen.getByRole('slider', { name: 'Motion window start' })).toBeInTheDocument();
    fireEvent.click(within(sources).getByRole('radio', { name: 'None' }));
    expect(state().motionTrack).toBeNull();
    expect(state().prompt).toBe('<Picture 1> dances like <Video 2>.');
  });

  it('Clear empties the shared prompt and every chunk part, and Undo brings them back', () => {
    render(<Harness paths={[IMG, DANCE]} initial={{ prompt: 'shared {chunk}', chunkParts: ['one', '', 'three'], duration: 30 }} />);
    fireEvent.click(screen.getByRole('button', { name: /Clear/ }));
    expect(state()).toMatchObject({ prompt: '', chunkParts: ['', '', ''] });
    fireEvent.click(screen.getByRole('button', { name: /Undo clear/ }));
    expect(state()).toMatchObject({ prompt: 'shared {chunk}', chunkParts: ['one', '', 'three'] });
  });

  it('the same clip as the sound track follows its window', () => {
    render(
      <Harness
        paths={[IMG, DANCE]}
        initial={{ prompt: 'x', duration: 10, soundTrack: { path: DANCE, use: 'soundtrack', start: 12, keep: true }, motionTrack: { path: DANCE, start: 0, fit: 'crop' } }}
      />
    );
    expect(screen.getByText(/also the sound track/)).toBeInTheDocument();
    expect(screen.getByRole('textbox', { name: /Motion window start/ })).toBeDisabled();
  });
});
