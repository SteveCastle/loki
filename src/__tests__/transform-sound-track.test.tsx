import React from 'react';
import { render, screen, fireEvent, act, within } from '@testing-library/react';
import '@testing-library/jest-dom';
import { TransformFlowView } from '../renderer/components/transform/flow-view';
import {
  buildJobs,
  referenceTokens,
  remapTokens,
  reshootChunks,
  reshootFrames,
  settingsFor,
  soundChunkSpans,
  soundWindowSeconds,
  type TransformSettings,
} from '../renderer/components/transform/intents';
import { withChunks } from '../renderer/components/transform/enhance-prompt';
import { fmtTime, parseTime } from '../renderer/components/transform/sound-track';

const IMG = 'C:/media/dancer.jpg';
const SONG = 'C:/media/song.mp3';
const SONG2 = 'C:/media/other.mp3';
const CLIP = 'C:/media/interview.mp4';
const fixed = { random: () => 0.5 };

describe('sound track: tokens and jobs', () => {
  it('the track is <Audio 1>; a video track is no picture reference', () => {
    const paths = [IMG, SONG, CLIP, SONG2];
    expect(referenceTokens('direct', paths, true)).toEqual({ [IMG]: '<Picture 1>', [CLIP]: '<Video 1>', [SONG]: '<Audio 1>', [SONG2]: '<Audio 2>' });
    expect(referenceTokens('direct', paths, true, [], SONG2)).toMatchObject({ [SONG2]: '<Audio 1>', [SONG]: '<Audio 2>' });
    const byClip = referenceTokens('direct', paths, true, [], CLIP);
    expect(byClip).toEqual({ [IMG]: '<Picture 1>', [CLIP]: '<Audio 1>', [SONG]: '<Audio 2>', [SONG2]: '<Audio 3>' });
    // a track that is not among the inputs changes nothing
    expect(referenceTokens('direct', [IMG, SONG], true, [], CLIP)).toEqual({ [IMG]: '<Picture 1>', [SONG]: '<Audio 1>' });
  });

  it('choosing a track renumbers the prompt so every token keeps its file', () => {
    const paths = [IMG, SONG, CLIP];
    const text = '<Picture 1> dances to <Audio 1> like <Video 1>.';
    // the clip becomes the track: it is <Audio 1>, the song <Audio 2>, and there is no <Video 1> any more
    expect(remapTokens(text, 'direct', paths, paths, [], [], [null, CLIP])).toBe('<Picture 1> dances to <Audio 2> like <Audio 1>.');
    expect(remapTokens('<Audio 2> then <Audio 1>', 'direct', paths, paths, [], [], [CLIP, null])).toBe('<Audio 1> then <Video 1>');
  });

  it('a Direct job carries the track, its start on the frame grid and what it drives', () => {
    const s: TransformSettings = { ...settingsFor('direct'), prompt: 'She dances to <Audio 1>.', duration: 30, soundTrack: { path: SONG, use: 'music', start: 12.51 } };
    const f = buildJobs('direct', s, [IMG, SONG], fixed).jobs[0].fields;
    expect(f).toMatchObject({ soundtrack: SONG, soundstart: String(300 / 24), sounduse: 'music' });
    expect(f.soundkeep).toBeUndefined();
    const keep = buildJobs('direct', { ...s, soundTrack: { path: SONG, use: 'soundtrack', start: 0, keep: true } }, [IMG, SONG], fixed).jobs[0].fields;
    expect(keep.soundkeep).toBe('1');
    // a voice reference is not in sync: nothing to keep
    expect(buildJobs('direct', { ...s, soundTrack: { path: SONG, use: 'voice', start: 0, keep: true } }, [IMG, SONG], fixed).jobs[0].fields.soundkeep).toBeUndefined();
    // still one of the inputs (the server takes it out of the references)
    expect(buildJobs('direct', s, [IMG, SONG], fixed).jobs[0].input).toContain(SONG);
    // a start of 0 is sent too
    expect(buildJobs('direct', { ...s, soundTrack: { path: SONG, use: 'voice', start: 0 } }, [IMG, SONG], fixed).jobs[0].fields.soundstart).toBe('0');
    // a track that is no longer an input is dropped
    expect(buildJobs('direct', s, [IMG], fixed).jobs[0].fields.soundtrack).toBeUndefined();
    // only Direct has one
    expect(buildJobs('alive', { ...settingsFor('alive'), soundTrack: s.soundTrack }, [IMG, SONG], fixed).jobs[0].fields.soundtrack).toBeUndefined();
  });

  it('the window is the video’s real length, and each chunk hears its own part of it', () => {
    const s = { ...settingsFor('direct'), duration: 30 };
    expect(soundWindowSeconds(s, 'music')).toBeCloseTo(reshootFrames(30) / 24);
    expect(soundWindowSeconds({ ...s, duration: 60 }, 'voice')).toBe(30);
    const spans = soundChunkSpans(reshootChunks(reshootFrames(30)), 10);
    expect(spans[0][0]).toBe(10);
    expect(spans[spans.length - 1][1]).toBeCloseTo(10 + reshootFrames(30) / 24);
    spans.slice(1).forEach(([a], i) => expect(a).toBeCloseTo(spans[i][1]));
  });

  it('the enhancer hears the track as audio, with what it drives', () => {
    const s = { ...settingsFor('direct'), soundTrack: { path: CLIP, use: 'dialogue' as const, start: 4 } };
    const body = withChunks({ prompt: 'x', model: 'h3-video', task: 'video', references: [{ token: '<Audio 1>', kind: 'video', path: CLIP }] }, 'direct', s);
    expect(body.references[0]).toEqual({ token: '<Audio 1>', kind: 'audio', path: CLIP, use: 'dialogue', start: 4 });
  });

  it('reads and writes times as m:ss.cc', () => {
    expect(fmtTime(62.5)).toBe('1:02.50');
    expect(fmtTime(7.291666)).toBe('0:07.29');
    expect(parseTime('1:02.5')).toBe(62.5);
    expect(parseTime('62')).toBe(62);
    expect(parseTime('abc')).toBeNull();
  });
});

describe('sound track: the Direct step', () => {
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
        <output data-testid="settings">{JSON.stringify({ soundTrack: settings.soundTrack, prompt: settings.prompt })}</output>
      </>
    );
  }
  const state = () => JSON.parse(screen.getByTestId('settings').textContent as string);

  it('offers the audio files and clips, and picking one renumbers the prompt', () => {
    render(<Harness paths={[IMG, SONG, CLIP]} initial={{ prompt: 'She dances to <Audio 1> like <Video 1>.', duration: 10 }} />);
    const sources = screen.getByRole('radiogroup', { name: 'Sound track source' });
    expect(sources).toHaveTextContent('song.mp3');
    expect(sources).toHaveTextContent('interview.mp4');
    // (the clip is offered as a motion track too)
    fireEvent.click(within(sources).getByRole('radio', { name: /interview\.mp4/ }));
    const s = state();
    // a clip keeps its whole soundtrack (a music video as often as people talking)
    expect(s.soundTrack).toEqual({ path: CLIP, use: 'soundtrack', start: 0, keep: true });
    expect(s.prompt).toBe('She dances to <Audio 2> like <Audio 1>.');
    expect(screen.getByRole('slider', { name: 'Sound window start' })).toBeInTheDocument();
    fireEvent.click(screen.getByRole('radio', { name: /^Music/ }));
    expect(state().soundTrack.use).toBe('music');
    // the whole soundtrack puts the track's own sound on the result (exact joins); leaving it turns that off again
    fireEvent.click(screen.getByRole('radio', { name: /^Soundtrack/ }));
    expect(state().soundTrack.keep).toBe(true);
    expect((screen.getByRole('checkbox', { name: /track’s own sound/ }) as HTMLInputElement).checked).toBe(true);
    fireEvent.click(screen.getByRole('radio', { name: /^Dialogue/ }));
    expect(state().soundTrack.keep).toBe(false);
    fireEvent.click(screen.getByRole('radio', { name: /^Voice/ }));
    expect(screen.queryByRole('checkbox', { name: /track’s own sound/ })).toBeNull();
    fireEvent.click(within(screen.getByRole('radiogroup', { name: 'Sound track source' })).getByRole('radio', { name: 'None' }));
    expect(state().soundTrack).toBeNull();
    expect(state().prompt).toBe('She dances to <Audio 1> like <Video 1>.');
  });

  it('a long video marks its chunks in the window', () => {
    render(<Harness paths={[IMG, SONG]} initial={{ prompt: 'x', duration: 30, soundTrack: { path: SONG, use: 'music', start: 0 } }} />);
    const chunks = reshootChunks(reshootFrames(30)).length;
    expect(screen.getAllByRole('button', { name: /^Play chunk \d/ })).toHaveLength(chunks);
    // a voice reference is not in sync: no chunks
    fireEvent.click(screen.getByRole('radio', { name: /^Voice/ }));
    expect(screen.queryAllByRole('button', { name: /^Play chunk \d/ })).toHaveLength(0);
  });

  it('Next makes the window right after this one, to the frame, with no drift over many steps', () => {
    render(<Harness paths={[IMG, SONG]} initial={{ prompt: 'x', duration: 5, soundTrack: { path: SONG, use: 'soundtrack', start: 3, keep: true } }} />);
    const next = screen.getByRole('button', { name: /Next/ });
    for (let i = 0; i < 25; i += 1) fireEvent.click(next);
    // 25 windows of 124 frames after frame 72: exactly frame 72 + 3100
    expect(state().soundTrack.start * 24).toBe(72 + 25 * reshootFrames(5));
  });

  it('the start moves on the frame grid: typed, by key, window by window', () => {
    render(<Harness paths={[IMG, SONG]} initial={{ prompt: 'x', duration: 5, soundTrack: { path: SONG, use: 'music', start: 0 } }} />);
    const input = screen.getByLabelText('Sound window start (m:ss.cc)');
    fireEvent.focus(input);
    fireEvent.change(input, { target: { value: '0:07.3' } });
    fireEvent.keyDown(input, { key: 'Enter' });
    expect(state().soundTrack.start).toBe(175 / 24);
    const slider = screen.getByRole('slider', { name: 'Sound window start' });
    fireEvent.keyDown(slider, { key: 'ArrowRight' });
    expect(state().soundTrack.start).toBe(176 / 24);
    fireEvent.keyDown(slider, { key: 'ArrowLeft', shiftKey: true });
    expect(state().soundTrack.start).toBe(152 / 24);
    // Next: the window after this one (the track's length is not known in jsdom, so nothing clamps it)
    act(() => {
      fireEvent.click(screen.getByRole('button', { name: /Next/ }));
    });
    expect(state().soundTrack.start).toBeCloseTo(152 / 24 + reshootFrames(5) / 24);
  });

  it('with a track, the clips’ own soundtracks are off', () => {
    render(<Harness paths={[IMG, CLIP, SONG]} initial={{ prompt: 'x', soundTrack: { path: SONG, use: 'music', start: 0 } }} />);
    fireEvent.click(screen.getByRole('button', { name: /More options/ }));
    const box = screen.getByRole('checkbox', { name: /soundtracks of reference clips/ }) as HTMLInputElement;
    expect(box.disabled).toBe(true);
    expect(box.checked).toBe(false);
  });
});
