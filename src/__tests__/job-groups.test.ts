import {
  groupCommands,
  groupJobs,
  groupSummary,
  type GroupableJob,
} from '../renderer/components/metadata/job-groups';

let n = 0;
const job = (over: Partial<GroupableJob>): GroupableJob => {
  n += 1;
  return {
    id: `job-${n}`,
    command: 'reshoot',
    state: 'completed',
    created_at: new Date(1_700_000_000_000 + n * 1000).toISOString(),
    ...over,
  };
};

describe('job groups', () => {
  it('puts the jobs of one workflow run under one entry', () => {
    const a = job({ workflow_id: 'run', command: 'dream', workflow_name: 'Music video' });
    const lone = job({});
    const b = job({ workflow_id: 'run', state: 'in_progress' });
    const c = job({ workflow_id: 'run', state: 'pending' });
    const single = job({ workflow_id: 'solo' }); // one job: not a group
    const all = [c, single, b, lone, a]; // any order
    const entries = groupJobs(all, all);
    expect(entries.map((e) => e.kind)).toEqual(['group', 'job', 'job']);
    const g = entries[0].kind === 'group' ? entries[0].group : null;
    expect(g).toMatchObject({
      id: 'run',
      name: 'Music video',
      commands: 'dream, 2 reshoot',
      total: 3,
      done: 1,
      running: 1,
      waiting: 1,
      active: true,
      state: 'in_progress',
    });
    // its jobs in the order they were queued
    expect(g?.jobs.map((j) => j.id)).toEqual([a.id, b.id, c.id]);
    expect(groupSummary(g!)).toBe('1 of 3 done · 1 running · 1 waiting');
  });

  it('keeps a filtered run under its header with the whole run counted', () => {
    const a = job({ workflow_id: 'run', state: 'error' });
    const b = job({ workflow_id: 'run' });
    const entries = groupJobs([a, b], [a]);
    expect(entries).toHaveLength(1);
    const g = entries[0].kind === 'group' ? entries[0].group : null;
    expect(g?.jobs).toHaveLength(1);
    expect(g).toMatchObject({ total: 2, failed: 1, done: 1, active: false, state: 'error', name: '' });
  });

  it('sums a run up by its commands', () => {
    expect(groupCommands(['dream', 'reshoot', 'reshoot', 'join-videos'])).toBe(
      'dream, 2 reshoot, join-videos'
    );
    expect(groupCommands(['a', 'b', 'c', 'd', 'e', 'f', 'g'])).toBe('a, b, c, d, e, f, …');
  });
});
