/**
 * Workflow runs in the job queue: the jobs one run of a graph queued share a
 * `workflow_id`, and the queue shows them as one entry that folds its jobs
 * away (collapsed until opened) and cancels or removes them together. Pure
 * functions; the server's Jobs page groups the same way (jobs_page.go).
 */

export type GroupableJob = {
  id: string;
  command: string;
  state: string;
  created_at: string;
  workflow_id?: string;
  /** The saved workflow's name, when the server knows it. */
  workflow_name?: string;
};

export type JobGroup<J extends GroupableJob> = {
  id: string;
  /** The workflow's name, else '' (the caller shows `commands`). */
  name: string;
  /** What the run is made of: "dream, 6 reshoot, join-videos". */
  commands: string;
  /** Its jobs that pass the filters, in the order they were queued. */
  jobs: J[];
  /** Counts over the whole run, whatever the filters show. */
  total: number;
  done: number;
  running: number;
  waiting: number;
  failed: number;
  stopped: number;
  /** Something is still queued, running or paused. */
  active: boolean;
  /** The header's state, as a job state. */
  state: string;
  /** When its first and its newest job were queued (ms). */
  firstAt: number;
  lastAt: number;
};

export type JobEntry<J extends GroupableJob> =
  | { kind: 'job'; job: J }
  | { kind: 'group'; group: JobGroup<J> };

const WAITING = new Set(['pending', 'paused']);
const at = (j: GroupableJob) => Date.parse(j.created_at) || 0;

/** "dream, 6 reshoot, join-videos": a run's commands in the order they were queued. */
export function groupCommands(commands: string[]): string {
  const n = new Map<string, number>();
  commands.forEach((c) => n.set(c, (n.get(c) || 0) + 1));
  const parts = [...n.entries()].map(([c, k]) => (k > 1 ? `${k} ${c}` : c));
  return parts.length > 6 ? [...parts.slice(0, 6), '…'].join(', ') : parts.join(', ');
}

/**
 * The queue's entries: every job of `shown` once, alone or inside its run's
 * group. A run is a group when it has two jobs or more among `all` (so a
 * filter that leaves one of them still shows it under its run).
 */
export function groupJobs<J extends GroupableJob>(all: J[], shown: J[]): JobEntry<J>[] {
  const members = new Map<string, J[]>();
  all.forEach((j) => {
    if (!j.workflow_id) return;
    const list = members.get(j.workflow_id);
    if (list) list.push(j);
    else members.set(j.workflow_id, [j]);
  });
  const groups = new Map<string, JobGroup<J>>();
  const entries: JobEntry<J>[] = [];
  shown.forEach((job) => {
    const run = job.workflow_id ? members.get(job.workflow_id) : undefined;
    if (!run || run.length < 2) {
      entries.push({ kind: 'job', job });
      return;
    }
    let g = groups.get(job.workflow_id as string);
    if (!g) {
      const ordered = [...run].sort((a, b) => at(a) - at(b));
      const count = (test: (s: string) => boolean) => run.filter((j) => test(j.state)).length;
      const running = count((s) => s === 'in_progress');
      const waiting = count((s) => WAITING.has(s));
      const failed = count((s) => s === 'error');
      const stopped = count((s) => s === 'cancelled');
      let state = 'completed';
      if (running) state = 'in_progress';
      else if (waiting) state = 'pending';
      else if (failed) state = 'error';
      else if (stopped) state = 'cancelled';
      g = {
        id: job.workflow_id as string,
        name: run.find((j) => j.workflow_name)?.workflow_name || '',
        commands: groupCommands(ordered.map((j) => j.command)),
        jobs: [],
        total: run.length,
        done: count((s) => s === 'completed'),
        running,
        waiting,
        failed,
        stopped,
        active: running + waiting > 0,
        state,
        firstAt: at(ordered[0]),
        lastAt: at(ordered[ordered.length - 1]),
      };
      groups.set(g.id, g);
      entries.push({ kind: 'group', group: g });
    }
    g.jobs.push(job);
  });
  groups.forEach((g) => g.jobs.sort((a, b) => at(a) - at(b)));
  return entries;
}

/** "3 of 40 done · 1 running · 36 waiting": a group's counts in words. */
export function groupSummary(g: Pick<JobGroup<GroupableJob>, 'total' | 'done' | 'running' | 'waiting' | 'failed' | 'stopped'>): string {
  const parts = [`${g.done} of ${g.total} done`];
  if (g.running) parts.push(`${g.running} running`);
  if (g.waiting) parts.push(`${g.waiting} waiting`);
  if (g.failed) parts.push(`${g.failed} failed`);
  if (g.stopped) parts.push(`${g.stopped} cancelled`);
  return parts.join(' · ');
}
