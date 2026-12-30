type PreviewTask = (
  signal: AbortSignal,
  background: boolean
) => Promise<string | null>;
type Job = {
  task: PreviewTask;
  controller: AbortController;
  running: boolean;
  viewers: number;
  subscribers: Set<(error: unknown, result: string | null) => void>;
};

// Share work across consumers, including different sizes of the same video.
// Keep slots open for visible tiles even while a large copy is in progress.
export class PreviewScheduler {
  private readonly jobs = new Map<string, Job>();
  private readonly visible = new Map<string, Job>();
  private readonly pending = new Map<string, Job>();
  private active = 0;
  private background = 0;

  constructor(private limit: number, private backgroundLimit: number) {}

  request(
    key: string,
    signal: AbortSignal | undefined,
    task: PreviewTask,
    foreground = !!signal
  ): Promise<string | null> {
    if (signal?.aborted) return Promise.resolve(null);
    const job: Job = this.jobs.get(key) ?? {
      task,
      controller: new AbortController(),
      running: false,
      viewers: 0,
      subscribers: new Set(),
    };
    this.jobs.set(key, job);
    if (foreground) job.viewers++;
    if (!job.running) this.enqueue(key, job);
    return new Promise((resolve, reject) => {
      const settle = (error: unknown, result: string | null) => {
        signal?.removeEventListener('abort', cancel);
        if (error) reject(error);
        else resolve(result);
      };
      const cancel = () => {
        job.subscribers.delete(settle);
        if (foreground) job.viewers--;
        if (!job.subscribers.size) {
          this.jobs.delete(key);
          this.visible.delete(key);
          this.pending.delete(key);
          job.controller.abort();
        } else if (!job.running) this.enqueue(key, job);
        settle(null, null);
      };
      signal?.addEventListener('abort', cancel, { once: true });
      job.subscribers.add(settle);
      this.drain();
    });
  }

  private enqueue(key: string, job: Job) {
    const [lane, other] = job.viewers
      ? [this.visible, this.pending]
      : [this.pending, this.visible];
    other.delete(key);
    lane.set(key, job);
  }

  private drain() {
    while (this.active < this.limit) {
      if (!this.visible.size && this.background >= this.backgroundLimit) return;
      const lane = this.visible.size ? this.visible : this.pending;
      const next = lane.entries().next();
      if (next.done) return;
      lane.delete(next.value[0]);
      void this.run(...next.value);
    }
  }

  private async run(key: string, job: Job) {
    job.running = true;
    this.active++;
    const background = !job.viewers;
    if (background) this.background++;
    try {
      const value = await job.task(job.controller.signal, background);
      for (const settle of job.subscribers) settle(null, value);
    } catch (error) {
      for (const settle of job.subscribers) settle(error, null);
    } finally {
      if (this.jobs.get(key) === job) this.jobs.delete(key);
      this.active--;
      if (background) this.background--;
      this.drain();
    }
  }
}
