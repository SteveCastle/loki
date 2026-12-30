import { mediaServerBase } from '../platform';
import { subscribeStream } from '../stream-bus';
import { isActiveJobState, type PathJob } from '../job-status';

// Outlives the palette. Events are fast, and a small status request covers
// jobs that completed before we subscribed and gaps in the shared SSE stream.
export function followConceptJob(
  jobId: string,
  token: string,
  stillCurrent: () => boolean,
  onComplete: () => void
) {
  let stopped = false;
  let timer: number;
  let failures = 0;
  const stop = () => {
    stopped = true;
    window.clearTimeout(timer);
    unsubscribe();
  };
  function check(job?: PathJob) {
    if (stopped || job?.id !== jobId || isActiveJobState(job.state)) return;
    stop();
    if (job.state === 'completed' && stillCurrent()) onComplete();
  }
  const unsubscribe = subscribeStream((type, event) => {
    if (type !== 'update') return;
    try {
      check(JSON.parse(event.data).job);
    } catch {
      // Polling can recover a missed event.
    }
  });
  async function poll() {
    if (stopped) return;
    if (!stillCurrent()) return stop();
    try {
      const result = await fetch(
        `${mediaServerBase}/api/job/${encodeURIComponent(jobId)}?tail=0`,
        {
          headers: { Authorization: `Bearer ${token}` },
          signal: AbortSignal.timeout(5000),
        }
      );
      if ([401, 403, 404].includes(result.status)) return stop();
      if (!result.ok) throw new Error('Job unavailable');
      check(await result.json());
      failures = 0;
    } catch {
      if (++failures >= 12) return stop();
    }
    if (!stopped) timer = window.setTimeout(poll, 10000);
  }
  timer = window.setTimeout(poll, 1200);
  return stop;
}
