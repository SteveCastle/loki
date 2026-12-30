import { mediaServerBase } from '../../platform';
import type { previewSource } from '../../context-selection';

export interface CachePolicy {
  searchHours: number;
  searchMiB: number;
  imageDays: number;
  largeDays: number;
  videoDays: number;
  maxMiB: number;
  automatic: boolean;
  observe: boolean;
  webpQuality: number;
}

type Usage = { count: number; bytes: number };
export interface CacheStatus {
  policy: CachePolicy;
  stats: Usage & {
    sources: number;
    moments: number;
    shared: number;
    protected: number;
    reclaimableBytes: number;
    byPurpose: Partial<
      Record<'file' | 'search' | 'tag' | 'pin' | 'legacy', Usage>
    >;
  };
  root: string;
  busy: boolean;
  message: string;
}

export type Maintenance =
  | 'analyze'
  | 'clean'
  | 'inventory'
  | 'reconcile'
  | 'clear-search'
  | 'rebuild'
  | 'consolidate';

type Command =
  | { action: Maintenance }
  | { action: 'save'; policy: CachePolicy }
  | { action: 'pin' | 'unpin'; items: ReturnType<typeof previewSource>[] };

const unsupported = 'Update the media server to manage thumbnail storage.';

async function request(token: string, command?: Command) {
  const response = await fetch(`${mediaServerBase}/api/thumbnails/cache`, {
    method: command ? 'POST' : 'GET',
    headers: {
      Authorization: `Bearer ${token}`,
      ...(command && { 'Content-Type': 'application/json' }),
    },
    body: command && JSON.stringify(command),
    cache: 'no-store',
    // Pinning may need to generate each missing preview before responding.
    signal:
      command && 'items' in command ? undefined : AbortSignal.timeout(15000),
    redirect: 'error',
  }).catch(() => {
    throw new Error('Cannot reach the media server. Check that it is running.');
  });
  if ([404, 405, 501].includes(response.status)) throw new Error(unsupported);
  if (response.status === 401)
    throw new Error('Sign in to the media server again.');
  if (response.status === 403)
    throw new Error('This account cannot manage thumbnail storage.');
  const data = await response.json().catch(() => null);
  if (!response.ok) {
    throw new Error(
      data?.error ||
        data?.message ||
        `Thumbnail request failed (HTTP ${response.status}).`
    );
  }
  if (!data || typeof data !== 'object') throw new Error(unsupported);
  return data;
}

export async function cacheStatus(token: string): Promise<CacheStatus> {
  const data = await request(token);
  if (!data.policy || !data.stats) throw new Error(unsupported);
  return data;
}

export async function updateCache(
  token: string,
  command: Command
): Promise<string> {
  const data = await request(token, command);
  return data.message || '';
}
