// A connection only the tag and category counts use. The viewer asks for a
// screenful of them at a time and a connection runs one statement after the
// other, so on the shared one every other query, down to the thumbnail of a
// tag, waited until the last count was done.
//
// They also run one at a time. sqlite3 works on the four libuv threads that all
// connections share, and statements waiting for a busy connection each hold one,
// so four pending counts stopped every other query whatever connection it used.
import { Database } from './database';

let dbPath = '';
let lane: Promise<Database | null> | null = null;
let last: Promise<unknown> = Promise.resolve();
let generation = 0;

async function open(file: string): Promise<Database | null> {
  const db = new Database(file);
  try {
    await db.ready;
    return db;
  } catch (err) {
    console.warn('[count-lane] open failed, counting on the shared db:', err);
    db.close().catch(() => undefined);
    return null;
  }
}

export async function closeCountLane(): Promise<void> {
  // Queued counts belong to the previous library. Never reopen a connection
  // for them after a switch or during shutdown.
  generation += 1;
  last = Promise.resolve();
  const closing = lane;
  lane = null;
  const db = await closing;
  // close() waits for a running count, which can take a minute.
  db?.interrupt();
  await db?.close();
}

// Called whenever load-db (re)opens the library; the connection itself opens
// with the first count.
export function setCountDbPath(file: string): void {
  if (file === dbPath) return;
  dbPath = file;
  closeCountLane().catch(() => undefined);
}

/**
 * Run one count, after the ones asked for before it. Falls back to `shared`
 * when the counts' own connection can't be opened.
 */
export function runCount(
  shared: Database,
  sql: string,
  params: unknown[],
  name?: string
): Promise<{ count: number } | undefined> {
  const requested = generation;
  const run = async () => {
    if (requested !== generation) return undefined;
    if (dbPath) lane ??= open(dbPath);
    const db = (await lane) ?? shared;
    if (requested !== generation) return undefined;
    const result = await db.get(sql, params as any[], name);
    return requested === generation ? result : undefined;
  };
  const result = last.then(run, run);
  last = result;
  return result;
}
