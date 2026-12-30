import crypto from 'crypto';
import fs from 'fs';
import type { Database } from './database';

async function revision(path: string) {
  const st = await fs.promises.stat(path, { bigint: true }).catch(() => null);
  return st?.isFile() && st.size > 0n
    ? { size: Number(st.size), ns: st.mtimeNs.toString() }
    : null;
}

async function digest(path: string) {
  try {
    const hash = crypto.createHash('sha256');
    for await (const part of fs.createReadStream(path)) hash.update(part);
    return hash.digest('hex');
  } catch {
    return null;
  }
}

type Row = {
  model: string;
  profile: string;
  dim: number;
  vector: Buffer;
  created_at: number | null;
  ns: string | null;
  size: number | null;
  expectedDim: number | null;
  expectedProfile: string | null;
};

function valid(row: Row) {
  if (
    !Buffer.isBuffer(row.vector) ||
    row.dim <= 0 ||
    row.vector.length !== row.dim * 4 ||
    (row.expectedDim != null && row.expectedDim !== row.dim) ||
    (row.profile && row.profile !== row.expectedProfile)
  )
    return false;
  let nonzero = false;
  for (let i = 0; i < row.vector.length; i += 4) {
    const x = row.vector.readFloatLE(i);
    if (!Number.isFinite(x)) return false;
    nonzero ||= x !== 0;
  }
  return nonzero;
}

// Read streams before taking the SQLite writer lock. Only hash a source
// when it offers a missing model and could be byte-identical to the target.
// Nanoseconds travel as text so the SQLite JS driver cannot round them.
export async function prepareMergedEmbeddings(
  db: Database,
  target: string,
  sources: string[]
) {
  const modern = !!(await db.get(
    "SELECT 1 FROM sqlite_master WHERE type='table' AND name='embedding_profiles'"
  ));
  const stamp = await revision(target);
  let targetHash: string | null | undefined;
  const missing = new Set<string>();
  const choices = new Map<string, { row: Row; path: string; ns: string }>();
  const columns = modern
    ? 'e.profile,CAST(e.source_ns AS TEXT) AS ns,e.source_size AS size,p.dim AS expectedDim,p.profile AS expectedProfile'
    : "'' AS profile,NULL AS ns,NULL AS size,NULL AS expectedDim,NULL AS expectedProfile";
  for (const path of sources) {
    const rows: Row[] = await db.all(
      `SELECT e.model,e.dim,e.vector,e.created_at,${columns} FROM media_embedding e
       ${modern ? 'LEFT JOIN embedding_profiles p ON p.model=e.model' : ''}
       WHERE e.media_path=? AND NOT EXISTS (SELECT 1 FROM media_embedding t WHERE t.media_path=? AND t.model=e.model)`,
      [path, target]
    );
    if (!rows.length) continue;
    const source = await revision(path);
    const potential = rows.filter((r) => {
      if (choices.has(r.model)) return false;
      if (r.expectedDim != null) missing.add(r.model);
      return (
        source &&
        stamp &&
        source.size === stamp.size &&
        (r.ns == null || r.ns === source.ns) &&
        (r.size == null || r.size === source.size) &&
        valid(r)
      );
    });
    if (!potential.length || !source) continue;
    if (targetHash === undefined) targetHash = await digest(target);
    if (!targetHash || targetHash !== (await digest(path))) continue;
    for (const row of potential)
      choices.set(row.model, { row, path, ns: source.ns });
  }

  return async () => {
    let count = 0;
    const current = await revision(target);
    if (stamp && current?.ns === stamp.ns && current.size === stamp.size) {
      for (const [model, { row, path, ns }] of choices) {
        const now = await revision(path);
        if (now?.ns !== ns || now.size !== stamp.size) continue;
        const result = await db.run(
          modern
            ? 'INSERT OR IGNORE INTO media_embedding(media_path,model,dim,vector,created_at,profile,source_size,source_ns) VALUES(?,?,?,?,?,?,?,?)'
            : 'INSERT OR IGNORE INTO media_embedding(media_path,model,dim,vector,created_at) VALUES(?,?,?,?,?)',
          [
            target,
            model,
            row.dim,
            row.vector,
            row.created_at,
            ...(modern ? [row.profile, stamp.size, stamp.ns] : []),
          ]
        );
        count += result.changes;
        missing.delete(model);
      }
    }
    if (modern) {
      if (count)
        await db.run('INSERT INTO embedding_changes(media_path) VALUES(?)', [
          target,
        ]);
      for (const model of missing) {
        await db.run(
          'INSERT OR IGNORE INTO embedding_repairs(media_path,model) VALUES(?,?)',
          [target, model]
        );
      }
    }
    return count;
  };
}
