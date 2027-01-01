import { Database } from './database';
import { prepareMergedEmbeddings } from './merge-embeddings';
import path from 'path';
import crypto from 'crypto';
import * as clipboard from './clipboard';
import type Store from 'electron-store';
import { asyncCreateThumbnail } from './image-processing';
import {
  checkSearchPreviewPath,
  scheduleSearchPreviewCleanup,
  searchPreviewBase,
  thumbnailTiers,
} from './search-preview-cache';
import { getFileType } from '../file-types';
import { IpcMainInvokeEvent, shell } from 'electron';
import fs from 'fs';
import { isNetworkPath } from './network-drive-cache';
import { buildMediaQuery, FilteringMode } from './query-sql';
import { runMediaQuery } from './media-query-lanes';
import type { Predicate } from '../renderer/query/types';

import { ManagedPreviews, existingObject, objectPaths, PreviewItem } from './managed-previews';
import { PreviewScheduler } from '../preview-scheduler';

const requests = new PreviewScheduler(16, 4);
const networkGeneration = new PreviewScheduler(3, 2);
const localGeneration = new PreviewScheduler(6, 3);
// Once handed to an Electron worker a transcode can't be interrupted. Reuse
// that write if a tile scrolls back before the worker finishes.
const writers = new Map<string, Promise<string>>();

type LoadMediaInput = [string[], string];

function createHash(input: string) {
  const hash = crypto.createHash('sha256');
  hash.update(input);
  return hash.digest('hex');
}

function getMediaCachePath(
  mediaPath: string,
  basePath: string,
  cache: string,
  timeStamp: number
) {
  // Parts of the thumbnail path. The filename is a sha256 hash of the input path.
  const thumbnailBasePath = path.join(basePath, cache);
  const thumbnailFileName = createHash(
    mediaPath + (timeStamp ? timeStamp.toString() : '')
  );
  const thumbnailFullPath = thumbnailBasePath + '/' + thumbnailFileName;
  const isVideo = getFileType(mediaPath, true) === 'video';
  if (isVideo) {
    return thumbnailFullPath + '.mp4';
  }
  return thumbnailFullPath;
}

async function checkIfMediaCacheExists(cachePath: string): Promise<boolean> {
  try {
    await fs.promises.access(cachePath);
  } catch {
    return false;
  }
  // Frameless .mp4 thumbnails (empty mdat box) were cached by older builds
  // for single-frame GIFs — ffmpeg exits 0 after seeking past the only
  // frame. Treat them as missing so they get regenerated.
  if (path.extname(cachePath).toLowerCase() === '.mp4') {
    return mp4ThumbnailHasFrames(cachePath);
  }
  return true;
}

// Scans top-level MP4 boxes for an mdat with a non-empty payload.
async function mp4ThumbnailHasFrames(filePath: string): Promise<boolean> {
  let buf: Buffer;
  try {
    buf = await fs.promises.readFile(filePath);
  } catch {
    return false;
  }
  let offset = 0;
  while (offset + 8 <= buf.length) {
    let size = buf.readUInt32BE(offset);
    const boxType = buf.toString('ascii', offset + 4, offset + 8);
    let payload = size - 8;
    if (size === 0) {
      // box extends to end of file
      size = buf.length - offset;
      payload = size - 8;
    } else if (size === 1) {
      // 64-bit largesize follows the type
      if (offset + 16 > buf.length) return false;
      size = Number(buf.readBigUInt64BE(offset + 8));
      payload = size - 16;
    }
    if (boxType === 'mdat' && payload > 0) return true;
    if (size < 8) return false;
    offset += size;
  }
  return false;
}

function parseSearchString(search: string): string[] {
  const tokens: string[] = [];
  let current = '';
  let inQuotes = false;

  for (let i = 0; i < search.length; i++) {
    const c = search[i];

    if (c === '"') {
      // Toggle inQuotes on/off
      inQuotes = !inQuotes;
    } else if (/\s/.test(c) && !inQuotes) {
      // Whitespace outside quotes => new token boundary
      if (current.trim()) {
        tokens.push(current);
      }
      current = '';
    } else {
      // Accumulate character
      current += c;
    }
  }

  // Push the last token if present
  if (current.trim()) {
    tokens.push(current);
  }

  return tokens;
}

const loadMediaByDescriptionSearch =
  (db: Database) => async (_: IpcMainInvokeEvent, args: any[]) => {
    const search = args[0] || '';
    const tags = args[1] || [];
    const filteringMode = args[2] || 'EXCLUSIVE';
    console.log('loadMediaByDescriptionSearch', search, tags, filteringMode);
    // 1) Tokenize: respect quoted phrases
    const rawTokens = parseSearchString(search);

    // 2) Build up WHERE clauses
    const whereClauses: string[] = [];
    const params: string[] = [];

    for (let token of rawTokens) {
      if (!token) continue;

      // Check if token is excluded (leading '-')
      let isExclude = false;
      if (token.startsWith('-')) {
        isExclude = true;
        token = token.slice(1).trim();
      }

      // Identify columns to search
      let columns: Array<'description' | 'path' | 'tag' | 'hash'> = [];

      // Check for column-specific prefixes
      if (token.startsWith('description:')) {
        columns = ['description'];
        token = token.replace(/^description:/, '').trim();
      } else if (token.startsWith('tag:')) {
        columns = ['tag'];
        token = token.replace(/^tag:/, '').trim();
      } else if (token.startsWith('path:')) {
        columns = ['path'];
        token = token.replace(/^path:/, '').trim();
      } else if (token.startsWith('hash:')) {
        columns = ['hash'];
        token = token.replace(/^hash:/, '').trim();
      } else {
        // No prefix => search in all three
        columns = ['description', 'path', 'tag'];
      }

      // If the token ended up empty after stripping prefixes, skip
      if (!token) continue;

      // We'll accumulate sub-expressions for these columns
      const subExprs: string[] = [];
      const likeParam = `%${token}%`;

      for (const col of columns) {
        if (col === 'description') {
          if (isExclude) {
            subExprs.push('(media.description NOT LIKE ?)');
            params.push(likeParam);
          } else {
            subExprs.push('(media.description LIKE ?)');
            params.push(likeParam);
          }
        } else if (col === 'path') {
          if (isExclude) {
            subExprs.push('(media.path NOT LIKE ?)');
            params.push(likeParam);
          } else {
            subExprs.push('(media.path LIKE ?)');
            params.push(likeParam);
          }
        } else if (col === 'hash') {
          if (isExclude) {
            subExprs.push('(media.hash NOT LIKE ?)');
            params.push(likeParam);
          } else {
            subExprs.push('(media.hash LIKE ?)');
            params.push(likeParam);
          }
        } else if (col === 'tag') {
          if (isExclude) {
            // Must NOT have this tag
            subExprs.push(`
            NOT EXISTS (
              SELECT 1 FROM media_tag_by_category mtc
              WHERE mtc.media_path = media.path
                AND mtc.tag_label LIKE ?
            )
          `);
            params.push(likeParam);
          } else {
            // Must have this tag
            subExprs.push(`
            EXISTS (
              SELECT 1 FROM media_tag_by_category mtc
              WHERE mtc.media_path = media.path
                AND mtc.tag_label LIKE ?
            )
          `);
            params.push(likeParam);
          }
        }
      }

      // If multiple columns, for "includes" we OR them; for "excludes" we AND them.
      // e.g. a no-prefix token "foo" => (description LIKE ? OR path LIKE ? OR tag LIKE ?)
      //      an exclude token "-foo" => (description NOT LIKE ? AND path NOT LIKE ? AND NOT EXISTS ... )
      let combined: string;
      if (columns.length > 1) {
        if (isExclude) {
          combined = '(' + subExprs.join(' AND ') + ')';
        } else {
          combined = '(' + subExprs.join(' OR ') + ')';
        }
      } else {
        // Only one sub-expression
        combined = subExprs[0];
      }

      whereClauses.push(combined);
    }

    // 3) Add tag filtering conditions if tags are provided
    if (tags && tags.length > 0) {
      if (filteringMode === 'EXCLUSIVE') {
        // For exclusive mode, media must have ALL specified tags
        for (const tag of tags) {
          whereClauses.push(`
            EXISTS (
              SELECT 1 FROM media_tag_by_category mtc
              WHERE mtc.media_path = media.path
                AND mtc.tag_label = ?
            )
          `);
          params.push(tag);
        }
      } else {
        // For inclusive mode, media must have ANY of the specified tags
        const tagConditions = tags.map(() => `mtc.tag_label = ?`).join(' OR ');
        whereClauses.push(`
          EXISTS (
            SELECT 1 FROM media_tag_by_category mtc
            WHERE mtc.media_path = media.path
              AND (${tagConditions})
          )
        `);
        params.push(...tags);
      }
    }

    // Combine all conditions with AND
    const whereClause = whereClauses.length
      ? `WHERE ${whereClauses.join(' AND ')}`
      : '';

    // Project only the columns the renderer actually consumes. The original
    // `SELECT DISTINCT media.*` pulled the BLOB `preview` column, the full
    // `transcript` text, and both thumbnail paths back over IPC for every
    // match — for a search that returned 341k rows the payload was hundreds
    // of MB. The renderer maps the result to {path, weight, ...} where the
    // useful fields are path / elo / height / width / description.
    //
    // DISTINCT was unnecessary too: this query has no joins (tag conditions
    // are EXISTS subqueries), so each media row appears at most once.
    const sql = `
    SELECT media.path, media.description, media.elo, media.battles, media.height, media.width, media.mtime AS modified_ms
    FROM media
    ${whereClause}
  `;

    try {
      const mediaRows = await db.all(
        sql,
        params,
        'loadMediaByDescriptionSearch'
      );

      const library = mediaRows.map((m: any) => ({
        path: m.path,
        description: m.description,
        elo: m.elo,
        battles: m.battles,
        modifiedMs: m.modified_ms ?? 0,
        height: m.height,
        width: m.width,
      }));

      return { library, cursor: 0 };
    } catch (error) {
      console.error('Error in loadMediaByDescriptionSearch:', error);
      throw error;
    }
  };

const loadMediaByQuery =
  (db: Database) => async (event: IpcMainInvokeEvent, args: any[]) => {
    const predicates = (args[0] || []) as Predicate[];
    const mode = (args[1] || 'AND') as FilteringMode;
    const { sql, params } = buildMediaQuery(predicates, mode);
    try {
      // The window's own interruptible lane (latest-wins), not the shared
      // connection — see media-query-lanes.ts.
      const mediaRows = await runMediaQuery(event.sender, db, sql, params);
      if (!Array.isArray(mediaRows)) return mediaRows; // QUERY_CANCELLED
      const library = mediaRows.map((m: any) => ({
        path: m.path,
        elo: m.elo,
        battles: m.battles,
        modifiedMs: m.modified_ms ?? 0,
        height: m.height,
        width: m.width,
        weight: m.weight ?? undefined,
        tagLabel: m.tag_label ?? undefined,
        timeStamp: m.time_stamp ?? undefined,
        mtimeMs: m.created_at || 0,
      }));
      return { library, cursor: 0 };
    } catch (error) {
      console.error('Error in loadMediaByQuery:', error);
      throw error;
    }
  };

const loadMediaByTags =
  (db: Database) => async (_: IpcMainInvokeEvent, args: LoadMediaInput) => {
    const tableName = 'media_tag_by_category';
    let sql = `SELECT mtc.media_path, mtc.tag_label, mtc.category_label, mtc.weight, mtc.time_stamp, mtc.created_at, m.height, m.width, m.elo, m.battles, m.mtime AS modified_ms FROM ${tableName} mtc left join media m on m.path = mtc.media_path`;
    const tags = args[0];
    const mode = args[1];
    const params: string[] = [];
    const conditions = tags.map((tag: string) => {
      return {
        column: 'tag_label',
        operator: '=',
        value: tag,
      };
    });

    if (conditions && conditions.length > 0) {
      sql += ' WHERE';

      // Generate the WHERE clause dynamically
      conditions.forEach((condition: any, index: number) => {
        const { column, operator, value } = condition;
        sql += ` ${column} ${operator} $${index + 1}`;
        params.push(value);

        if (index !== conditions.length - 1) {
          sql += ' OR';
        }
      });
    }
    sql += ` GROUP BY media_path`;
    if (conditions.length <= 1) {
      sql += `, time_stamp`;
    }
    sql += ` HAVING COUNT(DISTINCT tag_label) = ${
      mode === 'AND' ? conditions.length : 1
    }`;
    sql += ` ORDER BY weight;`;
    console.log('SQL', sql, params);
    try {
      const media = await db.all(sql, params, 'loadMediaByTags');

      const library = media.map((media) => ({
        path: media.media_path,
        weight: media.weight,
        mtimeMs: media.created_at || 0,
        modifiedMs: media.modified_ms ?? 0,
        timeStamp: media.time_stamp,
        elo: media.elo,
        battles: media.battles,
        tagLabel: media.tag_label,
        height: media.height,
        width: media.width,
      }));
      return { library, cursor: 0 };
    } catch (e) {
      console.log(e);
    }
  };

type FetchMediaPreviewInput = [
  filePath: string,
  cache?: string,
  timeStamp?: number,
  searchPreview?: boolean,
  requestId?: string
];

function previewFiles(dbPath: string, item: PreviewItem) {
  const libraryDir = path.dirname(dbPath);
  const base = item.searchPreview ? searchPreviewBase(libraryDir) : libraryDir;
  const legacy = [getMediaCachePath(item.path, base, item.cache, item.timeStamp)];
  if (legacy[0].endsWith('.mp4') && item.cache !== 'thumbnail_path_100') {
    const other = item.cache === 'thumbnail_path_600' ? 'thumbnail_path_1200' : 'thumbnail_path_600';
    legacy.push(getMediaCachePath(item.path, base, other, item.timeStamp));
  } else if (!legacy[0].endsWith('.mp4')) {
    legacy.push(legacy[0] + '.png', legacy[0] + '.webp');
  }
  return { libraryDir, base, objects: objectPaths(dbPath, item), legacy };
}

async function resolvePreview(
  service: ManagedPreviews, item: PreviewItem,
  consumer?: AbortSignal, force = false
) {
  if (!thumbnailTiers.some(tier => tier === item.cache) || !Number.isFinite(item.timeStamp)) {
    throw new Error('Invalid thumbnail request');
  }
  const { dbPath } = service;
  const { libraryDir, base, objects, legacy } = previewFiles(dbPath, item);
  const regenerate = force || service.regenerate;
  const key = JSON.stringify([dbPath, objects[0], !!item.searchPreview, regenerate]);
  return requests.request(key, consumer, async (signal, background) => {
    // A managed search can reuse an earlier tag preview in a regular tier.
    // Never generate a search result there when working offline.
    const candidates = [...objects, ...legacy];
    if (item.searchPreview) {
      candidates.push(...previewFiles(dbPath, { ...item, searchPreview: false }).legacy);
    }
    const remote = await service.resolve(item, candidates, signal, background, regenerate);
    if (signal.aborted) return null;
    if (remote) return remote;
    if (!regenerate) {
      const object = await existingObject(service.candidates(objects));
      if (object) {
        service.touch([item]);
        return object;
      }
    }
    if (item.searchPreview) {
      await checkSearchPreviewPath(libraryDir, item.cache, legacy[0]);
      void scheduleSearchPreviewCleanup(libraryDir, legacy[0]);
    }
    if (!regenerate) {
      for (const file of legacy) {
        if (signal.aborted) return null;
        if (item.searchPreview && !await checkSearchPreviewPath(libraryDir, path.basename(path.dirname(file)), file)) continue;
        if (await checkIfMediaCacheExists(file)) {
          service.touch([item]);
          return file;
        }
      }
    }
    if (signal.aborted) return null;
    const queue = isNetworkPath(item.path) ? networkGeneration : localGeneration;
    return queue.request(legacy[0], signal, async () => {
      const writing = writers.get(legacy[0]);
      if (writing) return writing;
      const result = (async () => {
        await asyncCreateThumbnail(item.path, base, item.cache, item.timeStamp);
        return legacy[0];
      })();
      writers.set(legacy[0], result);
      try {
        return await result;
      } finally {
        writers.delete(legacy[0]);
      }
    }, !background);
  });
}

const fetchMediaPreview =
  (db: Database, store: Store, service = new ManagedPreviews(store.get('dbPath') as string, store)) =>
  async (event: IpcMainInvokeEvent, args: FetchMediaPreviewInput) => {
    const [filePath, cache, timeStamp, searchPreview, requestId] = args;
    const id = requestId && event.sender.id + ':' + requestId;
    const signal = id ? service.subscribe(id) : undefined;
    try {
      const file = await resolvePreview(service, {
        path: filePath, cache: cache || 'thumbnail_path_600',
        timeStamp: timeStamp || (searchPreview ? -1 : 0),
        searchPreview: searchPreview === true,
      }, signal);
      return file || ''; // Preload maps canceled requests to null.
    } finally {
      if (id) service.unsubscribe(id);
    }
  };

// The renderer sends the full path array as `args` (see invoke wrapper in
// renderer/platform.ts). Reading args[0] would silently drop everything
// after the first path — that's the bug that made Ctrl+Shift+C
// (copyAllSelectedFiles) only place a single file on the clipboard.
type CopyFileIntoClipboardInput = string[];
const copyFileIntoClipboard =
  () => async (_: IpcMainInvokeEvent, args: CopyFileIntoClipboardInput) => {
    const filePaths = args ?? [];
    console.log('copying files into clipboard', filePaths.length, filePaths);
    clipboard.writeFilePaths(filePaths);
    console.log('copied files into clipboard');
  };

// Elo K-factor by battles played: provisional ratings move fast, established
// ones stabilise. Mirrored in the Go media-server (battle_api.go) — keep the
// schedules identical or shared databases drift.
const battleKFactor = (n: number) => (n < 10 ? 48 : n < 30 ? 24 : 12);

const DEFAULT_ELO = 1500;

// record-battle args: [winnerPath, loserPath, outcome?] where outcome is the
// winner's score: 1 (default) or 0.5 for a draw. The client only reports who
// won; the Elo math runs here inside a transaction so concurrent voters can't
// clobber each other with stale ratings, and every vote lands in the
// append-only battle log (media.elo is a derived cache of that log).
type RecordBattleInput = [string, string, number?];
const recordBattle =
  (db: Database) => async (_: IpcMainInvokeEvent, args: RecordBattleInput) => {
    const [winnerPath, loserPath] = args;
    const outcome = args[2] ?? 1;
    if (!winnerPath || !loserPath || winnerPath === loserPath) {
      throw new Error('record-battle: two distinct paths required');
    }
    if (outcome !== 1 && outcome !== 0.5) {
      throw new Error('record-battle: outcome must be 1 or 0.5');
    }
    return db.withTransaction(async () => {
      const readSide = async (path: string) => {
        const row = await db.get(
          `SELECT elo FROM media WHERE path = ?`,
          [path],
          'recordBattle:elo'
        );
        const count = await db.get(
          `SELECT COUNT(*) AS n FROM battle WHERE winner_path = ? OR loser_path = ?`,
          [path, path],
          'recordBattle:matches'
        );
        return { elo: row?.elo ?? DEFAULT_ELO, matches: count?.n ?? 0 };
      };
      const winner = await readSide(winnerPath);
      const loser = await readSide(loserPath);

      const expectedWinner = 1 / (1 + 10 ** ((loser.elo - winner.elo) / 400));
      const winnerElo =
        winner.elo + battleKFactor(winner.matches) * (outcome - expectedWinner);
      const loserElo =
        loser.elo +
        battleKFactor(loser.matches) * (1 - outcome - (1 - expectedWinner));

      // wins/losses/battles are convenience counters for display and pairing;
      // draws bump only battles. The battle log is the authoritative record,
      // so battles is (re)set from the fresh log count — self-healing for
      // rows written before the log existed.
      const winInc = outcome === 1 ? 1 : 0;
      const upsert = `INSERT INTO media (path, elo, wins, losses, battles) VALUES (?, ?, ?, ?, ?)
        ON CONFLICT(path) DO UPDATE SET
          elo = excluded.elo,
          wins = COALESCE(wins, 0) + ?,
          losses = COALESCE(losses, 0) + ?,
          battles = excluded.battles`;
      await db.run(
        upsert,
        [winnerPath, winnerElo, winInc, 0, winner.matches + 1, winInc, 0],
        'recordBattle:winner'
      );
      await db.run(
        upsert,
        [loserPath, loserElo, 0, winInc, loser.matches + 1, 0, winInc],
        'recordBattle:loser'
      );
      await db.run(
        `INSERT INTO battle
          (winner_path, loser_path, outcome,
           winner_elo_before, loser_elo_before, winner_elo_after, loser_elo_after, created_at)
         VALUES (?, ?, ?, ?, ?, ?, ?, ?)`,
        [
          winnerPath,
          loserPath,
          outcome,
          winner.elo,
          loser.elo,
          winnerElo,
          loserElo,
          Date.now(),
        ],
        'recordBattle:log'
      );
      return {
        winnerPath,
        winnerElo,
        winnerMatches: winner.matches + 1,
        loserPath,
        loserElo,
        loserMatches: loser.matches + 1,
      };
    });
  };

type UpdateDescriptionInput = [string, string];

const updateDescription =
  (db: Database) =>
  async (_: IpcMainInvokeEvent, args: UpdateDescriptionInput) => {
    const filePath = args[0];
    const description = args[1];
    db.run('UPDATE media SET description = ? WHERE path = ?', [
      description,
      filePath,
    ]);
  };

// updateTranscript stores the media transcript column: for images, the text
// captured from the picture (video/audio speech transcripts are .vtt files).
const updateTranscript =
  (db: Database) =>
  async (_: IpcMainInvokeEvent, args: UpdateDescriptionInput) => {
    db.run('UPDATE media SET transcript = ? WHERE path = ?', [
      args[1],
      args[0],
    ]);
  };

// removeFileFromDisk: trash the file, falling back to unlink. A file that is
// ALREADY gone counts as removed — trashItem can throw on network drives after
// the file has vanished, and the unlink fallback then reports ENOENT. Treating
// that as a failure skipped the database cleanup that follows, leaving rows for
// files that no longer exist (still matched by path search). Any other failure
// still throws so the rows stay.
async function removeFileFromDisk(filePath: string): Promise<void> {
  try {
    await shell.trashItem(filePath);
    console.log('File was moved to the trash');
  } catch {
    console.error('Error trashing file, trying unlink:');
    try {
      await fs.promises.unlink(filePath);
    } catch (e) {
      if ((e as NodeJS.ErrnoException)?.code !== 'ENOENT') throw e;
    }
  }
}

type DeleteMediaInput = [string];
const deleteMedia =
  (db: Database) => async (_: IpcMainInvokeEvent, args: DeleteMediaInput) => {
    const filePath = args[0];
    await removeFileFromDisk(filePath);
    // Same cleanup as forgetMedia: every index that stores the path (tags,
    // embeddings, faces + their assertions, scan markers, battle log) — not
    // just the media row. Runs only once the file is actually gone (including
    // "was already gone"); if the file is stuck for any other reason the rows
    // stay so the item remains recoverable via the media-unavailable panel.
    return eraseMediaReferences(db, filePath);
  };

// moveMedia: the bookkeeping half of moving a file on disk — re-point every
// database reference from one path to another. The filesystem is never
// touched; the caller has already moved the file(s).
//
// This mirrors the media-server's media.MovePath (POST /api/media/move) so
// both environments behave identically; the viewer can't call that endpoint
// because it runs against its own SQLite connection with no server required.
// Keep the two in step — the table list below is the whole contract.
type MoveMediaInput = [string, string, boolean?, boolean?];
export interface MoveMediaResult {
  from: string;
  to: string;
  prefix: boolean;
  dryRun: boolean;
  /** Media rows whose path changed — "how many files moved". */
  items: number;
  /** Rows updated per "table.column"; a missing key means the table is absent. */
  rows: Record<string, number>;
  total: number;
  conflicts?: string[];
}

// Every column in the schema that stores a media path. A missing entry here is
// a silently orphaned reference — the exact bug this replaces (the old
// "Find Media" rewrote media_tag_by_category and nothing else, so a found file
// kept its tags but lost its media row, ratings, embedding, and faces).
const MOVABLE_PATH_COLUMNS: Array<{ table: string; column: string }> = [
  { table: 'media', column: 'path' },
  { table: 'media_tag_by_category', column: 'media_path' },
  { table: 'media_embedding', column: 'media_path' },
  { table: 'embedding_repairs', column: 'media_path' },
  // All frame and motion vectors reference video_index_state.id. Cue
  // vectors use video_transcript_state.id. Keep these IDs stable on moves.
  { table: 'video_index_state', column: 'media_path' },
  { table: 'video_transcript_state', column: 'media_path' },
  { table: 'face', column: 'media_path' },
  { table: 'face_scan', column: 'media_path' },
  { table: 'battle', column: 'winner_path' },
  { table: 'battle', column: 'loser_path' },
  { table: 'duplicate_member', column: 'media_path' },
  { table: 'duplicate_group', column: 'anchor_path' },
];

/** Thrown when the destination already belongs to another media row. */
export class MoveConflictError extends Error {
  constructor(public conflicts: string[]) {
    super(
      conflicts.length === 1
        ? `destination already exists in the library: ${conflicts[0]}`
        : `${
            conflicts.length
          } destination paths already exist in the library (e.g. ${conflicts
            .slice(0, 3)
            .join(', ')})`
    );
    this.name = 'MoveConflictError';
  }
}

// Sentinel that unwinds withTransaction so a dry run rolls back after doing
// the real work — the reported counts are then exactly what a real run changes.
class DryRunRollback extends Error {}

/** Strip trailing separators so "/photos/" and "/photos" are one folder. */
function trimTrailingSeparators(p: string): string {
  const trimmed = p.replace(/[\\/]+$/, '');
  return trimmed === '' || trimmed.endsWith(':') ? p : trimmed;
}

// Segment-aligned prefix match: "/a/foo" must not drag "/a/foobar" along, so a
// prefix only matches when the next character is a separator. substr()
// comparison rather than LIKE — SQLite's LIKE is case-insensitive for ASCII
// and would need % and _ escaped.
function matchClause(
  col: string,
  from: string,
  prefix: boolean
): { where: string; args: unknown[] } {
  if (!prefix) return { where: `${col} = ?`, args: [from] };
  const n = [...from].length + 1; // +1 for the separator character
  return {
    where: `(${col} = ? OR substr(${col}, 1, ?) = ? OR substr(${col}, 1, ?) = ?)`,
    args: [from, n, `${from}/`, n, `${from}\\`],
  };
}

// The new value. In prefix mode the tail (separator included, so the stored
// separator style survives) is kept.
function rewriteExpr(
  col: string,
  from: string,
  to: string,
  prefix: boolean
): { expr: string; args: unknown[] } {
  if (!prefix) return { expr: '?', args: [to] };
  return { expr: `? || substr(${col}, ?)`, args: [to, [...from].length + 1] };
}

const moveMedia =
  (db: Database) =>
  async (
    _: IpcMainInvokeEvent,
    args: MoveMediaInput
  ): Promise<MoveMediaResult> => {
    const from = trimTrailingSeparators((args[0] ?? '').trim());
    const to = trimTrailingSeparators((args[1] ?? '').trim());
    const prefix = !!args[2];
    const dryRun = !!args[3];

    if (!from || !to) throw new Error('both from and to paths are required');
    if (from === to) throw new Error('from and to are the same path');
    if (prefix && (to.startsWith(`${from}/`) || to.startsWith(`${from}\\`))) {
      // Moving /a into /a/b would rewrite the destination again on the same
      // pass and produce nonsense like /a/b/b.
      throw new Error(`destination "${to}" is inside the source "${from}"`);
    }

    const result: MoveMediaResult = {
      from,
      to,
      prefix,
      dryRun,
      items: 0,
      rows: {},
      total: 0,
    };

    // Which media rows move, and what they become — the item count and the
    // conflict check both read from this.
    const match = matchClause('"path"', from, prefix);
    const rewrite = rewriteExpr('"path"', from, to, prefix);
    const pairs: Array<{ from: string; to: string }> = (
      await db.all(
        `SELECT "path" AS oldPath, ${rewrite.expr} AS newPath FROM media WHERE ${match.where} ORDER BY "path"`,
        [...rewrite.args, ...match.args],
        'moveMedia:pairs'
      )
    ).map((r) => ({ from: r.oldPath, to: r.newPath }));
    result.items = pairs.length;

    if (pairs.length > 0) {
      const moving = new Set(pairs.map((p) => p.from));
      // Bound bind variables for moves of entire library folders.
      const conflicts: string[] = [];
      for (let i = 0; i < pairs.length; i += 500) {
        const destinations = pairs.slice(i, i + 500).map((p) => p.to);
        const placeholders = destinations.map(() => '?').join(',');
        const taken: Array<{ path: string }> = await db.all(
          `SELECT "path" FROM media WHERE "path" IN (${placeholders})`,
          destinations,
          'moveMedia:conflicts'
        );
        for (const row of taken) {
          if (!moving.has(row.path)) conflicts.push(row.path);
        }
      }
      if (conflicts.length > 0) throw new MoveConflictError(conflicts);
    }

    const present = await libraryTables(db);

    try {
      await db.withTransaction(async () => {
        // Legacy libraries declare path references without ON UPDATE CASCADE.
        await db.run('PRAGMA defer_foreign_keys = ON');
        for (const { table, column } of MOVABLE_PATH_COLUMNS) {
          // A viewer-only library has no face/embedding tables; skipping is
          // correct, and the absent key tells the caller it was skipped.
          if (!present.has(table)) continue;
          const quoted = column === 'path' ? '"path"' : column;
          const where = matchClause(quoted, from, prefix);
          const set = rewriteExpr(quoted, from, to, prefix);
          if (table === 'media_embedding' && present.has('embedding_changes')) {
            // The server caches whole-file embeddings. Publish both ends
            // inside this transaction, including for folder rewrites.
            await db.run(
              `INSERT INTO embedding_changes(media_path)
               SELECT media_path FROM media_embedding WHERE ${where.where}
               UNION SELECT ${set.expr} FROM media_embedding WHERE ${where.where}`,
              [...where.args, ...set.args, ...where.args]
            );
          }
          // eslint-disable-next-line no-await-in-loop
          const res = await db.run(
            `UPDATE ${table} SET ${quoted} = ${set.expr} WHERE ${where.where}`,
            [...set.args, ...where.args],
            `moveMedia:${table}.${column}`
          );
          result.rows[`${table}.${column}`] = res.changes;
          result.total += res.changes;
        }
        if (dryRun) throw new DryRunRollback();
      });
    } catch (err) {
      if (!(err instanceof DryRunRollback)) throw err;
    }

    return result;
  };

// forgetMedia: erase every database reference to a path WITHOUT touching the
// file. This is the cleanup for media that is gone from disk (or permanently
// unreachable) — deleteMedia can't do it, because trashItem/unlink throw on a
// missing file and the DB deletes below never run.
//
// The face and embedding tables are created by the Go media-server, not by the
// viewer's initDB, so a viewer-only library may not have them: each optional
// table is checked against sqlite_master first rather than letting a "no such
// table" error abort the whole cleanup.
type ForgetMediaInput = [string];
export interface ForgetMediaResult {
  path: string;
  tags: number;
  media: number;
  embeddings: number;
  faces: number;
  battles: number;
}

async function libraryTables(db: Database): Promise<Set<string>> {
  const rows = await db.all("SELECT name FROM sqlite_master WHERE type = 'table'");
  return new Set(rows.map((row) => row.name));
}

// eraseMediaReferences: the one routine that removes EVERY database reference
// to a path. Shared by forgetMedia (file already gone) and deleteMedia (file
// just trashed) so the table list can never drift between them — this mirrors MOVABLE_PATH_COLUMNS above,
// plus the face-id-keyed assertion tables that only deletion has to clean.
export async function eraseMediaReferences(
  db: Database,
  filePath: string
): Promise<ForgetMediaResult> {
  const result: ForgetMediaResult = {
    path: filePath,
    tags: 0,
    media: 0,
    embeddings: 0,
    faces: 0,
    battles: 0,
  };
  const tables = await libraryTables(db);

  await db.withTransaction(async () => {
    const tags = await db.run(
      'DELETE FROM media_tag_by_category WHERE media_path = ?',
      [filePath],
      'forgetMedia:tags'
    );
    result.tags = tags.changes;

    // Erase even when a prior operation already removed the media row.
    // The state-delete triggers remove samples by indexed source ID.
    for (const table of [
      'video_index_state',
      'video_transcript_state',
      'embedding_repairs',
    ]) {
      if (tables.has(table)) {
        await db.run(`DELETE FROM ${table} WHERE media_path = ?`, [filePath]);
      }
    }
    if (tables.has('media_embedding')) {
      const embeddings = await db.run(
        'DELETE FROM media_embedding WHERE media_path = ?',
        [filePath],
        'forgetMedia:embeddings'
      );
      result.embeddings = embeddings.changes;
      if (embeddings.changes && tables.has('embedding_changes')) {
        await db.run('INSERT INTO embedding_changes(media_path) VALUES(?)', [
          filePath,
        ]);
      }
    }

    if (tables.has('face')) {
      // Curation assertions and cover pointers reference face ids, so they
      // have to go before the face rows they point at — otherwise the
      // subqueries below match nothing and the rows are orphaned forever.
      if (tables.has('person')) {
        await db.run(
          `UPDATE person SET cover_face_id = NULL
             WHERE cover_face_id IN (SELECT id FROM face WHERE media_path = ?)`,
          [filePath],
          'forgetMedia:personCover'
        );
      }
      const constraintDeletes: Array<{
        table: string;
        sql: string;
        params: string[];
      }> = [
        {
          table: 'face_veto',
          sql: `DELETE FROM face_veto
                  WHERE face_id IN (SELECT id FROM face WHERE media_path = ?)`,
          params: [filePath],
        },
        {
          table: 'face_cannot_link',
          sql: `DELETE FROM face_cannot_link
                  WHERE face_a IN (SELECT id FROM face WHERE media_path = ?)
                     OR face_b IN (SELECT id FROM face WHERE media_path = ?)`,
          params: [filePath, filePath],
        },
        {
          table: 'face_group_ban_member',
          sql: `DELETE FROM face_group_ban_member
                  WHERE face_id IN (SELECT id FROM face WHERE media_path = ?)`,
          params: [filePath],
        },
      ];
      for (const del of constraintDeletes) {
        // Each constraint table is itself optional on older libraries.
        // eslint-disable-next-line no-await-in-loop
        if (!tables.has(del.table)) continue;
        // eslint-disable-next-line no-await-in-loop
        await db.run(del.sql, del.params, `forgetMedia:${del.table}`);
      }
      const faces = await db.run(
        'DELETE FROM face WHERE media_path = ?',
        [filePath],
        'forgetMedia:faces'
      );
      result.faces = faces.changes;
    }
    if (tables.has('face_scan')) {
      await db.run(
        'DELETE FROM face_scan WHERE media_path = ?',
        [filePath],
        'forgetMedia:faceScan'
      );
    }

    if (tables.has('duplicate_member') && tables.has('duplicate_group')) {
      // A media path belongs to at most one group. Keep the same group
      // pruning and replacement-anchor rules as the server's batch erase.
      const group = await db.get(
        'SELECT group_id FROM duplicate_member WHERE media_path = ?',
        [filePath]
      );
      if (group) {
        await db.run('DELETE FROM duplicate_member WHERE media_path = ?', [filePath]);
        const members = await db.all(
          `SELECT media_path FROM duplicate_member WHERE group_id = ?
           ORDER BY excluded, score DESC, media_path LIMIT 2`,
          [group.group_id]
        );
        if (members.length < 2) {
          await db.run('DELETE FROM duplicate_member WHERE group_id = ?', [group.group_id]);
          await db.run('DELETE FROM duplicate_group WHERE id = ?', [group.group_id]);
        } else {
          await db.run(
            'UPDATE duplicate_group SET anchor_path = ? WHERE id = ? AND anchor_path = ?',
            [members[0].media_path, group.group_id, filePath]
          );
        }
      }
    }

    // Battle-log rows name the path directly; leaving them would keep a
    // deleted item in the Elo history and in rematch suppression.
    const battles = await db.run(
      'DELETE FROM battle WHERE winner_path = ? OR loser_path = ?',
      [filePath, filePath],
      'forgetMedia:battles'
    );
    result.battles = battles.changes;

    const media = await db.run(
      'DELETE FROM media WHERE path = ?',
      [filePath],
      'forgetMedia:media'
    );
    result.media = media.changes;
  });

  return result;
}

const forgetMedia =
  (db: Database) =>
  async (
    _: IpcMainInvokeEvent,
    args: ForgetMediaInput
  ): Promise<ForgetMediaResult> =>
    eraseMediaReferences(db, args[0]);

// mergeItemMetadata: consolidate a multi-selection into its FIRST item — the
// synchronous client-side "Merge" action behind the context palette's
// discrete selection. Metadata merge is additive (tag rows and per-model
// verified identical files may supply missing vectors. The target's own rows always
// win; an empty transcript is filled from the first source that has one, and
// that source's .vtt sidecar file is moved to sit next to the target). The
// sources are then DELETED: file trashed (unlink fallback), leftover .vtt
// sidecar trashed with it, and every database reference erased. A source
// whose file cannot be deleted keeps its rows and is reported in `failed`.
// Mirrored by the media-server's /api/media/merge-metadata so web mode
// behaves identically.
type MergeItemMetadataInput = [string[]]; // paths; [0] is the merge target
export interface MergeItemMetadataResult {
  target: string;
  sources: string[];
  tags: number; // tag rows added to the target
  embeddings: number; // embedding rows added to the target
  transcript: boolean; // true when the target's empty transcript was filled
  transcriptFile: string | null; // the moved sidecar's new path, when moved
  deleted: string[]; // sources whose file was removed and rows erased
  failed: string[]; // sources left intact because file deletion failed
}

// Transcript sidecars live next to the media file: `<base>.vtt` (extension
// replaced — the transcribe convention) or `<path>.vtt` (appended). Mirrors
// loadTranscript in transcript.ts.
function vttCandidates(mediaPath: string): string[] {
  const replaced = mediaPath.replace(/\.[^/.]+$/, '.vtt');
  return replaced === mediaPath
    ? [mediaPath + '.vtt']
    : [replaced, mediaPath + '.vtt'];
}

async function findVttSidecar(mediaPath: string): Promise<string | null> {
  for (const candidate of vttCandidates(mediaPath)) {
    try {
      // eslint-disable-next-line no-await-in-loop
      await fs.promises.access(candidate);
      return candidate;
    } catch {
      // keep looking
    }
  }
  return null;
}

const mergeItemMetadata =
  (db: Database) =>
  async (
    _: IpcMainInvokeEvent,
    args: MergeItemMetadataInput
  ): Promise<MergeItemMetadataResult> => {
    const [paths] = args;
    const [target, ...rest] = paths ?? [];
    const sources = rest.filter((p) => p && p !== target);
    const result: MergeItemMetadataResult = {
      target: target ?? '',
      sources,
      tags: 0,
      embeddings: 0,
      transcript: false,
      transcriptFile: null,
      deleted: [],
      failed: [],
    };
    if (!target || sources.length === 0) return result;

    // Embedding table belongs to the Go server's schema — a viewer-only
    // library may not have it (same guard as eraseMediaReferences above).
    const hasEmbeddings = (await libraryTables(db)).has('media_embedding');
    const mergeVectors = hasEmbeddings
      ? await prepareMergedEmbeddings(db, target, sources)
      : null;

    await db.withTransaction(async () => {
      const countRows = async (sql: string) =>
        Number(
          (await db.get(sql, [target], 'mergeItemMetadata:count'))?.n || 0
        );

      const tagsBefore = await countRows(
        `SELECT COUNT(*) AS n FROM media_tag_by_category WHERE media_path = ?`
      );
      for (const src of sources) {
        // NOT EXISTS with IS-comparison rather than ON CONFLICT: the PK
        // includes time_stamp, and SQLite treats NULL PK values as distinct,
        // so conflict resolution alone would duplicate NULL-timestamp tags.
        // eslint-disable-next-line no-await-in-loop
        await db.run(
          `INSERT INTO media_tag_by_category
             (media_path, tag_label, category_label, weight, time_stamp, created_at)
           SELECT $1, s.tag_label, s.category_label, s.weight, s.time_stamp, s.created_at
           FROM media_tag_by_category s
           WHERE s.media_path = $2
             AND NOT EXISTS (
               SELECT 1 FROM media_tag_by_category t
               WHERE t.media_path = $1
                 AND t.tag_label = s.tag_label
                 AND t.category_label IS s.category_label
                 AND t.time_stamp IS s.time_stamp
             )`,
          [target, src],
          'mergeItemMetadata:tags'
        );
      }
      result.tags =
        (await countRows(
          `SELECT COUNT(*) AS n FROM media_tag_by_category WHERE media_path = ?`
        )) - tagsBefore;

      if (mergeVectors) result.embeddings = await mergeVectors();

      // Only fill the transcript if the target has none.
      const targetRow = await db.get(
        `SELECT transcript FROM media WHERE path = ?`,
        [target],
        'mergeItemMetadata:transcript'
      );
      if (!targetRow?.transcript) {
        for (const src of sources) {
          // eslint-disable-next-line no-await-in-loop
          const srcRow = await db.get(
            `SELECT transcript FROM media WHERE path = ?`,
            [src],
            'mergeItemMetadata:transcript'
          );
          if (srcRow?.transcript) {
            // eslint-disable-next-line no-await-in-loop
            await db.run(
              `UPDATE media SET transcript = ? WHERE path = ?`,
              [srcRow.transcript, target],
              'mergeItemMetadata:transcript'
            );
            result.transcript = true;
            break;
          }
        }
      }
    });

    // Transcript sidecar file: when the target has no .vtt of its own, move
    // the first source's sidecar next to the target — BEFORE the sources are
    // deleted below, so the file is never lost.
    if (!(await findVttSidecar(target))) {
      for (const src of sources) {
        // eslint-disable-next-line no-await-in-loop
        const srcVtt = await findVttSidecar(src);
        if (!srcVtt) continue;
        const destVtt = vttCandidates(target)[0];
        try {
          // eslint-disable-next-line no-await-in-loop
          await fs.promises.rename(srcVtt, destVtt);
        } catch {
          // Cross-volume rename: copy + best-effort cleanup of the original.
          // eslint-disable-next-line no-await-in-loop
          await fs.promises.copyFile(srcVtt, destVtt);
          // eslint-disable-next-line no-await-in-loop
          await fs.promises.unlink(srcVtt).catch(() => {});
        }
        result.transcript = true;
        result.transcriptFile = destVtt;
        break;
      }
    }

    // Delete the merged-away sources: trash the media file (unlink fallback),
    // trash any leftover .vtt sidecar with it, then erase every database
    // reference. A source whose file can't be removed keeps its rows — same
    // recoverability contract as deleteMedia.
    for (const src of sources) {
      try {
        // eslint-disable-next-line no-await-in-loop
        await removeFileFromDisk(src);
        // eslint-disable-next-line no-await-in-loop
        const leftoverVtt = await findVttSidecar(src);
        if (leftoverVtt) {
          try {
            // eslint-disable-next-line no-await-in-loop
            await shell.trashItem(leftoverVtt);
          } catch {
            // eslint-disable-next-line no-await-in-loop
            await fs.promises.unlink(leftoverVtt).catch(() => {});
          }
        }
        // eslint-disable-next-line no-await-in-loop
        await eraseMediaReferences(db, src);
        result.deleted.push(src);
      } catch (e) {
        console.error('mergeItemMetadata: failed to delete source', src, e);
        result.failed.push(src);
      }
    }

    return result;
  };

// Function to calculate file hash
async function calculateFileHash(filePath: string): Promise<string> {
  return new Promise((resolve, reject) => {
    const hash = crypto.createHash('sha256');
    const maxBytes = 3 * 1024 * 1024; // 3MB

    // Create a read stream with a limit of 3MB
    const stream = fs.createReadStream(filePath, {
      start: 0,
      end: maxBytes - 1,
    });

    stream.on('data', (data: Buffer) => {
      const view = new Uint8Array(
        data.buffer,
        data.byteOffset,
        data.byteLength
      );
      hash.update(view);
    });
    stream.on('end', () => resolve(hash.digest('hex')));
    stream.on('error', (err) => reject(err));
  });
}
export async function insertBulkMedia(
  db: Database,
  filePaths: string[]
): Promise<void> {
  await db.withTransaction(async () => {
    const insertStatement = await db.prepare(
      `
    INSERT INTO media (path)
    VALUES (?)
    ON CONFLICT(path)
    DO NOTHING
    `
    );
    try {
      for (const filePath of filePaths) {
        await insertStatement.run(filePath);
      }
    } finally {
      await insertStatement.finalize().catch(() => {});
    }
  });
}

// Main function
async function insertMedia(db: Database, filePath: string): Promise<void> {
  try {
    let stats: fs.Stats;
    try {
      stats = await fs.promises.stat(filePath);
    } catch {
      console.error('File does not exist:', filePath);
      // A transient stat failure (for example, an offline drive) is not
      // a request to forget this path or discard its indexes.
      return;
    }

    const fileSize = stats.size;

    // Calculate file hash
    const fileHash = await calculateFileHash(filePath);

    db.run(
      `
        INSERT INTO media (path, size, hash, views)
        VALUES (?, ?, ?, 1)
        ON CONFLICT(path)
        DO UPDATE SET
          size = excluded.size,
          hash = excluded.hash,
          views = views + 1
        `,
      [filePath, fileSize, fileHash]
    );
  } catch (error) {
    console.error(
      'Error processing file:',
      error instanceof Error ? error.message : error
    );
  }
}

export {
  loadMediaByTags,
  loadMediaByDescriptionSearch,
  loadMediaByQuery,
  fetchMediaPreview,
  copyFileIntoClipboard,
  deleteMedia,
  forgetMedia,
  mergeItemMetadata,
  moveMedia,
  recordBattle,
  updateDescription,
  updateTranscript,
  importFiles,
};

// New helpers to manage thumbnails for a given media path
type ListThumbnailsInput = [string];
type ThumbnailInfo = {
  cache: (typeof thumbnailTiers)[number];
  path: string;
  exists: boolean;
  size: number;
};

const listThumbnails =
  (store: Store, service = new ManagedPreviews(store.get('dbPath') as string, store)) =>
  async (_: IpcMainInvokeEvent, args: ListThumbnailsInput): Promise<ThumbnailInfo[]> => {
    const { dbPath } = service;
    const remote = await service.list(args[0], cache => {
      const { objects, legacy } = previewFiles(dbPath, { path: args[0], cache, timeStamp: 0 });
      return [...objects, ...legacy];
    });
    if (remote) return remote;
    return Promise.all(thumbnailTiers.map(async cache => {
      const { objects, legacy } = previewFiles(dbPath, { path: args[0], cache, timeStamp: 0 });
      const object = await existingObject(service.candidates(objects));
      for (const file of object ? [object] : legacy) {
        try {
          if (!object && !(await checkIfMediaCacheExists(file))) continue;
          const { size } = await fs.promises.stat(file);
          return { cache, path: file, exists: true, size };
        } catch { /* Evicted while listing. */ }
      }
      return { cache, path: legacy[0], exists: false, size: 0 };
    }));
  };

type RegenerateThumbnailInput = [string, ThumbnailInfo['cache'], number?];
const regenerateThumbnail =
  (store: Store, service = new ManagedPreviews(store.get('dbPath') as string, store)) =>
  async (_: IpcMainInvokeEvent, args: RegenerateThumbnailInput) => {
    const [filePath, cache, timeStamp = 0] = args;
    return resolvePreview(service, { path: filePath, cache, timeStamp }, new AbortController().signal, true);
  };

type ImportFilesInput = [
  {
    files: string[];
    destination: string;
    move: boolean;
    tags: { label: string; category: string }[];
  }
];

const importFiles =
  (db: Database) => async (_: IpcMainInvokeEvent, args: ImportFilesInput) => {
    const { files, destination, move, tags } = args[0];
    const imported: string[] = [];
    const failed: string[] = [];

    // Guard: nothing to do if no files provided
    if (files.length === 0) {
      return { imported, failed };
    }

    // Ensure destination directory exists (skip for paths that already exist,
    // e.g. drive roots like D:\ where mkdir fails with EPERM on Windows)
    try {
      await fs.promises.access(destination);
    } catch {
      await fs.promises.mkdir(destination, { recursive: true });
    }

    for (const sourcePath of files) {
      try {
        const baseName = path.basename(sourcePath);
        const ext = path.extname(baseName);
        const nameWithoutExt = path.basename(baseName, ext);

        // Try copying with EXCL flag to atomically prevent overwrites
        let destPath = path.join(destination, baseName);
        let counter = 1;
        while (true) {
          try {
            await fs.promises.copyFile(
              sourcePath,
              destPath,
              fs.constants.COPYFILE_EXCL
            );
            break; // Success
          } catch (err: any) {
            if (err.code === 'EEXIST' && counter < 10000) {
              destPath = path.join(
                destination,
                `${nameWithoutExt}_${counter}${ext}`
              );
              counter++;
            } else {
              throw err;
            }
          }
        }
        if (move) {
          try {
            await fs.promises.unlink(sourcePath);
          } catch (unlinkErr) {
            // Unlink failed — clean up the copy and treat as failure
            console.error(`Failed to remove source ${sourcePath}:`, unlinkErr);
            await fs.promises.unlink(destPath).catch(() => {});
            failed.push(sourcePath);
            continue;
          }
        }

        imported.push(destPath);
      } catch (err) {
        console.error(`Failed to import ${sourcePath}:`, err);
        failed.push(sourcePath);
      }
    }

    // Insert all imported files into the database
    if (imported.length > 0) {
      try {
        await insertBulkMedia(db, imported);
      } catch (err) {
        console.error('Failed to insert imported media into database:', err);
      }
    }

    // Apply tags if provided
    if (tags.length > 0 && imported.length > 0) {
      const insertStmt = await db.prepare(
        `INSERT INTO media_tag_by_category (media_path, tag_label, category_label, weight, time_stamp, created_at)
         VALUES (?, ?, ?, ?, 0, ?)
         ON CONFLICT(media_path, tag_label, category_label, time_stamp) DO NOTHING`
      );
      try {
        await db.withTransaction(async () => {
          for (const tag of tags) {
            // Resolve category from DB if not provided
            let categoryLabel = tag.category;
            if (!categoryLabel) {
              const tagRow = await db.get(
                `SELECT category_label FROM tag WHERE label = ?`,
                [tag.label]
              );
              categoryLabel = tagRow?.category_label || '';
            }

            const maxRow = await db.get(
              `SELECT MAX(weight) AS maxWeight FROM media_tag_by_category WHERE tag_label = ?`,
              [tag.label]
            );
            let weight = (maxRow?.maxWeight || 0) + 1;
            for (const mediaPath of imported) {
              await insertStmt.run(
                mediaPath,
                tag.label,
                categoryLabel,
                weight,
                Date.now()
              );
              weight++;
            }
          }
        });
      } catch (err) {
        console.error('Failed to apply tags:', err);
      } finally {
        await insertStmt.finalize().catch(() => {});
      }
    }

    return { imported, failed };
  };

export { listThumbnails, regenerateThumbnail };
