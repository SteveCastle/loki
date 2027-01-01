import path from 'path';
import * as fs from 'fs';
import { Database } from './database';
import { moveMedia } from './media';
import { runCount } from './count-lane';
import { retryAsync, isDatabaseLockedError } from './db-retry';
import { IpcMainInvokeEvent, dialog, BrowserWindow } from 'electron';

import { getFileType } from '../file-types';

// Returns just the category list (no tags). Used by the taxonomy panel's
// initial render — lightweight even when the library has tens of thousands
// of tags. Per-category tag lists are fetched lazily via loadCategoryTags.
const loadCategories = (db: Database) => async () => {
  try {
    const rows = await db.all(
      `SELECT label, weight, description, tag_view_mode, tag_grouping,
              thumbnail_shape
         FROM category
         ORDER BY weight`
    );
    return rows.map((row) => ({
      label: row.label,
      weight: row.weight,
      description: row.description || '',
      tagViewMode: row.tag_view_mode || 'card',
      tagGrouping: row.tag_grouping === 'off' ? 'off' : 'on',
      thumbnailShape:
        row.thumbnail_shape === 'portrait' ? 'portrait' : 'landscape',
    }));
  } catch (e) {
    console.log(e);
    return [];
  }
};

type LoadCategoryTagsInput = [string];
// Returns the tags for a single category. Includes thumbnail_path_600 so the
// per-tag fetchTagPreview IPC roundtrip can be skipped on render.
const loadCategoryTags =
  (db: Database) =>
  async (_: IpcMainInvokeEvent, args: LoadCategoryTagsInput) => {
    try {
      const [categoryLabel] = args;
      const rows = await db.all(
        `SELECT label, category_label, weight, description, thumbnail_path_600,
                group_label
           FROM tag
           WHERE category_label = $1
           ORDER BY weight`,
        [categoryLabel]
      );
      return rows.map((row) => ({
        label: row.label,
        category: row.category_label,
        weight: row.weight,
        description: row.description || '',
        thumbnail_path_600: row.thumbnail_path_600 || null,
        group: row.group_label || null,
      }));
    } catch (e) {
      console.log(e);
      return [];
    }
  };

// Returns every tag across every category as a flat list. Backs the shared
// fuzzy-search index (warmed at startup) and the sidebar's search results.
//
// DELIBERATELY THIN: label + category + weight, nothing else.
//
// This is the whole tag table — ~190K rows on a large library — and it crosses
// the IPC boundary and then the tag-search worker's postMessage boundary, both
// of which serialize every property NAME once per row. Carrying `description`
// and `thumbnail_path_600` (empty/null on all but a few hundred rows) cost
// ~29 bytes of key text per row per hop for data no consumer of this list
// reads: the search index matches on label + category, the sidebar's tag cards
// take label/category/weight, and per-tag thumbnails come from
// `load-category-tags` / `fetch-tag-preview` instead. The one consumer that
// needs a description — the edit-tag modal — fetches that single row via
// `get-tag`. Keep this SELECT in sync with the server's
// /api/taxonomy/tags handler (media-server/loki_api.go), which returns the
// same three fields.
// UNORDERED, and aliased in SQL rather than remapped in JS — both for cost, at
// 190K rows. The ORDER BY had no index behind it, so every call sorted the
// whole table through a temp b-tree; no consumer depends on that order (the
// search index ranks by match quality, and the sidebar's per-category lists come
// from `load-category-tags`, which still sorts). Aliasing category_label in the
// query also drops a 190K-object `.map()` that ran on the main process's event
// loop — the same loop that serves gsm:// media reads.
//
// args[0] is an optional list of categories to leave out. The command palette
// passes ["Suggested"], which is 97% of the table (183,548 of 189,122) — doing
// that filter HERE means those rows are never read, never crammed through IPC,
// and never indexed. See src/renderer/search/tag-scopes.ts.
type LoadAllTagsInput = [string[]?] | undefined;
const loadAllTags =
  (db: Database) =>
  async (_: IpcMainInvokeEvent, args?: LoadAllTagsInput) => {
    const requested = args?.[0];
    const exclude = (Array.isArray(requested) ? requested : []).filter(
      (c): c is string => typeof c === 'string' && c.length > 0
    );
    try {
      if (exclude.length === 0) {
        return await db.all(
          `SELECT label, category_label AS category, weight FROM tag`
        );
      }
      const placeholders = exclude.map(() => '?').join(', ');
      return await db.all(
        `SELECT label, category_label AS category, weight
           FROM tag
          WHERE category_label IS NULL
             OR category_label NOT IN (${placeholders})`,
        exclude
      );
    } catch (e) {
      console.log(e);
      return [];
    }
  };

type GetTagInput = [string];

// Full detail for a SINGLE tag. The counterpart to loadAllTags staying thin:
// surfaces that need a tag's description (the edit-tag modal) ask for just the
// row they are editing.
const getTag =
  (db: Database) =>
  async (_: IpcMainInvokeEvent, args: GetTagInput) => {
    try {
      const [tagLabel] = args;
      if (!tagLabel) return null;
      const row = await db.get(
        `SELECT label, category_label, weight, description, thumbnail_path_600,
                group_label
           FROM tag
          WHERE label = $1`,
        [tagLabel]
      );
      if (!row) return null;
      return {
        label: row.label,
        category: row.category_label,
        weight: row.weight,
        description: row.description || '',
        thumbnail_path_600: row.thumbnail_path_600 || null,
        group: row.group_label || null,
      };
    } catch (e) {
      console.log(e);
      return null;
    }
  };

type TagCountInput = [string];

const getTagCount =
  (db: Database) => async (_: IpcMainInvokeEvent, args: TagCountInput) => {
    const tagLabel = args[0];
    const results = await runCount(
      db,
      `SELECT COUNT(*) AS count FROM media_tag_by_category WHERE tag_label = $1`,
      [tagLabel]
    );
    console.log(args);
    console.log(tagLabel, results);
    return results?.count ?? 0;
  };

// Distinct-media count for one category, stopped at an optional cap. The cap
// matters: COUNT(DISTINCT media_path) walks a table row per index entry, and
// the huge autotag "Suggested" category took 20+ seconds — which serializes
// every other query on the shared connection and froze the type-ahead UI.
// With the LIMIT subquery the count stops as soon as the cap is reached.
const getCategoryCount =
  (db: Database) => async (_: IpcMainInvokeEvent, args: [string, number?]) => {
    const category = args[0];
    const cap = args[1];
    const result =
      cap && cap > 0
        ? await runCount(
            db,
            `SELECT COUNT(*) AS count FROM (
               SELECT DISTINCT media_path FROM media_tag_by_category
               WHERE category_label = $1 LIMIT $2
             )`,
            [category, cap],
            'getCategoryCount.capped'
          )
        : await runCount(
            db,
            `SELECT COUNT(DISTINCT media_path) AS count FROM media_tag_by_category WHERE category_label = $1`,
            [category],
            'getCategoryCount'
          );
    return result?.count ?? 0;
  };

type TagInput = [string, string];

const createTag =
  (db: Database) => async (_: IpcMainInvokeEvent, args: TagInput) => {
    const [label, categoryLabel] = args;
    const results = await db.get(`SELECT COUNT(*) AS count FROM tag`);
    const newWeight = results.count + 1;
    await db.run(
      `INSERT INTO tag (label, category_label, weight) VALUES ($1, $2, $3) ON CONFLICT(label) DO NOTHING`,
      [label, categoryLabel, newWeight]
    );
  };

type CategoryInput = [string, number];
const createCategory =
  (db: Database) => async (_: IpcMainInvokeEvent, args: CategoryInput) => {
    const [label, weight] = args;
    await db.run(
      `INSERT INTO category (label, weight) VALUES ($1, $2) ON CONFLICT(label) DO NOTHING`,
      [label, weight]
    );
  };

type AssignmentInput = [string[], string, string, number | null, boolean, number[]?];
const createAssignment =
  (db: Database, fetchPreview: (event: IpcMainInvokeEvent, args: [string, string, number]) => Promise<string>) =>
  async (event: IpcMainInvokeEvent, args: AssignmentInput) => {
    const [mediaPaths, tagLabel, categoryLabel, timeStamp, applyTagPreview, times] =
      args;

    if (!tagLabel || tagLabel.length === 0) {
      return;
    }

    if (times && times.length !== mediaPaths.length) {
      throw new Error('Expected one timestamp per selected item');
    }
    const timeAt = (index: number) =>
      getFileType(mediaPaths[index]) === 'image'
        ? 0
        : times?.[index] ?? (mediaPaths.length === 1 ? timeStamp || 0 : 0);

    // withTransaction rolls back and rethrows on any failure, so the
    // connection can never be left wedged inside an open transaction (every
    // later write then failed with "cannot start a transaction within a
    // transaction"). On top of that, the whole write is retried through
    // transient SQLITE_BUSY locks — the Go media-server writes to the same
    // dream.sqlite, and tagging must survive its lock windows rather than
    // asking the user to try again. Safe to retry: the inserts are
    // ON CONFLICT DO NOTHING, so a replay is idempotent.
    await retryAsync(
      async () => {
        const results = await db.get(
          `SELECT COUNT(*) AS count FROM media_tag_by_category WHERE tag_label = $2`,
          [tagLabel]
        );
        let newWeight = results.count;
        await db.withTransaction(async () => {
          const insertStatement = await db.prepare(
            `INSERT INTO media_tag_by_category (media_path, tag_label, category_label, weight, time_stamp, created_at) VALUES ($1, $2, $3, $4, $5, $6) ON CONFLICT(media_path, tag_label, category_label, time_stamp) DO NOTHING`
          );
          try {
            for (const [index, mediaPath] of mediaPaths.entries()) {
              newWeight = newWeight + 1;
              const createdAt = Date.now();
              await insertStatement.run(
                mediaPath,
                tagLabel,
                categoryLabel,
                newWeight,
                timeAt(index),
                createdAt
              );
            }
          } finally {
            // Finalize before COMMIT/ROLLBACK — an open statement makes both
            // fail with "SQL statements in progress".
            await insertStatement.finalize().catch(() => {});
          }
        });
      },
      {
        retries: 5,
        isRetryable: isDatabaseLockedError,
        onRetry: (err, attempt, delayMs) =>
          console.warn(
            `create-assignment: retrying after lock (attempt ${attempt}, waiting ${delayMs}ms):`,
            err instanceof Error ? err.message : err
          ),
      }
    );

    // Save the preview in the database, use the tags table.
    try {
      if (applyTagPreview) {
        const thumbnail_path_600 = await fetchPreview(event, [
          mediaPaths[0], 'thumbnail_path_600', timeAt(0),
        ]);
        await db.run(
          `UPDATE tag
  SET thumbnail_path_600 = $1
  WHERE label = $2;`,
          [thumbnail_path_600, tagLabel]
        );
      }
    } catch (e) {
      console.log(e);
    }

    //If there was more than one mediaPath wait one second before returning.
    if (mediaPaths.length > 1) {
      await new Promise((resolve) => setTimeout(resolve, 3000));
    }
  };

type Tag = {
  tag_label: string;
  time_stamp: number | null;
  category_label?: string;
  exactTimestamp?: boolean;
};

type DeleteAssignmentInput = [string, Tag];
const deleteAssignment =
  (db: Database) =>
  async (_: IpcMainInvokeEvent, args: DeleteAssignmentInput) => {
    const [mediaPath, tag] = args;
    const { tag_label: tagLabel, time_stamp: timeStamp } = tag;
    if (timeStamp || tag.exactTimestamp) {
      await db.run(
        `DELETE FROM media_tag_by_category WHERE media_path = $1 AND tag_label = $2 AND COALESCE(time_stamp, 0) = $3`,
        [mediaPath, tagLabel, timeStamp ?? 0]
      );
      if (tag.category_label === 'People') {
        const remaining = await db.get(
          'SELECT 1 FROM media_tag_by_category WHERE media_path = ? AND tag_label = ? LIMIT 1',
          [mediaPath, tagLabel]
        );
        return { hasRemaining: !!remaining };
      }
      return;
    }
    await db.run(
      `DELETE FROM media_tag_by_category WHERE media_path = $1 AND tag_label = $2`,
      [mediaPath, tagLabel]
    );
  };

type UpdateAssignmentWeightInput = [string, string, number, number];
const updateAssignmentWeight =
  (db: Database) =>
  async (_: IpcMainInvokeEvent, args: UpdateAssignmentWeightInput) => {
    const [mediaPath, tagLabel, weight, mediaTimeStamp] = args;
    const normalizedMediaPath = path.normalize(mediaPath);
    if (mediaTimeStamp) {
      await db.run(
        `UPDATE media_tag_by_category SET weight = $1 WHERE media_path = $2 AND tag_label = $3 AND time_stamp = $4;`,
        [weight, normalizedMediaPath, tagLabel, mediaTimeStamp]
      );
      return;
    }

    await db.run(
      `UPDATE media_tag_by_category SET weight = $1 WHERE media_path = $2 AND tag_label = $3;`,
      [weight, normalizedMediaPath, tagLabel]
    );
  };

type UpdateTagWeightInput = [string, number];
const updateTagWeight =
  (db: Database) =>
  async (_: IpcMainInvokeEvent, args: UpdateTagWeightInput) => {
    const [tagLabel, weight] = args;
    const results = await db.run(
      `UPDATE tag SET weight = $1 WHERE label = $2`,
      [weight, tagLabel]
    );
    console.log(results);
  };

type FetchTagPreviewInput = [string];
const fetchTagPreview =
  (db: Database) =>
  async (_: IpcMainInvokeEvent, args: FetchTagPreviewInput) => {
    const [tagLabel] = args;
    const results = await db.get(
      `SELECT thumbnail_path_600 FROM tag WHERE label = $1`,
      [tagLabel]
    );
    return results?.thumbnail_path_600;
  };

type RenameCategoryInput = [string, string];
const renameCategory =
  (db: Database) =>
  async (_: IpcMainInvokeEvent, args: RenameCategoryInput) => {
    const [oldCategoryLabel, newCategoryLabel] = args;
    await db.run(`UPDATE category SET label = $1 WHERE label = $2`, [
      newCategoryLabel,
      oldCategoryLabel,
    ]);
    await db.run(
      'UPDATE media_tag_by_category SET category_label = $1 WHERE category_label = $2',
      [newCategoryLabel, oldCategoryLabel]
    );
    await db.run(
      'UPDATE tag SET category_label = $1 WHERE category_label = $2',
      [newCategoryLabel, oldCategoryLabel]
    );
    await db.run(
      'UPDATE tag_group SET category_label = $1 WHERE category_label = $2',
      [newCategoryLabel, oldCategoryLabel]
    );
  };
type DeleteCategoryInput = [string];
const deleteCategory =
  (db: Database) =>
  async (_: IpcMainInvokeEvent, args: DeleteCategoryInput) => {
    const [categoryLabel] = args;
    await db.run(`DELETE FROM category WHERE label = $1`, [categoryLabel]);
    await db.run(
      'DELETE FROM media_tag_by_category WHERE category_label = $1',
      [categoryLabel]
    );
    await db.run('DELETE FROM tag WHERE category_label = $1', [categoryLabel]);
    await db.run('DELETE FROM tag_group WHERE category_label = $1', [
      categoryLabel,
    ]);
  };

type RenameTagInput = [string, string];
const renameTag =
  (db: Database) => async (_: IpcMainInvokeEvent, args: RenameTagInput) => {
    const [oldTagLabel, newTagLabel] = args;
    await db.run(`UPDATE tag SET label = $1 WHERE label = $2`, [
      newTagLabel,
      oldTagLabel,
    ]);
    await db.run(
      'UPDATE media_tag_by_category SET tag_label = $1 WHERE tag_label = $2',
      [newTagLabel, oldTagLabel]
    );
  };

type MoveTagInput = [string, string];
const moveTag =
  (db: Database) => async (_: IpcMainInvokeEvent, args: MoveTagInput) => {
    const [tagLabel, categoryLabel] = args;
    // Groups belong to a category, so a tag leaves its group when it moves.
    await db.run(
      `UPDATE tag SET category_label = $1, group_label = NULL WHERE label = $2`,
      [categoryLabel, tagLabel]
    );
    await db.run(
      'UPDATE media_tag_by_category SET category_label = $1 WHERE tag_label = $2',
      [categoryLabel, tagLabel]
    );
  };

type DeleteTagInput = [string];
const deleteTag =
  (db: Database) => async (_: IpcMainInvokeEvent, args: DeleteTagInput) => {
    const [tagLabel] = args;
    await db.run(`DELETE FROM tag WHERE label = $1`, [tagLabel]);
    await db.run('DELETE FROM media_tag_by_category WHERE tag_label = $1', [
      tagLabel,
    ]);
  };

type Media = {
  path: string;
  timeStamp: number;
};
type LoadTagsByMediaPath = [Media];
const loadTagsByMediaPath =
  (db: Database) =>
  async (_: IpcMainInvokeEvent, args: LoadTagsByMediaPath) => {
    let tags = [];
    try {
      const [media] = args;
      if (!media.timeStamp) {
        const query = `SELECT * FROM media_tag_by_category WHERE media_path = $1 ORDER BY weight ASC`;
        tags = await db.all(query, [media.path]);
      } else {
        const query = `SELECT * FROM media_tag_by_category WHERE media_path = $1 ORDER BY weight ASC`;
        tags = await db.all(query, [media.path]);
      }

      if (!tags) {
        return null;
      }
      return {
        tags: tags.map((tag) => tag),
      };
    } catch (e) {
      console.log(e);
    }
  };

// selectNewPath ONLY picks the file — "where did this media move to?". The
// database side is the move-media handler (src/main/media.ts), which re-points
// every table the way POST /api/media/move does. This used to update
// media_tag_by_category here and nothing else, so a relocated file kept its
// tags but left its media row, ratings, embedding, and faces pointing at a
// path that no longer existed.
type SelectNewPathInput = [string, boolean];
const selectNewPath =
  (mainWindow: Electron.BrowserWindow | null) =>
  async (event: IpcMainInvokeEvent, args: SelectNewPathInput) => {
    // Parent the dialog to the window that asked (there may be several);
    // the registration-time window is only a fallback.
    const win = BrowserWindow.fromWebContents(event.sender) ?? mainWindow;
    if (!win) {
      return null;
    }
    const targetPath = args[0];
    const updateAll = args[1];
    const result = await dialog.showOpenDialog(win, {
      defaultPath: targetPath,
      properties: ['openFile'],
      filters: [
        {
          name: 'Media',
          extensions: [
            'jpg',
            'jpeg',
            'png',
            'gif',
            'bmp',
            'svg',
            'jfif',
            'pjpeg',
            'pjp',
            'webp',
            'avif',
            'mp4',
            'mov',
            'mkv',
            'webm',
          ],
        },

        {
          name: 'Images',
          extensions: [
            'jpg',
            'jpeg',
            'png',
            'gif',
            'bmp',
            'svg',
            'jfif',
            'pjpeg',
            'pjp',
            'webp',
            'avif',
          ],
        },
        { name: 'Movies', extensions: ['mp4', 'mkv', 'webm', 'mov'] },
        { name: 'All Files', extensions: ['*'] },
      ],
    });

    if (result.canceled || !result.filePaths[0]) {
      return null;
    }
    // The caller (the machine's selectingFilePath state) turns this into the
    // actual move — including widening to the parent folders when updateAll.
    return { newPath: result.filePaths[0], path: targetPath, updateAll };
  };

type OrderTagInput = [string];
const orderTags =
  (db: Database) => async (_: IpcMainInvokeEvent, args: OrderTagInput) => {
    const [categoryLabel] = args;
    const tags = await db.all(
      `WITH RankedLabels AS (
          SELECT
            label,
            ROW_NUMBER() OVER (ORDER BY label ASC) AS rank
          FROM
            tag
          WHERE
            category_label = $1
        )

        UPDATE tag
        SET weight = (SELECT rank FROM RankedLabels WHERE tag.label = RankedLabels.label)
        WHERE
          category_label = $1
          AND EXISTS (SELECT 1 FROM RankedLabels WHERE tag.label = RankedLabels.label);
        `,
      [categoryLabel]
    );
    return tags;
  };

type UpdateTimestampInput = [string, string, number, number];
const updateTimestamp =
  (db: Database) =>
  async (_: IpcMainInvokeEvent, args: UpdateTimestampInput) => {
    const [mediaPath, tagLabel, oldTimestamp, newTimestamp] = args;
    const normalizedMediaPath = path.normalize(mediaPath);
    await db.run(
      `UPDATE media_tag_by_category SET time_stamp = $1 WHERE media_path = $2 AND tag_label = $3 AND time_stamp = $4;`,
      [newTimestamp, normalizedMediaPath, tagLabel, oldTimestamp]
    );
  };

type RemoveTimestampInput = [string, string, number];
const removeTimestamp =
  (db: Database) =>
  async (_: IpcMainInvokeEvent, args: RemoveTimestampInput) => {
    const [mediaPath, tagLabel, timestamp] = args;
    const normalizedMediaPath = path.normalize(mediaPath);
    console.log('Removing timestamp:', { mediaPath: normalizedMediaPath, tagLabel, timestamp });
    
    // First, check if there's already a tag without timestamp
    const existingTag = await db.get(
      `SELECT * FROM media_tag_by_category WHERE media_path = $1 AND tag_label = $2 AND time_stamp = 0`,
      [normalizedMediaPath, tagLabel]
    );
    
    if (existingTag) {
      // If there's already a tag without timestamp, just delete the timestamped one
      const result = await db.run(
        `DELETE FROM media_tag_by_category WHERE media_path = $1 AND tag_label = $2 AND time_stamp = $3;`,
        [normalizedMediaPath, tagLabel, timestamp]
      );
      console.log('Deleted timestamped tag (keeping existing non-timestamped):', result);
    } else {
      // If there's no tag without timestamp, update the timestamp to 0
      const result = await db.run(
        `UPDATE media_tag_by_category SET time_stamp = 0 WHERE media_path = $1 AND tag_label = $2 AND time_stamp = $3;`,
        [normalizedMediaPath, tagLabel, timestamp]
      );
      console.log('Updated timestamp to 0:', result);
    }
  };

type UpdateTagDescriptionInput = [string, string];
const updateTagDescription =
  (db: Database) =>
  async (_: IpcMainInvokeEvent, args: UpdateTagDescriptionInput) => {
    const [label, description] = args;
    await db.run(`UPDATE tag SET description = $1 WHERE label = $2`, [
      description,
      label,
    ]);
  };

type UpdateCategoryDescriptionInput = [string, string];
const updateCategoryDescription =
  (db: Database) =>
  async (_: IpcMainInvokeEvent, args: UpdateCategoryDescriptionInput) => {
    const [label, description] = args;
    await db.run(`UPDATE category SET description = $1 WHERE label = $2`, [
      description,
      label,
    ]);
  };

type UpdateCategoryTagViewModeInput = [string, string];
const updateCategoryTagViewMode =
  (db: Database) =>
  async (_: IpcMainInvokeEvent, args: UpdateCategoryTagViewModeInput) => {
    const [label, mode] = args;
    await db.run(`UPDATE category SET tag_view_mode = $1 WHERE label = $2`, [
      mode,
      label,
    ]);
  };

type UpdateCategoryTagGroupingInput = [string, 'on' | 'off'];
const updateCategoryTagGrouping =
  (db: Database) =>
  async (_: IpcMainInvokeEvent, args: UpdateCategoryTagGroupingInput) => {
    const [label, mode] = args;
    await db.run(`UPDATE category SET tag_grouping = $1 WHERE label = $2`, [
      mode === 'off' ? 'off' : 'on',
      label,
    ]);
  };

type UpdateCategoryThumbnailShapeInput = [string, 'landscape' | 'portrait'];
const updateCategoryThumbnailShape =
  (db: Database) =>
  async (_: IpcMainInvokeEvent, args: UpdateCategoryThumbnailShapeInput) => {
    const [label, shape] = args;
    await db.run(`UPDATE category SET thumbnail_shape = $1 WHERE label = $2`, [
      shape === 'portrait' ? 'portrait' : 'landscape',
      label,
    ]);
  };

// ---- Tag groups ----
// A visual level between a category and its tags (see tag_group in
// database.ts). Mirrored by the /api/tag-groups handlers in
// media-server/loki_api.go.

type LoadTagGroupsInput = [string];
const loadTagGroups =
  (db: Database) =>
  async (_: IpcMainInvokeEvent, args: LoadTagGroupsInput) => {
    const [categoryLabel] = args;
    if (!categoryLabel) return [];
    try {
      const rows = await db.all(
        `SELECT label, weight, hidden, view_mode FROM tag_group
          WHERE category_label = $1
          ORDER BY weight, label`,
        [categoryLabel]
      );
      return rows.map((row) => ({
        label: row.label,
        weight: row.weight ?? 0,
        hidden: !!row.hidden,
        viewMode:
          row.view_mode === 'card' || row.view_mode === 'list'
            ? row.view_mode
            : null,
      }));
    } catch (e) {
      console.log(e);
      return [];
    }
  };

type CreateTagGroupInput = [string, string];
const createTagGroup =
  (db: Database) =>
  async (_: IpcMainInvokeEvent, args: CreateTagGroupInput) => {
    const [categoryLabel, label] = args;
    // New groups go to the end of the category's list.
    await db.run(
      `INSERT INTO tag_group (category_label, label, weight)
       VALUES ($1, $2, (SELECT COALESCE(MAX(weight), 0) + 1
                          FROM tag_group WHERE category_label = $1))
       ON CONFLICT(category_label, label) DO NOTHING`,
      [categoryLabel, label]
    );
  };

type RenameTagGroupInput = [string, string, string];
const renameTagGroup =
  (db: Database) =>
  async (_: IpcMainInvokeEvent, args: RenameTagGroupInput) => {
    const [categoryLabel, label, newLabel] = args;
    if (!newLabel || newLabel === label) return;
    await db.run(
      `UPDATE tag_group SET label = $1 WHERE category_label = $2 AND label = $3`,
      [newLabel, categoryLabel, label]
    );
    await db.run(
      `UPDATE tag SET group_label = $1 WHERE category_label = $2 AND group_label = $3`,
      [newLabel, categoryLabel, label]
    );
  };

// Deleting a group never deletes its tags — they become ungrouped.
type DeleteTagGroupInput = [string, string];
const deleteTagGroup =
  (db: Database) =>
  async (_: IpcMainInvokeEvent, args: DeleteTagGroupInput) => {
    const [categoryLabel, label] = args;
    await db.run(
      `DELETE FROM tag_group WHERE category_label = $1 AND label = $2`,
      [categoryLabel, label]
    );
    await db.run(
      `UPDATE tag SET group_label = NULL WHERE category_label = $1 AND group_label = $2`,
      [categoryLabel, label]
    );
  };

type UpdateTagGroupWeightInput = [string, string, number];
const updateTagGroupWeight =
  (db: Database) =>
  async (_: IpcMainInvokeEvent, args: UpdateTagGroupWeightInput) => {
    const [categoryLabel, label, weight] = args;
    await db.run(
      `UPDATE tag_group SET weight = $1 WHERE category_label = $2 AND label = $3`,
      [weight, categoryLabel, label]
    );
  };

type UpdateTagGroupHiddenInput = [string, string, boolean];
const updateTagGroupHidden =
  (db: Database) =>
  async (_: IpcMainInvokeEvent, args: UpdateTagGroupHiddenInput) => {
    const [categoryLabel, label, hidden] = args;
    await db.run(
      `UPDATE tag_group SET hidden = $1 WHERE category_label = $2 AND label = $3`,
      [hidden ? 1 : 0, categoryLabel, label]
    );
  };

// mode null (or anything but 'card' / 'list') follows the category's mode.
type UpdateTagGroupViewModeInput = [string, string, 'card' | 'list' | null];
const updateTagGroupViewMode =
  (db: Database) =>
  async (_: IpcMainInvokeEvent, args: UpdateTagGroupViewModeInput) => {
    const [categoryLabel, label, mode] = args;
    await db.run(
      `UPDATE tag_group SET view_mode = $1 WHERE category_label = $2 AND label = $3`,
      [
        mode === 'card' || mode === 'list' ? mode : null,
        categoryLabel,
        label,
      ]
    );
  };

// groupLabel null (or '') ungroups the tag.
type SetTagGroupInput = [string, string | null];
const setTagGroup =
  (db: Database) =>
  async (_: IpcMainInvokeEvent, args: SetTagGroupInput) => {
    const [tagLabel, groupLabel] = args;
    await db.run(`UPDATE tag SET group_label = $1 WHERE label = $2`, [
      groupLabel || null,
      tagLabel,
    ]);
  };

type ApplyEloOrderingInput = [string];
const applyEloOrdering =
  (db: Database) =>
  async (_: IpcMainInvokeEvent, args: ApplyEloOrderingInput) => {
    const [tagLabel] = args;

    // Get distinct media items for this tag, sorted by ELO descending
    const mediaItems = await db.all(
      `SELECT DISTINCT m.path, m.elo
       FROM media m
       JOIN media_tag_by_category mtc ON m.path = mtc.media_path
       WHERE mtc.tag_label = $1
       ORDER BY COALESCE(m.elo, -1) DESC`,
      [tagLabel]
    );

    // Library sorts by weight ASC, so lowest weight = first.
    // Highest ELO should appear first, so give it the lowest weight.
    for (let i = 0; i < mediaItems.length; i++) {
      await db.run(
        `UPDATE media_tag_by_category SET weight = $1 WHERE media_path = $2 AND tag_label = $3`,
        [i + 1, mediaItems[i].path, tagLabel]
      );
    }

    return { count: mediaItems.length };
  };

// Keep the file revision used by the video indexes across a copy.
async function copyForConsolidation(source: string, destination: string) {
  const stat = await fs.promises.stat(source);
  await fs.promises.copyFile(source, destination, fs.constants.COPYFILE_EXCL);
  // Avoid rounding nanoseconds on systems where copyFile preserves mtime.
  const copy = await fs.promises.stat(destination);
  if (copy.mtimeMs !== stat.mtimeMs) {
    await fs.promises.utimes(destination, stat.atimeMs / 1000, stat.mtimeMs / 1000);
  }
}

type ConsolidateTagFilesInput = [string, string];
const consolidateTagFiles =
  (db: Database) =>
  async (event: IpcMainInvokeEvent, args: ConsolidateTagFilesInput) => {
    const [tagLabel, targetDir] = args;

    // Create a subfolder named after the tag inside the target directory
    const tagDir = path.join(targetDir, tagLabel);
    if (!fs.existsSync(tagDir)) {
      fs.mkdirSync(tagDir, { recursive: true });
    }

    const mediaItems = await db.all(
      `SELECT DISTINCT m.path
       FROM media m
       JOIN media_tag_by_category mtc ON m.path = mtc.media_path
       WHERE mtc.tag_label = $1`,
      [tagLabel]
    );

    let copied = 0;
    let errors = 0;

    for (const item of mediaItems) {
      const sourcePath = item.path;
      let fileName = path.basename(sourcePath);
      let destPath = path.join(tagDir, fileName);

      // Handle filename collisions with numeric suffix
      let counter = 1;
      const ext = path.extname(fileName);
      const base = path.basename(fileName, ext);
      while (fs.existsSync(destPath) && destPath !== sourcePath) {
        fileName = `${base}_${counter}${ext}`;
        destPath = path.join(tagDir, fileName);
        counter++;
      }

      // Skip if source and destination are the same
      if (destPath === sourcePath) {
        continue;
      }

      try {
        await copyForConsolidation(sourcePath, destPath);
        await moveMedia(db)(event, [sourcePath, destPath]);
        copied++;
      } catch (e) {
        console.error(`Failed to copy ${sourcePath} to ${destPath}:`, e);
        errors++;
      }
    }

    return { copied, errors, total: mediaItems.length };
  };

type ConsolidateCategoryFilesInput = [string, string];
const consolidateCategoryFiles =
  (db: Database) =>
  async (event: IpcMainInvokeEvent, args: ConsolidateCategoryFilesInput) => {
    const [categoryLabel, targetDir] = args;

    // Create a subfolder named after the category inside the target directory
    const categoryDir = path.join(targetDir, categoryLabel);
    if (!fs.existsSync(categoryDir)) {
      fs.mkdirSync(categoryDir, { recursive: true });
    }

    // Query media grouped by tag so we can create subfolders per tag
    const mediaItems = await db.all(
      `SELECT DISTINCT m.path, mtc.tag_label
       FROM media m
       JOIN media_tag_by_category mtc ON m.path = mtc.media_path
       WHERE mtc.category_label = $1`,
      [categoryLabel]
    );

    let copied = 0;
    let errors = 0;
    const alreadyCopied = new Map<string, string>();

    for (const item of mediaItems) {
      const sourcePath = item.path;
      const tagLabel = item.tag_label;
      const tagDir = path.join(categoryDir, tagLabel);

      if (!fs.existsSync(tagDir)) {
        fs.mkdirSync(tagDir, { recursive: true });
      }

      // If this file was already copied to a different tag subfolder,
      // use the same source path (it may have been updated)
      const effectiveSource = alreadyCopied.get(sourcePath) || sourcePath;

      let fileName = path.basename(effectiveSource);
      let destPath = path.join(tagDir, fileName);

      let counter = 1;
      const ext = path.extname(fileName);
      const base = path.basename(fileName, ext);
      while (fs.existsSync(destPath) && destPath !== effectiveSource) {
        fileName = `${base}_${counter}${ext}`;
        destPath = path.join(tagDir, fileName);
        counter++;
      }

      if (destPath === effectiveSource) {
        continue;
      }

      try {
        await copyForConsolidation(effectiveSource, destPath);

        // Only update DB path on first copy (avoid double-updating)
        if (!alreadyCopied.has(sourcePath)) {
          await moveMedia(db)(event, [sourcePath, destPath]);
          alreadyCopied.set(sourcePath, destPath);
        }

        copied++;
      } catch (e) {
        console.error(`Failed to copy ${effectiveSource} to ${destPath}:`, e);
        errors++;
      }
    }

    return { copied, errors, total: mediaItems.length };
  };

export {
  loadCategories,
  loadCategoryTags,
  loadAllTags,
  getTag,
  getTagCount,
  getCategoryCount,
  createTag,
  createAssignment,
  createCategory,
  deleteAssignment,
  updateAssignmentWeight,
  updateTagWeight,
  fetchTagPreview,
  renameCategory,
  deleteCategory,
  renameTag,
  moveTag,
  orderTags,
  deleteTag,
  loadTagsByMediaPath,
  selectNewPath,
  updateTimestamp,
  removeTimestamp,
  updateTagDescription,
  updateCategoryDescription,
  updateCategoryTagViewMode,
  updateCategoryTagGrouping,
  updateCategoryThumbnailShape,
  loadTagGroups,
  createTagGroup,
  renameTagGroup,
  deleteTagGroup,
  updateTagGroupWeight,
  updateTagGroupHidden,
  updateTagGroupViewMode,
  setTagGroup,
  applyEloOrdering,
  consolidateTagFiles,
  consolidateCategoryFiles,
};
