jest.mock('electron', () => ({ shell: { trashItem: jest.fn() } }));

import fs from 'fs';
import os from 'os';
import path from 'path';
import { Database } from '../main/database';
import { eraseMediaReferences, moveMedia } from '../main/media';
import {
  consolidateTagFiles,
  consolidateCategoryFiles,
} from '../main/taxonomy';

const event = {} as never;
let db: Database;
const state = ['video_index_state', 'video_transcript_state'];
const vectors = [
  'video_frame_embedding',
  'video_clip_embedding',
  'video_transcript_embedding',
];

beforeEach(async () => {
  db = new Database(':memory:');
  await db.ready;
  await db.run('PRAGMA foreign_keys = ON');
  await db.run('CREATE TABLE media (path TEXT PRIMARY KEY)');
  await db.run('CREATE TABLE battle (winner_path TEXT, loser_path TEXT)');
  await db.run(`CREATE TABLE media_tag_by_category (
    media_path TEXT REFERENCES media(path), tag_label TEXT, category_label TEXT)`);
  for (const table of [
    'media_embedding',
    'embedding_changes',
    'embedding_repairs',
  ]) {
    await db.run(`CREATE TABLE ${table} (media_path TEXT)`);
  }
  // Model the server's source IDs and cleanup triggers. Moves must leave
  // the potentially very large sample tables alone.
  for (const table of state) {
    await db.run(
      `CREATE TABLE ${table} (id INTEGER PRIMARY KEY, media_path TEXT, model TEXT, UNIQUE(media_path,model))`
    );
  }
  for (const [i, table] of vectors.entries()) {
    await db.run(`CREATE TABLE ${table} (source INTEGER PRIMARY KEY)`);
    await db.run(`INSERT INTO ${table} VALUES (?)`, [i + 1]);
    await db.run(`CREATE TRIGGER remove_${table} AFTER DELETE ON ${
      state[i === 2 ? 1 : 0]
    }
      BEGIN DELETE FROM ${table} WHERE source=OLD.id; END`);
  }
});

afterEach(async () => db.close());

async function seed(file: string) {
  await db.run('INSERT INTO media VALUES (?)', [file]);
  await db.run("INSERT INTO media_tag_by_category VALUES (?, 'sun', 'scene')", [
    file,
  ]);
  await db.run(
    "INSERT INTO video_index_state VALUES (1, ?, 'frame'), (2, ?, 'motion')",
    [file, file]
  );
  await db.run("INSERT INTO video_transcript_state VALUES (3, ?, 'speech')", [
    file,
  ]);
  await db.run('INSERT INTO media_embedding VALUES (?)', [file]);
  await db.run('INSERT INTO embedding_repairs VALUES (?)', [file]);
}

async function expectTracks(file: string) {
  for (const [i, table] of vectors.entries()) {
    const owner = state[i === 2 ? 1 : 0];
    expect(
      await db.all(
        `SELECT media_path, source FROM ${table} JOIN ${owner} ON source=id`
      )
    ).toEqual([{ media_path: file, source: i + 1 }]);
  }
  expect(await db.all('SELECT * FROM embedding_repairs')).toEqual([
    { media_path: file },
  ]);
}

it('relinks all tracks on a folder move and rename, including cache invalidations', async () => {
  const original = 'C:\\old\\file.mp4';
  const renamed = 'D:\\new\\item.mp4';
  await seed(original);
  const move = moveMedia(db);
  await move(event, ['C:\\old', 'D:\\new', true, true]);
  await expectTracks(original);
  expect(await db.all('SELECT * FROM embedding_changes')).toEqual([]);
  await move(event, ['C:\\old', 'D:\\new', true]);
  await expectTracks('D:\\new\\file.mp4');
  await move(event, ['D:\\new\\file.mp4', renamed]);
  await expectTracks(renamed);
  expect(
    await db.all(
      'SELECT DISTINCT media_path FROM embedding_changes ORDER BY media_path'
    )
  ).toEqual(
    [original, 'D:\\new\\file.mp4', renamed].map((media_path) => ({
      media_path,
    }))
  );
  await eraseMediaReferences(db, renamed);
  for (const table of [...vectors, ...state, 'embedding_repairs']) {
    expect(await db.all(`SELECT * FROM ${table}`)).toEqual([]);
  }
});

it('repairs duplicate anchors and removes orphan tracks even without a media row', async () => {
  await db.run(
    'CREATE TABLE duplicate_group (id INTEGER PRIMARY KEY, anchor_path TEXT)'
  );
  await db.run(
    'CREATE TABLE duplicate_member (group_id INTEGER, media_path TEXT, score REAL, excluded INTEGER)'
  );
  await db.run("INSERT INTO duplicate_group VALUES (1, '/old.mp4')");
  await db.run(`INSERT INTO duplicate_member VALUES
    (1, '/old.mp4', 1, 0), (1, '/other.mp4', .9, 0), (1, '/last.mp4', .8, 0)`);
  await seed('/old.mp4');
  await moveMedia(db)(event, ['/old.mp4', '/new.mp4']);
  expect(
    (await db.get('SELECT anchor_path FROM duplicate_group')).anchor_path
  ).toBe('/new.mp4');
  await db.run('DELETE FROM media_tag_by_category');
  await db.run('DELETE FROM media');
  await eraseMediaReferences(db, '/new.mp4');
  expect(
    (await db.get('SELECT anchor_path FROM duplicate_group')).anchor_path
  ).toBe('/other.mp4');
  await eraseMediaReferences(db, '/other.mp4');
  for (const table of [
    ...vectors,
    ...state,
    'duplicate_group',
    'duplicate_member',
  ]) {
    expect(await db.all(`SELECT * FROM ${table}`)).toEqual([]);
  }
});

it('rolls back the entire relink if a video track conflicts', async () => {
  await seed('/old.mp4');
  await db.run(
    "INSERT INTO video_transcript_state VALUES (4, '/new.mp4', 'speech')"
  );
  await expect(moveMedia(db)(event, ['/old.mp4', '/new.mp4'])).rejects.toThrow(
    /UNIQUE/
  );
  await expectTracks('/old.mp4');
  expect(await db.all('SELECT * FROM media')).toEqual([{ path: '/old.mp4' }]);
  expect(await db.all('SELECT * FROM embedding_changes')).toEqual([]);
});

it('keeps the same video samples through tag and category consolidation', async () => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'video-paths-'));
  try {
    const source = path.join(dir, 'item.mp4');
    fs.writeFileSync(source, 'test');
    await seed(source);
    await consolidateTagFiles(db)(event, ['sun', dir]);
    await expectTracks(path.join(dir, 'sun', 'item.mp4'));
    await consolidateCategoryFiles(db)(event, ['scene', dir]);
    await expectTracks(path.join(dir, 'scene', 'sun', 'item.mp4'));
  } finally {
    fs.rmSync(dir, { recursive: true, force: true });
  }
});
