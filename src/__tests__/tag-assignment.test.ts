import { Database } from '../main/database';
import { createAssignment } from '../main/taxonomy';
import { listTagArgs, resultTagTime } from '../renderer/tag-assignment';

it('uses the search playback timestamp only for timed results', () => {
  expect(resultTagTime({ momentStart: 10, timeStamp: 12.375 })).toBe(12.375);
  expect(resultTagTime({ momentStart: 0, timeStamp: 0 })).toBe(-1);
  expect(resultTagTime({ timeStamp: 23 })).toBeNull();
  expect(resultTagTime({ timeStamp: 0 })).toBeNull();
  expect(resultTagTime({ momentStart: 0 })).toBeNull();
  expect(listTagArgs([{ path: 'a.mp4', timeStamp: 13, momentStart: 10 }], 'tag', 'cat', true))
    .toEqual([['a.mp4'], 'tag', 'cat', 13, true]);
});

it('stores separate native tags for each matched moment in a mixed selection', async () => {
  const db = new Database(':memory:');
  await db.ready;
  try {
    await db.run(`CREATE TABLE media_tag_by_category (
      media_path TEXT, tag_label TEXT, category_label TEXT, time_stamp REAL,
      weight REAL, created_at INTEGER, PRIMARY KEY(media_path, tag_label, category_label, time_stamp))`);
    const assign = createAssignment(db, async () => '');
    const items = [
      { path: 'a.mp4', momentStart: 0, timeStamp: 0 },
      { path: 'b.jpg' },
      { path: 'a.mp4', momentStart: 8, timeStamp: 9.375 },
    ];
    const args = listTagArgs(items, 'dog', 'animal', false);
    await assign({} as never, args as Parameters<typeof assign>[1]);
    expect(await db.all('SELECT media_path, time_stamp FROM media_tag_by_category ORDER BY weight')).toEqual([
      { media_path: 'a.mp4', time_stamp: -1 },
      { media_path: 'b.jpg', time_stamp: 0 },
      { media_path: 'a.mp4', time_stamp: 9.375 },
    ]);
  } finally {
    await db.close();
  }
}, 10000);
