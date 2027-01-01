import { Database } from '../main/database';
import { deleteAssignment } from '../main/taxonomy';

it('keeps other timestamps when deleting a single chip and supports explicit bulk removal', async () => {
  const db = new Database(':memory:');
  await db.ready;
  try {
    await db.run(`CREATE TABLE media_tag_by_category (
      media_path TEXT, tag_label TEXT, time_stamp REAL)`);
    await db.run(`INSERT INTO media_tag_by_category VALUES
      ('a.mp4','dog',NULL), ('a.mp4','dog',0),
      ('a.mp4','dog',-1), ('a.mp4','dog',22.5)`);
    const stamps = () =>
      db.all('SELECT time_stamp FROM media_tag_by_category ORDER BY time_stamp');
    const remove = (timestamp: number | null, exactTimestamp: boolean) =>
      deleteAssignment(db)({} as never, [
        'a.mp4',
        {
          tag_label: 'dog',
          category_label: 'People',
          time_stamp: timestamp,
          exactTimestamp,
        },
      ]);
    expect(await remove(null, true)).toEqual({ hasRemaining: true });
    expect(await stamps()).toEqual([{ time_stamp: -1 }, { time_stamp: 22.5 }]);
    await remove(-1, true);
    expect(await stamps()).toEqual([{ time_stamp: 22.5 }]);
    await remove(0, false);
    expect(await stamps()).toEqual([]);
  } finally {
    await db.close();
  }
});
