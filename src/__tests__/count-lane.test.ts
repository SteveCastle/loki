// Tag counts are asked for a screenful at a time. On the shared connection
// everything else, tag thumbnails included, queued behind them.
import fs from 'fs';
import os from 'os';
import path from 'path';
import { Database } from '../main/database';
import { closeCountLane, runCount, setCountDbPath } from '../main/count-lane';
import { getCategoryCount, getTagCount } from '../main/taxonomy';

jest.mock('electron', () => ({ app: {} }));
jest.mock('../main/queryLog', () => ({ logQuery: jest.fn() }));

let dir: string;
let shared: Database;

beforeEach(async () => {
  dir = fs.mkdtempSync(path.join(os.tmpdir(), 'count-lane-'));
  const file = path.join(dir, 'lib.sqlite');
  shared = new Database(file);
  await shared.ready;
  // A view that takes a good while to count stands in for a huge tag.
  await shared.run(`CREATE VIEW media_tag_by_category AS
    WITH RECURSIVE c(x) AS (SELECT 1 UNION ALL SELECT x + 1 FROM c WHERE x < 1000000)
    SELECT x AS media_path, 'big' AS tag_label, 'cat' AS category_label FROM c`);
  setCountDbPath(file);
});

afterEach(async () => {
  await closeCountLane();
  setCountDbPath('');
  await shared.close();
  fs.rmSync(dir, { recursive: true, force: true });
});

test.each([
  ['tag', () => getTagCount(shared)({} as any, ['big'])],
  ['category', () => getCategoryCount(shared)({} as any, ['cat'])],
])('other queries do not wait for %s counts', async (_name, count) => {
  const order: string[] = [];
  // More than the four threads sqlite3's work runs on.
  const counting = Promise.all(
    Array.from({ length: 8 }, () =>
      count().then((n: number) => {
        order.push('count');
        return n;
      })
    )
  );
  await new Promise((r) => {
    setTimeout(r, 50);
  });
  await shared.get('SELECT 1').then(() => order.push('other'));
  await expect(counting).resolves.toEqual(Array(8).fill(1000000));
  expect(order.indexOf('other')).toBeLessThan(2);
});

test('counts still work when the second connection is not available', async () => {
  setCountDbPath('');
  await expect(getTagCount(shared)({} as any, ['big'])).resolves.toBe(1000000);
});

test('switching libraries discards counts waiting in the queue', async () => {
  const pending = runCount(shared, 'SELECT 1 AS count', []);
  setCountDbPath(path.join(dir, 'other.sqlite'));
  await expect(pending).resolves.toBeUndefined();
  expect(fs.existsSync(path.join(dir, 'other.sqlite'))).toBe(false);
});
