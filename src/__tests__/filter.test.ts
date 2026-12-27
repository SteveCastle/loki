import filter from '../renderer/filter';
import type { Item } from '../renderer/state';

// Mock the file-types module
jest.mock('file-types', () => ({
  getMediaType: (fileName: string) => {
    const ext = fileName.split('.').pop()?.toLowerCase();
    if (['jpg', 'jpeg', 'png', 'gif', 'webp'].includes(ext || '')) {
      return 'static';
    }
    if (['mp4', 'mov', 'webm', 'mkv'].includes(ext || '')) {
      return 'motion';
    }
    if (['mp3', 'wav', 'flac'].includes(ext || '')) {
      return 'audio';
    }
    return 'all';
  },
}));

describe('filter', () => {
  const createItem = (
    path: string,
    mtimeMs: number = Date.now(),
    options: Partial<Item> = {}
  ): Item => ({
    path,
    mtimeMs,
    ...options,
  });

  const sampleLibrary: Item[] = [
    createItem('/photos/zebra.jpg', 1000),
    createItem('/photos/apple.png', 2000),
    createItem('/videos/movie.mp4', 3000),
    createItem('/music/song.mp3', 4000),
    createItem('/photos/banana.jpg', 5000),
  ];

  beforeEach(() => {
    // Reset memoization cache between tests by using unique libraryLoadIds
  });

  describe('media type filtering', () => {
    it('should return all items when filter is "all"', () => {
      const result = filter('test-1', '', sampleLibrary, 'all', 'name');
      expect(result).toHaveLength(5);
    });

    it('should filter to only static images when filter is "static"', () => {
      const result = filter('test-2', '', sampleLibrary, 'static', 'name');
      expect(result).toHaveLength(3);
      expect(result.every((item) => item.path.match(/\.(jpg|png)$/))).toBe(
        true
      );
    });

    it('should filter to only videos when filter is "video"', () => {
      const result = filter('test-3', '', sampleLibrary, 'video', 'name');
      expect(result).toHaveLength(1);
      expect(result[0].path).toBe('/videos/movie.mp4');
    });

    it('should filter to only audio when filter is "audio"', () => {
      const result = filter('test-4', '', sampleLibrary, 'audio', 'name');
      expect(result).toHaveLength(1);
      expect(result[0].path).toBe('/music/song.mp3');
    });
  });

  describe('sorting by name', () => {
    it('should sort alphabetically by path using natural compare', () => {
      const result = filter('test-5', '', sampleLibrary, 'all', 'name');
      const paths = result.map((item) => item.path);
      expect(paths).toEqual([
        '/music/song.mp3',
        '/photos/apple.png',
        '/photos/banana.jpg',
        '/photos/zebra.jpg',
        '/videos/movie.mp4',
      ]);
    });

    it('should handle natural sorting with numbers correctly', () => {
      const numberedItems: Item[] = [
        createItem('/photo1.jpg', 1000),
        createItem('/photo10.jpg', 2000),
        createItem('/photo2.jpg', 3000),
        createItem('/photo20.jpg', 4000),
      ];
      const result = filter('test-6', '', numberedItems, 'all', 'name');
      const paths = result.map((item) => item.path);
      expect(paths).toEqual([
        '/photo1.jpg',
        '/photo2.jpg',
        '/photo10.jpg',
        '/photo20.jpg',
      ]);
    });
  });

  it('keeps Date independent of Modified and uses disk times for folder items', () => {
    const items = [
      createItem('a.jpg', 300, { modifiedMs: 0 }),
      createItem('b.jpg', 100, { modifiedMs: 400 }),
      createItem('c.jpg', 200),
    ];
    const paths = (sort: 'date' | 'modified') =>
      filter('separate-dates', '', items, 'all', sort).map((i) => i.path);
    expect(paths('date')).toEqual(['a.jpg', 'c.jpg', 'b.jpg']);
    expect(paths('modified')).toEqual(['b.jpg', 'c.jpg', 'a.jpg']);
  });

  describe('sorting by date', () => {
    it('should sort by modification time descending (newest first)', () => {
      const result = filter('test-7', '', sampleLibrary, 'all', 'date');
      const times = result.map((item) => item.mtimeMs);
      expect(times).toEqual([5000, 4000, 3000, 2000, 1000]);
    });
  });

  describe('sorting by weight', () => {
    it('should sort by weight ascending', () => {
      const weightedItems: Item[] = [
        createItem('/a.jpg', 1000, { weight: 30 }),
        createItem('/b.jpg', 2000, { weight: 10 }),
        createItem('/c.jpg', 3000, { weight: 20 }),
      ];
      const result = filter('test-8', '', weightedItems, 'all', 'weight');
      expect(result.map((item) => item.weight)).toEqual([10, 20, 30]);
    });

    it('should handle undefined weights as 0', () => {
      const weightedItems: Item[] = [
        createItem('/a.jpg', 1000, { weight: 10 }),
        createItem('/b.jpg', 2000),
        createItem('/c.jpg', 3000, { weight: 5 }),
      ];
      const result = filter('test-9', '', weightedItems, 'all', 'weight');
      expect(result.map((item) => item.weight)).toEqual([undefined, 5, 10]);
    });
  });

  describe('sorting by elo', () => {
    it('should sort by elo descending (highest first)', () => {
      const eloItems: Item[] = [
        createItem('/a.jpg', 1000, { elo: 1400 }),
        createItem('/b.jpg', 2000, { elo: 1600 }),
        createItem('/c.jpg', 3000, { elo: 1500 }),
      ];
      const result = filter('test-10', '', eloItems, 'all', 'elo');
      expect(result.map((item) => item.elo)).toEqual([1600, 1500, 1400]);
    });

    it('should default missing elo to 1500', () => {
      const eloItems: Item[] = [
        createItem('/a.jpg', 1000, { elo: 1400 }),
        createItem('/b.jpg', 2000),
        createItem('/c.jpg', 3000, { elo: 1600 }),
      ];
      const result = filter('test-11', '', eloItems, 'all', 'elo');
      // 1600 > 1500 (default) > 1400
      expect(result.map((item) => item.path)).toEqual([
        '/c.jpg',
        '/b.jpg',
        '/a.jpg',
      ]);
    });
  });

  describe('shuffle sorting', () => {
    it('should produce deterministic order based on libraryLoadId', () => {
      const result1 = filter('shuffle-1', '', sampleLibrary, 'all', 'shuffle');
      const result2 = filter('shuffle-1', '', sampleLibrary, 'all', 'shuffle');
      expect(result1.map((i) => i.path)).toEqual(result2.map((i) => i.path));
    });

    it('should produce different order with different libraryLoadId', () => {
      const result1 = filter('shuffle-a', '', sampleLibrary, 'all', 'shuffle');
      const result2 = filter('shuffle-b', '', sampleLibrary, 'all', 'shuffle');
      // Different seeds should (very likely) produce different orders
      const order1 = result1.map((i) => i.path).join(',');
      const order2 = result2.map((i) => i.path).join(',');
      // This could theoretically fail if we're extremely unlucky
      expect(order1).not.toBe(order2);
    });

    // Regression: the seed used to be folded into a djb2 hash as a string
    // prefix, so counter-like seeds ("1", "2", "3", ...) produced orders that
    // were near-rotations of each other — the reported "shuffle always gives
    // the same shuffle". Consecutive seeds must now decorrelate.
    it('should decorrelate consecutive counter-like seeds', () => {
      const many: Item[] = Array.from({ length: 500 }, (_, i) =>
        createItem(`/photos/IMG_${String(i).padStart(4, '0')}.jpg`, i)
      );
      const orders = ['1', '2', '3', '4', '5'].map((seed) =>
        filter(seed, '', many, 'all', 'shuffle').map((i) => i.path)
      );

      // No two seeds may agree on more than a trivial number of positions,
      // and neighbours must not be carried over wholesale between seeds.
      for (let a = 0; a < orders.length; a++) {
        for (let b = a + 1; b < orders.length; b++) {
          const samePos = orders[a].filter((p, i) => orders[b][i] === p).length;
          expect(samePos).toBeLessThan(10);

          const posB = new Map(orders[b].map((p, i) => [p, i]));
          let adjacentPreserved = 0;
          for (let i = 0; i < orders[a].length - 1; i++) {
            const d =
              (posB.get(orders[a][i + 1]) as number) -
              (posB.get(orders[a][i]) as number);
            if (d === 1) adjacentPreserved++;
          }
          expect(adjacentPreserved).toBeLessThan(25); // 5% of 499 pairs
        }
      }
    });

    it('should not drop or duplicate items', () => {
      const many: Item[] = Array.from({ length: 300 }, (_, i) =>
        createItem(`/photos/IMG_${i}.jpg`, i, i % 3 === 0 ? { elo: 1500 } : {})
      );
      const result = filter('shuffle-integrity', '', many, 'all', 'shuffle');
      expect(result).toHaveLength(many.length);
      expect(new Set(result.map((i) => i.path)).size).toBe(many.length);
    });

    it('should spread each item across positions over many seeds', () => {
      const five: Item[] = ['a', 'b', 'c', 'd', 'e'].map((n) =>
        createItem(`/${n}.jpg`, 1000)
      );
      const positions = new Set<number>();
      for (let s = 0; s < 200; s++) {
        const result = filter(`spread-${s}`, '', five, 'all', 'shuffle');
        positions.add(result.findIndex((i) => i.path === '/a.jpg'));
      }
      // A uniform shuffle reaches every slot; a degenerate one gets stuck.
      expect(positions.size).toBe(5);
    });

    it('should prioritize items without elo ratings in shuffle', () => {
      const mixedEloItems: Item[] = [
        createItem('/a.jpg', 1000, { elo: 1500 }),
        createItem('/b.jpg', 2000),
        createItem('/c.jpg', 3000, { elo: 1600 }),
        createItem('/d.jpg', 4000),
      ];
      const result = filter(
        'shuffle-elo',
        '',
        mixedEloItems,
        'all',
        'shuffle'
      );
      // Items without elo should come first
      const firstTwo = result.slice(0, 2);
      expect(firstTwo.every((item) => !item.elo)).toBe(true);
    });
  });

  describe('stream sorting', () => {
    it('should preserve original order when using stream sort', () => {
      const result = filter('stream-1', '', sampleLibrary, 'all', 'stream');
      expect(result.map((i) => i.path)).toEqual(sampleLibrary.map((i) => i.path));
    });
  });

  describe('memoization', () => {
    it('should return cached result for same cacheKey', () => {
      const lib = [...sampleLibrary];
      const result1 = filter('memo-test', '', lib, 'all', 'name');
      // Mutate the array (this shouldn't affect cached result)
      lib.push(createItem('/new.jpg', 9999));
      const result2 = filter('memo-test', '', lib, 'all', 'name');
      // Should return cached result, not include the new item
      expect(result1).toBe(result2);
      expect(result2).toHaveLength(5);
    });

    it('should invalidate cache when libraryLoadId changes', () => {
      const lib = [...sampleLibrary];
      const result1 = filter('memo-1', '', lib, 'all', 'shuffle');
      const result2 = filter('memo-2', '', lib, 'all', 'shuffle');
      // A new libraryLoadId re-seeds the shuffle: a fresh result
      expect(result1).not.toBe(result2);
    });

    // Every single-item edit mints a new libraryLoadId. Those must not
    // re-sort the whole library (seconds at 1M items for a name sort).
    describe('incremental updates across libraryLoadIds', () => {
      const big = (n: number) =>
        Array.from({ length: n }, (_, i) =>
          createItem(`/p/img${(i * 7919) % n}.jpg`, i, { elo: 1500 + (i % 97) })
        );

      it('reuses the order when only item fields changed in place', () => {
        const lib = big(50);
        const r1 = filter('inc-a1', '', lib, 'all', 'name');
        const r2 = filter('inc-a2', '', [...lib], 'all', 'name');
        expect(r2).toBe(r1);
      });

      it('re-sorts elo after an in-place elo update', () => {
        const lib = big(50);
        const r1 = filter('inc-b1', '', lib, 'all', 'elo');
        const last = r1[r1.length - 1];
        last.elo = 99999;
        const r2 = filter('inc-b2', '', [...lib], 'all', 'elo');
        expect(r2[0]).toBe(last);
      });

      it('drops removed items from the cached view, keeping its order', () => {
        for (const sortBy of ['name', 'date', 'elo', 'shuffle'] as const) {
          const lib = big(200);
          const r1 = filter(`inc-c1-${sortBy}`, '', lib, 'all', sortBy);
          const gone = new Set([lib[3], lib[150], lib[199]]);
          const next = lib.filter((x) => !gone.has(x));
          const r2 = filter(`inc-c2-${sortBy}`, '', next, 'all', sortBy);
          expect(r2).toEqual(r1.filter((x) => !gone.has(x)));
        }
      });

      it('does a full pass when items were added', () => {
        const lib = big(20);
        filter('inc-d1', '', lib, 'all', 'name');
        const added = createItem('/p/aaa.jpg', 0);
        const r2 = filter('inc-d2', '', [...lib, added], 'all', 'name');
        expect(r2[0]).toBe(added);
        expect(r2).toHaveLength(21);
      });
    });

    it('sorts names in natural order', () => {
      const lib = ['/a/img10.jpg', '/a/IMG2.jpg', '/a/img1.jpg', '/a/b-2.jpg'].map(
        (p) => createItem(p)
      );
      expect(filter('nat-1', '', lib, 'all', 'name').map((i) => i.path)).toEqual([
        '/a/b-2.jpg',
        '/a/img1.jpg',
        '/a/IMG2.jpg',
        '/a/img10.jpg',
      ]);
    });

    it('should invalidate cache when filter changes', () => {
      const result1 = filter('filter-cache', '', sampleLibrary, 'all', 'name');
      const result2 = filter('filter-cache', '', sampleLibrary, 'static', 'name');
      expect(result1.length).not.toBe(result2.length);
    });

    it('should invalidate cache when sortBy changes', () => {
      const result1 = filter('sort-cache', '', sampleLibrary, 'all', 'name');
      const result2 = filter('sort-cache', '', sampleLibrary, 'all', 'date');
      expect(result1[0].path).not.toBe(result2[0].path);
    });
  });

  describe('edge cases', () => {
    it('should handle empty library', () => {
      const result = filter('empty', '', [], 'all', 'name');
      expect(result).toEqual([]);
    });

    it('should handle single item', () => {
      const single = [createItem('/single.jpg', 1000)];
      const result = filter('single', '', single, 'all', 'name');
      expect(result).toHaveLength(1);
      expect(result[0].path).toBe('/single.jpg');
    });

    it('should return library as-is when no filtering or sorting needed', () => {
      // When textFilter, filters, and sortBy are all falsy
      const result = filter('passthrough', '', sampleLibrary, '' as any, '' as any);
      expect(result).toBe(sampleLibrary);
    });
  });
});
