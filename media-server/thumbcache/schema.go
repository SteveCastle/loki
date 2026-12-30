package thumbcache

// Derive the eviction class once when owners or metadata change. A search
// result promoted to a saved tag can use precisely the same physical file.
// Unknown ownership and inventory outside the managed tree fail closed.
const class = `CASE
	WHEN managed=0 OR EXISTS (SELECT 1 FROM owners o
		WHERE o.path=entries.path AND o.profile=entries.profile AND o.ms=entries.ms
		AND o.purpose NOT IN ('file','search')) THEN 'protected'
	WHEN EXISTS (SELECT 1 FROM owners o WHERE o.path=entries.path AND o.profile=entries.profile
		AND o.ms=entries.ms AND o.purpose='search')
		AND NOT EXISTS (SELECT 1 FROM owners o WHERE o.path=entries.path AND o.profile=entries.profile
		AND o.ms=entries.ms AND o.purpose='file') THEN 'search'
	WHEN profile='i1200' THEN 'large'
	WHEN profile IN ('i100','i600') THEN 'image'
	WHEN profile IN ('v448','v100') THEN 'video'
	ELSE 'protected' END`

// The totals let automatic maintenance decide whether a size cap is exceeded
// without scanning the cache. Age-based cleanup only visits the expired
// prefix of the LRU index. Last-access writes never update the totals.
const schema = `
BEGIN IMMEDIATE;
CREATE TABLE IF NOT EXISTS entries(
	id INTEGER PRIMARY KEY, path TEXT NOT NULL, profile TEXT NOT NULL, ms INTEGER NOT NULL,
	file TEXT NOT NULL, bytes INTEGER NOT NULL, mtime INTEGER NOT NULL, source_mtime INTEGER NOT NULL,
	start_ms INTEGER NOT NULL, end_ms INTEGER NOT NULL, version INTEGER NOT NULL,
	managed INTEGER NOT NULL, accessed INTEGER NOT NULL, class TEXT NOT NULL DEFAULT 'protected',
	UNIQUE(path,profile,ms)
);
CREATE INDEX IF NOT EXISTS by_file ON entries(file);
CREATE UNIQUE INDEX IF NOT EXISTS object_file ON entries(file) WHERE managed=1;
CREATE INDEX IF NOT EXISTS lru ON entries(class,accessed,id,bytes);
CREATE INDEX IF NOT EXISTS lru_global ON entries(accessed,id) WHERE class!='protected';
CREATE INDEX IF NOT EXISTS moments ON entries(path,ms) WHERE ms>=0;
CREATE TABLE IF NOT EXISTS owners(
	path TEXT NOT NULL, profile TEXT NOT NULL, ms INTEGER NOT NULL,
	library TEXT NOT NULL, purpose TEXT NOT NULL, id TEXT NOT NULL,
	PRIMARY KEY(path,profile,ms,library,purpose,id)
) WITHOUT ROWID;
CREATE INDEX IF NOT EXISTS owners_library ON owners(library,purpose);
CREATE TABLE IF NOT EXISTS totals(class TEXT PRIMARY KEY, count INTEGER NOT NULL, bytes INTEGER NOT NULL);
CREATE TABLE IF NOT EXISTS settings(id INTEGER PRIMARY KEY CHECK(id=1),policy TEXT NOT NULL);

CREATE TRIGGER IF NOT EXISTS add_entry AFTER INSERT ON entries BEGIN
	INSERT INTO totals VALUES(NEW.class,1,NEW.bytes)
		ON CONFLICT(class) DO UPDATE SET count=count+1,bytes=bytes+NEW.bytes;
	UPDATE entries SET class=` + class + ` WHERE id=NEW.id;
END;
CREATE TRIGGER IF NOT EXISTS reclassify AFTER UPDATE OF managed,path ON entries BEGIN
	DELETE FROM owners WHERE OLD.managed=0 AND NEW.managed=1
		AND path=NEW.path AND profile=NEW.profile AND ms=NEW.ms AND purpose='legacy';
	UPDATE entries SET class=` + class + ` WHERE id=NEW.id;
END;
CREATE TRIGGER IF NOT EXISTS change_size AFTER UPDATE OF class,bytes ON entries
	WHEN NEW.class!=OLD.class OR NEW.bytes!=OLD.bytes BEGIN
	UPDATE totals SET count=count-1, bytes=bytes-OLD.bytes WHERE class=OLD.class;
	INSERT INTO totals VALUES(NEW.class,1,NEW.bytes)
		ON CONFLICT(class) DO UPDATE SET count=count+1,bytes=bytes+NEW.bytes;
END;
CREATE TRIGGER IF NOT EXISTS remove_entry AFTER DELETE ON entries BEGIN
	UPDATE totals SET count=count-1, bytes=bytes-OLD.bytes WHERE class=OLD.class;
	DELETE FROM owners WHERE path=OLD.path AND profile=OLD.profile AND ms=OLD.ms
		AND purpose IN ('search','file','legacy');
END;
CREATE TRIGGER IF NOT EXISTS add_owner AFTER INSERT ON owners BEGIN
	UPDATE entries SET class=` + class + ` WHERE path=NEW.path AND profile=NEW.profile AND ms=NEW.ms;
END;
CREATE TRIGGER IF NOT EXISTS remove_owner AFTER DELETE ON owners BEGIN
	UPDATE entries SET class=` + class + ` WHERE path=OLD.path AND profile=OLD.profile AND ms=OLD.ms;
END;
COMMIT;`
