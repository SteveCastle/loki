# Thumbnail storage

Open **Settings → Database → Thumbnail storage** with the media server connected. The cache manager lives on the server. It records usage in a separate SQLite database without migrating the media library. Electron can continue reading local previews when the service is unavailable. Offline generation uses the compatible cache directories until the manager is available again.

## First use

1. Leave **Limit cleanup to search previews** selected while the cache learns which files you view. Regular previews have no automatic expiry in this mode.
2. Browse as usual. A cache hit can adopt a single legacy file without walking its directory or opening the original.
3. Use **Cache maintenance ? Scan files** to register known legacy previews in bulk. This is optional. It reads the existing files and library records without re-encoding the media. The usage display covers indexed previews. Unrecognized hashes and extra copies outside the index are excluded.
4. Check **Analyze** to review storage and potential savings. The estimate includes files that would qualify with general cleanup enabled. It can differ from actual savings because the service removes whole files, skips locked files and protects recent activity.
5. Change the limits and save. Clear **Limit cleanup to search previews** when ready to apply general retention to managed files. Pinned previews and timestamped tags stay protected.

## Retention

| Setting | Initial value |
| --- | ---: |
| Search preview age since last use | 24 hours |
| Search preview budget | 1,024 MiB |
| Small and standard images | 180 days |
| Large images | 60 days |
| Videos | 180 days |
| Global limit | Disabled |
| WebP quality for new photos | 85 |

Zero disables an age or size limit. The manager checks shortly after startup and hourly. It removes expired candidates and then the least recently used eligible files over budget. New activity gets a five-minute grace period. The limit can be exceeded when protected files alone exceed the budget. **Clear search previews** explicitly removes eligible search-only previews regardless of age. It leaves saved and pinned content alone.

Usage is tracked from preview requests and successful tile loads. Repeated accesses coalesce in memory and flush in batches every 45 seconds, at capacity, before cleanup and on shutdown. The time reflects activity in Lowkey. Opening a file directly in Explorer or Finder does not extend its life. A crash can lose recent unflushed touches. Offline activity can be reported when the same library reconnects during the session.

## Moments and ownership

The cache key uses the exact source path, integer milliseconds and generation profile. The midpoint and the first frame are distinct. Standard and large requests for a video share a 448 px preview. The small tier has a separate 100 px profile. Images retain separate resolutions.

A search hit and a saved tag at the same timestamp share the preview. Tag references are synchronized after edits and before expiry, including neighboring library databases. Removing a single tag cannot release a clip another tag still references. **Pin previews** protects the selected standard previews independently of tags. **Unpin previews** releases that library's manual pin. For training, use **Copy thumbnails** and paste the MP4s into your dataset. Those copies belong to the dataset and are outside cache management.

**Regenerate thumbnails** replaces selected video previews through the media server. New video previews are silent H.264 MP4s. A four-second window centers on the requested time and shifts inward at the boundaries. Short videos use the available duration. The long edge is capped at 448 px. There is no explicit frame-rate reduction. The x264 veryfast preset and CRF 21 apply to newly encoded clips. Replacing thumbnails does not change embeddings.

## Storage and recovery

The default location is `thumbnails/thumbnails.sqlite` beside the library, with generated files below `thumbnails/objects/aa/bb/`. The two directory levels use the leading bytes of the digest. Detected network database volumes use a local cache under the server account's cache directory. The panel reports the actual location. Persistent S3 thumbnails continue using the existing bucket workflow. Temporary S3 search previews stay local.

- **Scan files** discovers existing files by reproducing the original filename rules. Legacy files remain protected in their original locations.
- **Consolidate** copies recognized previews to managed storage and preserves the originals for older viewers. It can increase disk use. It does not transcode files or reclaim the original space.
- **Reconcile** checks for missing artifacts and abandoned temporary writes. Stale entries can be regenerated on demand.
- **Rebuild index** reconciles the index and recovers known files from source and tag records. Digest filenames cannot recover arbitrary forgotten search timestamps or manual pins after loss of the index. Keep the sidecar if you need to preserve pin and access history.

Maintenance is serialized. A shared library that cannot be read blocks retention until its ownership can be checked. General cleanup does not remove original media, old unclassified hashes, or training data. The existing orphan cleanup task is a separate operation for the legacy directories.
